//! Node-to-surface pair contact with Coulomb friction between tetrahedral bodies: pair
//! preparation and projection, and an outer augmented-Lagrangian loop of linear solves.

use std::sync::atomic::AtomicBool;

use femr_core::{FemrError, TetMesh};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use crate::equilibrium::reaction_equilibrium_report;
use crate::options::{SolveOptions, check_cancelled};
use crate::solid::assembly::{assemble_loads, assemble_stiffness};
use crate::solid::contact::types::{
    ContactIterationRecord, ContactPair, ContactPairResult, ContactState, PairContactConfig,
    PairContactSolution,
};
use crate::solid::csr::{TripletCsrBuilder, add_rank1, add_scaled};
use crate::solid::linear::solve_spd_auto;
use crate::solid::problem::{
    ResolvedMaterials, TetStructuralProblem, check_tet_supports, collect_support_maps,
    partition_dofs, validate_mesh,
};
use crate::solid::static_solve::{TetStaticSolution, solve_partitioned};
use crate::solid::stress::recover_stresses;
use crate::solid::vec3::{cross3, dot3, nodal_displacements, norm3, scale3, sub3};
use crate::sparse::SparseCsrMatrix;
use crate::tensor_bridge::{check_all_finite, check_float_dtype};

/// Pairs with initial gap at or below this value start closed (`Stick`), in m (`1e-6 mm` in the
/// millimetre reference).
const INITIAL_CLOSED_GAP_M: f64 = 1e-9;

/// Master faces with `|(x1 - x0) x (x2 - x0)|` at or below this value are degenerate, in `m^2`
/// (`1e-18 mm^2` in the millimetre reference).
const DEGENERATE_FACE_CROSS_M2: f64 = 1e-24;

/// Projection Gram determinants at or below this value fall back to the centroid, in `m^4`
/// (`1e-24 mm^4` in the millimetre reference).
const DEGENERATE_GRAM_DET_M4: f64 = 1e-36;

/// Clamped barycentric weight sums at or below this value fall back to the centroid.
const BARYCENTRIC_SUM_FLOOR: f64 = 1e-24;

/// Stick tangential penalty stiffness as a fraction of the normal stiffness.
const TANGENT_STIFFNESS_RATIO: f64 = 0.5;

/// Slack of the stick test `||f_t,trial|| <= mu f_n + slack`, in N.
const STICK_SLACK_N: f64 = 1e-12;

/// Lower bound of the force scale of the multiplier convergence test, in N.
pub(super) const FORCE_SCALE_FLOOR_N: f64 = 1.0;

/// Validated pair with its projection frame on the undeformed master face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct PreparedPair {
    slave_node: usize,
    master_face: [usize; 3],
    weights: [f64; 3],
    normal: [f64; 3],
    tangent1: [f64; 3],
    tangent2: [f64; 3],
    initial_gap_m: f64,
    k_n: f64,
    k_t: f64,
    mu: f64,
    area_m2: f64,
}

/// Unit tangents `(t1, t2)` completing the right-handed frame `(t1, t2, n)`.
pub(super) fn orthonormal_tangents(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_v = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1_raw = cross3(n, ref_v);
    let t1 = scale3(t1_raw, norm3(t1_raw).recip());
    let t2 = cross3(n, t1);
    (t1, t2)
}

/// Barycentric weights of the projection of `p` onto triangle `abc`, clamped to the triangle
/// and renormalized.
fn project_point_barycentric(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let v0 = sub3(b, a);
    let v1 = sub3(c, a);
    let v2 = sub3(p, a);
    let d00 = dot3(v0, v0);
    let d01 = dot3(v0, v1);
    let d11 = dot3(v1, v1);
    let d20 = dot3(v2, v0);
    let d21 = dot3(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() <= DEGENERATE_GRAM_DET_M4 {
        return [1.0 / 3.0; 3];
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;
    let uc = u.clamp(0.0, 1.0);
    let vc = v.clamp(0.0, 1.0);
    let wc = w.clamp(0.0, 1.0);
    let sum = uc + vc + wc;
    if sum <= BARYCENTRIC_SUM_FLOOR {
        [1.0 / 3.0; 3]
    } else {
        [uc / sum, vc / sum, wc / sum]
    }
}

/// Validates every pair against the mesh and projects each slave node onto its master face.
pub(super) fn prepare_pairs(
    mesh: &TetMesh,
    pairs: &[ContactPair],
) -> Result<Vec<PreparedPair>, FemrError> {
    let n_nodes = mesh.nodes.len();
    let mut prepared = Vec::with_capacity(pairs.len());
    for (idx, p) in pairs.iter().enumerate() {
        let Some(&xs) = mesh.nodes.get(p.slave_node) else {
            return Err(FemrError::InvalidParameter(format!(
                "contact pair {idx} slave_node {} >= node count ({n_nodes})",
                p.slave_node
            )));
        };
        let mut xm = [[0.0_f64; 3]; 3];
        for (slot, &m) in xm.iter_mut().zip(p.master_face.iter()) {
            let Some(&x) = mesh.nodes.get(m) else {
                return Err(FemrError::InvalidParameter(format!(
                    "contact pair {idx} master_face node {m} >= node count ({n_nodes})"
                )));
            };
            if m == p.slave_node {
                return Err(FemrError::InvalidParameter(format!(
                    "contact pair {idx} slave_node {m} also appears in master_face"
                )));
            }
            *slot = x;
        }
        if !p.normal_stiffness_n_per_m.is_finite() || p.normal_stiffness_n_per_m <= 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "contact pair {idx} normal_stiffness_n_per_m must be finite and > 0, got {}",
                p.normal_stiffness_n_per_m
            )));
        }
        if !p.friction_coefficient.is_finite() || p.friction_coefficient < 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "contact pair {idx} friction_coefficient must be finite and >= 0, got {}",
                p.friction_coefficient
            )));
        }
        if !p.contact_area_m2.is_finite() || p.contact_area_m2 <= 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "contact pair {idx} contact_area_m2 must be finite and > 0, got {}",
                p.contact_area_m2
            )));
        }

        let [x0, x1, x2] = xm;
        let raw_n = cross3(sub3(x1, x0), sub3(x2, x0));
        let n_len = norm3(raw_n);
        if !n_len.is_finite() || n_len <= DEGENERATE_FACE_CROSS_M2 {
            return Err(FemrError::DegenerateGeometry(format!(
                "contact pair {idx} has a degenerate master_face triangle"
            )));
        }
        let normal = scale3(raw_n, n_len.recip());
        let weights = project_point_barycentric(xs, x0, x1, x2);
        let x_proj = [
            weights[0] * x0[0] + weights[1] * x1[0] + weights[2] * x2[0],
            weights[0] * x0[1] + weights[1] * x1[1] + weights[2] * x2[1],
            weights[0] * x0[2] + weights[1] * x1[2] + weights[2] * x2[2],
        ];
        let (tangent1, tangent2) = orthonormal_tangents(normal);
        prepared.push(PreparedPair {
            slave_node: p.slave_node,
            master_face: p.master_face,
            weights,
            normal,
            tangent1,
            tangent2,
            initial_gap_m: dot3(sub3(xs, x_proj), normal),
            k_n: p.normal_stiffness_n_per_m,
            k_t: TANGENT_STIFFNESS_RATIO * p.normal_stiffness_n_per_m,
            mu: p.friction_coefficient,
            area_m2: p.contact_area_m2,
        });
    }
    Ok(prepared)
}

/// Coefficients `(dof, c)` of the relative displacement `(u_s - sum(w_m u_m)) . dir`.
fn pair_dof_coeffs(pair: &PreparedPair, dir: [f64; 3]) -> [(usize, f64); 12] {
    let mut out = [(0usize, 0.0_f64); 12];
    for (d, slot) in out.iter_mut().take(3).enumerate() {
        *slot = (3 * pair.slave_node + d, dir[d]);
    }
    for (m, (&node, &weight)) in pair.master_face.iter().zip(pair.weights.iter()).enumerate() {
        for (d, &c) in dir.iter().enumerate() {
            out[3 + 3 * m + d] = (3 * node + d, -weight * c);
        }
    }
    out
}

/// Relative displacement `u_s - sum(w_m u_m)` of a validated pair (`u.len() == 3 * nodes`).
fn relative_displacement(pair: &PreparedPair, u: &[f64]) -> [f64; 3] {
    let s = 3 * pair.slave_node;
    let us = [u[s], u[s + 1], u[s + 2]];
    let mut um = [0.0_f64; 3];
    for (&w, &m) in pair.weights.iter().zip(pair.master_face.iter()) {
        let base = 3 * m;
        um[0] += w * u[base];
        um[1] += w * u[base + 1];
        um[2] += w * u[base + 2];
    }
    sub3(us, um)
}

/// Convergence measures of one multiplier update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct MultiplierUpdate {
    pub(super) changed: bool,
    pub(super) max_penetration_m: f64,
    pub(super) max_force_change_n: f64,
    pub(super) force_scale_n: f64,
}

/// Constraint set iterated by [`al_outer_loop`]: adds its penalty stiffness and multiplier
/// forces to the linear system, then updates its multipliers from the solved displacement.
pub(super) trait AlConstraints {
    /// Adds the constraint stiffness to `penalty` and the constraint forces to `f_eff`.
    fn assemble(&self, penalty: &mut TripletCsrBuilder, f_eff: &mut [f64]);

    /// Updates the multipliers and states from the displacement `u` of the last solve.
    fn update(&mut self, u: &[f64]) -> MultiplierUpdate;
}

/// Node-to-surface pairs with normal and Coulomb tangential multipliers.
pub(super) struct FrictionalPairs {
    pairs: Vec<PreparedPair>,
    lambda_n: Vec<f64>,
    lambda_t: Vec<[f64; 2]>,
    state: Vec<ContactState>,
}

impl FrictionalPairs {
    pub(super) fn new(pairs: Vec<PreparedPair>) -> Self {
        let state = pairs
            .iter()
            .map(|p| {
                if p.initial_gap_m <= INITIAL_CLOSED_GAP_M {
                    ContactState::Stick
                } else {
                    ContactState::Separated
                }
            })
            .collect();
        Self {
            lambda_n: vec![0.0; pairs.len()],
            lambda_t: vec![[0.0; 2]; pairs.len()],
            state,
            pairs,
        }
    }

    /// Per-pair results at displacement `u`.
    pub(super) fn results(&self, u: &[f64]) -> Vec<ContactPairResult> {
        self.pairs
            .iter()
            .zip(self.lambda_n.iter())
            .zip(self.lambda_t.iter())
            .zip(self.state.iter())
            .map(|(((pair, &f_n), lt), &state)| {
                let u_rel = relative_displacement(pair, u);
                let u_t1 = dot3(u_rel, pair.tangent1);
                let u_t2 = dot3(u_rel, pair.tangent2);
                ContactPairResult {
                    normal_force_n: f_n,
                    contact_pressure_pa: f_n / pair.area_m2,
                    tangential_force_n: (lt[0] * lt[0] + lt[1] * lt[1]).sqrt(),
                    final_gap_m: pair.initial_gap_m + dot3(u_rel, pair.normal),
                    slip_m: (u_t1 * u_t1 + u_t2 * u_t2).sqrt(),
                    state,
                }
            })
            .collect()
    }
}

impl AlConstraints for FrictionalPairs {
    fn assemble(&self, penalty: &mut TripletCsrBuilder, f_eff: &mut [f64]) {
        for (((pair, &f_n), lt), &state) in self
            .pairs
            .iter()
            .zip(self.lambda_n.iter())
            .zip(self.lambda_t.iter())
            .zip(self.state.iter())
        {
            if state == ContactState::Separated {
                continue;
            }
            let c_n = pair_dof_coeffs(pair, pair.normal);
            add_rank1(penalty, &c_n, pair.k_n);
            let rhs_n = f_n - pair.k_n * pair.initial_gap_m;
            add_scaled(f_eff, &c_n, rhs_n);
            if pair.mu > 0.0 {
                let c_t1 = pair_dof_coeffs(pair, pair.tangent1);
                let c_t2 = pair_dof_coeffs(pair, pair.tangent2);
                if state == ContactState::Stick {
                    add_rank1(penalty, &c_t1, pair.k_t);
                    add_rank1(penalty, &c_t2, pair.k_t);
                }
                add_scaled(f_eff, &c_t1, -lt[0]);
                add_scaled(f_eff, &c_t2, -lt[1]);
            }
        }
    }

    fn update(&mut self, u: &[f64]) -> MultiplierUpdate {
        let mut out = MultiplierUpdate {
            changed: false,
            max_penetration_m: 0.0,
            max_force_change_n: 0.0,
            force_scale_n: FORCE_SCALE_FLOOR_N,
        };
        for (((pair, lambda_n), lambda_t), state) in self
            .pairs
            .iter()
            .zip(self.lambda_n.iter_mut())
            .zip(self.lambda_t.iter_mut())
            .zip(self.state.iter_mut())
        {
            let u_rel = relative_displacement(pair, u);
            let g_n = pair.initial_gap_m + dot3(u_rel, pair.normal);
            let f_n_trial = *lambda_n - pair.k_n * g_n;

            if f_n_trial > 0.0 {
                out.max_force_change_n = out.max_force_change_n.max((f_n_trial - *lambda_n).abs());
                out.force_scale_n = out.force_scale_n.max(f_n_trial.abs());
                *lambda_n = f_n_trial;
                if g_n < 0.0 {
                    out.max_penetration_m = out.max_penetration_m.max(-g_n);
                }
                let next_state = if pair.mu > 0.0 {
                    let ft_trial = [
                        lambda_t[0] + pair.k_t * dot3(u_rel, pair.tangent1),
                        lambda_t[1] + pair.k_t * dot3(u_rel, pair.tangent2),
                    ];
                    let ft_norm = (ft_trial[0] * ft_trial[0] + ft_trial[1] * ft_trial[1]).sqrt();
                    let limit = pair.mu * *lambda_n;
                    let (next_lt, next_st) = if ft_norm <= limit + STICK_SLACK_N {
                        (ft_trial, ContactState::Stick)
                    } else {
                        let scale = limit / ft_norm;
                        (
                            [ft_trial[0] * scale, ft_trial[1] * scale],
                            ContactState::Slip,
                        )
                    };
                    let df = ((next_lt[0] - lambda_t[0]).powi(2)
                        + (next_lt[1] - lambda_t[1]).powi(2))
                    .sqrt();
                    out.max_force_change_n = out.max_force_change_n.max(df);
                    *lambda_t = next_lt;
                    next_st
                } else {
                    *lambda_t = [0.0, 0.0];
                    ContactState::Stick
                };
                if next_state != *state {
                    out.changed = true;
                    *state = next_state;
                }
            } else {
                if *state != ContactState::Separated {
                    out.changed = true;
                    *state = ContactState::Separated;
                }
                out.max_force_change_n = out.max_force_change_n.max(lambda_n.abs());
                *lambda_n = 0.0;
                *lambda_t = [0.0, 0.0];
            }
        }
        out
    }
}

/// Fixed linear system around which the constraints iterate: base stiffness and load, and the
/// DOF partition with prescribed values.
pub(super) struct AlSystem<'s> {
    pub(super) k_base: &'s SparseCsrMatrix,
    pub(super) f_base: &'s [f64],
    pub(super) free: &'s [usize],
    pub(super) constrained: &'s [usize],
    pub(super) prescribed: &'s [f64],
}

/// Final iterate of [`al_outer_loop`] with the system of its last solve.
pub(super) struct AlOutcome {
    pub(super) u: Vec<f64>,
    equilibrium_residual: f64,
    k_last: SparseCsrMatrix,
    f_last: Vec<f64>,
    pub(super) iterations: usize,
    pub(super) history: Vec<ContactIterationRecord>,
    pub(super) converged: bool,
}

/// Augmented-Lagrangian outer loop: per iteration, assembles `K_base + K_constraints` and
/// `f_base + f_constraints`, solves the partitioned system (dense direct up to 600 free DOFs,
/// otherwise `IC(0)`/Jacobi PCG), updates the multipliers, and stops when no state changed,
/// the largest penetration is `<= gap_tolerance_m`, and the largest multiplier change is
/// `<= force_tolerance * force_scale`.
pub(super) fn al_outer_loop<R, C>(
    client: &R::Client,
    system: &AlSystem<'_>,
    constraints: &mut C,
    config: &PairContactConfig,
    cancel: Option<&AtomicBool>,
) -> Result<AlOutcome, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
    C: AlConstraints,
{
    let n_dof = system.f_base.len();
    let mut f_eff = vec![0.0_f64; n_dof];
    let mut history = Vec::with_capacity(config.max_iterations);
    let mut last: Option<(Vec<f64>, f64, SparseCsrMatrix)> = None;
    let mut converged = false;

    for _ in 0..config.max_iterations {
        check_cancelled(cancel)?;
        f_eff.copy_from_slice(system.f_base);
        let mut penalty = TripletCsrBuilder::new(n_dof, n_dof);
        constraints.assemble(&mut penalty, &mut f_eff);
        let k_iter = system.k_base.add(&penalty.build())?;
        let (u, residual) = solve_partitioned(
            &k_iter,
            &f_eff,
            system.free,
            system.constrained,
            system.prescribed,
            n_dof,
            cancel,
            |k_ff, rhs| solve_spd_auto::<R>(client, k_ff, rhs, config.dtype, cancel),
        )?;
        check_all_finite(&u, "contact displacement vector")?;
        let update = constraints.update(&u);
        history.push(ContactIterationRecord {
            equilibrium_residual: residual,
            max_penetration_m: update.max_penetration_m,
            max_force_change_n: update.max_force_change_n,
            force_scale_n: update.force_scale_n,
            state_changed: update.changed,
        });
        last = Some((u, residual, k_iter));
        if !update.changed
            && update.max_penetration_m <= config.gap_tolerance_m
            && update.max_force_change_n <= config.force_tolerance * update.force_scale_n
        {
            converged = true;
            break;
        }
    }

    let Some((u, equilibrium_residual, k_last)) = last else {
        return Err(FemrError::InvalidParameter(
            "PairContactConfig max_iterations must be >= 1".to_string(),
        ));
    };
    Ok(AlOutcome {
        u,
        equilibrium_residual,
        k_last,
        f_last: f_eff,
        iterations: history.len(),
        history,
        converged,
    })
}

/// Builds the structural fields of a contact solution from the last solve of `outcome`.
pub(super) fn structural_solution(
    mesh: &TetMesh,
    mats: &ResolvedMaterials<'_>,
    fixed: &[[bool; 3]],
    outcome: &AlOutcome,
) -> Result<TetStaticSolution, FemrError> {
    let report = reaction_equilibrium_report(
        &outcome.k_last,
        &mesh.nodes,
        fixed,
        &outcome.f_last,
        &outcome.u,
        [0.0; 3],
    )?;
    let (displacements_m, max_displacement_m) = nodal_displacements(&outcome.u);
    let stress = recover_stresses(mesh, mats, &outcome.u)?;
    let max_von_mises_pa = stress
        .element_von_mises_pa
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    Ok(TetStaticSolution {
        displacements_m,
        element_von_mises_pa: stress.element_von_mises_pa,
        nodal_stress_pa: stress.nodal_stress_pa,
        max_displacement_m,
        max_von_mises_pa,
        equilibrium_residual: outcome.equilibrium_residual,
        reaction_forces_n: report.reaction_forces_n,
        total_reaction_n: report.net_reaction_force_n,
        total_applied_load_n: report.net_applied_force_n,
        reaction_balance_residual: report.force_imbalance_n,
    })
}

/// Solves static node-to-surface contact with Coulomb friction between elastic `Tet4`/`Tet10`
/// bodies of one mesh by an augmented-Lagrangian outer loop of linear solves.
///
/// Each pair ties a slave node to its projection on a master corner triangle. Pairs with
/// initial gap `<= 1e-9 m` start closed. Every iteration adds `k_n c_n c_n^T` (and, for sticking
/// frictional pairs, `0.5 k_n` tangential terms) and the multiplier forces of closed pairs,
/// solves the linear system, then updates the normal multiplier `f_n = max(f_n - k_n g_n, 0)`
/// and returns the tangential trial force `f_t + 0.5 k_n u_t` to the Coulomb cone
/// `||f_t|| <= mu f_n`. It stops when no pair changed state, penetration is within
/// `config.gap_tolerance_m`, and multipliers changed by at most
/// `config.force_tolerance * max(f_n, 1 N)`. Per-element materials come from
/// `problem.materials`.
///
/// Returns [`FemrError::Cancelled`] when `options.cancel` is set (polled per iteration and
/// inside solves), [`FemrError::DegenerateGeometry`] for a degenerate mesh or master face, and
/// [`FemrError::InvalidParameter`] for an invalid config, dtype, material assignment, support
/// set, load, or pair, or a failed linear solve. An unconverged solve still returns; check
/// [`PairContactSolution::converged`].
pub fn solve_tet_pair_contact<R>(
    client: &R::Client,
    problem: &TetStructuralProblem<'_>,
    pairs: &[ContactPair],
    config: &PairContactConfig,
    options: &SolveOptions,
) -> Result<PairContactSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = options.cancel.as_deref();
    check_cancelled(cancel)?;
    config.validate()?;
    check_float_dtype::<R>(config.dtype)?;
    let mesh = problem.mesh;
    validate_mesh(mesh)?;
    let mats = problem.materials.resolve(mesh.elements.len())?;
    check_tet_supports(mesh.nodes.len(), problem.supports)?;
    let prepared = prepare_pairs(mesh, pairs)?;

    let k_base = assemble_stiffness(mesh, &mats, cancel)?;
    let f_base = assemble_loads(mesh, problem.nodal_loads, problem.tractions)?;
    let (fixed, prescribed) = collect_support_maps(mesh.nodes.len(), problem.supports)?;
    let (free, constrained, u_c) = partition_dofs(&fixed, &prescribed);

    let mut constraints = FrictionalPairs::new(prepared);
    let system = AlSystem {
        k_base: &k_base,
        f_base: &f_base,
        free: &free,
        constrained: &constrained,
        prescribed: &u_c,
    };
    let outcome = al_outer_loop::<R, _>(client, &system, &mut constraints, config, cancel)?;
    let structural = structural_solution(mesh, &mats, &fixed, &outcome)?;
    Ok(PairContactSolution {
        structural,
        pairs: constraints.results(&outcome.u),
        iterations: outcome.iterations,
        history: outcome.history,
        converged: outcome.converged,
    })
}
