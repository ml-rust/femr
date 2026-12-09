//! Two-step bolt preload of tetrahedral joints: split-section pretension, then a locked
//! pretension closure under service loads, with joint contact pairs iterated in the same
//! augmented-Lagrangian outer loop.

use femr_core::{FemrError, TetMesh};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use crate::options::{SolveOptions, check_cancelled};
use crate::solid::assembly::{assemble_loads, assemble_stiffness};
use crate::solid::contact::pair::{
    AlConstraints, AlSystem, FORCE_SCALE_FLOOR_N, FrictionalPairs, MultiplierUpdate, PreparedPair,
    al_outer_loop, orthonormal_tangents, prepare_pairs, structural_solution,
};
use crate::solid::contact::types::{
    BoltPreloadConfig, BoltPreloadSolution, BoltResult, BoltSpec, ContactPair, ContactState,
    PairContactSolution,
};
use crate::solid::csr::{TripletCsrBuilder, add_rank1, add_scaled};
use crate::solid::problem::{
    ResolvedMaterials, TetStructuralProblem, check_tet_supports, collect_support_maps,
    partition_dofs, validate_mesh,
};
use crate::solid::vec3::{dot3, norm3, scale3, sub3};
use crate::sparse::SparseCsrMatrix;
use crate::tensor_bridge::check_float_dtype;

/// Bolt axes with length at or below this value are degenerate (dimensionless direction).
const DEGENERATE_AXIS_LENGTH: f64 = 1e-18;

/// Validated bolt with its unit axis and transverse frame.
#[derive(Debug, Clone, PartialEq)]
struct PreparedBolt {
    target_force_n: f64,
    /// `F_p / n_pairs` in N.
    force_per_pair_n: f64,
    axis: [f64; 3],
    tangent1: [f64; 3],
    tangent2: [f64; 3],
    pairs: Vec<(usize, usize)>,
    lock_n_per_m: f64,
}

/// Validates every bolt against the node count and builds its frame.
fn prepare_bolts(n_nodes: usize, bolts: &[BoltSpec]) -> Result<Vec<PreparedBolt>, FemrError> {
    if bolts.is_empty() {
        return Err(FemrError::InvalidParameter(
            "solve_tet_bolt_preload requires at least one BoltSpec".to_string(),
        ));
    }
    let mut prepared = Vec::with_capacity(bolts.len());
    for (bi, bolt) in bolts.iter().enumerate() {
        if !bolt.pretension_force_n.is_finite() || bolt.pretension_force_n < 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "bolt {bi} pretension_force_n must be finite and >= 0, got {}",
                bolt.pretension_force_n
            )));
        }
        if !bolt.lock_stiffness_n_per_m.is_finite() || bolt.lock_stiffness_n_per_m <= 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "bolt {bi} lock_stiffness_n_per_m must be finite and > 0, got {}",
                bolt.lock_stiffness_n_per_m
            )));
        }
        if bolt.split_node_pairs.is_empty() {
            return Err(FemrError::InvalidParameter(format!(
                "bolt {bi} split_node_pairs must be non-empty"
            )));
        }
        for &(up, lo) in &bolt.split_node_pairs {
            if up >= n_nodes || lo >= n_nodes || up == lo {
                return Err(FemrError::InvalidParameter(format!(
                    "bolt {bi} invalid split pair ({up}, {lo}) for {n_nodes} nodes"
                )));
            }
        }
        let ax_len = norm3(bolt.axis);
        if !ax_len.is_finite() || ax_len <= DEGENERATE_AXIS_LENGTH {
            return Err(FemrError::InvalidParameter(format!(
                "bolt {bi} axis must be finite and non-zero, got {:?}",
                bolt.axis
            )));
        }
        let axis = scale3(bolt.axis, ax_len.recip());
        let (tangent1, tangent2) = orthonormal_tangents(axis);
        prepared.push(PreparedBolt {
            target_force_n: bolt.pretension_force_n,
            force_per_pair_n: bolt.pretension_force_n / bolt.split_node_pairs.len() as f64,
            axis,
            tangent1,
            tangent2,
            pairs: bolt.split_node_pairs.clone(),
            lock_n_per_m: bolt.lock_stiffness_n_per_m,
        });
    }
    Ok(prepared)
}

/// Coefficients `(dof, c)` of the pair difference `(u_up - u_lo) . dir`.
fn pair_diff_coeffs(up: usize, lo: usize, dir: [f64; 3]) -> [(usize, f64); 6] {
    [
        (3 * up, dir[0]),
        (3 * up + 1, dir[1]),
        (3 * up + 2, dir[2]),
        (3 * lo, -dir[0]),
        (3 * lo + 1, -dir[1]),
        (3 * lo + 2, -dir[2]),
    ]
}

/// Pair difference `(u_up - u_lo) . dir` of validated nodes (`u.len() == 3 * nodes`).
fn pair_diff(u: &[f64], up: usize, lo: usize, dir: [f64; 3]) -> f64 {
    let u_up = [u[3 * up], u[3 * up + 1], u[3 * up + 2]];
    let u_lo = [u[3 * lo], u[3 * lo + 1], u[3 * lo + 2]];
    dot3(sub3(u_up, u_lo), dir)
}

/// Step of a [`BoltPreload`] constraint set.
#[derive(Debug, Clone, Copy, PartialEq)]
enum BoltStep<'c> {
    /// Pretension forces, transverse tie, and planar-section coupling.
    Pretension,
    /// Axial lock around the per-pair preload closures (one slice per bolt) and transverse tie.
    Service(&'c [Vec<f64>]),
}

/// Bolt pretension and lock penalties. They carry no multipliers, so each update is neutral
/// and the bolts only shape the system the contact multipliers iterate on.
struct BoltPreload<'b> {
    bolts: &'b [PreparedBolt],
    step: BoltStep<'b>,
}

impl BoltPreload<'_> {
    /// Pretension step of one bolt: `-F_p / n` along the pair difference, transverse tie
    /// `k_lock (c_t1 c_t1^T + c_t2 c_t2^T)`, and planar-section coupling
    /// `(u_up - u_lo) . axis = (u_up0 - u_lo0) . axis` for every pair after the first.
    fn assemble_pretension(bolt: &PreparedBolt, penalty: &mut TripletCsrBuilder, f: &mut [f64]) {
        let Some(&(up0, lo0)) = bolt.pairs.first() else {
            return;
        };
        let c_ax0 = pair_diff_coeffs(up0, lo0, bolt.axis);
        for (pair_idx, &(up, lo)) in bolt.pairs.iter().enumerate() {
            let c_ax = pair_diff_coeffs(up, lo, bolt.axis);
            add_scaled(f, &c_ax, -bolt.force_per_pair_n);
            add_rank1(
                penalty,
                &pair_diff_coeffs(up, lo, bolt.tangent1),
                bolt.lock_n_per_m,
            );
            add_rank1(
                penalty,
                &pair_diff_coeffs(up, lo, bolt.tangent2),
                bolt.lock_n_per_m,
            );
            if pair_idx > 0 {
                let mut diff_plane = [(0usize, 0.0_f64); 12];
                for (k, (&a, &(dof0, c0))) in c_ax.iter().zip(c_ax0.iter()).enumerate() {
                    diff_plane[k] = a;
                    diff_plane[6 + k] = (dof0, -c0);
                }
                add_rank1(penalty, &diff_plane, bolt.lock_n_per_m);
            }
        }
    }

    /// Service step of one bolt: axial lock `F = F_p / n + k_lock ((u_up - u_lo) . axis +
    /// delta_p)` per pair (stiffness `k_lock c_ax c_ax^T`, load `-(F_p / n + k_lock delta_p)
    /// c_ax`) and transverse tie.
    fn assemble_service(
        bolt: &PreparedBolt,
        closures: &[f64],
        penalty: &mut TripletCsrBuilder,
        f: &mut [f64],
    ) {
        for (&(up, lo), &delta_p) in bolt.pairs.iter().zip(closures.iter()) {
            let c_ax = pair_diff_coeffs(up, lo, bolt.axis);
            add_rank1(penalty, &c_ax, bolt.lock_n_per_m);
            add_rank1(
                penalty,
                &pair_diff_coeffs(up, lo, bolt.tangent1),
                bolt.lock_n_per_m,
            );
            add_rank1(
                penalty,
                &pair_diff_coeffs(up, lo, bolt.tangent2),
                bolt.lock_n_per_m,
            );
            add_scaled(
                f,
                &c_ax,
                -(bolt.force_per_pair_n + bolt.lock_n_per_m * delta_p),
            );
        }
    }
}

impl AlConstraints for BoltPreload<'_> {
    fn assemble(&self, penalty: &mut TripletCsrBuilder, f_eff: &mut [f64]) {
        match self.step {
            BoltStep::Pretension => {
                for bolt in self.bolts {
                    Self::assemble_pretension(bolt, penalty, f_eff);
                }
            }
            BoltStep::Service(closures) => {
                for (bolt, c) in self.bolts.iter().zip(closures.iter()) {
                    Self::assemble_service(bolt, c, penalty, f_eff);
                }
            }
        }
    }

    fn update(&mut self, _u: &[f64]) -> MultiplierUpdate {
        MultiplierUpdate {
            changed: false,
            max_penetration_m: 0.0,
            max_force_change_n: 0.0,
            force_scale_n: FORCE_SCALE_FLOOR_N,
        }
    }
}

/// Two constraint sets iterated together: assembles `A` then `B`, updates both, and merges
/// the convergence measures (any state change, largest penetration, force change, and scale).
impl<A: AlConstraints, B: AlConstraints> AlConstraints for (A, B) {
    fn assemble(&self, penalty: &mut TripletCsrBuilder, f_eff: &mut [f64]) {
        self.0.assemble(penalty, f_eff);
        self.1.assemble(penalty, f_eff);
    }

    fn update(&mut self, u: &[f64]) -> MultiplierUpdate {
        let a = self.0.update(u);
        let b = self.1.update(u);
        MultiplierUpdate {
            changed: a.changed || b.changed,
            max_penetration_m: a.max_penetration_m.max(b.max_penetration_m),
            max_force_change_n: a.max_force_change_n.max(b.max_force_change_n),
            force_scale_n: a.force_scale_n.max(b.force_scale_n),
        }
    }
}

/// Mesh, materials, and DOF partition shared by both steps.
struct BoltModel<'m> {
    mesh: &'m TetMesh,
    mats: ResolvedMaterials<'m>,
    k_base: SparseCsrMatrix,
    fixed: Vec<[bool; 3]>,
    free: Vec<usize>,
    constrained: Vec<usize>,
    prescribed: Vec<f64>,
}

/// Runs one step: bolts and fresh contact pairs in one augmented-Lagrangian loop. Returns the
/// step solution and its final displacement vector.
fn run_step<R>(
    client: &R::Client,
    model: &BoltModel<'_>,
    f_base: &[f64],
    bolts: BoltPreload<'_>,
    pairs: &[PreparedPair],
    config: &BoltPreloadConfig,
    options: &SolveOptions,
) -> Result<(PairContactSolution, Vec<f64>), FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = options.cancel.as_deref();
    let system = AlSystem {
        k_base: &model.k_base,
        f_base,
        free: &model.free,
        constrained: &model.constrained,
        prescribed: &model.prescribed,
    };
    let mut constraints = (bolts, FrictionalPairs::new(pairs.to_vec()));
    let outcome =
        al_outer_loop::<R, _>(client, &system, &mut constraints, &config.contact, cancel)?;
    let structural = structural_solution(model.mesh, &model.mats, &model.fixed, &outcome)?;
    let pairs = constraints.1.results(&outcome.u);
    let solution = PairContactSolution {
        structural,
        pairs,
        iterations: outcome.iterations,
        history: outcome.history,
        converged: outcome.converged,
    };
    Ok((solution, outcome.u))
}

/// Solves a two-step bolted joint on elastic `Tet4`/`Tet10` bodies of one mesh.
///
/// **Preload step**: with no external load, each bolt pulls its split pairs together with
/// `F_p / n_pairs` per pair along the axis, ties the transverse pair differences with
/// `k_lock`, and couples every pair's axial difference to the first pair's (planar cut). The
/// closure `delta_p = (u_lower - u_upper) . axis` of every pair is measured.
///
/// **Service step**: the problem's nodal loads and tractions act, each pair is locked axially
/// around its preload closure with `k_lock`, and the transverse tie stays. The final bolt
/// force is `sum(F_p / n + k_lock ((u_upper - u_lower) . axis + delta_p))`.
///
/// Both steps iterate the bolt penalties together with `pairs` (node-to-surface contact with
/// Coulomb friction, starting from fresh multipliers in each step) in the augmented-Lagrangian
/// outer loop of [`solve_tet_pair_contact`](crate::solid::contact::solve_tet_pair_contact),
/// with the same convergence test. Supports and prescribed displacements apply in both steps.
/// Per-element materials come from `problem.materials`.
///
/// Returns [`FemrError::Cancelled`] when `options.cancel` is set (polled per iteration and
/// inside solves), [`FemrError::DegenerateGeometry`] for a degenerate mesh or master face, and
/// [`FemrError::InvalidParameter`] for an invalid config, dtype, material assignment, support
/// set, load, bolt, or pair, or a failed linear solve. An unconverged step still returns;
/// check [`BoltPreloadSolution::converged`].
pub fn solve_tet_bolt_preload<R>(
    client: &R::Client,
    problem: &TetStructuralProblem<'_>,
    bolts: &[BoltSpec],
    pairs: &[ContactPair],
    config: &BoltPreloadConfig,
    options: &SolveOptions,
) -> Result<BoltPreloadSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = options.cancel.as_deref();
    check_cancelled(cancel)?;
    config.validate()?;
    check_float_dtype::<R>(config.contact.dtype)?;
    let mesh = problem.mesh;
    validate_mesh(mesh)?;
    let mats = problem.materials.resolve(mesh.elements.len())?;
    check_tet_supports(mesh.nodes.len(), problem.supports)?;
    let prepared_bolts = prepare_bolts(mesh.nodes.len(), bolts)?;
    let prepared_pairs = prepare_pairs(mesh, pairs)?;

    let k_base = assemble_stiffness(mesh, &mats, cancel)?;
    let f_service = assemble_loads(mesh, problem.nodal_loads, problem.tractions)?;
    let (fixed, prescribed_map) = collect_support_maps(mesh.nodes.len(), problem.supports)?;
    let (free, constrained, prescribed) = partition_dofs(&fixed, &prescribed_map);
    let model = BoltModel {
        mesh,
        mats,
        k_base,
        fixed,
        free,
        constrained,
        prescribed,
    };

    // Preload step: pretension forces only, no external load.
    let f_preload = vec![0.0_f64; f_service.len()];
    let pretension = BoltPreload {
        bolts: &prepared_bolts,
        step: BoltStep::Pretension,
    };
    let (preload, u_preload) = run_step::<R>(
        client,
        &model,
        &f_preload,
        pretension,
        &prepared_pairs,
        config,
        options,
    )?;

    // delta_p = (u_lo - u_up) . axis per pair.
    let closures: Vec<Vec<f64>> = prepared_bolts
        .iter()
        .map(|b| {
            b.pairs
                .iter()
                .map(|&(up, lo)| -pair_diff(&u_preload, up, lo, b.axis))
                .collect()
        })
        .collect();

    let locked = BoltPreload {
        bolts: &prepared_bolts,
        step: BoltStep::Service(&closures),
    };
    let (service, u_service) = run_step::<R>(
        client,
        &model,
        &f_service,
        locked,
        &prepared_pairs,
        config,
        options,
    )?;

    let bolt_results = prepared_bolts
        .iter()
        .zip(closures)
        .map(|(b, pair_closures_m)| {
            let final_axial_force_n = b
                .pairs
                .iter()
                .zip(pair_closures_m.iter())
                .map(|(&(up, lo), &delta_p)| {
                    let rel_ax = pair_diff(&u_service, up, lo, b.axis);
                    b.force_per_pair_n + b.lock_n_per_m * (rel_ax + delta_p)
                })
                .sum();
            let pretension_closure_m =
                pair_closures_m.iter().sum::<f64>() / pair_closures_m.len() as f64;
            BoltResult {
                target_force_n: b.target_force_n,
                pair_closures_m,
                pretension_closure_m,
                final_axial_force_n,
            }
        })
        .collect();

    let flange_clamping_force_n = service.pairs.iter().map(|p| p.normal_force_n).sum();
    let flange_separated = !service.pairs.is_empty()
        && service
            .pairs
            .iter()
            .all(|p| p.state == ContactState::Separated);
    let converged = preload.converged && service.converged;
    Ok(BoltPreloadSolution {
        preload,
        service,
        bolts: bolt_results,
        flange_clamping_force_n,
        flange_separated,
        converged,
    })
}
