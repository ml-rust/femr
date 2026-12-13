//! Linear static elasticity on tetrahedral meshes with preconditioned conjugate gradient on `numr`.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use femr_core::{FemrError, LinearMpc, MpcDof, PilotNode, SolidSupport, TetMesh};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use crate::equilibrium::{ReactionEquilibriumReport, reaction_equilibrium_report};
use crate::options::{SolveOptions, check_cancelled};
use crate::solid::assembly::{
    assemble_all_loads, assemble_loads, assemble_stiffness, assemble_winkler_stiffness,
    rotate_load_vector, rotate_stiffness_csr,
};
use crate::solid::csr::{
    TripletCsrBuilder, add_rank1, add_scaled, global_to_free_map, matvec_into, principal_submatrix,
    subtract_constrained_rhs,
};
use crate::solid::elasticity::TetElasticity;
use crate::solid::linear::{SparsePreconditioner, solve_spd_auto, solve_spd_preconditioned};
use crate::solid::problem::{
    NodalRotation, StaticSolidProblem, TetStructuralProblem, check_rigid_body_restraint,
    check_rigid_body_restraint_with_rotations, collect_nodal_rotations, collect_support_maps,
    partition_dofs, validate_mesh, validate_mpcs_and_pilots, validate_winkler_supports,
};
use crate::solid::stress::recover_stresses;
use crate::solid::vec3::{add3, cross3, nodal_displacements, norm3};
use crate::sparse::SparseCsrMatrix;
use crate::tensor_bridge::check_float_dtype;

/// Linear solver used for the reduced free-DOF system of a tetrahedral static solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StaticLinearSolver {
    /// Preconditioned conjugate gradient with the `preconditioner`, `tolerance`, and
    /// `max_iterations` of [`TetStaticConfig`].
    #[default]
    Preconditioned,
    /// Automatic strategy: a dense direct solve for small systems, otherwise `IC(0)`/Jacobi
    /// preconditioned conjugate gradient with a dense fallback for moderate sizes.
    ///
    /// Ignores the `preconditioner`, `tolerance`, and `max_iterations` of [`TetStaticConfig`];
    /// the `dtype` still applies.
    Auto,
}

/// Configuration of [`solve_tet_static`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TetStaticConfig {
    /// Floating-point precision on the runtime (`F64` or `F32`).
    pub dtype: DType,
    /// Conjugate-gradient preconditioner.
    pub preconditioner: SparsePreconditioner,
    /// Relative residual tolerance of the equilibrated system (`> 0`).
    pub tolerance: f64,
    /// Maximum conjugate-gradient iterations (`>= 1`).
    pub max_iterations: usize,
    /// Linear solver of the reduced system. [`StaticLinearSolver::Auto`] ignores
    /// `preconditioner`, `tolerance`, and `max_iterations`.
    pub linear_solver: StaticLinearSolver,
}

impl Default for TetStaticConfig {
    fn default() -> Self {
        Self {
            dtype: DType::F64,
            preconditioner: SparsePreconditioner::Jacobi,
            tolerance: 1e-10,
            max_iterations: 4_000,
            linear_solver: StaticLinearSolver::Preconditioned,
        }
    }
}

impl TetStaticConfig {
    /// Rejects a non-positive or non-finite tolerance and a zero iteration cap; both are
    /// ignored (and unchecked) under [`StaticLinearSolver::Auto`].
    pub(crate) fn validate(&self) -> Result<(), FemrError> {
        if self.linear_solver == StaticLinearSolver::Auto {
            return Ok(());
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "static solver tolerance must be finite and > 0, got {}",
                self.tolerance
            )));
        }
        if self.max_iterations == 0 {
            return Err(FemrError::InvalidParameter(
                "static solver max_iterations must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Linear static solution of a tetrahedral problem in SI units.
#[derive(Debug, Clone, PartialEq)]
pub struct TetStaticSolution {
    /// Nodal displacements `[ux, uy, uz]` in meters.
    pub displacements_m: Vec<[f64; 3]>,
    /// Representative element von Mises stress in Pa.
    pub element_von_mises_pa: Vec<f64>,
    /// Averaged nodal Cauchy stress `[sxx, syy, szz, sxy, syz, szx]` in Pa.
    pub nodal_stress_pa: Vec<[f64; 6]>,
    /// Maximum nodal displacement magnitude in meters.
    pub max_displacement_m: f64,
    /// Maximum element von Mises stress in Pa.
    pub max_von_mises_pa: f64,
    /// Free-DOF equilibrium residual `||K_ff u_f - (f_f - K_fc u_c)||_2` in N.
    pub equilibrium_residual: f64,
    /// Nodal reaction forces `[Rx, Ry, Rz]` in N (`[0, 0, 0]` on unrestrained DOFs).
    pub reaction_forces_n: Vec<[f64; 3]>,
    /// Sum of reaction forces in N.
    pub total_reaction_n: [f64; 3],
    /// Sum of applied nodal and traction loads in N.
    pub total_applied_load_n: [f64; 3],
    /// Translational reaction balance `||total_applied_load_n + total_reaction_n||_2` in N.
    pub reaction_balance_residual: f64,
}

impl TetStaticSolution {
    /// Returns the displacements as a flat global vector `[ux0, uy0, uz0, ux1, ...]`.
    #[must_use]
    pub fn displacement_vector(&self) -> Vec<f64> {
        self.displacements_m.iter().flatten().copied().collect()
    }
}

/// Partitions `K u = f` into free and constrained DOFs, solves the reduced system with
/// `solve_reduced`, and returns `(full_u, ||K_ff u_f - rhs_f||_2)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_partitioned<F>(
    k_global: &SparseCsrMatrix,
    f_global: &[f64],
    free: &[usize],
    cons: &[usize],
    u_c: &[f64],
    n_dof: usize,
    cancel: Option<&AtomicBool>,
    solve_reduced: F,
) -> Result<(Vec<f64>, f64), FemrError>
where
    F: FnOnce(&SparseCsrMatrix, &[f64]) -> Result<Vec<f64>, FemrError>,
{
    check_cancelled(cancel)?;
    let nf = free.len();
    let mut full_u = vec![0.0_f64; n_dof];
    for (&g, &val) in cons.iter().zip(u_c.iter()) {
        full_u[g] = val;
    }
    if nf == 0 {
        return Ok((full_u, 0.0));
    }

    let g2f = global_to_free_map(n_dof, free)?;
    let k_ff = principal_submatrix(k_global, free, &g2f);
    let mut rhs: Vec<f64> = free.iter().map(|&g| f_global[g]).collect();
    if !cons.is_empty() && u_c.iter().any(|&v| v != 0.0) {
        subtract_constrained_rhs(k_global, free, &full_u, &mut rhs);
    }

    let u_f = solve_reduced(&k_ff, &rhs)?;
    if u_f.len() != nf {
        return Err(FemrError::InvalidParameter(format!(
            "reduced solve returned {} values for {nf} free DOFs",
            u_f.len()
        )));
    }
    for (&g, &val) in free.iter().zip(u_f.iter()) {
        full_u[g] = val;
    }

    let mut ku = vec![0.0_f64; nf];
    matvec_into(&k_ff, &u_f, &mut ku)?;
    let res_sq: f64 = ku
        .iter()
        .zip(rhs.iter())
        .map(|(&kui, &rhsi)| (kui - rhsi) * (kui - rhsi))
        .sum();
    Ok((full_u, res_sq.sqrt()))
}

/// Rejects a cancelled solve, an invalid configuration or dtype, a degenerate mesh, and supports
/// that leave a rigid-body mode free.
pub(crate) fn check_static_inputs<R>(
    mesh: &TetMesh,
    supports: &[SolidSupport],
    config: &TetStaticConfig,
    cancel: Option<&AtomicBool>,
) -> Result<(), FemrError>
where
    R: Runtime<DType = DType>,
{
    check_cancelled(cancel)?;
    config.validate()?;
    check_float_dtype::<R>(config.dtype)?;
    validate_mesh(mesh)?;
    check_rigid_body_restraint(mesh, supports)
}

/// Displacement solution and reaction balance of an assembled linear static system.
pub(crate) struct StaticSystemSolution {
    /// Global displacement vector `[ux0, uy0, uz0, ux1, ...]` in meters.
    pub(crate) full_u: Vec<f64>,
    /// Free-DOF equilibrium residual in N.
    pub(crate) equilibrium_residual: f64,
    /// Reactions and force balance about the origin.
    pub(crate) report: ReactionEquilibriumReport,
    /// Nodal displacements `[ux, uy, uz]` in meters.
    pub(crate) displacements_m: Vec<[f64; 3]>,
    /// Maximum nodal displacement magnitude in meters.
    pub(crate) max_displacement_m: f64,
}

/// Applies `supports` to the assembled `K u = f`, solves the free DOFs with
/// the solver chosen by `config.linear_solver`, and evaluates reactions and nodal displacements.
pub(crate) fn solve_static_system<R>(
    client: &R::Client,
    mesh: &TetMesh,
    supports: &[SolidSupport],
    k_global: &SparseCsrMatrix,
    f_global: &[f64],
    config: &TetStaticConfig,
    cancel: Option<&AtomicBool>,
) -> Result<StaticSystemSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let (fixed, prescribed) = collect_support_maps(n_nodes, supports)?;
    let (free, cons, u_c) = partition_dofs(&fixed, &prescribed);

    let (full_u, equilibrium_residual) = solve_partitioned(
        k_global,
        f_global,
        &free,
        &cons,
        &u_c,
        n_dof,
        cancel,
        |k_ff, rhs| match config.linear_solver {
            StaticLinearSolver::Preconditioned => solve_spd_preconditioned::<R>(
                client,
                k_ff,
                rhs,
                config.preconditioner.to_numr(),
                config.tolerance,
                config.max_iterations,
                config.dtype,
                cancel,
            ),
            StaticLinearSolver::Auto => {
                solve_spd_auto::<R>(client, k_ff, rhs, config.dtype, cancel)
            }
        },
    )?;
    check_cancelled(cancel)?;

    let report =
        reaction_equilibrium_report(k_global, &mesh.nodes, &fixed, f_global, &full_u, [0.0; 3])?;
    let (displacements_m, max_displacement_m) = nodal_displacements(&full_u);
    Ok(StaticSystemSolution {
        full_u,
        equilibrium_residual,
        report,
        displacements_m,
        max_displacement_m,
    })
}

/// Largest element von Mises stress in Pa (`0` for an empty list).
pub(crate) fn max_von_mises(element_von_mises_pa: &[f64]) -> f64 {
    element_von_mises_pa.iter().copied().fold(0.0_f64, f64::max)
}

/// Solves 3D linear static elasticity `K u = f` on a `Tet4` or `Tet10` mesh with Jacobi
/// equilibration and either `numr` preconditioned conjugate gradient or the automatic solver
/// (see [`StaticLinearSolver`]).
///
/// The material is any [`TetElasticity`] model: isotropic
/// [`SolidMaterial`](femr_core::SolidMaterial), `femr_material::OrthotropicMaterial` with
/// material axes along the global axes, or `femr_material::AnisotropicMaterial` for rotated
/// orthotropic and general anisotropic stiffness. Stresses are reported in global axes. Rejects
/// degenerate meshes and supports that leave a rigid-body mode free; polls `options.cancel`
/// during assembly and the iterative solve.
pub fn solve_tet_static<R>(
    client: &R::Client,
    problem: &TetStructuralProblem<'_, impl TetElasticity>,
    config: &TetStaticConfig,
    options: &SolveOptions,
) -> Result<TetStaticSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = options.cancel.as_deref();
    let mesh = problem.mesh;
    check_static_inputs::<R>(mesh, problem.supports, config, cancel)?;
    let mats = problem.materials.resolve_stiffness(mesh.elements.len())?;

    let k_global = assemble_stiffness(mesh, &mats, cancel)?;
    check_cancelled(cancel)?;
    let f_global = assemble_loads(mesh, problem.nodal_loads, problem.tractions)?;

    let sys = solve_static_system::<R>(
        client,
        mesh,
        problem.supports,
        &k_global,
        &f_global,
        config,
        cancel,
    )?;

    let stress = recover_stresses(mesh, &mats, &sys.full_u)?;
    let max_von_mises_pa = max_von_mises(&stress.element_von_mises_pa);

    Ok(TetStaticSolution {
        displacements_m: sys.displacements_m,
        element_von_mises_pa: stress.element_von_mises_pa,
        nodal_stress_pa: stress.nodal_stress_pa,
        max_displacement_m: sys.max_displacement_m,
        max_von_mises_pa,
        equilibrium_residual: sys.equilibrium_residual,
        reaction_forces_n: sys.report.reaction_forces_n,
        total_reaction_n: sys.report.net_reaction_force_n,
        total_applied_load_n: sys.report.net_applied_force_n,
        reaction_balance_residual: sys.report.force_imbalance_n,
    })
}

/// Evaluates global force and moment equilibrium about `moment_origin_m` and the free-DOF
/// residual of `solution` against `problem`.
pub fn tet_reaction_equilibrium(
    problem: &TetStructuralProblem<'_, impl TetElasticity>,
    solution: &TetStaticSolution,
    moment_origin_m: [f64; 3],
) -> Result<ReactionEquilibriumReport, FemrError> {
    let mesh = problem.mesh;
    validate_mesh(mesh)?;
    let n_nodes = mesh.nodes.len();
    if solution.displacements_m.len() != n_nodes {
        return Err(FemrError::InvalidParameter(format!(
            "solution displacement count ({}) does not match mesh node count ({n_nodes})",
            solution.displacements_m.len()
        )));
    }
    for bc in problem.supports {
        if !bc.prescribed_m.iter().all(|v| v.is_finite()) {
            return Err(FemrError::InvalidParameter(
                "support prescribed_m contains a non-finite value".to_string(),
            ));
        }
    }
    let mats = problem.materials.resolve_stiffness(mesh.elements.len())?;
    let k_global = assemble_stiffness(mesh, &mats, None)?;
    let f_global = assemble_loads(mesh, problem.nodal_loads, problem.tractions)?;
    let (fixed, _) = collect_support_maps(n_nodes, problem.supports)?;
    reaction_equilibrium_report(
        &k_global,
        &mesh.nodes,
        &fixed,
        &f_global,
        &solution.displacement_vector(),
        moment_origin_m,
    )
}

/// Extended linear static solution supporting local-frame supports, Winkler elastic foundations,
/// linear multipoint constraints, and auxiliary 6-DOF pilot nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticSolidSolution {
    /// Core displacement, stress, reaction, and force-equilibrium results on the solid mesh.
    pub static_solution: TetStaticSolution,
    /// Solved pilot displacements and rotations `[ux, uy, uz, rx, ry, rz]` (`m`, `rad`).
    pub pilot_displacements: Vec<[f64; 6]>,
    /// Pilot reaction forces and moments `[Rx, Ry, Rz, Mx, My, Mz]` (`N`, `N*m`) on fixed pilot DOFs.
    pub pilot_reactions: Vec<[f64; 6]>,
    /// Net applied moment about the origin `[Mx, My, Mz]` in `N*m`.
    pub net_applied_moment_nm: [f64; 3],
    /// Net reaction moment about the origin `[Mx, My, Mz]` in `N*m`.
    pub net_reaction_moment_nm: [f64; 3],
    /// Global moment balance residual `||net_applied_moment_nm + net_reaction_moment_nm||_2` (`N*m`).
    pub moment_balance_residual: f64,
    /// Maximum absolute `LinearMpc` constraint residual `max_j |sum_k c_jk u_k - rhs_j|`.
    pub mpc_max_residual: f64,
}

fn solve_reduced_with_config<R>(
    client: &R::Client,
    k_ff: &SparseCsrMatrix,
    rhs: &[f64],
    config: &TetStaticConfig,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f64>, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    match config.linear_solver {
        StaticLinearSolver::Preconditioned => solve_spd_preconditioned::<R>(
            client,
            k_ff,
            rhs,
            config.preconditioner.to_numr(),
            config.tolerance,
            config.max_iterations,
            config.dtype,
            cancel,
        ),
        StaticLinearSolver::Auto => solve_spd_auto::<R>(client, k_ff, rhs, config.dtype, cancel),
    }
}

fn expand_csr_with_zero_pilots(k_solid: &SparseCsrMatrix, n_pilots: usize) -> SparseCsrMatrix {
    if n_pilots == 0 {
        return k_solid.clone();
    }
    let extra = 6 * n_pilots;
    let n_total = k_solid.nrows + extra;
    let mut row_ptrs = k_solid.row_ptrs.clone();
    let tail = row_ptrs.last().copied().unwrap_or(0);
    row_ptrs.resize(n_total + 1, tail);
    SparseCsrMatrix {
        nrows: n_total,
        ncols: n_total,
        row_ptrs,
        col_indices: k_solid.col_indices.clone(),
        values: k_solid.values.clone(),
    }
}

fn partition_extended_dofs(
    rotations: &[NodalRotation],
    pilots: &[PilotNode],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let n_nodes = rotations.len();
    let mut free = Vec::new();
    let mut cons = Vec::new();
    let mut u_c = Vec::new();
    for (ni, rot) in rotations.iter().enumerate() {
        for d in 0..3 {
            let g = 3 * ni + d;
            if rot.fixed[d] {
                cons.push(g);
                u_c.push(rot.prescribed_m[d]);
            } else {
                free.push(g);
            }
        }
    }
    for (pi, pilot) in pilots.iter().enumerate() {
        for d in 0..6 {
            let g = 3 * n_nodes + 6 * pi + d;
            if pilot.fixed[d] {
                cons.push(g);
                u_c.push(pilot.prescribed[d]);
            } else {
                free.push(g);
            }
        }
    }
    (free, cons, u_c)
}

struct NormalizedMpc {
    free_terms: Vec<(usize, f64)>,
    all_local_terms: Vec<(usize, f64)>,
    hat_rhs: f64,
    scale: f64,
}

fn prepare_local_mpcs(
    mpcs: &[LinearMpc],
    rotations: &[NodalRotation],
    n_nodes: usize,
    g2f: &[Option<usize>],
    full_u_c: &[f64],
    is_constrained: &[bool],
) -> Result<Vec<NormalizedMpc>, FemrError> {
    let mut out = Vec::new();
    let mut merged: BTreeMap<usize, f64> = BTreeMap::new();

    for (mi, mpc) in mpcs.iter().enumerate() {
        merged.clear();
        for term in &mpc.terms {
            if term.coeff == 0.0 {
                continue;
            }
            match term.dof {
                MpcDof::Node { node, component } => {
                    let rot = &rotations[node];
                    if !rot.is_rotated {
                        *merged.entry(3 * node + component).or_insert(0.0) += term.coeff;
                    } else {
                        for (a, &q_ca) in rot.q[component].iter().enumerate() {
                            let c = term.coeff * q_ca;
                            if c != 0.0 {
                                *merged.entry(3 * node + a).or_insert(0.0) += c;
                            }
                        }
                    }
                }
                MpcDof::Pilot { pilot, component } => {
                    *merged
                        .entry(3 * n_nodes + 6 * pilot + component)
                        .or_insert(0.0) += term.coeff;
                }
            }
        }

        let mut rhs_free = mpc.rhs;
        let mut free_terms = Vec::new();
        let mut all_local_terms = Vec::new();
        for (&g_dof, &coeff) in &merged {
            if coeff == 0.0 {
                continue;
            }
            all_local_terms.push((g_dof, coeff));
            if is_constrained[g_dof] {
                rhs_free -= coeff * full_u_c[g_dof];
            } else if let Some(f_idx) = g2f[g_dof] {
                free_terms.push((f_idx, coeff));
            }
        }

        let norm_sq: f64 = free_terms.iter().map(|&(_, c)| c * c).sum();
        if norm_sq <= 1e-30 {
            let tol = 1e-9 * mpc.rhs.abs().max(1.0);
            if rhs_free.abs() > tol {
                return Err(FemrError::InvalidParameter(format!(
                    "linear MPC {mi} conflicts with prescribed boundary conditions (residual {rhs_free:.3e})"
                )));
            }
            continue;
        }
        let scale = norm_sq.sqrt();
        let inv_scale = scale.recip();
        for (_, c) in &mut free_terms {
            *c *= inv_scale;
        }
        for (_, c) in &mut all_local_terms {
            *c *= inv_scale;
        }
        out.push(NormalizedMpc {
            free_terms,
            all_local_terms,
            hat_rhs: rhs_free * inv_scale,
            scale,
        });
    }
    Ok(out)
}

fn eval_global_mpc_max_residual(
    mpcs: &[LinearMpc],
    u_solid_global: &[f64],
    pilot_u: &[[f64; 6]],
) -> f64 {
    let mut max_res = 0.0_f64;
    for mpc in mpcs {
        let mut lhs = 0.0_f64;
        for term in &mpc.terms {
            let val = match term.dof {
                MpcDof::Node { node, component } => u_solid_global[3 * node + component],
                MpcDof::Pilot { pilot, component } => pilot_u[pilot][component],
            };
            lhs += term.coeff * val;
        }
        max_res = max_res.max((lhs - mpc.rhs).abs());
    }
    max_res
}

struct AlMpcSystem<'a> {
    k_total_local: &'a SparseCsrMatrix,
    f_total_local: &'a [f64],
    rotations: &'a [NodalRotation],
    n_nodes: usize,
    free: &'a [usize],
    cons: &'a [usize],
    u_c: &'a [f64],
    mpcs: &'a [LinearMpc],
}

fn solve_augmented_lagrangian_mpcs<R>(
    client: &R::Client,
    sys: &AlMpcSystem<'_>,
    config: &TetStaticConfig,
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<f64>, f64, Vec<f64>), FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let n_total = sys.f_total_local.len();
    let nf = sys.free.len();
    let mut full_u = vec![0.0_f64; n_total];
    let mut is_constrained = vec![false; n_total];
    for (&g, &val) in sys.cons.iter().zip(sys.u_c.iter()) {
        full_u[g] = val;
        is_constrained[g] = true;
    }
    if nf == 0 {
        return Ok((full_u, 0.0, vec![0.0_f64; n_total]));
    }

    let g2f = global_to_free_map(n_total, sys.free)?;
    let norm_mpcs = prepare_local_mpcs(
        sys.mpcs,
        sys.rotations,
        sys.n_nodes,
        &g2f,
        &full_u,
        &is_constrained,
    )?;
    if norm_mpcs.is_empty() {
        let (u, res) = solve_partitioned(
            sys.k_total_local,
            sys.f_total_local,
            sys.free,
            sys.cons,
            sys.u_c,
            n_total,
            cancel,
            |k_ff, rhs| solve_reduced_with_config::<R>(client, k_ff, rhs, config, cancel),
        )?;
        return Ok((u, res, vec![0.0_f64; n_total]));
    }

    let k_ff = principal_submatrix(sys.k_total_local, sys.free, &g2f);
    let mut rhs_base: Vec<f64> = sys.free.iter().map(|&g| sys.f_total_local[g]).collect();
    if !sys.cons.is_empty() && sys.u_c.iter().any(|&v| v != 0.0) {
        subtract_constrained_rhs(sys.k_total_local, sys.free, &full_u, &mut rhs_base);
    }

    let diag = k_ff.diagonal()?;
    let mut pos_diags: Vec<f64> = diag
        .iter()
        .copied()
        .filter(|&d| d.is_finite() && d > 0.0)
        .collect();
    pos_diags.sort_by(f64::total_cmp);
    let k_ref = if pos_diags.is_empty() {
        1.0
    } else {
        pos_diags[pos_diags.len() / 2]
    };
    let alpha = if config.dtype == DType::F64 {
        1e3 * k_ref
    } else {
        5e2 * k_ref
    };

    let mut penalty_builder = TripletCsrBuilder::new(nf, nf);
    for mpc in &norm_mpcs {
        add_rank1(&mut penalty_builder, &mpc.free_terms, alpha);
    }
    let k_aug = k_ff.add(&penalty_builder.build())?;

    let m = norm_mpcs.len();
    let mut lambda_hat = vec![0.0_f64; m];
    let mut rhs_iter = vec![0.0_f64; nf];
    let mut u_f = vec![0.0_f64; nf];
    let mut prev_u_f = vec![0.0_f64; nf];
    let mut ku = vec![0.0_f64; nf];

    let max_al_iters = 24usize;
    let mpc_tol = if config.dtype == DType::F64 {
        1e-11
    } else {
        1e-5
    };

    for iter in 0..max_al_iters {
        check_cancelled(cancel)?;
        rhs_iter.copy_from_slice(&rhs_base);
        for (j, mpc) in norm_mpcs.iter().enumerate() {
            let scale = alpha * mpc.hat_rhs - lambda_hat[j];
            if scale != 0.0 {
                add_scaled(&mut rhs_iter, &mpc.free_terms, scale);
            }
        }

        u_f = solve_reduced_with_config::<R>(client, &k_aug, &rhs_iter, config, cancel)?;

        let mut max_viol = 0.0_f64;
        for (j, mpc) in norm_mpcs.iter().enumerate() {
            let dot: f64 = mpc.free_terms.iter().map(|&(fi, c)| c * u_f[fi]).sum();
            let viol = dot - mpc.hat_rhs;
            lambda_hat[j] += alpha * viol;
            max_viol = max_viol.max((viol * mpc.scale).abs());
        }

        let u_scale = u_f.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        let step_diff = if iter == 0 {
            f64::INFINITY
        } else {
            u_f.iter()
                .zip(prev_u_f.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
        };
        prev_u_f.copy_from_slice(&u_f);

        if max_viol <= mpc_tol * u_scale && step_diff <= mpc_tol * u_scale {
            break;
        }
    }

    for (&g, &val) in sys.free.iter().zip(u_f.iter()) {
        full_u[g] = val;
    }

    // Compute C_total^T * lambda_hat across all local DOFs (free and constrained).
    let mut c_t_lambda = vec![0.0_f64; n_total];
    for (j, mpc) in norm_mpcs.iter().enumerate() {
        add_scaled(&mut c_t_lambda, &mpc.all_local_terms, lambda_hat[j]);
    }

    // Free-DOF equilibrium residual ||(K_total u - f_total + C^T lambda)_free||_2.
    matvec_into(&k_ff, &u_f, &mut ku)?;
    let mut res_sq = 0.0_f64;
    for (fi, &g) in sys.free.iter().enumerate() {
        let r = ku[fi] - rhs_base[fi] + c_t_lambda[g];
        res_sq += r * r;
    }

    Ok((full_u, res_sq.sqrt(), c_t_lambda))
}

/// Solves 3D linear static elasticity `K u = f` for an extended [`StaticSolidProblem`] supporting
/// global supports, rotated nodal local-frame supports ([`femr_core::LocalSupport`]), Winkler
/// elastic foundations ([`femr_core::WinklerSupport`]), linear multipoint constraints
/// ([`LinearMpc`]) with 6-DOF pilot nodes ([`PilotNode`]), and spatially varying surface traction
/// fields ([`femr_core::SurfaceTractionField`]).
pub fn solve_static_solid<R>(
    client: &R::Client,
    problem: &StaticSolidProblem<'_, impl TetElasticity>,
    config: &TetStaticConfig,
    options: &SolveOptions,
) -> Result<StaticSolidSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = options.cancel.as_deref();
    check_cancelled(cancel)?;
    config.validate()?;
    check_float_dtype::<R>(config.dtype)?;
    let mesh = problem.base.mesh;
    validate_mesh(mesh)?;
    let n_nodes = mesh.nodes.len();
    let n_solid_dof = n_nodes * 3;
    let n_pilots = problem.pilots.len();
    let n_total_dof = n_solid_dof + 6 * n_pilots;

    let rotations = collect_nodal_rotations(mesh, problem.base.supports, problem.local_supports)?;
    validate_winkler_supports(mesh, problem.winkler_supports)?;
    validate_mpcs_and_pilots(n_nodes, problem.mpcs, problem.pilots)?;
    check_rigid_body_restraint_with_rotations(
        mesh,
        &rotations,
        problem.winkler_supports,
        problem.mpcs,
        problem.pilots,
    )?;

    let mats = problem
        .base
        .materials
        .resolve_stiffness(mesh.elements.len())?;
    let k_solid = assemble_stiffness(mesh, &mats, cancel)?;
    let k_winkler = assemble_winkler_stiffness(mesh, problem.winkler_supports)?;
    let k_eff_global = if problem.winkler_supports.is_empty() {
        k_solid
    } else {
        k_solid.add(&k_winkler)?
    };
    check_cancelled(cancel)?;

    let f_solid_global = assemble_all_loads(
        mesh,
        problem.base.nodal_loads,
        problem.base.tractions,
        problem.traction_fields,
    )?;

    let k_solid_local = rotate_stiffness_csr(&k_eff_global, &rotations);
    let f_solid_local = rotate_load_vector(&f_solid_global, &rotations);
    let k_total_local = expand_csr_with_zero_pilots(&k_solid_local, n_pilots);
    let mut f_total_local = Vec::with_capacity(n_total_dof);
    f_total_local.extend_from_slice(&f_solid_local);
    for pilot in problem.pilots {
        f_total_local.extend_from_slice(&pilot.force_n);
        f_total_local.extend_from_slice(&pilot.moment_nm);
    }

    let (free, cons, u_c) = partition_extended_dofs(&rotations, problem.pilots);
    let (full_u_local, equilibrium_residual, c_t_lambda_local) = if problem.mpcs.is_empty() {
        let (u, res) = solve_partitioned(
            &k_total_local,
            &f_total_local,
            &free,
            &cons,
            &u_c,
            n_total_dof,
            cancel,
            |k_ff, rhs| solve_reduced_with_config::<R>(client, k_ff, rhs, config, cancel),
        )?;
        (u, res, vec![0.0_f64; n_total_dof])
    } else {
        let al_sys = AlMpcSystem {
            k_total_local: &k_total_local,
            f_total_local: &f_total_local,
            rotations: &rotations,
            n_nodes,
            free: &free,
            cons: &cons,
            u_c: &u_c,
            mpcs: problem.mpcs,
        };
        solve_augmented_lagrangian_mpcs::<R>(client, &al_sys, config, cancel)?
    };
    check_cancelled(cancel)?;

    // Rotate solid displacements back to global: u_global = Q u_local.
    let mut u_solid_global = vec![0.0_f64; n_solid_dof];
    for (ni, rot) in rotations.iter().enumerate() {
        let base = 3 * ni;
        if !rot.is_rotated {
            u_solid_global[base..base + 3].copy_from_slice(&full_u_local[base..base + 3]);
        } else {
            let ul = [
                full_u_local[base],
                full_u_local[base + 1],
                full_u_local[base + 2],
            ];
            for r in 0..3 {
                u_solid_global[base + r] =
                    rot.q[r][0] * ul[0] + rot.q[r][1] * ul[1] + rot.q[r][2] * ul[2];
            }
        }
    }

    let mut pilot_displacements = Vec::with_capacity(n_pilots);
    for pi in 0..n_pilots {
        let base = n_solid_dof + 6 * pi;
        let mut p_u = [0.0_f64; 6];
        p_u.copy_from_slice(&full_u_local[base..base + 6]);
        pilot_displacements.push(p_u);
    }

    // Reactions in local frame: (K_total_local u_local - f_total_local + C^T lambda)_constrained.
    let ku_total_local = k_total_local.spmv(&full_u_local)?;
    let mut reaction_forces_n = vec![[0.0_f64; 3]; n_nodes];
    for (ni, rot) in rotations.iter().enumerate() {
        let base = 3 * ni;
        let mut r_loc = [0.0_f64; 3];
        for d in 0..3 {
            if rot.fixed[d] {
                r_loc[d] =
                    ku_total_local[base + d] - f_total_local[base + d] + c_t_lambda_local[base + d];
            }
        }
        reaction_forces_n[ni] = if !rot.is_rotated {
            r_loc
        } else {
            [
                rot.q[0][0] * r_loc[0] + rot.q[0][1] * r_loc[1] + rot.q[0][2] * r_loc[2],
                rot.q[1][0] * r_loc[0] + rot.q[1][1] * r_loc[1] + rot.q[1][2] * r_loc[2],
                rot.q[2][0] * r_loc[0] + rot.q[2][1] * r_loc[1] + rot.q[2][2] * r_loc[2],
            ]
        };
    }

    // Add Winkler elastic foundation reaction -(K_w u_solid_global) to nodal reactions.
    if !problem.winkler_supports.is_empty() {
        let kw_u = k_winkler.spmv(&u_solid_global)?;
        for (ni, r_slot) in reaction_forces_n.iter_mut().enumerate() {
            r_slot[0] -= kw_u[3 * ni];
            r_slot[1] -= kw_u[3 * ni + 1];
            r_slot[2] -= kw_u[3 * ni + 2];
        }
    }

    let mut pilot_reactions = vec![[0.0_f64; 6]; n_pilots];
    for (pi, pilot) in problem.pilots.iter().enumerate() {
        let base = n_solid_dof + 6 * pi;
        for d in 0..6 {
            if pilot.fixed[d] {
                pilot_reactions[pi][d] =
                    ku_total_local[base + d] - f_total_local[base + d] + c_t_lambda_local[base + d];
            }
        }
    }

    let mut total_applied_load_n = [0.0_f64; 3];
    let mut total_reaction_n = [0.0_f64; 3];
    let mut net_applied_moment_nm = [0.0_f64; 3];
    let mut net_reaction_moment_nm = [0.0_f64; 3];

    for (ni, (&pos, &r_node)) in mesh.nodes.iter().zip(reaction_forces_n.iter()).enumerate() {
        let f_node = [
            f_solid_global[3 * ni],
            f_solid_global[3 * ni + 1],
            f_solid_global[3 * ni + 2],
        ];
        total_applied_load_n = add3(total_applied_load_n, f_node);
        total_reaction_n = add3(total_reaction_n, r_node);
        net_applied_moment_nm = add3(net_applied_moment_nm, cross3(pos, f_node));
        net_reaction_moment_nm = add3(net_reaction_moment_nm, cross3(pos, r_node));
    }
    for (pi, pilot) in problem.pilots.iter().enumerate() {
        total_applied_load_n = add3(total_applied_load_n, pilot.force_n);
        net_applied_moment_nm = add3(
            net_applied_moment_nm,
            add3(pilot.moment_nm, cross3(pilot.position_m, pilot.force_n)),
        );
        let r_p = [
            pilot_reactions[pi][0],
            pilot_reactions[pi][1],
            pilot_reactions[pi][2],
        ];
        let m_p = [
            pilot_reactions[pi][3],
            pilot_reactions[pi][4],
            pilot_reactions[pi][5],
        ];
        total_reaction_n = add3(total_reaction_n, r_p);
        net_reaction_moment_nm = add3(
            net_reaction_moment_nm,
            add3(m_p, cross3(pilot.position_m, r_p)),
        );
    }

    let reaction_balance_residual = norm3(add3(total_applied_load_n, total_reaction_n));
    let moment_balance_residual = norm3(add3(net_applied_moment_nm, net_reaction_moment_nm));
    let mpc_max_residual =
        eval_global_mpc_max_residual(problem.mpcs, &u_solid_global, &pilot_displacements);

    let (displacements_m, max_displacement_m) = nodal_displacements(&u_solid_global);
    let stress = recover_stresses(mesh, &mats, &u_solid_global)?;
    let max_von_mises_pa = max_von_mises(&stress.element_von_mises_pa);

    Ok(StaticSolidSolution {
        static_solution: TetStaticSolution {
            displacements_m,
            element_von_mises_pa: stress.element_von_mises_pa,
            nodal_stress_pa: stress.nodal_stress_pa,
            max_displacement_m,
            max_von_mises_pa,
            equilibrium_residual,
            reaction_forces_n,
            total_reaction_n,
            total_applied_load_n,
            reaction_balance_residual,
        },
        pilot_displacements,
        pilot_reactions,
        net_applied_moment_nm,
        net_reaction_moment_nm,
        moment_balance_residual,
        mpc_max_residual,
    })
}
