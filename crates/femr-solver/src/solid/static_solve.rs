//! Linear static elasticity on tetrahedral meshes with preconditioned conjugate gradient on `numr`.

use std::sync::atomic::AtomicBool;

use femr_core::FemrError;
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use crate::equilibrium::{ReactionEquilibriumReport, reaction_equilibrium_report};
use crate::options::{SolveOptions, check_cancelled};
use crate::solid::assembly::{assemble_loads, assemble_stiffness};
use crate::solid::csr::{
    global_to_free_map, matvec_into, principal_submatrix, subtract_constrained_rhs,
};
use crate::solid::linear::{SparsePreconditioner, solve_spd_preconditioned};
use crate::solid::problem::{
    TetStructuralProblem, check_rigid_body_restraint, collect_support_maps, partition_dofs,
    validate_mesh,
};
use crate::solid::stress::recover_stresses;
use crate::sparse::SparseCsrMatrix;
use crate::tensor_bridge::check_float_dtype;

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
}

impl Default for TetStaticConfig {
    fn default() -> Self {
        Self {
            dtype: DType::F64,
            preconditioner: SparsePreconditioner::Jacobi,
            tolerance: 1e-10,
            max_iterations: 4_000,
        }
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

/// Solves 3D linear static elasticity `K u = f` on a `Tet4` or `Tet10` mesh with Jacobi
/// equilibration and `numr` preconditioned conjugate gradient.
///
/// Rejects degenerate meshes and supports that leave a rigid-body mode free; polls
/// `options.cancel` during assembly and the iterative solve.
pub fn solve_tet_static<R>(
    client: &R::Client,
    problem: &TetStructuralProblem<'_>,
    config: &TetStaticConfig,
    options: &SolveOptions,
) -> Result<TetStaticSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = options.cancel.as_deref();
    check_cancelled(cancel)?;
    if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
        return Err(FemrError::InvalidParameter(format!(
            "static solver tolerance must be finite and > 0, got {}",
            config.tolerance
        )));
    }
    if config.max_iterations == 0 {
        return Err(FemrError::InvalidParameter(
            "static solver max_iterations must be >= 1".to_string(),
        ));
    }
    check_float_dtype::<R>(config.dtype)?;
    let mesh = problem.mesh;
    validate_mesh(mesh)?;
    check_rigid_body_restraint(mesh, problem.supports)?;
    let mats = problem.materials.resolve(mesh.elements.len())?;

    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let k_global = assemble_stiffness(mesh, &mats, cancel)?;
    check_cancelled(cancel)?;
    let f_global = assemble_loads(mesh, problem.nodal_loads, problem.tractions)?;

    let (fixed, prescribed) = collect_support_maps(n_nodes, problem.supports)?;
    let (free, cons, u_c) = partition_dofs(&fixed, &prescribed);

    let (full_u, equilibrium_residual) = solve_partitioned(
        &k_global,
        &f_global,
        &free,
        &cons,
        &u_c,
        n_dof,
        cancel,
        |k_ff, rhs| {
            solve_spd_preconditioned::<R>(
                client,
                k_ff,
                rhs,
                config.preconditioner.to_numr(),
                config.tolerance,
                config.max_iterations,
                config.dtype,
                cancel,
            )
        },
    )?;
    check_cancelled(cancel)?;

    let report =
        reaction_equilibrium_report(&k_global, &mesh.nodes, &fixed, &f_global, &full_u, [0.0; 3])?;

    let mut displacements_m = Vec::with_capacity(n_nodes);
    let mut max_displacement_m = 0.0_f64;
    for chunk in full_u.as_chunks::<3>().0 {
        let disp = [chunk[0], chunk[1], chunk[2]];
        max_displacement_m = max_displacement_m
            .max((disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2]).sqrt());
        displacements_m.push(disp);
    }

    let stress = recover_stresses(mesh, &mats, &full_u)?;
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
        equilibrium_residual,
        reaction_forces_n: report.reaction_forces_n,
        total_reaction_n: report.net_reaction_force_n,
        total_applied_load_n: report.net_applied_force_n,
        reaction_balance_residual: report.force_imbalance_n,
    })
}

/// Evaluates global force and moment equilibrium about `moment_origin_m` and the free-DOF
/// residual of `solution` against `problem`.
pub fn tet_reaction_equilibrium(
    problem: &TetStructuralProblem<'_>,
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
    let mats = problem.materials.resolve(mesh.elements.len())?;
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
