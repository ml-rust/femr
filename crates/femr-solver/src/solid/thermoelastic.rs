//! Linear thermoelastic static analysis of `Tet4`/`Tet10` meshes: a prescribed nodal temperature
//! field adds the thermal eigenstrain load `f_th = int B^T D alpha (T - T_ref) m dV` to
//! `K u = f`, and stresses are recovered as `sigma = D (eps - eps_th)`.

use std::sync::atomic::AtomicBool;

use femr_core::{FemrError, SolidMaterial, TetElements, TetMesh};
use femr_elements::{
    tet_gauss4, tet_strain_displacement_matrix, tet4_shape_gradients, tet10_jacobian,
};
use femr_material::ThermoelasticMaterial;
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use crate::equilibrium::reaction_equilibrium_report;
use crate::options::{SolveOptions, check_cancelled};
use crate::solid::assembly::{assemble_loads, assemble_stiffness, coords4, coords10, poll_cancel};
use crate::solid::linear::solve_spd_preconditioned;
use crate::solid::problem::{
    TetMaterials, TetStructuralProblem, check_rigid_body_restraint, collect_support_maps,
    partition_dofs, validate_mesh,
};
use crate::solid::static_solve::{TetStaticConfig, solve_partitioned};
use crate::solid::stress::{ThermalEigenstrain, recover_stress_detail};
use crate::solid::vec3::nodal_displacements;
use crate::tensor_bridge::check_float_dtype;

/// Linear thermoelastic static solution of a tetrahedral problem in SI units.
///
/// Stresses are mechanical Cauchy stresses `sigma = D (eps - eps_th)` in Voigt order
/// `[sxx, syy, szz, sxy, syz, szx]`.
#[derive(Debug, Clone, PartialEq)]
pub struct TetThermoelasticSolution {
    /// Nodal displacements `[ux, uy, uz]` in meters.
    pub displacements_m: Vec<[f64; 3]>,
    /// Maximum nodal displacement magnitude in meters.
    pub max_displacement_m: f64,
    /// Element thermal eigenstrain `[eps_th, eps_th, eps_th, 0, 0, 0]` with
    /// `eps_th = alpha (T - T_ref)` (centroid for `Tet4`, Gauss-point mean for `Tet10`).
    pub element_thermal_strain: Vec<[f64; 6]>,
    /// Element mechanical Cauchy stress in Pa (constant for `Tet4`, Gauss-point mean for
    /// `Tet10`).
    pub element_stress_pa: Vec<[f64; 6]>,
    /// Representative element von Mises stress in Pa (constant for `Tet4`, Gauss-point maximum
    /// for `Tet10`).
    pub element_von_mises_pa: Vec<f64>,
    /// Averaged nodal mechanical Cauchy stress in Pa (`Tet10` Gauss values extrapolated to
    /// corners and edge-averaged to midsides first).
    pub nodal_stress_pa: Vec<[f64; 6]>,
    /// Maximum element von Mises stress in Pa.
    pub max_von_mises_pa: f64,
    /// Free-DOF equilibrium residual `||K_ff u_f - (f_f - K_fc u_c)||_2` in N.
    pub equilibrium_residual: f64,
    /// Nodal reaction forces `[Rx, Ry, Rz]` in N (`[0, 0, 0]` on unrestrained DOFs).
    pub reaction_forces_n: Vec<[f64; 3]>,
    /// Sum of reaction forces in N.
    pub total_reaction_n: [f64; 3],
    /// Sum of applied nodal and traction loads in N (the thermal load is self-equilibrated
    /// and adds nothing beyond round-off).
    pub total_applied_load_n: [f64; 3],
    /// Translational reaction balance `||total_applied_load_n + total_reaction_n||_2` in N.
    pub reaction_balance_residual: f64,
}

/// Solves linear thermoelastic statics `K u = f + f_th` on a `Tet4` or `Tet10` mesh for the
/// nodal temperature field `temperatures_k` (K, one per node, e.g. from
/// [`solve_tet_thermal`](crate::solid::solve_tet_thermal)) relative to the stress-free
/// reference temperature `reference_temperature_k` (K).
///
/// Each element uses its [`ThermoelasticMaterial`] for stiffness and expansion. `Tet4` uses the
/// element-mean temperature change (exact for a linear field); `Tet10` interpolates the
/// temperature change at the 4 Gauss points. Rejects degenerate meshes, supports that leave a
/// rigid-body mode free, and non-finite or mis-sized temperatures; polls `options.cancel`.
pub fn solve_tet_thermoelastic<R>(
    client: &R::Client,
    problem: &TetStructuralProblem<'_, ThermoelasticMaterial>,
    temperatures_k: &[f64],
    reference_temperature_k: f64,
    config: &TetStaticConfig,
    options: &SolveOptions,
) -> Result<TetThermoelasticSolution, FemrError>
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
    check_rigid_body_restraint(mesh, problem.supports)?;
    let nodal_delta_t_k = temperature_changes(mesh, temperatures_k, reference_temperature_k)?;

    let n_elems = mesh.elements.len();
    let (table, ids) = problem.materials.table(n_elems)?;
    let solids: Vec<SolidMaterial> = table.iter().map(|m| *m.solid()).collect();
    let uniform_ids;
    let element_material = match ids {
        Some(ids) => ids,
        None => {
            uniform_ids = vec![0usize; n_elems];
            &uniform_ids
        }
    };
    let element_coefficients: Vec<(f64, [f64; 6])> = element_material
        .iter()
        .map(|&mi| {
            let m = &table[mi];
            (m.thermal_expansion_per_k(), *m.thermal_stress_per_k_pa())
        })
        .collect();
    let mats = TetMaterials::PerElement {
        materials: &solids,
        element_material,
    }
    .resolve(n_elems)?;
    let thermal = ThermalEigenstrain {
        nodal_delta_t_k: &nodal_delta_t_k,
        element_coefficients: &element_coefficients,
    };

    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let k_global = assemble_stiffness(mesh, &mats, cancel)?;
    let mut f_global = assemble_loads(mesh, problem.nodal_loads, problem.tractions)?;
    add_thermal_loads(mesh, &thermal, &mut f_global, cancel)?;
    check_cancelled(cancel)?;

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
    let (displacements_m, max_displacement_m) = nodal_displacements(&full_u);
    let stress = recover_stress_detail(mesh, &mats, &full_u, Some(&thermal))?;
    let max_von_mises_pa = stress
        .field
        .element_von_mises_pa
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);

    Ok(TetThermoelasticSolution {
        displacements_m,
        max_displacement_m,
        element_thermal_strain: stress
            .element_thermal_strain
            .iter()
            .map(|&e| [e, e, e, 0.0, 0.0, 0.0])
            .collect(),
        element_stress_pa: stress.element_stress_pa,
        element_von_mises_pa: stress.field.element_von_mises_pa,
        nodal_stress_pa: stress.field.nodal_stress_pa,
        max_von_mises_pa,
        equilibrium_residual,
        reaction_forces_n: report.reaction_forces_n,
        total_reaction_n: report.net_reaction_force_n,
        total_applied_load_n: report.net_applied_force_n,
        reaction_balance_residual: report.force_imbalance_n,
    })
}

/// Validates `temperatures_k` against the mesh and returns `T - T_ref` per node in K.
fn temperature_changes(
    mesh: &TetMesh,
    temperatures_k: &[f64],
    reference_temperature_k: f64,
) -> Result<Vec<f64>, FemrError> {
    if !reference_temperature_k.is_finite() {
        return Err(FemrError::InvalidParameter(format!(
            "reference temperature must be finite, got {reference_temperature_k}"
        )));
    }
    if temperatures_k.len() != mesh.nodes.len() {
        return Err(FemrError::InvalidParameter(format!(
            "temperature count ({}) must match mesh node count ({})",
            temperatures_k.len(),
            mesh.nodes.len()
        )));
    }
    if let Some(ni) = temperatures_k.iter().position(|t| !t.is_finite()) {
        return Err(FemrError::InvalidParameter(format!(
            "temperature at node {ni} is non-finite"
        )));
    }
    Ok(temperatures_k
        .iter()
        .map(|&t| t - reference_temperature_k)
        .collect())
}

/// Adds the thermal eigenstrain load `int B^T (dT * D alpha m) dV` (N) into `f_global`.
fn add_thermal_loads(
    mesh: &TetMesh,
    thermal: &ThermalEigenstrain<'_>,
    f_global: &mut [f64],
    cancel: Option<&AtomicBool>,
) -> Result<(), FemrError> {
    let dt = thermal.nodal_delta_t_k;
    match &mesh.elements {
        TetElements::Tet4(elements) => {
            let mut b = [0.0_f64; 6 * 12];
            for (ei, (e, &(_, s_per_k))) in elements
                .iter()
                .zip(thermal.element_coefficients.iter())
                .enumerate()
            {
                poll_cancel(ei, cancel)?;
                let (vol, grads) = tet4_shape_gradients(&coords4(&mesh.nodes, e))?;
                tet_strain_displacement_matrix(&grads, &mut b)?;
                // B is constant, so int(dT) dV = V * mean(dT) for the linear temperature field.
                let dt_mean = 0.25 * e.iter().map(|&ni| dt[ni]).sum::<f64>();
                add_bt_sigma(e, &b, s_per_k.map(|c| c * dt_mean), vol, f_global);
            }
        }
        TetElements::Tet10(elements) => {
            let mut b = [0.0_f64; 6 * 30];
            for (ei, (e, &(_, s_per_k))) in elements
                .iter()
                .zip(thermal.element_coefficients.iter())
                .enumerate()
            {
                poll_cancel(ei, cancel)?;
                let coords = coords10(&mesh.nodes, e);
                for (l, w_ref) in tet_gauss4() {
                    let (det_j, n, grads) = tet10_jacobian(&coords, l);
                    if !det_j.is_finite() || det_j <= 0.0 {
                        return Err(FemrError::DegenerateGeometry(format!(
                            "non-positive Gauss Jacobian {det_j} in Tet10 thermal load assembly"
                        )));
                    }
                    let dt_gp: f64 = n.iter().zip(e.iter()).map(|(&na, &ni)| na * dt[ni]).sum();
                    tet_strain_displacement_matrix(&grads, &mut b)?;
                    add_bt_sigma(e, &b, s_per_k.map(|c| c * dt_gp), det_j * w_ref, f_global);
                }
            }
        }
    }
    Ok(())
}

/// Adds `B^T sigma dv` for a row-major `6 x 3n` `B` into the global 3-DOF-per-node vector.
fn add_bt_sigma(elem: &[usize], b: &[f64], sigma: [f64; 6], dv: f64, f_global: &mut [f64]) {
    let edof = 3 * elem.len();
    for (a, &na) in elem.iter().enumerate() {
        for d in 0..3 {
            let col = 3 * a + d;
            let val: f64 = sigma
                .iter()
                .enumerate()
                .map(|(m, &sm)| b[m * edof + col] * sm)
                .sum();
            f_global[3 * na + d] += val * dv;
        }
    }
}
