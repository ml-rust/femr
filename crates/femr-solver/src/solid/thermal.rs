//! Steady-state isotropic heat conduction `K_th T = Q` on tetrahedral meshes.

use femr_core::FemrError;
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use crate::options::{SolveOptions, check_cancelled};
use crate::solid::assembly::{assemble_conductance, assemble_heat_fluxes};
use crate::solid::linear::solve_spd_auto;
use crate::solid::problem::{TetThermalProblem, validate_mesh};
use crate::solid::static_solve::solve_partitioned;
use crate::tensor_bridge::check_float_dtype;

/// Steady-state nodal temperature field.
#[derive(Debug, Clone, PartialEq)]
pub struct TetThermalSolution {
    /// Nodal temperatures in K.
    pub temperatures_k: Vec<f64>,
    /// Minimum nodal temperature in K.
    pub min_temperature_k: f64,
    /// Maximum nodal temperature in K.
    pub max_temperature_k: f64,
}

fn min_max(vals: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

/// Solves steady-state isotropic heat conduction on a `Tet4` or `Tet10` mesh with prescribed
/// temperatures and surface heat fluxes.
///
/// Requires at least one prescribed temperature and positive conductivity in every material.
pub fn solve_tet_thermal<R>(
    client: &R::Client,
    problem: &TetThermalProblem<'_>,
    dtype: DType,
    options: &SolveOptions,
) -> Result<TetThermalSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = options.cancel.as_deref();
    check_cancelled(cancel)?;
    check_float_dtype::<R>(dtype)?;
    let mesh = problem.mesh;
    validate_mesh(mesh)?;
    let mats = problem.materials.resolve(mesh.elements.len())?;
    if mats
        .all()
        .iter()
        .any(|m| m.thermal_conductivity_w_mk <= 0.0)
    {
        return Err(FemrError::InvalidParameter(
            "thermal analysis requires positive thermal_conductivity_w_mk".to_string(),
        ));
    }

    let n_nodes = mesh.nodes.len();
    let mut is_fixed = vec![false; n_nodes];
    let mut t_prescribed = vec![0.0_f64; n_nodes];
    for bc in problem.fixed_temperatures {
        if !bc.temperature_k.is_finite() {
            return Err(FemrError::InvalidParameter(format!(
                "non-finite prescribed temperature {}",
                bc.temperature_k
            )));
        }
        for &ni in &bc.nodes {
            if ni >= n_nodes {
                return Err(FemrError::InvalidParameter(format!(
                    "fixed temperature references node {ni} >= {n_nodes}"
                )));
            }
            is_fixed[ni] = true;
            t_prescribed[ni] = bc.temperature_k;
        }
    }

    let free: Vec<usize> = (0..n_nodes).filter(|&i| !is_fixed[i]).collect();
    let cons: Vec<usize> = (0..n_nodes).filter(|&i| is_fixed[i]).collect();
    if cons.is_empty() {
        return Err(FemrError::InvalidParameter(
            "thermal problem requires at least one fixed temperature".to_string(),
        ));
    }

    let k_global = assemble_conductance(mesh, &mats, cancel)?;
    let q_global = assemble_heat_fluxes(mesh, problem.heat_fluxes)?;
    check_cancelled(cancel)?;

    if free.is_empty() {
        let (min_temperature_k, max_temperature_k) = min_max(&t_prescribed);
        return Ok(TetThermalSolution {
            temperatures_k: t_prescribed,
            min_temperature_k,
            max_temperature_k,
        });
    }

    let u_c: Vec<f64> = cons.iter().map(|&i| t_prescribed[i]).collect();
    let (temps, _) = solve_partitioned(
        &k_global,
        &q_global,
        &free,
        &cons,
        &u_c,
        n_nodes,
        cancel,
        |k_ff, rhs| solve_spd_auto::<R>(client, k_ff, rhs, dtype, cancel),
    )?;

    let (min_temperature_k, max_temperature_k) = min_max(&temps);
    Ok(TetThermalSolution {
        temperatures_k: temps,
        min_temperature_k,
        max_temperature_k,
    })
}
