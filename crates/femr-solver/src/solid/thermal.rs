//! Steady-state isotropic heat conduction `(K_th + K_conv) T = Q + Q_conv` on tetrahedral meshes
//! with prescribed temperatures, surface heat fluxes, and convective (Robin) film boundaries.

use std::collections::BTreeMap;

use femr_core::{FemrError, FixedTemperature, SurfaceConvection, TetElements, TetMesh};
use femr_elements::{tet_gauss4, tet4_shape_gradients, tet10_jacobian};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use crate::options::{SolveOptions, check_cancelled};
use crate::solid::assembly::{
    add_conductance, add_convection, assemble_heat_fluxes, coords4, coords10, face_mass,
    validate_convections,
};
use crate::solid::csr::TripletCsrBuilder;
use crate::solid::linear::solve_spd_auto;
use crate::solid::problem::{ResolvedMaterials, TetThermalProblem, validate_mesh};
use crate::solid::static_solve::solve_partitioned;
use crate::solid::vec3::{norm3, scale3};
use crate::tensor_bridge::check_float_dtype;

/// Steady-state temperature field and heat-flow balance of a tetrahedral thermal problem, in
/// SI units (K, W, `W/m^2`).
///
/// Heat flows are signed positive into the solid for applied fluxes and reactions, and
/// positive out of the solid for convective losses, so
/// `total_applied_heat_w + total_reaction_heat_w = total_convective_heat_loss_w` at balance.
#[derive(Debug, Clone, PartialEq)]
pub struct TetThermalSolution {
    /// Nodal temperatures in K.
    pub temperatures_k: Vec<f64>,
    /// Minimum nodal temperature in K.
    pub min_temperature_k: f64,
    /// Maximum nodal temperature in K.
    pub max_temperature_k: f64,
    /// Element conductive heat flux `q = -k grad(T)` in `W/m^2` (constant for `Tet4`,
    /// volume-weighted Gauss-point mean for `Tet10`).
    pub element_heat_flux_w_m2: Vec<[f64; 3]>,
    /// Maximum element heat flux magnitude in `W/m^2`.
    pub max_heat_flux_w_m2: f64,
    /// Nodal heat flow into the solid that holds the prescribed temperatures, in W (`0` on
    /// nodes without a fixed temperature).
    pub reaction_heat_w: Vec<f64>,
    /// Sum of `reaction_heat_w` in W.
    pub total_reaction_heat_w: f64,
    /// Heat input from surface heat fluxes in W.
    pub total_applied_heat_w: f64,
    /// Heat lost to the ambient fluid through each entry of
    /// [`TetThermalProblem::convections`], `int h (T - T_ambient) dA` in W.
    pub convective_heat_loss_w: Vec<f64>,
    /// Sum of `convective_heat_loss_w` in W.
    pub total_convective_heat_loss_w: f64,
    /// Global heat balance
    /// `|total_applied_heat_w + total_reaction_heat_w - total_convective_heat_loss_w|` in W.
    pub heat_balance_residual_w: f64,
    /// Free-node residual `||K_ff T_f - (Q_f - K_fc T_c)||_2` in W.
    pub equilibrium_residual: f64,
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

/// Returns per-node fixed flags and prescribed temperatures (K).
fn collect_fixed_temperatures(
    n_nodes: usize,
    fixed_temperatures: &[FixedTemperature],
) -> Result<(Vec<bool>, Vec<f64>), FemrError> {
    let mut is_fixed = vec![false; n_nodes];
    let mut t_prescribed = vec![0.0_f64; n_nodes];
    for bc in fixed_temperatures {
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
    Ok((is_fixed, t_prescribed))
}

/// Solves steady-state isotropic heat conduction on a `Tet4` or `Tet10` mesh with prescribed
/// temperatures, surface heat fluxes, and convective film boundaries
/// `q_n = h (T_ambient - T)`.
///
/// Requires positive conductivity in every material and at least one prescribed temperature or
/// one convective boundary with `h > 0`. Returns the temperature field, element heat fluxes,
/// reaction heat at prescribed temperatures, and convective losses.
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
    let (is_fixed, t_prescribed) = collect_fixed_temperatures(n_nodes, problem.fixed_temperatures)?;
    let has_convection = validate_convections(problem.convections, n_nodes)?;
    let free: Vec<usize> = (0..n_nodes).filter(|&i| !is_fixed[i]).collect();
    let cons: Vec<usize> = (0..n_nodes).filter(|&i| is_fixed[i]).collect();
    if cons.is_empty() && !has_convection {
        return Err(FemrError::InvalidParameter(
            "thermal problem requires at least one fixed temperature or a convection boundary with h > 0"
                .to_string(),
        ));
    }

    let q_flux = assemble_heat_fluxes(mesh, problem.heat_fluxes)?;
    let total_applied_heat_w: f64 = q_flux.iter().sum();
    let mut q_global = q_flux;
    let mut builder = TripletCsrBuilder::new(n_nodes, n_nodes);
    add_conductance(mesh, &mats, cancel, &mut builder)?;
    add_convection(mesh, problem.convections, &mut builder, &mut q_global);
    let k_global = builder.build();
    check_cancelled(cancel)?;

    let u_c: Vec<f64> = cons.iter().map(|&i| t_prescribed[i]).collect();
    let (temps, equilibrium_residual) = solve_partitioned(
        &k_global,
        &q_global,
        &free,
        &cons,
        &u_c,
        n_nodes,
        cancel,
        |k_ff, rhs| solve_spd_auto::<R>(client, k_ff, rhs, dtype, cancel),
    )?;
    check_cancelled(cancel)?;

    // Reactions R = K T - Q on prescribed nodes (heat supplied into the solid).
    let kt = k_global.spmv(&temps)?;
    let reaction_heat_w: Vec<f64> = kt
        .iter()
        .zip(q_global.iter())
        .zip(is_fixed.iter())
        .map(|((&k, &q), &fixed)| if fixed { k - q } else { 0.0 })
        .collect();
    let total_reaction_heat_w: f64 = reaction_heat_w.iter().sum();
    let convective_heat_loss_w = convective_losses(mesh, problem.convections, &temps);
    let total_convective_heat_loss_w: f64 = convective_heat_loss_w.iter().sum();

    let element_heat_flux_w_m2 = element_heat_fluxes(mesh, &mats, &temps)?;
    let max_heat_flux_w_m2 = element_heat_flux_w_m2
        .iter()
        .map(|&q| norm3(q))
        .fold(0.0_f64, f64::max);
    let (min_temperature_k, max_temperature_k) = min_max(&temps);
    let heat_balance_residual_w =
        (total_applied_heat_w + total_reaction_heat_w - total_convective_heat_loss_w).abs();
    Ok(TetThermalSolution {
        temperatures_k: temps,
        min_temperature_k,
        max_temperature_k,
        element_heat_flux_w_m2,
        max_heat_flux_w_m2,
        reaction_heat_w,
        total_reaction_heat_w,
        total_applied_heat_w,
        convective_heat_loss_w,
        total_convective_heat_loss_w,
        heat_balance_residual_w,
        equilibrium_residual,
    })
}

/// Convective loss `int h (T - T_ambient) dA` (W) of each validated boundary.
fn convective_losses(mesh: &TetMesh, convections: &[SurfaceConvection], temps: &[f64]) -> Vec<f64> {
    let mids: BTreeMap<(usize, usize), usize> = mesh.edge_midside_lookup();
    convections
        .iter()
        .map(|conv| {
            let h = conv.film_coefficient_w_m2k;
            if h == 0.0 {
                return 0.0;
            }
            let mut loss = 0.0_f64;
            for &tri in &conv.triangles {
                let face = face_mass(mesh, &mids, tri);
                let nodes = &face.nodes[..face.len];
                for row in &face.mass_m2[..face.len] {
                    for (&nb, &m_ab) in nodes.iter().zip(row.iter()) {
                        loss += h * m_ab * (temps[nb] - conv.ambient_temperature_k);
                    }
                }
            }
            loss
        })
        .collect()
}

/// Element heat flux `q = -k grad(T)` in `W/m^2`.
fn element_heat_fluxes(
    mesh: &TetMesh,
    mats: &ResolvedMaterials<'_>,
    temps: &[f64],
) -> Result<Vec<[f64; 3]>, FemrError> {
    let mut out = Vec::with_capacity(mesh.elements.len());
    match &mesh.elements {
        TetElements::Tet4(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                let (_, grads) = tet4_shape_gradients(&coords4(&mesh.nodes, e))?;
                let k = mats.material(ei).thermal_conductivity_w_mk;
                out.push(scale3(gradient(e, &grads, temps), -k));
            }
        }
        TetElements::Tet10(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                let coords = coords10(&mesh.nodes, e);
                let mut grad_sum = [0.0_f64; 3];
                let mut vol = 0.0_f64;
                for (l, w_ref) in tet_gauss4() {
                    let (det_j, _, grads) = tet10_jacobian(&coords, l);
                    let dv = det_j * w_ref;
                    let g = gradient(e, &grads, temps);
                    for (acc, gi) in grad_sum.iter_mut().zip(g) {
                        *acc += gi * dv;
                    }
                    vol += dv;
                }
                if !vol.is_finite() || vol <= 0.0 {
                    return Err(FemrError::DegenerateGeometry(format!(
                        "non-positive Tet10 volume {vol} in heat flux recovery"
                    )));
                }
                let k = mats.material(ei).thermal_conductivity_w_mk;
                out.push(scale3(grad_sum, -k / vol));
            }
        }
    }
    Ok(out)
}

/// `grad(T) = sum_a T_a grad(N_a)` in `K/m`.
fn gradient(elem: &[usize], grads: &[[f64; 3]], temps: &[f64]) -> [f64; 3] {
    let mut g = [0.0_f64; 3];
    for (&ni, gn) in elem.iter().zip(grads.iter()) {
        let t = temps[ni];
        g[0] += t * gn[0];
        g[1] += t * gn[1];
        g[2] += t * gn[2];
    }
    g
}
