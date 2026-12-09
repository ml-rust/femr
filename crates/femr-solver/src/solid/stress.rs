//! Element and nodal Cauchy stress recovery for tetrahedral meshes.

use femr_core::{FemrError, TetElements, TetMesh};
use femr_elements::{
    tet_gauss4, tet4_stress, tet10_extrapolate_nodal_stresses, tet10_gauss_stresses, tet10_shape,
    von_mises_stress,
};

use crate::solid::assembly::{coords4, coords10, gather_u};
use crate::solid::elasticity::ElementStiffness;
use crate::solid::problem::{TetMaterials, validate_mesh};

/// Recovered stress field of a tetrahedral solution.
#[derive(Debug, Clone, PartialEq)]
pub struct TetStressField {
    /// Representative element von Mises stress in Pa (constant for `Tet4`, Gauss-point maximum
    /// for `Tet10`).
    pub element_von_mises_pa: Vec<f64>,
    /// Element-averaged nodal Cauchy stress `[sxx, syy, szz, sxy, syz, szx]` in Pa (`Tet10`
    /// Gauss values are extrapolated to corners and edge-averaged to midsides first).
    pub nodal_stress_pa: Vec<[f64; 6]>,
}

/// Thermal eigenstrain applied during stress recovery: `sigma = D (B u - eps_th)` with
/// `eps_th = alpha * dT * m` and `D eps_th = dT * thermal_stress_per_k_pa`.
pub(crate) struct ThermalEigenstrain<'a> {
    /// Nodal temperature change `T - T_ref` in K (`len == node count`).
    pub(crate) nodal_delta_t_k: &'a [f64],
    /// Per-element `(alpha [1/K], D * alpha * m [Pa/K])` (`len == element count`).
    pub(crate) element_coefficients: &'a [(f64, [f64; 6])],
}

/// Stress field with element-level detail.
pub(crate) struct StressRecovery {
    /// Element von Mises and averaged nodal stresses.
    pub(crate) field: TetStressField,
    /// Element Cauchy stress in Pa (constant for `Tet4`, Gauss-point mean for `Tet10`).
    pub(crate) element_stress_pa: Vec<[f64; 6]>,
    /// Element isotropic thermal strain `alpha * dT` (centroid for `Tet4`, Gauss-point mean
    /// for `Tet10`; zero without an eigenstrain).
    pub(crate) element_thermal_strain: Vec<f64>,
}

pub(crate) fn recover_stresses<S: ElementStiffness>(
    mesh: &TetMesh,
    mats: &S,
    full_u: &[f64],
) -> Result<TetStressField, FemrError> {
    Ok(recover_stress_detail(mesh, mats, full_u, None)?.field)
}

/// Subtracts `dT * D alpha m` from `sigma` and returns the thermal strain `alpha * dT`.
fn remove_thermal(sigma: &mut [f64; 6], coeffs: (f64, [f64; 6]), delta_t_k: f64) -> f64 {
    for (s, &c) in sigma.iter_mut().zip(coeffs.1.iter()) {
        *s -= c * delta_t_k;
    }
    coeffs.0 * delta_t_k
}

/// Adds per-node `stresses` of one element into the nodal sums and increments the counts.
fn accumulate_nodal(
    elem: &[usize],
    stresses: &[[f64; 6]],
    nodal_sum: &mut [[f64; 6]],
    nodal_cnt: &mut [usize],
) {
    for (&ni, s) in elem.iter().zip(stresses.iter()) {
        for (acc, &v) in nodal_sum[ni].iter_mut().zip(s.iter()) {
            *acc += v;
        }
        nodal_cnt[ni] += 1;
    }
}

/// Recovers element and averaged nodal stresses from `full_u`, subtracting the thermal
/// eigenstrain stress when `thermal` is given.
pub(crate) fn recover_stress_detail<S: ElementStiffness>(
    mesh: &TetMesh,
    mats: &S,
    full_u: &[f64],
    thermal: Option<&ThermalEigenstrain<'_>>,
) -> Result<StressRecovery, FemrError> {
    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elements.len();
    if full_u.len() != n_nodes * 3 {
        return Err(FemrError::InvalidParameter(format!(
            "displacement vector length ({}) must match 3 * node count ({})",
            full_u.len(),
            n_nodes * 3
        )));
    }
    if let Some(th) = thermal
        && (th.nodal_delta_t_k.len() != n_nodes || th.element_coefficients.len() != n_elems)
    {
        return Err(FemrError::InvalidParameter(format!(
            "thermal eigenstrain sizes ({} nodal, {} element) must match mesh ({n_nodes} nodes, {n_elems} elements)",
            th.nodal_delta_t_k.len(),
            th.element_coefficients.len()
        )));
    }
    let mut elem_vm = Vec::with_capacity(n_elems);
    let mut elem_stress = Vec::with_capacity(n_elems);
    let mut elem_eps_th = Vec::with_capacity(n_elems);
    let mut nodal_sum = vec![[0.0_f64; 6]; n_nodes];
    let mut nodal_cnt = vec![0usize; n_nodes];

    match &mesh.elements {
        TetElements::Tet4(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                let u_e = gather_u::<12>(e, full_u);
                let mut s = tet4_stress(&coords4(&mesh.nodes, e), mats.element_d(ei), &u_e)?;
                let mut eps_th = 0.0_f64;
                if let Some(th) = thermal {
                    // Linear temperature: the centroid value is the mean of the corner values.
                    let dt = 0.25 * e.iter().map(|&ni| th.nodal_delta_t_k[ni]).sum::<f64>();
                    eps_th = remove_thermal(&mut s, th.element_coefficients[ei], dt);
                }
                elem_vm.push(von_mises_stress(s));
                elem_stress.push(s);
                elem_eps_th.push(eps_th);
                accumulate_nodal(e, &[s; 4], &mut nodal_sum, &mut nodal_cnt);
            }
        }
        TetElements::Tet10(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                let u_e = gather_u::<30>(e, full_u);
                let mut gp =
                    tet10_gauss_stresses(&coords10(&mesh.nodes, e), mats.element_d(ei), &u_e);
                let mut eps_th = 0.0_f64;
                if let Some(th) = thermal {
                    for (sig, (l, _)) in gp.iter_mut().zip(tet_gauss4()) {
                        let (n, _) = tet10_shape(l);
                        let dt: f64 = n
                            .iter()
                            .zip(e.iter())
                            .map(|(&na, &ni)| na * th.nodal_delta_t_k[ni])
                            .sum();
                        eps_th += 0.25 * remove_thermal(sig, th.element_coefficients[ei], dt);
                    }
                }
                let max_gp_vm = gp
                    .iter()
                    .map(|&s| von_mises_stress(s))
                    .fold(0.0_f64, f64::max);
                let mut mean = [0.0_f64; 6];
                for s in &gp {
                    for (m, &v) in mean.iter_mut().zip(s.iter()) {
                        *m += 0.25 * v;
                    }
                }
                elem_vm.push(max_gp_vm);
                elem_stress.push(mean);
                elem_eps_th.push(eps_th);
                let nodal = tet10_extrapolate_nodal_stresses(&gp);
                accumulate_nodal(e, &nodal, &mut nodal_sum, &mut nodal_cnt);
            }
        }
    }

    let mut nodal_stress_pa = Vec::with_capacity(n_nodes);
    for (sum, cnt) in nodal_sum.into_iter().zip(nodal_cnt) {
        if cnt > 0 {
            let inv = (cnt as f64).recip();
            nodal_stress_pa.push(sum.map(|v| v * inv));
        } else {
            nodal_stress_pa.push([0.0; 6]);
        }
    }
    Ok(StressRecovery {
        field: TetStressField {
            element_von_mises_pa: elem_vm,
            nodal_stress_pa,
        },
        element_stress_pa: elem_stress,
        element_thermal_strain: elem_eps_th,
    })
}

/// Recovers element von Mises and averaged nodal Cauchy stresses (`Pa`) for the global
/// displacement vector `displacements_m` (`[ux0, uy0, uz0, ux1, ...]`).
pub fn recover_tet_stresses(
    mesh: &TetMesh,
    materials: TetMaterials<'_>,
    displacements_m: &[f64],
) -> Result<TetStressField, FemrError> {
    validate_mesh(mesh)?;
    let mats = materials.resolve(mesh.elements.len())?;
    recover_stresses(mesh, &mats, displacements_m)
}
