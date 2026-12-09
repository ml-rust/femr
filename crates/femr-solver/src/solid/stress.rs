//! Element and nodal Cauchy stress recovery for tetrahedral meshes.

use femr_core::{FemrError, TetElements, TetMesh};
use femr_elements::{
    tet4_stress, tet10_extrapolate_nodal_stresses, tet10_gauss_stresses, von_mises_stress,
};

use crate::solid::assembly::{coords4, coords10, gather_u};
use crate::solid::problem::{ResolvedMaterials, TetMaterials, validate_mesh};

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

pub(crate) fn recover_stresses(
    mesh: &TetMesh,
    mats: &ResolvedMaterials<'_>,
    full_u: &[f64],
) -> Result<TetStressField, FemrError> {
    let n_nodes = mesh.nodes.len();
    if full_u.len() != n_nodes * 3 {
        return Err(FemrError::InvalidParameter(format!(
            "displacement vector length ({}) must match 3 * node count ({})",
            full_u.len(),
            n_nodes * 3
        )));
    }
    let mut elem_vm = Vec::with_capacity(mesh.elements.len());
    let mut nodal_sum = vec![[0.0_f64; 6]; n_nodes];
    let mut nodal_cnt = vec![0usize; n_nodes];

    match &mesh.elements {
        TetElements::Tet4(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                let u_e = gather_u::<12>(e, full_u);
                let s = tet4_stress(&coords4(&mesh.nodes, e), mats.d(ei), &u_e)?;
                elem_vm.push(von_mises_stress(s));
                for &ni in e {
                    for (acc, &v) in nodal_sum[ni].iter_mut().zip(s.iter()) {
                        *acc += v;
                    }
                    nodal_cnt[ni] += 1;
                }
            }
        }
        TetElements::Tet10(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                let u_e = gather_u::<30>(e, full_u);
                let gp = tet10_gauss_stresses(&coords10(&mesh.nodes, e), mats.d(ei), &u_e);
                let max_gp_vm = gp
                    .iter()
                    .map(|&s| von_mises_stress(s))
                    .fold(0.0_f64, f64::max);
                elem_vm.push(max_gp_vm);
                let nodal = tet10_extrapolate_nodal_stresses(&gp);
                for (&ni, s) in e.iter().zip(nodal.iter()) {
                    for (acc, &v) in nodal_sum[ni].iter_mut().zip(s.iter()) {
                        *acc += v;
                    }
                    nodal_cnt[ni] += 1;
                }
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
    Ok(TetStressField {
        element_von_mises_pa: elem_vm,
        nodal_stress_pa,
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
