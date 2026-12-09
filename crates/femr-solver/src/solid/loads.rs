//! Statically equivalent nodal load builders for tetrahedral meshes: rigid torque couples,
//! cosine bearing pressure distributions, and consistent centrifugal body forces.

use std::collections::BTreeSet;

use femr_core::{FemrError, SolidNodalLoad, TetElements, TetMesh};
use femr_elements::{tet_duffy36, tet_gauss4, tet_signed_volume6, tet10_jacobian};

use crate::solid::assembly::{coords4, coords10};
use crate::solid::problem::validate_mesh;
use crate::solid::vec3::{add3, cross3, dot3, norm3, scale3, sub3};

/// Builds tangential nodal forces on `node_indices` about the axis `(axis_origin_m, axis_dir)`
/// with net torque `total_torque_nm` about the axis and zero net force.
///
/// Forces are proportional to each node's lever arm relative to the mean arm. Returns an empty
/// list for a degenerate axis, zero or non-finite torque, or nodes that are all on one line
/// through the mean arm.
#[must_use]
pub fn build_torque_nodal_loads(
    mesh: &TetMesh,
    node_indices: &[usize],
    axis_origin_m: [f64; 3],
    axis_dir: [f64; 3],
    total_torque_nm: f64,
) -> Vec<SolidNodalLoad> {
    let axis_norm = norm3(axis_dir);
    if !axis_norm.is_finite()
        || axis_norm <= 1e-15
        || !total_torque_nm.is_finite()
        || total_torque_nm == 0.0
        || !axis_origin_m.iter().all(|v| v.is_finite())
    {
        return Vec::new();
    }
    let u = scale3(axis_dir, axis_norm.recip());

    let unique_nodes: BTreeSet<usize> = node_indices
        .iter()
        .copied()
        .filter(|&ni| ni < mesh.nodes.len())
        .collect();
    if unique_nodes.is_empty() {
        return Vec::new();
    }

    let mut nodes = Vec::with_capacity(unique_nodes.len());
    let mut r_vecs = Vec::with_capacity(unique_nodes.len());
    let mut r_sum = [0.0_f64; 3];
    for ni in unique_nodes {
        let p = sub3(mesh.nodes[ni], axis_origin_m);
        let r_vec = sub3(p, scale3(u, dot3(p, u)));
        r_sum = add3(r_sum, r_vec);
        nodes.push(ni);
        r_vecs.push(r_vec);
    }

    let r_mean = scale3(r_sum, (nodes.len() as f64).recip());
    let mut r_effs = Vec::with_capacity(nodes.len());
    let mut denom = 0.0_f64;
    for &r_vec in &r_vecs {
        let r_eff = sub3(r_vec, r_mean);
        denom += dot3(r_eff, r_eff);
        r_effs.push(r_eff);
    }
    if !denom.is_finite() || denom <= 1e-24 {
        return Vec::new();
    }

    let alpha = total_torque_nm / denom;
    nodes
        .into_iter()
        .zip(r_effs)
        .map(|(node, r_eff)| SolidNodalLoad {
            node,
            force_n: scale3(cross3(u, r_eff), alpha),
        })
        .collect()
}

/// Builds a cosine bearing distribution `p(theta) ~ cos(theta)` on the half of `node_indices`
/// facing `load_dir` (projected normal to the axis), with resultant `total_force_n` along it.
///
/// Returns an empty list for a degenerate axis or load direction, zero or non-finite force, or
/// no node on the loaded side.
#[must_use]
pub fn build_bearing_nodal_loads(
    mesh: &TetMesh,
    node_indices: &[usize],
    axis_origin_m: [f64; 3],
    axis_dir: [f64; 3],
    load_dir: [f64; 3],
    total_force_n: f64,
) -> Vec<SolidNodalLoad> {
    let axis_norm = norm3(axis_dir);
    if !axis_norm.is_finite()
        || axis_norm <= 1e-15
        || !total_force_n.is_finite()
        || total_force_n == 0.0
        || !axis_origin_m.iter().all(|v| v.is_finite())
        || !load_dir.iter().all(|v| v.is_finite())
    {
        return Vec::new();
    }
    let u = scale3(axis_dir, axis_norm.recip());

    let d_perp = sub3(load_dir, scale3(u, dot3(load_dir, u)));
    let d_norm = norm3(d_perp);
    if !d_norm.is_finite() || d_norm <= 1e-15 {
        return Vec::new();
    }
    let sign = if total_force_n >= 0.0 { 1.0 } else { -1.0 };
    let d = scale3(d_perp, sign / d_norm);
    let mag = total_force_n.abs();

    let unique_nodes: BTreeSet<usize> = node_indices
        .iter()
        .copied()
        .filter(|&ni| ni < mesh.nodes.len())
        .collect();

    let mut weighted: Vec<(usize, [f64; 3], f64)> = Vec::new();
    let mut sum_cos_sq = 0.0_f64;
    for ni in unique_nodes {
        let p = sub3(mesh.nodes[ni], axis_origin_m);
        let r_vec = sub3(p, scale3(u, dot3(p, u)));
        let r_len = norm3(r_vec);
        if r_len <= 1e-15 {
            continue;
        }
        let r_hat = scale3(r_vec, r_len.recip());
        let cos_theta = dot3(r_hat, d);
        if cos_theta > 0.0 {
            sum_cos_sq += cos_theta * cos_theta;
            weighted.push((ni, r_hat, cos_theta));
        }
    }
    if !sum_cos_sq.is_finite() || sum_cos_sq <= 1e-18 {
        return Vec::new();
    }
    let scale = mag / sum_cos_sq;
    weighted
        .into_iter()
        .map(|(node, r_hat, cos_theta)| SolidNodalLoad {
            node,
            force_n: scale3(r_hat, scale * cos_theta),
        })
        .collect()
}

/// Integrates consistent nodal centrifugal body forces `rho omega^2 r_perp` (N) over every
/// element rotating about `(axis_origin_m, axis_dir)` at `omega_rad_s`.
///
/// `Tet4` uses the 4-point Gauss rule; `Tet10` uses the 36-point collapsed Gauss rule. Loads
/// are returned in ascending node order; nodes with zero force are omitted.
pub fn build_centrifugal_nodal_loads(
    mesh: &TetMesh,
    density_kg_m3: f64,
    axis_origin_m: [f64; 3],
    axis_dir: [f64; 3],
    omega_rad_s: f64,
) -> Result<Vec<SolidNodalLoad>, FemrError> {
    validate_mesh(mesh)?;
    if !density_kg_m3.is_finite() || density_kg_m3 < 0.0 {
        return Err(FemrError::InvalidParameter(format!(
            "density_kg_m3 must be finite and >= 0, got {density_kg_m3}"
        )));
    }
    if !omega_rad_s.is_finite() {
        return Err(FemrError::InvalidParameter(format!(
            "omega_rad_s must be finite, got {omega_rad_s}"
        )));
    }
    if !axis_origin_m.iter().all(|v| v.is_finite()) {
        return Err(FemrError::InvalidParameter(
            "axis origin must contain finite coordinates".to_string(),
        ));
    }
    if !axis_dir.iter().all(|v| v.is_finite()) {
        return Err(FemrError::InvalidParameter(
            "axis direction must contain finite components".to_string(),
        ));
    }
    let axis_norm = norm3(axis_dir);
    if !axis_norm.is_finite() || axis_norm <= 1e-15 {
        return Err(FemrError::InvalidParameter(format!(
            "axis direction norm must be > 1e-15, got {axis_norm}"
        )));
    }
    if density_kg_m3 == 0.0 || omega_rad_s == 0.0 {
        return Ok(Vec::new());
    }

    let u = scale3(axis_dir, axis_norm.recip());
    let factor = density_kg_m3 * omega_rad_s * omega_rad_s;
    let mut nodal_forces = vec![[0.0_f64; 3]; mesh.nodes.len()];
    let mut accumulate_qp = |elem: &[usize], shape: &[f64], coords: &[[f64; 3]], dv: f64| {
        let mut x_qp = [0.0_f64; 3];
        for (&na, &ca) in shape.iter().zip(coords.iter()) {
            x_qp[0] += na * ca[0];
            x_qp[1] += na * ca[1];
            x_qp[2] += na * ca[2];
        }
        let p = sub3(x_qp, axis_origin_m);
        let axial = scale3(u, dot3(p, u));
        let f_qp = scale3(sub3(p, axial), factor * dv);
        for (&ni, &na) in elem.iter().zip(shape.iter()) {
            nodal_forces[ni] = add3(nodal_forces[ni], scale3(f_qp, na));
        }
    };

    match &mesh.elements {
        TetElements::Tet4(elements) => {
            let gauss4 = tet_gauss4();
            for e in elements {
                let corners = coords4(&mesh.nodes, e);
                let det6 = tet_signed_volume6(corners[0], corners[1], corners[2], corners[3]);
                if !det6.is_finite() || det6 <= 0.0 {
                    return Err(FemrError::DegenerateGeometry(format!(
                        "non-positive Tet4 Jacobian determinant {det6} in centrifugal load assembly"
                    )));
                }
                for (l, w_ref) in gauss4 {
                    accumulate_qp(e, &l, &corners, det6 * w_ref);
                }
            }
        }
        TetElements::Tet10(elements) => {
            let duffy = tet_duffy36();
            for e in elements {
                let coords = coords10(&mesh.nodes, e);
                for &(l, w_ref) in &duffy {
                    let (det_j, n, _) = tet10_jacobian(&coords, l);
                    if !det_j.is_finite() || det_j <= 0.0 {
                        return Err(FemrError::DegenerateGeometry(format!(
                            "non-positive Gauss Jacobian determinant {det_j} in Tet10 centrifugal load assembly"
                        )));
                    }
                    accumulate_qp(e, &n, &coords, det_j * w_ref);
                }
            }
        }
    }

    Ok(nodal_forces
        .into_iter()
        .enumerate()
        .filter_map(|(node, force_n)| {
            (force_n[0] != 0.0 || force_n[1] != 0.0 || force_n[2] != 0.0)
                .then_some(SolidNodalLoad { node, force_n })
        })
        .collect())
}
