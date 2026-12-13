//! Statically equivalent nodal load builders for tetrahedral meshes: rigid torque couples,
//! cosine bearing pressure distributions, and consistent centrifugal body forces.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use femr_core::{
    FemrError, LinearMpc, MpcDof, MpcTerm, PilotNode, SolidNodalLoad, TetElements, TetMesh,
};
use femr_elements::{
    tet_duffy36, tet_gauss4, tet_signed_volume6, tet10_jacobian, tri3_surface_quadrature,
    tri6_surface_quadrature,
};

use crate::solid::assembly::{FaceNodes, coords4, coords6, coords10, face_mass, resolve_face};
use crate::solid::problem::{TetMaterials, validate_mesh};
use crate::solid::vec3::{add3, cross3, dot3, norm3, normalize3, scale3, solve_sym3_spd, sub3};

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
    if !density_kg_m3.is_finite() || density_kg_m3 < 0.0 {
        return Err(FemrError::InvalidParameter(format!(
            "density_kg_m3 must be finite and >= 0, got {density_kg_m3}"
        )));
    }
    let mat = femr_core::SolidMaterial {
        density_kg_m3,
        ..femr_core::SolidMaterial::steel()
    };
    build_rotational_body_loads(
        mesh,
        TetMaterials::Uniform(&mat),
        axis_origin_m,
        axis_dir,
        omega_rad_s,
        0.0,
    )
}

fn integrate_volume_body_loads(
    mesh: &TetMesh,
    materials: TetMaterials<'_>,
    body_force_at: impl Fn(f64, [f64; 3]) -> [f64; 3],
) -> Result<Vec<SolidNodalLoad>, FemrError> {
    validate_mesh(mesh)?;
    let (table, ids) = materials.table(mesh.elements.len())?;
    for (mi, mat) in table.iter().enumerate() {
        if !mat.density_kg_m3.is_finite() || mat.density_kg_m3 < 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "material {mi} density_kg_m3 must be finite and >= 0, got {}",
                mat.density_kg_m3
            )));
        }
    }

    let mut nodal_forces = vec![[0.0_f64; 3]; mesh.nodes.len()];
    let mut accumulate_qp =
        |rho: f64, elem: &[usize], shape: &[f64], coords: &[[f64; 3]], dv: f64| {
            if rho == 0.0 {
                return;
            }
            let mut x_qp = [0.0_f64; 3];
            for (&na, &ca) in shape.iter().zip(coords.iter()) {
                x_qp[0] += na * ca[0];
                x_qp[1] += na * ca[1];
                x_qp[2] += na * ca[2];
            }
            let f_qp = scale3(body_force_at(rho, x_qp), dv);
            for (&ni, &na) in elem.iter().zip(shape.iter()) {
                nodal_forces[ni] = add3(nodal_forces[ni], scale3(f_qp, na));
            }
        };

    match &mesh.elements {
        TetElements::Tet4(elements) => {
            let gauss4 = tet_gauss4();
            for (ei, e) in elements.iter().enumerate() {
                let rho = table[ids.map_or(0, |v| v[ei])].density_kg_m3;
                let corners = coords4(&mesh.nodes, e);
                let det6 = tet_signed_volume6(corners[0], corners[1], corners[2], corners[3]);
                if !det6.is_finite() || det6 <= 0.0 {
                    return Err(FemrError::DegenerateGeometry(format!(
                        "non-positive Tet4 Jacobian determinant {det6} in body load assembly"
                    )));
                }
                for (l, w_ref) in gauss4 {
                    accumulate_qp(rho, e, &l, &corners, det6 * w_ref);
                }
            }
        }
        TetElements::Tet10(elements) => {
            let duffy = tet_duffy36();
            for (ei, e) in elements.iter().enumerate() {
                let rho = table[ids.map_or(0, |v| v[ei])].density_kg_m3;
                let coords = coords10(&mesh.nodes, e);
                for &(l, w_ref) in &duffy {
                    let (det_j, n, _) = tet10_jacobian(&coords, l);
                    if !det_j.is_finite() || det_j <= 0.0 {
                        return Err(FemrError::DegenerateGeometry(format!(
                            "non-positive Gauss Jacobian determinant {det_j} in Tet10 body load assembly"
                        )));
                    }
                    accumulate_qp(rho, e, &n, &coords, det_j * w_ref);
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

/// Integrates consistent nodal gravitational body forces `int_Omega rho g N_i dV` (N) over every
/// element using `tet_gauss4` (`Tet4`) or `tet_duffy36` (`Tet10`).
pub fn build_gravity_nodal_loads(
    mesh: &TetMesh,
    materials: TetMaterials<'_>,
    gravity_m_s2: [f64; 3],
) -> Result<Vec<SolidNodalLoad>, FemrError> {
    if !gravity_m_s2.iter().all(|v| v.is_finite()) {
        return Err(FemrError::InvalidParameter(
            "gravity_m_s2 must contain finite components".to_string(),
        ));
    }
    if gravity_m_s2 == [0.0; 3] {
        validate_mesh(mesh)?;
        let _ = materials.table(mesh.elements.len())?;
        return Ok(Vec::new());
    }
    integrate_volume_body_loads(mesh, materials, |rho, _| scale3(gravity_m_s2, rho))
}

/// Integrates consistent nodal centrifugal and Euler angular-acceleration body forces
/// `rho * (omega^2 r_perp - alpha * (u x r_perp))` (N) over every element using `tet_gauss4` /
/// `tet_duffy36`.
pub fn build_rotational_body_loads(
    mesh: &TetMesh,
    materials: TetMaterials<'_>,
    axis_origin_m: [f64; 3],
    axis_dir: [f64; 3],
    omega_rad_s: f64,
    alpha_rad_s2: f64,
) -> Result<Vec<SolidNodalLoad>, FemrError> {
    if !omega_rad_s.is_finite() || !alpha_rad_s2.is_finite() {
        return Err(FemrError::InvalidParameter(
            "omega_rad_s and alpha_rad_s2 must be finite".to_string(),
        ));
    }
    if !axis_origin_m.iter().all(|v| v.is_finite()) {
        return Err(FemrError::InvalidParameter(
            "axis origin must contain finite coordinates".to_string(),
        ));
    }
    let u = normalize3(axis_dir, "axis direction")?;
    if omega_rad_s == 0.0 && alpha_rad_s2 == 0.0 {
        validate_mesh(mesh)?;
        let _ = materials.table(mesh.elements.len())?;
        return Ok(Vec::new());
    }
    let omega_sq = omega_rad_s * omega_rad_s;
    integrate_volume_body_loads(mesh, materials, |rho, x_qp| {
        let p = sub3(x_qp, axis_origin_m);
        let r_perp = sub3(p, scale3(u, dot3(p, u)));
        let cent = scale3(r_perp, rho * omega_sq);
        let euler = scale3(cross3(u, r_perp), -rho * alpha_rad_s2);
        add3(cent, euler)
    })
}

/// Builds consistent tangential nodal forces on `triangles` about `(axis_origin_m, axis_dir)`
/// using the surface mass matrix (`face_mass`), guaranteeing `sum(F) == 0` and
/// `u . sum((x - origin) x F) == total_torque_nm` even on graded or skewed meshes.
pub fn build_torque_nodal_loads_consistent(
    mesh: &TetMesh,
    triangles: &[[usize; 3]],
    axis_origin_m: [f64; 3],
    axis_dir: [f64; 3],
    total_torque_nm: f64,
) -> Result<Vec<SolidNodalLoad>, FemrError> {
    mesh.validate_topology()?;
    if !axis_origin_m.iter().all(|v| v.is_finite()) {
        return Err(FemrError::InvalidParameter(
            "axis origin must contain finite coordinates".to_string(),
        ));
    }
    let u = normalize3(axis_dir, "axis direction")?;
    if !total_torque_nm.is_finite() {
        return Err(FemrError::InvalidParameter(format!(
            "total_torque_nm must be finite, got {total_torque_nm}"
        )));
    }
    let n_nodes = mesh.nodes.len();
    for &tri in triangles {
        if tri.iter().any(|&n| n >= n_nodes) {
            return Err(FemrError::InvalidParameter(
                "torque surface triangle references out-of-range node".to_string(),
            ));
        }
    }
    if total_torque_nm == 0.0 {
        return Ok(Vec::new());
    }
    if triangles.is_empty() {
        return Err(FemrError::InvalidParameter(
            "consistent torque builder requires at least one target triangle".to_string(),
        ));
    }

    let mids = mesh.edge_midside_lookup();
    let mut faces = Vec::with_capacity(triangles.len());
    let mut nodal_area: BTreeMap<usize, f64> = BTreeMap::new();
    let mut total_area = 0.0_f64;

    for &tri in triangles {
        let face = face_mass(mesh, &mids, tri);
        let mut tri_area = 0.0_f64;
        for (a, &na) in face.nodes[..face.len].iter().enumerate() {
            let row_sum: f64 = face.mass_m2[a][..face.len].iter().sum();
            *nodal_area.entry(na).or_insert(0.0) += row_sum;
            tri_area += row_sum;
        }
        if !tri_area.is_finite() || tri_area <= 1e-30 {
            return Err(FemrError::DegenerateGeometry(
                "degenerate zero-area triangle in consistent torque assembly".to_string(),
            ));
        }
        total_area += tri_area;
        faces.push(face);
    }

    let mut r_sum = [0.0_f64; 3];
    let mut r_perp_map: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
    for (&ni, &m_a) in &nodal_area {
        let p = sub3(mesh.nodes[ni], axis_origin_m);
        let r_perp = sub3(p, scale3(u, dot3(p, u)));
        r_sum = add3(r_sum, scale3(r_perp, m_a));
        r_perp_map.insert(ni, r_perp);
    }
    let r_bar = scale3(r_sum, total_area.recip());

    let mut r_eff_map: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
    for (&ni, &r_perp) in &r_perp_map {
        r_eff_map.insert(ni, sub3(r_perp, r_bar));
    }

    let mut j_cons = 0.0_f64;
    let mut unscaled: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
    for face in &faces {
        let nodes = &face.nodes[..face.len];
        for (a, &na) in nodes.iter().enumerate() {
            let r_a = r_eff_map.get(&na).copied().unwrap_or([0.0; 3]);
            for (b, &nb) in nodes.iter().enumerate() {
                let m_ab = face.mass_m2[a][b];
                let r_b = r_eff_map.get(&nb).copied().unwrap_or([0.0; 3]);
                j_cons += m_ab * dot3(r_a, r_b);
                let tang = cross3(u, r_b);
                let entry = unscaled.entry(na).or_insert([0.0; 3]);
                *entry = add3(*entry, scale3(tang, m_ab));
            }
        }
    }

    if !j_cons.is_finite() || j_cons <= 1e-24 {
        return Err(FemrError::DegenerateGeometry(
            "zero effective polar moment of inertia in consistent torque assembly".to_string(),
        ));
    }
    let alpha = total_torque_nm / j_cons;
    Ok(unscaled
        .into_iter()
        .filter_map(|(node, f)| {
            let force_n = scale3(f, alpha);
            (force_n[0] != 0.0 || force_n[1] != 0.0 || force_n[2] != 0.0)
                .then_some(SolidNodalLoad { node, force_n })
        })
        .collect())
}

/// Radial pressure profile over the compression-only (`cos(theta) > 0`) half-cylinder of a
/// consistent bearing load.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BearingProfile {
    /// Standard cosine distribution `w(theta) = max(0, cos(theta))`.
    Cosine,
    /// Stiffer pin-clearance parabolic distribution `w(theta) = max(0, cos(theta))^2`.
    Parabolic,
    /// Hertzian distribution `w(theta) = sqrt(max(0, 1 - (theta / half_angle_rad)^2))` for
    /// `|theta| < half_angle_rad` (`0 < half_angle_rad <= pi/2`).
    Hertzian {
        /// Contact half-angle in radians (`0 < half_angle_rad <= pi/2`).
        half_angle_rad: f64,
    },
}

impl BearingProfile {
    fn validate(self) -> Result<(), FemrError> {
        if let Self::Hertzian { half_angle_rad } = self
            && (!half_angle_rad.is_finite()
                || half_angle_rad <= 0.0
                || half_angle_rad > 0.5 * PI + 1e-12)
        {
            return Err(FemrError::InvalidParameter(format!(
                "Hertzian half_angle_rad must lie in (0, pi/2], got {half_angle_rad}"
            )));
        }
        Ok(())
    }

    #[inline]
    fn weight(self, cos_theta: f64) -> f64 {
        if cos_theta <= 0.0 {
            return 0.0;
        }
        match self {
            Self::Cosine => cos_theta,
            Self::Parabolic => cos_theta * cos_theta,
            Self::Hertzian { half_angle_rad } => {
                let theta = cos_theta.clamp(-1.0, 1.0).acos();
                if theta >= half_angle_rad {
                    0.0
                } else {
                    let ratio = theta / half_angle_rad;
                    (1.0 - ratio * ratio).max(0.0).sqrt()
                }
            }
        }
    }
}

/// Integrates a consistent compression-only bearing pressure distribution over `triangles`
/// (`cos(theta) > 0` half facing `load_dir` perpendicular to `(axis_origin_m, axis_dir)`),
/// normalized so the net force along `load_dir` equals `total_force_n`.
pub fn build_bearing_nodal_loads_consistent(
    mesh: &TetMesh,
    triangles: &[[usize; 3]],
    axis_origin_m: [f64; 3],
    axis_dir: [f64; 3],
    load_dir: [f64; 3],
    total_force_n: f64,
    profile: BearingProfile,
) -> Result<Vec<SolidNodalLoad>, FemrError> {
    mesh.validate_topology()?;
    profile.validate()?;
    if !axis_origin_m.iter().all(|v| v.is_finite()) {
        return Err(FemrError::InvalidParameter(
            "axis origin must contain finite coordinates".to_string(),
        ));
    }
    let u = normalize3(axis_dir, "axis direction")?;
    if !load_dir.iter().all(|v| v.is_finite()) {
        return Err(FemrError::InvalidParameter(
            "load_dir must contain finite components".to_string(),
        ));
    }
    if !total_force_n.is_finite() {
        return Err(FemrError::InvalidParameter(format!(
            "total_force_n must be finite, got {total_force_n}"
        )));
    }
    let d_perp = sub3(load_dir, scale3(u, dot3(load_dir, u)));
    let d_hat_raw = normalize3(d_perp, "bearing load_dir orthogonal to axis")?;
    let sign = if total_force_n >= 0.0 { 1.0 } else { -1.0 };
    let d = scale3(d_hat_raw, sign);
    let mag = total_force_n.abs();

    let n_nodes = mesh.nodes.len();
    for &tri in triangles {
        if tri.iter().any(|&n| n >= n_nodes) {
            return Err(FemrError::InvalidParameter(
                "bearing triangle references out-of-range node".to_string(),
            ));
        }
    }
    if mag == 0.0 {
        return Ok(Vec::new());
    }

    let mids = mesh.edge_midside_lookup();
    let mut i_d = 0.0_f64;
    let mut unscaled: BTreeMap<usize, [f64; 3]> = BTreeMap::new();

    let mut accumulate_qp = |nodes: &[usize], shape: &[f64], pos: [f64; 3], da: f64| {
        let p = sub3(pos, axis_origin_m);
        let r_vec = sub3(p, scale3(u, dot3(p, u)));
        let r_len = norm3(r_vec);
        if r_len <= 1e-15 {
            return;
        }
        let r_hat = scale3(r_vec, r_len.recip());
        let cos_theta = dot3(r_hat, d);
        let w = profile.weight(cos_theta);
        if w <= 0.0 {
            return;
        }
        i_d += w * cos_theta * da;
        let f_q = scale3(r_hat, w * da);
        for (&ni, &phi) in nodes.iter().zip(shape.iter()) {
            if phi != 0.0 {
                let entry = unscaled.entry(ni).or_insert([0.0; 3]);
                *entry = add3(*entry, scale3(f_q, phi));
            }
        }
    };

    for &tri in triangles {
        match resolve_face(&mids, tri) {
            FaceNodes::Tri6(n6) => {
                let qps = tri6_surface_quadrature(&coords6(&mesh.nodes, &n6))?;
                for qp in qps {
                    accumulate_qp(&n6, &qp.shape, qp.position, qp.area_weight);
                }
            }
            FaceNodes::Tri3(t) => {
                let qps =
                    tri3_surface_quadrature(mesh.nodes[t[0]], mesh.nodes[t[1]], mesh.nodes[t[2]])?;
                for qp in qps {
                    accumulate_qp(&t, &qp.shape, qp.position, qp.area_weight);
                }
            }
        }
    }

    if !i_d.is_finite() || i_d <= 1e-18 {
        return Err(FemrError::InvalidParameter(
            "bearing triangles have zero loaded area facing load_dir".to_string(),
        ));
    }

    let p0 = mag / i_d;
    Ok(unscaled
        .into_iter()
        .filter_map(|(node, f)| {
            let force_n = scale3(f, p0);
            (force_n[0] != 0.0 || force_n[1] != 0.0 || force_n[2] != 0.0)
                .then_some(SolidNodalLoad { node, force_n })
        })
        .collect())
}

/// Coupling formulation for [`build_remote_force_rbe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RbeCoupling {
    /// Rigid spider (`u_a = u_ref + theta_ref x (x_a - p_ref)`).
    RigidRbe2,
    /// Deformable distributing coupling (`u_ref = sum w_a u_a`, `theta_ref = J^-1 sum w_a r_a x u_a`).
    DeformableRbe3,
}

/// Auxiliary 6-DOF pilot node, multipoint constraints, and (for `Rbe3`) statically equivalent
/// nodal loads returned by [`build_remote_force_rbe`].
#[derive(Debug, Clone, PartialEq)]
pub struct RemoteForceRbe {
    /// Coupling mode used (`RigidRbe2` or `DeformableRbe3`).
    pub coupling: RbeCoupling,
    /// Pilot node at `ref_point_m` carrying `force_n` and `moment_nm`.
    pub pilot: PilotNode,
    /// Multipoint constraint equations linking `pilot_index` to target surface nodes.
    pub mpcs: Vec<LinearMpc>,
    /// Statically equivalent nodal loads on target nodes (`DeformableRbe3` only; empty for
    /// `RigidRbe2`).
    pub equivalent_nodal_loads: Vec<SolidNodalLoad>,
}

/// Builds a remote force/moment coupling at `ref_point_m` coupled to `triangles` (`Rbe2` rigid or
/// `Rbe3` deformable) using area-weighted tributary node weights.
pub fn build_remote_force_rbe(
    mesh: &TetMesh,
    triangles: &[[usize; 3]],
    pilot_index: usize,
    ref_point_m: [f64; 3],
    force_n: [f64; 3],
    moment_nm: [f64; 3],
    coupling: RbeCoupling,
) -> Result<RemoteForceRbe, FemrError> {
    mesh.validate_topology()?;
    if !ref_point_m.iter().all(|v| v.is_finite())
        || !force_n.iter().all(|v| v.is_finite())
        || !moment_nm.iter().all(|v| v.is_finite())
    {
        return Err(FemrError::InvalidParameter(
            "remote force reference point, force, and moment must be finite".to_string(),
        ));
    }
    if triangles.is_empty() {
        return Err(FemrError::InvalidParameter(
            "remote force RBE requires at least one target triangle".to_string(),
        ));
    }
    let n_nodes = mesh.nodes.len();
    for &tri in triangles {
        if tri.iter().any(|&n| n >= n_nodes) {
            return Err(FemrError::InvalidParameter(
                "remote force triangle references out-of-range node".to_string(),
            ));
        }
    }

    let mids = mesh.edge_midside_lookup();
    let mut node_areas: BTreeMap<usize, f64> = BTreeMap::new();
    let mut total_area = 0.0_f64;
    for &tri in triangles {
        match resolve_face(&mids, tri) {
            FaceNodes::Tri6(n6) => {
                let qps = tri6_surface_quadrature(&coords6(&mesh.nodes, &n6))?;
                let area: f64 = qps.iter().map(|qp| qp.area_weight).sum();
                let w_node = area / 6.0;
                for &ni in &n6 {
                    *node_areas.entry(ni).or_insert(0.0) += w_node;
                }
                total_area += area;
            }
            FaceNodes::Tri3(t) => {
                let p0 = mesh.nodes[t[0]];
                let p1 = mesh.nodes[t[1]];
                let p2 = mesh.nodes[t[2]];
                let area = 0.5 * norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
                if !area.is_finite() || area <= 1e-30 {
                    return Err(FemrError::DegenerateGeometry(
                        "degenerate zero-area triangle in remote force RBE".to_string(),
                    ));
                }
                let w_node = area / 3.0;
                for &ni in &t {
                    *node_areas.entry(ni).or_insert(0.0) += w_node;
                }
                total_area += area;
            }
        }
    }
    if !total_area.is_finite() || total_area <= 1e-30 {
        return Err(FemrError::DegenerateGeometry(
            "remote force target surface has zero area".to_string(),
        ));
    }

    let pilot = PilotNode::free(ref_point_m, force_n, moment_nm);
    match coupling {
        RbeCoupling::RigidRbe2 => {
            let mut mpcs = Vec::with_capacity(node_areas.len() * 3);
            for &ni in node_areas.keys() {
                let r = sub3(mesh.nodes[ni], ref_point_m);
                // u_{a,0} - u_{p,0} - r_z theta_y + r_y theta_z = 0
                mpcs.push(LinearMpc {
                    terms: vec![
                        MpcTerm {
                            dof: MpcDof::Node {
                                node: ni,
                                component: 0,
                            },
                            coeff: 1.0,
                        },
                        MpcTerm {
                            dof: MpcDof::Pilot {
                                pilot: pilot_index,
                                component: 0,
                            },
                            coeff: -1.0,
                        },
                        MpcTerm {
                            dof: MpcDof::Pilot {
                                pilot: pilot_index,
                                component: 4,
                            },
                            coeff: -r[2],
                        },
                        MpcTerm {
                            dof: MpcDof::Pilot {
                                pilot: pilot_index,
                                component: 5,
                            },
                            coeff: r[1],
                        },
                    ],
                    rhs: 0.0,
                });
                // u_{a,1} - u_{p,1} + r_z theta_x - r_x theta_z = 0
                mpcs.push(LinearMpc {
                    terms: vec![
                        MpcTerm {
                            dof: MpcDof::Node {
                                node: ni,
                                component: 1,
                            },
                            coeff: 1.0,
                        },
                        MpcTerm {
                            dof: MpcDof::Pilot {
                                pilot: pilot_index,
                                component: 1,
                            },
                            coeff: -1.0,
                        },
                        MpcTerm {
                            dof: MpcDof::Pilot {
                                pilot: pilot_index,
                                component: 3,
                            },
                            coeff: r[2],
                        },
                        MpcTerm {
                            dof: MpcDof::Pilot {
                                pilot: pilot_index,
                                component: 5,
                            },
                            coeff: -r[0],
                        },
                    ],
                    rhs: 0.0,
                });
                // u_{a,2} - u_{p,2} - r_y theta_x + r_x theta_y = 0
                mpcs.push(LinearMpc {
                    terms: vec![
                        MpcTerm {
                            dof: MpcDof::Node {
                                node: ni,
                                component: 2,
                            },
                            coeff: 1.0,
                        },
                        MpcTerm {
                            dof: MpcDof::Pilot {
                                pilot: pilot_index,
                                component: 2,
                            },
                            coeff: -1.0,
                        },
                        MpcTerm {
                            dof: MpcDof::Pilot {
                                pilot: pilot_index,
                                component: 3,
                            },
                            coeff: -r[1],
                        },
                        MpcTerm {
                            dof: MpcDof::Pilot {
                                pilot: pilot_index,
                                component: 4,
                            },
                            coeff: r[0],
                        },
                    ],
                    rhs: 0.0,
                });
            }
            Ok(RemoteForceRbe {
                coupling,
                pilot,
                mpcs,
                equivalent_nodal_loads: Vec::new(),
            })
        }
        RbeCoupling::DeformableRbe3 => {
            let inv_area = total_area.recip();
            let weights: Vec<(usize, f64)> = node_areas
                .into_iter()
                .map(|(ni, a)| (ni, a * inv_area))
                .collect();
            let mut x_bar = [0.0_f64; 3];
            for &(ni, w) in &weights {
                x_bar = add3(x_bar, scale3(mesh.nodes[ni], w));
            }
            let d = sub3(ref_point_m, x_bar);

            let mut j_mat = [[0.0_f64; 3]; 3];
            for &(ni, w) in &weights {
                let r = sub3(mesh.nodes[ni], x_bar);
                let r_sq = dot3(r, r);
                for row in 0..3 {
                    for col in 0..3 {
                        let diag = if row == col { r_sq } else { 0.0 };
                        j_mat[row][col] += w * (diag - r[row] * r[col]);
                    }
                }
            }

            let j_inv_cols = [
                solve_sym3_spd(j_mat, [1.0, 0.0, 0.0])?,
                solve_sym3_spd(j_mat, [0.0, 1.0, 0.0])?,
                solve_sym3_spd(j_mat, [0.0, 0.0, 1.0])?,
            ];

            let mut mpcs = Vec::with_capacity(6);
            // Translational averaging: u_ref - theta_ref x d - sum w_a u_a = 0.
            let rot_cross_terms = [
                [(4usize, -d[2]), (5usize, d[1])],
                [(3usize, d[2]), (5usize, -d[0])],
                [(3usize, -d[1]), (4usize, d[0])],
            ];
            for (comp, cross_pairs) in rot_cross_terms.iter().enumerate() {
                let mut terms = Vec::with_capacity(weights.len() + 3);
                terms.push(MpcTerm {
                    dof: MpcDof::Pilot {
                        pilot: pilot_index,
                        component: comp,
                    },
                    coeff: 1.0,
                });
                for &(rot_comp, coeff) in cross_pairs {
                    if coeff != 0.0 {
                        terms.push(MpcTerm {
                            dof: MpcDof::Pilot {
                                pilot: pilot_index,
                                component: rot_comp,
                            },
                            coeff,
                        });
                    }
                }
                for &(ni, w) in &weights {
                    terms.push(MpcTerm {
                        dof: MpcDof::Node {
                            node: ni,
                            component: comp,
                        },
                        coeff: -w,
                    });
                }
                mpcs.push(LinearMpc { terms, rhs: 0.0 });
            }

            // Rotational averaging: theta_ref_k - sum w_a (j_inv_k x r_a) . u_a = 0.
            for (k, &j_inv_k) in j_inv_cols.iter().enumerate() {
                let mut terms = Vec::with_capacity(weights.len() * 3 + 1);
                terms.push(MpcTerm {
                    dof: MpcDof::Pilot {
                        pilot: pilot_index,
                        component: 3 + k,
                    },
                    coeff: 1.0,
                });
                for &(ni, w) in &weights {
                    let r = sub3(mesh.nodes[ni], x_bar);
                    let g = scale3(cross3(j_inv_k, r), -w);
                    for (comp, &coeff) in g.iter().enumerate() {
                        if coeff != 0.0 {
                            terms.push(MpcTerm {
                                dof: MpcDof::Node {
                                    node: ni,
                                    component: comp,
                                },
                                coeff,
                            });
                        }
                    }
                }
                mpcs.push(LinearMpc { terms, rhs: 0.0 });
            }

            let m_total = add3(moment_nm, cross3(d, force_n));
            let psi = solve_sym3_spd(j_mat, m_total)?;
            let equivalent_nodal_loads = weights
                .into_iter()
                .map(|(node, w)| SolidNodalLoad {
                    node,
                    force_n: scale3(add3(force_n, cross3(psi, sub3(mesh.nodes[node], x_bar))), w),
                })
                .collect();

            Ok(RemoteForceRbe {
                coupling,
                pilot,
                mpcs,
                equivalent_nodal_loads,
            })
        }
    }
}
