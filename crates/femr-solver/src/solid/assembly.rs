//! Global CSR assembly of tetrahedral stiffness, consistent mass, geometric stiffness, thermal
//! conductance and convection, and consistent nodal load vectors.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use femr_core::{
    FemrError, SolidNodalLoad, SurfaceConvection, SurfaceHeatFlux, SurfaceTraction,
    SurfaceTractionField, TetElements, TetMesh, TractionFieldKind, WinklerSupport, sorted_edge_key,
};
use femr_elements::{
    tet4_conductance, tet4_scalar_geometric_stiffness, tet4_scalar_mass, tet4_stiffness,
    tet10_conductance, tet10_scalar_geometric_stiffness, tet10_scalar_mass, tet10_stiffness,
    tri3_load_weights, tri3_surface_mass, tri3_surface_quadrature, tri6_load_weights,
    tri6_surface_mass, tri6_surface_quadrature,
};

use crate::options::check_cancelled;
use crate::solid::csr::TripletCsrBuilder;
use crate::solid::elasticity::ElementStiffness;
use crate::solid::problem::{
    NodalRotation, ResolvedMaterials, TetMaterials, validate_mesh, validate_traction_fields,
    validate_winkler_supports,
};
use crate::solid::vec3::{add3, cross3, dot3, norm3, scale3, sub3};
use crate::sparse::SparseCsrMatrix;

pub(crate) fn coords4(nodes: &[[f64; 3]], e: &[usize; 4]) -> [[f64; 3]; 4] {
    [nodes[e[0]], nodes[e[1]], nodes[e[2]], nodes[e[3]]]
}

pub(crate) fn coords10(nodes: &[[f64; 3]], e: &[usize; 10]) -> [[f64; 3]; 10] {
    let mut c = [[0.0_f64; 3]; 10];
    for (slot, &ni) in c.iter_mut().zip(e.iter()) {
        *slot = nodes[ni];
    }
    c
}

/// Gathers `3 * elem.len()` element DOF values from a global 3-DOF-per-node vector.
pub(crate) fn gather_u<const E: usize>(elem: &[usize], full_u: &[f64]) -> [f64; E] {
    let mut u_e = [0.0_f64; E];
    for (chunk, &ni) in u_e.as_chunks_mut::<3>().0.iter_mut().zip(elem.iter()) {
        chunk.copy_from_slice(&full_u[3 * ni..3 * ni + 3]);
    }
    u_e
}

fn scatter_full<const E: usize>(
    elem: &[usize],
    ke: &[[f64; E]; E],
    builder: &mut TripletCsrBuilder,
) {
    for (a, &na) in elem.iter().enumerate() {
        for da in 0..3 {
            let row = &ke[3 * a + da];
            let ga = 3 * na + da;
            for (b, &nb) in elem.iter().enumerate() {
                for db in 0..3 {
                    builder.add(ga, 3 * nb + db, row[3 * b + db]);
                }
            }
        }
    }
}

fn scatter_scalar_expanded<const N: usize>(
    elem: &[usize],
    m: &[[f64; N]; N],
    builder: &mut TripletCsrBuilder,
) {
    for (i, &ni) in elem.iter().enumerate() {
        for (j, &nj) in elem.iter().enumerate() {
            let val = m[i][j];
            for d in 0..3 {
                builder.add(3 * ni + d, 3 * nj + d, val);
            }
        }
    }
}

#[inline]
pub(crate) fn poll_cancel(ei: usize, cancel: Option<&AtomicBool>) -> Result<(), FemrError> {
    if ei & 63 == 0 {
        check_cancelled(cancel)?;
    }
    Ok(())
}

pub(crate) fn assemble_stiffness<S: ElementStiffness>(
    mesh: &TetMesh,
    mats: &S,
    cancel: Option<&AtomicBool>,
) -> Result<SparseCsrMatrix, FemrError> {
    let n_dof = mesh.nodes.len() * 3;
    let mut builder = TripletCsrBuilder::new(n_dof, n_dof);
    match &mesh.elements {
        TetElements::Tet4(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                poll_cancel(ei, cancel)?;
                let ke = tet4_stiffness(&coords4(&mesh.nodes, e), mats.element_d(ei))?;
                scatter_full(e, &ke, &mut builder);
            }
        }
        TetElements::Tet10(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                poll_cancel(ei, cancel)?;
                let ke = tet10_stiffness(&coords10(&mesh.nodes, e), mats.element_d(ei))?;
                scatter_full(e, &ke, &mut builder);
            }
        }
    }
    check_cancelled(cancel)?;
    Ok(builder.build())
}

pub(crate) fn assemble_mass(
    mesh: &TetMesh,
    mats: &ResolvedMaterials<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<SparseCsrMatrix, FemrError> {
    let n_dof = mesh.nodes.len() * 3;
    let mut builder = TripletCsrBuilder::new(n_dof, n_dof);
    match &mesh.elements {
        TetElements::Tet4(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                poll_cancel(ei, cancel)?;
                let rho = mats.material(ei).density_kg_m3;
                let m = tet4_scalar_mass(&coords4(&mesh.nodes, e), rho)?;
                scatter_scalar_expanded(e, &m, &mut builder);
            }
        }
        TetElements::Tet10(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                poll_cancel(ei, cancel)?;
                let rho = mats.material(ei).density_kg_m3;
                let m = tet10_scalar_mass(&coords10(&mesh.nodes, e), rho)?;
                for i in 0..10 {
                    for j in i..10 {
                        let val = m[i][j];
                        for d in 0..3 {
                            let gi = 3 * e[i] + d;
                            let gj = 3 * e[j] + d;
                            builder.add(gi, gj, val);
                            if i != j {
                                builder.add(gj, gi, val);
                            }
                        }
                    }
                }
            }
        }
    }
    check_cancelled(cancel)?;
    Ok(builder.build())
}

pub(crate) fn assemble_geometric_stiffness(
    mesh: &TetMesh,
    mats: &ResolvedMaterials<'_>,
    full_u: &[f64],
    cancel: Option<&AtomicBool>,
) -> Result<SparseCsrMatrix, FemrError> {
    let n_dof = mesh.nodes.len() * 3;
    if full_u.len() != n_dof {
        return Err(FemrError::InvalidParameter(format!(
            "displacement vector length ({}) must match 3 * node count ({n_dof})",
            full_u.len()
        )));
    }
    let mut builder = TripletCsrBuilder::new(n_dof, n_dof);
    match &mesh.elements {
        TetElements::Tet4(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                poll_cancel(ei, cancel)?;
                let u_e = gather_u::<12>(e, full_u);
                let kg =
                    tet4_scalar_geometric_stiffness(&coords4(&mesh.nodes, e), mats.d(ei), &u_e)?;
                scatter_scalar_expanded(e, &kg, &mut builder);
            }
        }
        TetElements::Tet10(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                poll_cancel(ei, cancel)?;
                let u_e = gather_u::<30>(e, full_u);
                let kg =
                    tet10_scalar_geometric_stiffness(&coords10(&mesh.nodes, e), mats.d(ei), &u_e)?;
                scatter_scalar_expanded(e, &kg, &mut builder);
            }
        }
    }
    Ok(builder.build())
}

pub(crate) fn assemble_conductance(
    mesh: &TetMesh,
    mats: &ResolvedMaterials<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<SparseCsrMatrix, FemrError> {
    let n_nodes = mesh.nodes.len();
    let mut builder = TripletCsrBuilder::new(n_nodes, n_nodes);
    add_conductance(mesh, mats, cancel, &mut builder)?;
    Ok(builder.build())
}

/// Adds the volumetric conductance `int k grad(N_i) . grad(N_j) dV` (`W/K`) into `builder`
/// (`n_nodes x n_nodes`).
pub(crate) fn add_conductance(
    mesh: &TetMesh,
    mats: &ResolvedMaterials<'_>,
    cancel: Option<&AtomicBool>,
    builder: &mut TripletCsrBuilder,
) -> Result<(), FemrError> {
    match &mesh.elements {
        TetElements::Tet4(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                poll_cancel(ei, cancel)?;
                let k = mats.material(ei).thermal_conductivity_w_mk;
                let ke = tet4_conductance(&coords4(&mesh.nodes, e), k)?;
                scatter_scalar(e, &ke, builder);
            }
        }
        TetElements::Tet10(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                poll_cancel(ei, cancel)?;
                let k = mats.material(ei).thermal_conductivity_w_mk;
                let ke = tet10_conductance(&coords10(&mesh.nodes, e), k)?;
                scatter_scalar(e, &ke, builder);
            }
        }
    }
    Ok(())
}

/// Boundary face resolved from a corner triangle: flat 3-node, or quadratic 6-node when every
/// edge has a `Tet10` midside node (corners, then midsides `(0,1)`, `(1,2)`, `(2,0)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FaceNodes {
    Tri3([usize; 3]),
    Tri6([usize; 6]),
}

/// Resolves `tri` against the `Tet10` midside lookup of the mesh.
pub(crate) fn resolve_face(mids: &BTreeMap<(usize, usize), usize>, tri: [usize; 3]) -> FaceNodes {
    match (
        mids.get(&sorted_edge_key(tri[0], tri[1])),
        mids.get(&sorted_edge_key(tri[1], tri[2])),
        mids.get(&sorted_edge_key(tri[2], tri[0])),
    ) {
        (Some(&m01), Some(&m12), Some(&m20)) => {
            FaceNodes::Tri6([tri[0], tri[1], tri[2], m01, m12, m20])
        }
        _ => FaceNodes::Tri3(tri),
    }
}

pub(crate) fn coords6(nodes: &[[f64; 3]], f: &[usize; 6]) -> [[f64; 3]; 6] {
    f.map(|ni| nodes[ni])
}

/// Evaluates `3x3` Winkler Robin stiffness density `k_n n n^T + k_t (I - n n^T)` at unit normal `n`.
#[inline]
fn winkler_robin_tensor(n: [f64; 3], k_n: f64, k_t: f64) -> [[f64; 3]; 3] {
    let diff = k_n - k_t;
    let mut k = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let mut val = diff * n[r] * n[c];
            if r == c {
                val += k_t;
            }
            k[r][c] = val;
        }
    }
    k
}

/// Assembles the symmetric `3n x 3n` Winkler elastic foundation stiffness matrix `K_w`
/// (`int_Gamma N^T (k_n n n^T + k_t (I - n n^T)) N dA`) for validated `winkler_supports`.
pub(crate) fn assemble_winkler_stiffness(
    mesh: &TetMesh,
    winkler_supports: &[WinklerSupport],
) -> Result<SparseCsrMatrix, FemrError> {
    let n_dof = mesh.nodes.len() * 3;
    let mut builder = TripletCsrBuilder::new(n_dof, n_dof);
    if winkler_supports.is_empty() {
        return Ok(builder.build());
    }
    let mids = mesh.edge_midside_lookup();
    for w in winkler_supports {
        let k_n = w.k_n_n_m3;
        let k_t = w.k_t_n_m3;
        if k_n == 0.0 && k_t == 0.0 {
            continue;
        }
        for &tri in &w.triangles {
            match resolve_face(&mids, tri) {
                FaceNodes::Tri3(t) => {
                    let p0 = mesh.nodes[t[0]];
                    let p1 = mesh.nodes[t[1]];
                    let p2 = mesh.nodes[t[2]];
                    let n_vec = cross3(sub3(p1, p0), sub3(p2, p0));
                    let n_norm = norm3(n_vec);
                    if !n_norm.is_finite() || n_norm <= 1e-30 {
                        return Err(FemrError::DegenerateGeometry(
                            "degenerate zero-area triangle in Winkler support".to_string(),
                        ));
                    }
                    let n_hat = scale3(n_vec, n_norm.recip());
                    let k_rob = winkler_robin_tensor(n_hat, k_n, k_t);
                    let m3 = tri3_surface_mass(p0, p1, p2);
                    for (a, &na) in t.iter().enumerate() {
                        for (b, &nb) in t.iter().enumerate() {
                            let mab = m3[a][b];
                            for (r, k_row) in k_rob.iter().enumerate() {
                                for (c, &k_rc) in k_row.iter().enumerate() {
                                    builder.add(3 * na + r, 3 * nb + c, mab * k_rc);
                                }
                            }
                        }
                    }
                }
                FaceNodes::Tri6(n6) => {
                    let qps = tri6_surface_quadrature(&coords6(&mesh.nodes, &n6))?;
                    for qp in qps {
                        let k_rob = winkler_robin_tensor(qp.normal, k_n, k_t);
                        for (a, &na) in n6.iter().enumerate() {
                            let wa = qp.area_weight * qp.shape[a];
                            for (b, &nb) in n6.iter().enumerate() {
                                let w_ab = wa * qp.shape[b];
                                for (r, k_row) in k_rob.iter().enumerate() {
                                    for (c, &k_rc) in k_row.iter().enumerate() {
                                        builder.add(3 * na + r, 3 * nb + c, w_ab * k_rc);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(builder.build())
}

/// Applies per-node orthogonal rotations `Q^T K Q` (`u_global = Q u_local`) to a `3n x 3n` CSR
/// matrix.
pub(crate) fn rotate_stiffness_csr(
    k: &SparseCsrMatrix,
    rotations: &[NodalRotation],
) -> SparseCsrMatrix {
    if !rotations.iter().any(|r| r.is_rotated) {
        return k.clone();
    }
    let n_nodes = rotations.len();
    let n_dof = n_nodes * 3;
    let mut builder = TripletCsrBuilder::new(n_dof, n_dof);
    let mut blocks: BTreeMap<usize, [[f64; 3]; 3]> = BTreeMap::new();

    for (ni, rot_i) in rotations.iter().enumerate() {
        blocks.clear();
        for r in 0..3 {
            let g_row = 3 * ni + r;
            for idx in k.row_ptrs[g_row]..k.row_ptrs[g_row + 1] {
                let g_col = k.col_indices[idx];
                let nj = g_col / 3;
                let c = g_col % 3;
                let entry = blocks.entry(nj).or_insert([[0.0_f64; 3]; 3]);
                entry[r][c] += k.values[idx];
            }
        }
        for (nj, block) in &blocks {
            let rot_j = &rotations[*nj];
            let transformed = if !rot_i.is_rotated && !rot_j.is_rotated {
                *block
            } else {
                let mut temp = [[0.0_f64; 3]; 3];
                if rot_j.is_rotated {
                    for r in 0..3 {
                        for b in 0..3 {
                            temp[r][b] = block[r][0] * rot_j.q[0][b]
                                + block[r][1] * rot_j.q[1][b]
                                + block[r][2] * rot_j.q[2][b];
                        }
                    }
                } else {
                    temp = *block;
                }
                if rot_i.is_rotated {
                    let mut out = [[0.0_f64; 3]; 3];
                    for a in 0..3 {
                        for b in 0..3 {
                            out[a][b] = rot_i.q[0][a] * temp[0][b]
                                + rot_i.q[1][a] * temp[1][b]
                                + rot_i.q[2][a] * temp[2][b];
                        }
                    }
                    out
                } else {
                    temp
                }
            };
            for (r, row) in transformed.iter().enumerate() {
                for (c, &val) in row.iter().enumerate() {
                    builder.add(3 * ni + r, 3 * nj + c, val);
                }
            }
        }
    }
    builder.build()
}

/// Rotates a global `3n` force vector into nodal local frames (`f_local = Q^T f_global`).
pub(crate) fn rotate_load_vector(f_global: &[f64], rotations: &[NodalRotation]) -> Vec<f64> {
    let mut f_local = f_global.to_vec();
    for (ni, rot) in rotations.iter().enumerate() {
        if !rot.is_rotated {
            continue;
        }
        let base = 3 * ni;
        let fg = [f_global[base], f_global[base + 1], f_global[base + 2]];
        for a in 0..3 {
            f_local[base + a] = rot.q[0][a] * fg[0] + rot.q[1][a] * fg[1] + rot.q[2][a] * fg[2];
        }
    }
    f_local
}

/// Consistent surface mass `int(N_a N_b) dA` (`m^2`) of a resolved boundary face, padded to
/// six nodes; only the first `len` nodes and rows are meaningful.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FaceMass {
    pub(crate) nodes: [usize; 6],
    pub(crate) mass_m2: [[f64; 6]; 6],
    pub(crate) len: usize,
}

/// Surface mass of `tri`; every node of `tri` (and its midsides) must index `mesh.nodes`.
pub(crate) fn face_mass(
    mesh: &TetMesh,
    mids: &BTreeMap<(usize, usize), usize>,
    tri: [usize; 3],
) -> FaceMass {
    match resolve_face(mids, tri) {
        FaceNodes::Tri6(n6) => FaceMass {
            nodes: n6,
            mass_m2: tri6_surface_mass(&coords6(&mesh.nodes, &n6)),
            len: 6,
        },
        FaceNodes::Tri3(t) => {
            let m3 = tri3_surface_mass(mesh.nodes[t[0]], mesh.nodes[t[1]], mesh.nodes[t[2]]);
            let mut mass_m2 = [[0.0_f64; 6]; 6];
            for (dst, src) in mass_m2.iter_mut().zip(m3.iter()) {
                dst[..3].copy_from_slice(src);
            }
            FaceMass {
                nodes: [t[0], t[1], t[2], 0, 0, 0],
                mass_m2,
                len: 3,
            }
        }
    }
}

/// Rejects non-finite or negative film coefficients, non-finite ambient temperatures, and
/// triangles referencing nodes `>= n_nodes`; returns `true` when some boundary has `h > 0`.
pub(crate) fn validate_convections(
    convections: &[SurfaceConvection],
    n_nodes: usize,
) -> Result<bool, FemrError> {
    let mut any_positive = false;
    for conv in convections {
        let h = conv.film_coefficient_w_m2k;
        if !h.is_finite() || h < 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "convection film_coefficient_w_m2k must be finite and >= 0, got {h}"
            )));
        }
        if !conv.ambient_temperature_k.is_finite() {
            return Err(FemrError::InvalidParameter(format!(
                "convection ambient_temperature_k must be finite, got {}",
                conv.ambient_temperature_k
            )));
        }
        if conv.triangles.iter().flatten().any(|&n| n >= n_nodes) {
            return Err(FemrError::InvalidParameter(
                "convection triangle references out-of-range node".to_string(),
            ));
        }
        any_positive |= h > 0.0 && !conv.triangles.is_empty();
    }
    Ok(any_positive)
}

/// Adds the convective (Robin) terms `int h N_a N_b dA` into `builder` and
/// `int h T_ambient N_a dA` (`W`) into `q_global` for validated `convections`.
pub(crate) fn add_convection(
    mesh: &TetMesh,
    convections: &[SurfaceConvection],
    builder: &mut TripletCsrBuilder,
    q_global: &mut [f64],
) {
    let mids = mesh.edge_midside_lookup();
    for conv in convections {
        let h = conv.film_coefficient_w_m2k;
        if h == 0.0 {
            continue;
        }
        for &tri in &conv.triangles {
            let face = face_mass(mesh, &mids, tri);
            let nodes = &face.nodes[..face.len];
            for (&na, row) in nodes.iter().zip(face.mass_m2.iter()) {
                let row = &row[..face.len];
                // Row sum of the surface mass is int(N_a) dA because sum_b N_b = 1.
                q_global[na] += h * conv.ambient_temperature_k * row.iter().sum::<f64>();
                for (&nb, &m_ab) in nodes.iter().zip(row.iter()) {
                    builder.add(na, nb, h * m_ab);
                }
            }
        }
    }
}

fn scatter_scalar<const N: usize>(
    elem: &[usize],
    m: &[[f64; N]; N],
    builder: &mut TripletCsrBuilder,
) {
    for (row, &ni) in m.iter().zip(elem.iter()) {
        for (&val, &nj) in row.iter().zip(elem.iter()) {
            builder.add(ni, nj, val);
        }
    }
}

/// Integrates a uniform vector field `value` (one component per DOF) over a boundary corner
/// triangle, using the quadratic 6-node face when every edge has a `Tet10` midside node.
fn integrate_triangle_load<const D: usize>(
    mesh: &TetMesh,
    mids: &BTreeMap<(usize, usize), usize>,
    tri: [usize; 3],
    value: [f64; D],
    rhs: &mut [f64],
) {
    match resolve_face(mids, tri) {
        FaceNodes::Tri6(nodes6) => {
            for qp in tri6_load_weights(&coords6(&mesh.nodes, &nodes6)) {
                add_weighted(&nodes6, &qp, value, rhs);
            }
        }
        FaceNodes::Tri3(t) => {
            let weights = tri3_load_weights(mesh.nodes[t[0]], mesh.nodes[t[1]], mesh.nodes[t[2]]);
            add_weighted(&t, &weights, value, rhs);
        }
    }
}

fn add_weighted<const D: usize>(
    nodes: &[usize],
    weights: &[f64],
    value: [f64; D],
    rhs: &mut [f64],
) {
    for (&w, &ni) in weights.iter().zip(nodes.iter()) {
        let base = ni * D;
        for (slot, &v) in rhs[base..base + D].iter_mut().zip(value.iter()) {
            *slot += w * v;
        }
    }
}

fn add_quadrature_traction<const N: usize>(
    nodes: &[usize; N],
    shape: &[f64; N],
    area_weight: f64,
    traction: [f64; 3],
    rhs: &mut [f64],
) {
    for (&phi, &ni) in shape.iter().zip(nodes.iter()) {
        let w = area_weight * phi;
        let base = 3 * ni;
        rhs[base] += w * traction[0];
        rhs[base + 1] += w * traction[1];
        rhs[base + 2] += w * traction[2];
    }
}

fn integrate_face_field<const N: usize>(
    nodes: &[usize; N],
    qps: &[femr_elements::TriSurfaceQuadPoint<N>],
    field: &TractionFieldKind,
    rhs: &mut [f64],
) {
    match field {
        TractionFieldKind::UniformNormal { pressure_pa } => {
            for qp in qps {
                add_quadrature_traction(
                    nodes,
                    &qp.shape,
                    qp.area_weight,
                    scale3(qp.normal, -*pressure_pa),
                    rhs,
                );
            }
        }
        TractionFieldKind::Hydrostatic {
            p0_pa,
            ref_point_m,
            fluid_density_kg_m3,
            gravity_m_s2,
            compressive_only,
        } => {
            for qp in qps {
                let mut p = *p0_pa
                    + *fluid_density_kg_m3 * dot3(*gravity_m_s2, sub3(qp.position, *ref_point_m));
                if *compressive_only && p < 0.0 {
                    p = 0.0;
                }
                add_quadrature_traction(
                    nodes,
                    &qp.shape,
                    qp.area_weight,
                    scale3(qp.normal, -p),
                    rhs,
                );
            }
        }
        TractionFieldKind::Spatial { nodal_traction_pa } => {
            let t_nodes = nodes.map(|ni| nodal_traction_pa.get(&ni).copied().unwrap_or([0.0; 3]));
            for qp in qps {
                let mut t_q = [0.0_f64; 3];
                for (&phi, &tn) in qp.shape.iter().zip(t_nodes.iter()) {
                    t_q = add3(t_q, scale3(tn, phi));
                }
                add_quadrature_traction(nodes, &qp.shape, qp.area_weight, t_q, rhs);
            }
        }
    }
}

fn integrate_traction_field_triangle(
    mesh: &TetMesh,
    mids: &BTreeMap<(usize, usize), usize>,
    tri: [usize; 3],
    field: &TractionFieldKind,
    rhs: &mut [f64],
) -> Result<(), FemrError> {
    match resolve_face(mids, tri) {
        FaceNodes::Tri6(n6) => {
            let qps = tri6_surface_quadrature(&coords6(&mesh.nodes, &n6))?;
            integrate_face_field(&n6, &qps, field, rhs);
        }
        FaceNodes::Tri3(t) => {
            let qps =
                tri3_surface_quadrature(mesh.nodes[t[0]], mesh.nodes[t[1]], mesh.nodes[t[2]])?;
            integrate_face_field(&t, &qps, field, rhs);
        }
    }
    Ok(())
}

pub(crate) fn assemble_loads(
    mesh: &TetMesh,
    loads: &[SolidNodalLoad],
    tractions: &[SurfaceTraction],
) -> Result<Vec<f64>, FemrError> {
    assemble_all_loads(mesh, loads, tractions, &[])
}

pub(crate) fn assemble_all_loads(
    mesh: &TetMesh,
    loads: &[SolidNodalLoad],
    tractions: &[SurfaceTraction],
    traction_fields: &[SurfaceTractionField],
) -> Result<Vec<f64>, FemrError> {
    let n_nodes = mesh.nodes.len();
    let mut f_global = vec![0.0_f64; n_nodes * 3];

    for load in loads {
        if load.node >= n_nodes {
            return Err(FemrError::InvalidParameter(format!(
                "nodal load references node {} >= {n_nodes}",
                load.node
            )));
        }
        for d in 0..3 {
            if !load.force_n[d].is_finite() {
                return Err(FemrError::InvalidParameter(
                    "nodal load contains non-finite force".to_string(),
                ));
            }
            f_global[3 * load.node + d] += load.force_n[d];
        }
    }

    let mids = mesh.edge_midside_lookup();
    for traction in tractions {
        if !traction.traction_pa.iter().all(|c| c.is_finite()) {
            return Err(FemrError::InvalidParameter(
                "surface traction contains non-finite components".to_string(),
            ));
        }
        for &tri in &traction.triangles {
            if tri.iter().any(|&n| n >= n_nodes) {
                return Err(FemrError::InvalidParameter(
                    "surface traction triangle references out-of-range node".to_string(),
                ));
            }
            integrate_triangle_load(mesh, &mids, tri, traction.traction_pa, &mut f_global);
        }
    }

    if !traction_fields.is_empty() {
        validate_traction_fields(n_nodes, traction_fields)?;
        for field in traction_fields {
            for &tri in &field.triangles {
                integrate_traction_field_triangle(mesh, &mids, tri, &field.field, &mut f_global)?;
            }
        }
    }
    Ok(f_global)
}

pub(crate) fn assemble_heat_fluxes(
    mesh: &TetMesh,
    heat_fluxes: &[SurfaceHeatFlux],
) -> Result<Vec<f64>, FemrError> {
    let n_nodes = mesh.nodes.len();
    let mut q_global = vec![0.0_f64; n_nodes];
    let mids = mesh.edge_midside_lookup();
    for flux in heat_fluxes {
        if !flux.flux_w_m2.is_finite() {
            return Err(FemrError::InvalidParameter(
                "surface heat flux contains non-finite flux_w_m2".to_string(),
            ));
        }
        for &tri in &flux.triangles {
            if tri.iter().any(|&n| n >= n_nodes) {
                return Err(FemrError::InvalidParameter(
                    "surface heat flux triangle references out-of-range node".to_string(),
                ));
            }
            integrate_triangle_load(mesh, &mids, tri, [flux.flux_w_m2], &mut q_global);
        }
    }
    Ok(q_global)
}

/// Assembles the global `3n x 3n` linear elastic stiffness matrix of a tetrahedral mesh.
pub fn assemble_tet_stiffness_csr(
    mesh: &TetMesh,
    materials: TetMaterials<'_>,
) -> Result<SparseCsrMatrix, FemrError> {
    validate_mesh(mesh)?;
    let mats = materials.resolve(mesh.elements.len())?;
    assemble_stiffness(mesh, &mats, None)
}

/// Assembles the global `3n x 3n` consistent mass matrix of a tetrahedral mesh.
pub fn assemble_tet_mass_csr(
    mesh: &TetMesh,
    materials: TetMaterials<'_>,
) -> Result<SparseCsrMatrix, FemrError> {
    validate_mesh(mesh)?;
    let mats = materials.resolve(mesh.elements.len())?;
    assemble_mass(mesh, &mats, None)
}

/// Assembles the global `3n x 3n` geometric (initial-stress) stiffness matrix of a tetrahedral
/// mesh for the global displacement vector `displacements_m` (`[ux0, uy0, uz0, ux1, ...]`).
pub fn assemble_tet_geometric_stiffness_csr(
    mesh: &TetMesh,
    materials: TetMaterials<'_>,
    displacements_m: &[f64],
) -> Result<SparseCsrMatrix, FemrError> {
    validate_mesh(mesh)?;
    let mats = materials.resolve(mesh.elements.len())?;
    assemble_geometric_stiffness(mesh, &mats, displacements_m, None)
}

/// Assembles the global `n x n` thermal conductance matrix (`W/K`) of a tetrahedral mesh.
pub fn assemble_tet_conductance_csr(
    mesh: &TetMesh,
    materials: TetMaterials<'_>,
) -> Result<SparseCsrMatrix, FemrError> {
    validate_mesh(mesh)?;
    let mats = materials.resolve(mesh.elements.len())?;
    assemble_conductance(mesh, &mats, None)
}

/// Assembles the global `3n x 3n` symmetric Winkler elastic foundation stiffness matrix (`N/m`)
/// over boundary triangles.
pub fn assemble_tet_winkler_stiffness_csr(
    mesh: &TetMesh,
    winkler_supports: &[WinklerSupport],
) -> Result<SparseCsrMatrix, FemrError> {
    mesh.validate_topology()?;
    validate_winkler_supports(mesh, winkler_supports)?;
    assemble_winkler_stiffness(mesh, winkler_supports)
}

/// Assembles the global `3n` consistent force vector (`N`) from nodal loads and surface
/// tractions.
pub fn assemble_tet_load_vector(
    mesh: &TetMesh,
    nodal_loads: &[SolidNodalLoad],
    tractions: &[SurfaceTraction],
) -> Result<Vec<f64>, FemrError> {
    mesh.validate_topology()?;
    assemble_loads(mesh, nodal_loads, tractions)
}

/// Assembles the global `3n` consistent force vector (`N`) from nodal loads, uniform surface
/// tractions, and spatially varying / normal-following traction fields.
pub fn assemble_tet_all_load_vector(
    mesh: &TetMesh,
    nodal_loads: &[SolidNodalLoad],
    tractions: &[SurfaceTraction],
    traction_fields: &[SurfaceTractionField],
) -> Result<Vec<f64>, FemrError> {
    mesh.validate_topology()?;
    assemble_all_loads(mesh, nodal_loads, tractions, traction_fields)
}

/// Assembles the global `n` consistent heat input vector (`W`) from surface heat fluxes.
pub fn assemble_tet_heat_flux_vector(
    mesh: &TetMesh,
    heat_fluxes: &[SurfaceHeatFlux],
) -> Result<Vec<f64>, FemrError> {
    mesh.validate_topology()?;
    assemble_heat_fluxes(mesh, heat_fluxes)
}
