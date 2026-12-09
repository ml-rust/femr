//! Global CSR assembly of tetrahedral stiffness, consistent mass, geometric stiffness, thermal
//! conductance and convection, and consistent nodal load vectors.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use femr_core::{
    FemrError, SolidNodalLoad, SurfaceConvection, SurfaceHeatFlux, SurfaceTraction, TetElements,
    TetMesh, sorted_edge_key,
};
use femr_elements::{
    tet4_conductance, tet4_scalar_geometric_stiffness, tet4_scalar_mass, tet4_stiffness,
    tet10_conductance, tet10_scalar_geometric_stiffness, tet10_scalar_mass, tet10_stiffness,
    tri3_load_weights, tri3_surface_mass, tri6_load_weights, tri6_surface_mass,
};

use crate::options::check_cancelled;
use crate::solid::csr::TripletCsrBuilder;
use crate::solid::elasticity::ElementStiffness;
use crate::solid::problem::{ResolvedMaterials, TetMaterials, validate_mesh};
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

fn coords6(nodes: &[[f64; 3]], f: &[usize; 6]) -> [[f64; 3]; 6] {
    f.map(|ni| nodes[ni])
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

pub(crate) fn assemble_loads(
    mesh: &TetMesh,
    loads: &[SolidNodalLoad],
    tractions: &[SurfaceTraction],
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

/// Assembles the global `n` consistent heat input vector (`W`) from surface heat fluxes.
pub fn assemble_tet_heat_flux_vector(
    mesh: &TetMesh,
    heat_fluxes: &[SurfaceHeatFlux],
) -> Result<Vec<f64>, FemrError> {
    mesh.validate_topology()?;
    assemble_heat_fluxes(mesh, heat_fluxes)
}
