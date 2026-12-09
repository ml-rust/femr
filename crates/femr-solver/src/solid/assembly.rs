//! Global CSR assembly of tetrahedral stiffness, consistent mass, geometric stiffness, thermal
//! conductance, and consistent nodal load vectors.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use femr_core::{
    FemrError, SolidNodalLoad, SurfaceHeatFlux, SurfaceTraction, TetElements, TetMesh,
    sorted_edge_key,
};
use femr_elements::{
    tet4_conductance, tet4_scalar_geometric_stiffness, tet4_scalar_mass, tet4_stiffness,
    tet10_conductance, tet10_scalar_geometric_stiffness, tet10_scalar_mass, tet10_stiffness,
    tri3_load_weights, tri6_load_weights,
};

use crate::options::check_cancelled;
use crate::solid::csr::TripletCsrBuilder;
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

pub(crate) fn assemble_stiffness(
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
                let ke = tet4_stiffness(&coords4(&mesh.nodes, e), mats.d(ei))?;
                scatter_full(e, &ke, &mut builder);
            }
        }
        TetElements::Tet10(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                poll_cancel(ei, cancel)?;
                let ke = tet10_stiffness(&coords10(&mesh.nodes, e), mats.d(ei))?;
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
    match &mesh.elements {
        TetElements::Tet4(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                poll_cancel(ei, cancel)?;
                let k = mats.material(ei).thermal_conductivity_w_mk;
                let ke = tet4_conductance(&coords4(&mesh.nodes, e), k)?;
                scatter_scalar(e, &ke, &mut builder);
            }
        }
        TetElements::Tet10(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                poll_cancel(ei, cancel)?;
                let k = mats.material(ei).thermal_conductivity_w_mk;
                let ke = tet10_conductance(&coords10(&mesh.nodes, e), k)?;
                scatter_scalar(e, &ke, &mut builder);
            }
        }
    }
    Ok(builder.build())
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
    if let (Some(&m01), Some(&m12), Some(&m20)) = (
        mids.get(&sorted_edge_key(tri[0], tri[1])),
        mids.get(&sorted_edge_key(tri[1], tri[2])),
        mids.get(&sorted_edge_key(tri[2], tri[0])),
    ) {
        let nodes6 = [tri[0], tri[1], tri[2], m01, m12, m20];
        let mut x6 = [[0.0_f64; 3]; 6];
        for (slot, &ni) in x6.iter_mut().zip(nodes6.iter()) {
            *slot = mesh.nodes[ni];
        }
        for qp in tri6_load_weights(&x6) {
            for (&w, &ni) in qp.iter().zip(nodes6.iter()) {
                let base = ni * D;
                for (slot, &v) in rhs[base..base + D].iter_mut().zip(value.iter()) {
                    *slot += w * v;
                }
            }
        }
        return;
    }

    let weights = tri3_load_weights(mesh.nodes[tri[0]], mesh.nodes[tri[1]], mesh.nodes[tri[2]]);
    for (&w, &ni) in weights.iter().zip(tri.iter()) {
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
