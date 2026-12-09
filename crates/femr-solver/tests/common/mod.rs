//! Shared mesh builders, materials, and assertions for the tetrahedral solver integration tests.
//!
//! Inputs ported from millimetre/MPa references are converted to SI: `1 mm = 1e-3 m`,
//! `1 MPa = 1e6 Pa`, `1 N/mm = 1e3 N/m`; forces (`MPa * mm^2 = N = Pa * m^2`) are unchanged.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use femr_core::{FemrError, SolidMaterial, TetElements, TetMesh, sorted_edge_key};
use femr_solver::{ContactPair, CpuDevice, CpuRuntime, Runtime};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Coordinate match tolerance in m (`1e-6 mm` in the reference).
pub const EPS: f64 = 1e-9;

/// CPU `numr` client.
pub fn cpu() -> <CpuRuntime as Runtime>::Client {
    CpuRuntime::default_client(&CpuDevice::new())
}

/// Nodes and `Tet4` connectivity of a structured 5-tetrahedra-per-cell box with corner
/// `origin`, extent `dims`, and `n` cells per axis (the reference box mesher's split).
pub fn box_parts(
    origin: [f64; 3],
    dims: [f64; 3],
    n: [usize; 3],
) -> (Vec<[f64; 3]>, Vec<[usize; 4]>) {
    let [nx, ny, nz] = n;
    let stride_y = nx + 1;
    let stride_z = (nx + 1) * (ny + 1);
    let idx = |ix: usize, iy: usize, iz: usize| iz * stride_z + iy * stride_y + ix;

    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    for iz in 0..=nz {
        for iy in 0..=ny {
            for ix in 0..=nx {
                nodes.push([
                    origin[0] + dims[0] * ix as f64 / nx as f64,
                    origin[1] + dims[1] * iy as f64 / ny as f64,
                    origin[2] + dims[2] * iz as f64 / nz as f64,
                ]);
            }
        }
    }

    let mut tets = Vec::with_capacity(nx * ny * nz * 5);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let v000 = idx(ix, iy, iz);
                let v100 = idx(ix + 1, iy, iz);
                let v010 = idx(ix, iy + 1, iz);
                let v110 = idx(ix + 1, iy + 1, iz);
                let v001 = idx(ix, iy, iz + 1);
                let v101 = idx(ix + 1, iy, iz + 1);
                let v011 = idx(ix, iy + 1, iz + 1);
                let v111 = idx(ix + 1, iy + 1, iz + 1);
                let cell = if (ix + iy + iz).is_multiple_of(2) {
                    [
                        [v000, v100, v010, v001],
                        [v110, v010, v100, v111],
                        [v101, v100, v001, v111],
                        [v011, v001, v010, v111],
                        [v100, v010, v001, v111],
                    ]
                } else {
                    [
                        [v100, v110, v000, v101],
                        [v010, v000, v110, v011],
                        [v001, v101, v000, v011],
                        [v111, v110, v101, v011],
                        [v000, v110, v011, v101],
                    ]
                };
                tets.extend_from_slice(&cell);
            }
        }
    }
    (nodes, tets)
}

pub fn box_mesh(origin: [f64; 3], dims: [f64; 3], n: [usize; 3]) -> Result<TetMesh, FemrError> {
    let (nodes, tets) = box_parts(origin, dims, n);
    TetMesh::new(nodes, TetElements::Tet4(tets))
}

/// Two disconnected boxes in one mesh; returns the mesh, the node offset of the second box,
/// and the element count of the first.
pub fn stacked_boxes(
    lower: ([f64; 3], [f64; 3]),
    upper: ([f64; 3], [f64; 3]),
    n: [usize; 3],
) -> Result<(TetMesh, usize, usize), FemrError> {
    let (mut nodes, mut tets) = box_parts(lower.0, lower.1, n);
    let offset = nodes.len();
    let lower_elements = tets.len();
    let (upper_nodes, upper_tets) = box_parts(upper.0, upper.1, n);
    nodes.extend_from_slice(&upper_nodes);
    tets.extend(upper_tets.iter().map(|t| t.map(|ni| ni + offset)));
    Ok((
        TetMesh::new(nodes, TetElements::Tet4(tets))?,
        offset,
        lower_elements,
    ))
}

pub fn nodes_at_z(mesh: &TetMesh, range: Range<usize>, z: f64) -> Vec<usize> {
    range
        .filter(|&i| (mesh.nodes[i][2] - z).abs() < EPS)
        .collect()
}

/// Element-face corner triangles lying on the plane `z` with all nodes in `range`, wound so
/// that their normal points along `outward_z`.
pub fn surface_tris_at_z(
    mesh: &TetMesh,
    range: Range<usize>,
    z: f64,
    outward_z: f64,
) -> Vec<[usize; 3]> {
    let mut out = Vec::new();
    for ei in 0..mesh.element_count() {
        let Some(e) = mesh.elements.element(ei) else {
            continue;
        };
        for [i0, i1, i2] in [
            [e[0], e[2], e[1]],
            [e[0], e[1], e[3]],
            [e[1], e[2], e[3]],
            [e[2], e[0], e[3]],
        ] {
            let on_plane = [i0, i1, i2]
                .iter()
                .all(|&ni| range.contains(&ni) && (mesh.nodes[ni][2] - z).abs() < EPS);
            if !on_plane {
                continue;
            }
            let (p0, p1, p2) = (mesh.nodes[i0], mesh.nodes[i1], mesh.nodes[i2]);
            let nz = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            out.push(if nz * outward_z > 0.0 {
                [i0, i1, i2]
            } else {
                [i0, i2, i1]
            });
        }
    }
    out
}

/// One pair per slave node of the upper box on `z_iface`, against the lower-box face whose
/// centroid is nearest in XY; tributary area `area_total / slave count`.
pub fn stacked_pairs(
    mesh: &TetMesh,
    offset: usize,
    z_iface: f64,
    area_total: f64,
    k_n: f64,
    mu: f64,
) -> Result<Vec<ContactPair>, Box<dyn std::error::Error>> {
    let slaves = nodes_at_z(mesh, offset..mesh.node_count(), z_iface);
    let masters = surface_tris_at_z(mesh, 0..offset, z_iface, 1.0);
    let Some(&first) = masters.first() else {
        return Err("no master triangles on the interface".into());
    };
    if slaves.is_empty() {
        return Err("no slave nodes on the interface".into());
    }
    let area_per_node = area_total / slaves.len() as f64;
    let mut pairs = Vec::with_capacity(slaves.len());
    for &sn in &slaves {
        let p = mesh.nodes[sn];
        let mut best = first;
        let mut best_dist = f64::INFINITY;
        for &tri in &masters {
            let c = tri.map(|ni| mesh.nodes[ni]);
            let cx = (c[0][0] + c[1][0] + c[2][0]) / 3.0;
            let cy = (c[0][1] + c[1][1] + c[2][1]) / 3.0;
            let d = (p[0] - cx).hypot(p[1] - cy);
            if d < best_dist {
                best_dist = d;
                best = tri;
            }
        }
        pairs.push(ContactPair {
            slave_node: sn,
            master_face: best,
            normal_stiffness_n_per_m: k_n,
            friction_coefficient: mu,
            contact_area_m2: area_per_node,
        });
    }
    Ok(pairs)
}

pub fn elastic(e_pa: f64, density_kg_m3: f64, conductivity_w_mk: f64) -> SolidMaterial {
    SolidMaterial {
        elastic_modulus_pa: e_pa,
        poisson_ratio: 0.0,
        density_kg_m3,
        thermal_conductivity_w_mk: conductivity_w_mk,
    }
}

pub fn mean_uz(displacements_m: &[[f64; 3]], nodes: &[usize]) -> f64 {
    nodes.iter().map(|&n| displacements_m[n][2]).sum::<f64>() / nodes.len() as f64
}

/// Structured box mesh of [`box_parts`], upgraded to straight-sided `Tet10` (midside nodes at
/// edge midpoints) when `quadratic`.
pub fn box_mesh_order(
    dims: [f64; 3],
    n: [usize; 3],
    quadratic: bool,
) -> Result<TetMesh, FemrError> {
    let (mut nodes, tets) = box_parts([0.0; 3], dims, n);
    if !quadratic {
        return TetMesh::new(nodes, TetElements::Tet4(tets));
    }
    let mut mids: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut mid = |nodes: &mut Vec<[f64; 3]>, a: usize, b: usize| -> usize {
        *mids.entry(sorted_edge_key(a, b)).or_insert_with(|| {
            let (pa, pb) = (nodes[a], nodes[b]);
            nodes.push([
                0.5 * (pa[0] + pb[0]),
                0.5 * (pa[1] + pb[1]),
                0.5 * (pa[2] + pb[2]),
            ]);
            nodes.len() - 1
        })
    };
    let mut tet10 = Vec::with_capacity(tets.len());
    for &[n0, n1, n2, n3] in &tets {
        let m01 = mid(&mut nodes, n0, n1);
        let m12 = mid(&mut nodes, n1, n2);
        let m20 = mid(&mut nodes, n2, n0);
        let m03 = mid(&mut nodes, n0, n3);
        let m13 = mid(&mut nodes, n1, n3);
        let m23 = mid(&mut nodes, n2, n3);
        tet10.push([n0, n1, n2, n3, m01, m12, m20, m03, m13, m23]);
    }
    TetMesh::new(nodes, TetElements::Tet10(tet10))
}

/// Mesh nodes whose coordinates satisfy `pred`.
pub fn nodes_where(mesh: &TetMesh, pred: impl Fn([f64; 3]) -> bool) -> BTreeSet<usize> {
    mesh.nodes
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| pred(p).then_some(i))
        .collect()
}

/// Corner triangles of element faces whose three corners all satisfy `pred` (winding is not
/// normalised; scalar fluxes and film terms do not depend on it).
pub fn face_tris_where(mesh: &TetMesh, pred: impl Fn([f64; 3]) -> bool) -> Vec<[usize; 3]> {
    let mut out = Vec::new();
    for ei in 0..mesh.element_count() {
        let Some(e) = mesh.elements.element(ei) else {
            continue;
        };
        for tri in [
            [e[0], e[2], e[1]],
            [e[0], e[1], e[3]],
            [e[1], e[2], e[3]],
            [e[2], e[0], e[3]],
        ] {
            if tri.iter().all(|&ni| pred(mesh.nodes[ni])) {
                out.push(tri);
            }
        }
    }
    out
}
