//! Analytical gates for tetrahedral contact: rigid-plane penalty contact (reaction and
//! penetration of a block on a wall), augmented-Lagrangian pair contact with friction (stacked
//! blocks in compression and tension, dissimilar materials as series springs), equivalence with
//! the linear static solver when nothing touches, cancellation, and input validation.
//!
//! Inputs ported from millimetre/MPa references are converted to SI: `1 mm = 1e-3 m`,
//! `1 MPa = 1e6 Pa`, `1 N/mm = 1e3 N/m`; forces (`MPa * mm^2 = N = Pa * m^2`) are unchanged.

use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use femr_core::{FemrError, SolidMaterial, SolidSupport, SurfaceTraction, TetElements, TetMesh};
use femr_solver::{
    ContactPair, ContactState, CpuDevice, CpuRuntime, NonlinearProblem, PairContactConfig,
    PlaneContactConfig, PlaneContactProblem, RigidContactPlane, Runtime, SolveOptions,
    TetMaterials, TetStaticConfig, TetStructuralProblem, solve_tet_pair_contact,
    solve_tet_plane_contact, solve_tet_static,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Coordinate match tolerance in m (`1e-6 mm` in the reference).
const EPS: f64 = 1e-9;

fn cpu() -> <CpuRuntime as Runtime>::Client {
    CpuRuntime::default_client(&CpuDevice::new())
}

/// Nodes and `Tet4` connectivity of a structured 5-tetrahedra-per-cell box with corner
/// `origin`, extent `dims`, and `n` cells per axis (the reference box mesher's split).
fn box_parts(origin: [f64; 3], dims: [f64; 3], n: [usize; 3]) -> (Vec<[f64; 3]>, Vec<[usize; 4]>) {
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

fn box_mesh(origin: [f64; 3], dims: [f64; 3], n: [usize; 3]) -> Result<TetMesh, FemrError> {
    let (nodes, tets) = box_parts(origin, dims, n);
    TetMesh::new(nodes, TetElements::Tet4(tets))
}

/// Two disconnected boxes in one mesh; returns the mesh, the node offset of the second box,
/// and the element count of the first.
fn stacked_boxes(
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

fn nodes_at_z(mesh: &TetMesh, range: Range<usize>, z: f64) -> Vec<usize> {
    range
        .filter(|&i| (mesh.nodes[i][2] - z).abs() < EPS)
        .collect()
}

/// Element-face corner triangles lying on the plane `z` with all nodes in `range`, wound so
/// that their normal points along `outward_z`.
fn surface_tris_at_z(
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
fn stacked_pairs(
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

fn elastic(e_pa: f64, density_kg_m3: f64, conductivity_w_mk: f64) -> SolidMaterial {
    SolidMaterial {
        elastic_modulus_pa: e_pa,
        poisson_ratio: 0.0,
        density_kg_m3,
        thermal_conductivity_w_mk: conductivity_w_mk,
    }
}

fn mean_uz(displacements_m: &[[f64; 3]], nodes: &[usize]) -> f64 {
    nodes.iter().map(|&n| displacements_m[n][2]).sum::<f64>() / nodes.len() as f64
}

#[test]
fn plane_contact_elastic_block_matches_reaction_and_penetration() -> TestResult {
    // 10 x 10 x 10 mm block -> 0.01 m cube on the rigid plane z = 0, 2 x 2 x 2 cells.
    let size = 0.01;
    let mesh = box_mesh([0.0; 3], [size; 3], [2, 2, 2])?;
    // E = 200 000 MPa -> 200e9 Pa.
    let material = elastic(200.0e9, 7850.0, 50.0);

    // Lateral restraint on every node; Z is free so the plane carries the whole load.
    let supports = vec![SolidSupport {
        nodes: (0..mesh.node_count()).collect(),
        fixed: [true, true, false],
        prescribed_m: [0.0; 3],
    }];
    // 10 MPa -> 10e6 Pa on 100 mm^2 = 1e-4 m^2: 1000 N.
    let applied_pressure_pa = 10.0e6;
    let applied_force_n = applied_pressure_pa * size * size;
    let tractions = vec![SurfaceTraction {
        triangles: surface_tris_at_z(&mesh, 0..mesh.node_count(), size, 1.0),
        traction_pa: [0.0, 0.0, -applied_pressure_pa],
    }];
    // 1e5 N/mm per contact node -> 1e8 N/m.
    let k_penalty = 1.0e8;
    let plane = RigidContactPlane {
        origin_m: [0.0; 3],
        normal: [0.0, 0.0, 1.0],
        penalty_stiffness_n_per_m: k_penalty,
    };
    let config = PlaneContactConfig {
        max_iterations: 20,
        tolerance: 1e-10,
        ..PlaneContactConfig::default()
    };
    let problem =
        TetStructuralProblem::new(&mesh, &material, &supports).with_loads(&[], &tractions);

    let res = solve_tet_plane_contact::<CpuRuntime>(
        &cpu(),
        &problem,
        &[plane],
        &config,
        &SolveOptions::new(),
    )?;

    assert!(res.converged);
    // Force residual in N (unit-independent).
    assert!(res.equilibrium_residual < 1e-6);
    assert!(!res.active_contact_nodes.is_empty());
    assert_eq!(res.iterations, res.newton.residual_history.len());

    let reaction_rel_err =
        ((res.total_contact_reaction_n - applied_force_n) / applied_force_n).abs();
    assert!(
        reaction_rel_err < 1e-3,
        "contact reaction {} N vs applied {applied_force_n} N (rel_err={reaction_rel_err:.3e})",
        res.total_contact_reaction_n
    );
    let wall_force_z: f64 = res.contact_forces_n.iter().map(|f| f[2]).sum();
    assert!((wall_force_z - res.total_contact_reaction_n).abs() < 1e-9 * applied_force_n);

    // Parallel penalty springs: sum of nodal penetrations = F / k_penalty (1e-5 m).
    let sum_penetration: f64 = res
        .active_contact_nodes
        .iter()
        .map(|&ni| (-res.displacements_m[ni][2]).max(0.0))
        .sum();
    let expected_sum_pen = applied_force_n / k_penalty;
    let pen_rel_err = ((sum_penetration - expected_sum_pen) / expected_sum_pen).abs();
    assert!(
        pen_rel_err < 1e-3,
        "sum penetration {sum_penetration} m vs F / k = {expected_sum_pen} m (rel_err={pen_rel_err:.3e})"
    );
    Ok(())
}

#[test]
fn pair_contact_stacked_blocks_compression_and_tension() -> TestResult {
    let client = cpu();
    // 10 mm -> 0.01 m blocks, each 10 x 10 x 10 mm, 3 x 3 x 2 cells.
    let w = 0.01;
    let h1 = 0.01;
    let h2 = 0.01;
    let area = w * w;
    // E = 200 000 MPa -> 200e9 Pa; zero Poisson ratio isolates the 1D series-spring solution.
    let e_pa = 200.0e9;
    let material = elastic(e_pa, 7850.0, 50.0);
    let (mesh, offset, _) = stacked_boxes(
        ([0.0, 0.0, 0.0], [w, w, h1]),
        ([0.0, 0.0, h1], [w, w, h2]),
        [3, 3, 2],
    )?;
    let n_nodes = mesh.node_count();

    let bottom: BTreeSet<usize> = nodes_at_z(&mesh, 0..offset, 0.0).into_iter().collect();
    let upper: BTreeSet<usize> = (offset..n_nodes).collect();
    let supports_comp = vec![
        SolidSupport::clamped(bottom.clone()),
        // Upper block slides only along Z.
        SolidSupport {
            nodes: upper.clone(),
            fixed: [true, true, false],
            prescribed_m: [0.0; 3],
        },
    ];
    // 100 MPa -> 100e6 Pa.
    let p_comp = 100.0e6;
    let tractions = vec![SurfaceTraction {
        triangles: surface_tris_at_z(&mesh, offset..n_nodes, h1 + h2, 1.0),
        traction_pa: [0.0, 0.0, -p_comp],
    }];
    // k_n = 1e6 N/mm -> 1e9 N/m, mu = 0.2.
    let pairs = stacked_pairs(&mesh, offset, h1, area, 1.0e9, 0.2)?;
    // gap_tol 1e-6 mm -> 1e-9 m.
    let config = PairContactConfig {
        max_iterations: 40,
        gap_tolerance_m: 1e-9,
        force_tolerance: 1e-6,
        ..PairContactConfig::default()
    };

    let problem =
        TetStructuralProblem::new(&mesh, &material, &supports_comp).with_loads(&[], &tractions);
    let comp = solve_tet_pair_contact::<CpuRuntime>(
        &client,
        &problem,
        &pairs,
        &config,
        &SolveOptions::new(),
    )?;
    assert!(comp.converged, "compression contact did not converge");
    assert_eq!(comp.iterations, comp.history.len());

    // Series springs: u_top = -p (h1 + h2) / E = -1e-5 m.
    let exact_u_top = -p_comp * (h1 + h2) / e_pa;
    let top = nodes_at_z(&mesh, offset..n_nodes, h1 + h2);
    let mean_top = mean_uz(&comp.structural.displacements_m, &top);
    let rel_err = ((mean_top - exact_u_top) / exact_u_top).abs();
    assert!(
        rel_err < 0.01,
        "series-spring displacement rel_err={rel_err:.6e} (got {mean_top:.6e}, exact {exact_u_top:.6e})"
    );

    // 1e-4 mm -> 1e-7 m.
    let max_pen = comp
        .pairs
        .iter()
        .map(|p| (-p.final_gap_m).max(0.0))
        .fold(0.0_f64, f64::max);
    assert!(
        max_pen < 1e-7,
        "interpenetration {max_pen:.6e} m exceeds 1e-7 m"
    );

    let total_fn: f64 = comp.pairs.iter().map(|p| p.normal_force_n).sum();
    let expected_fn = p_comp * area;
    assert!(
        ((total_fn - expected_fn) / expected_fn).abs() < 0.01,
        "total contact force {total_fn:.3} vs expected {expected_fn:.3}"
    );

    // Tension: lift the top face by 0.5 mm -> 5e-4 m; the blocks separate cleanly.
    let top_set: BTreeSet<usize> = top.into_iter().collect();
    let supports_tens = vec![
        SolidSupport::clamped(bottom),
        SolidSupport {
            nodes: upper,
            fixed: [true, true, false],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: top_set,
            fixed: [false, false, true],
            prescribed_m: [0.0, 0.0, 5.0e-4],
        },
    ];
    let problem_tens = TetStructuralProblem::new(&mesh, &material, &supports_tens);
    let tens = solve_tet_pair_contact::<CpuRuntime>(
        &client,
        &problem_tens,
        &pairs,
        &config,
        &SolveOptions::new(),
    )?;
    assert!(tens.converged, "tension separation did not converge");
    for pr in &tens.pairs {
        assert_eq!(pr.state, ContactState::Separated);
        assert_eq!(pr.contact_pressure_pa, 0.0);
        // 0.49 mm -> 4.9e-4 m.
        assert!(pr.final_gap_m > 4.9e-4);
    }
    Ok(())
}

#[test]
fn pair_contact_dissimilar_blocks_match_series_springs() -> TestResult {
    // E1 = 210 000 MPa -> 210e9 Pa (lower block), E2 = 70 000 MPa -> 70e9 Pa (upper block).
    let e1 = 210.0e9;
    let e2 = 70.0e9;
    let materials = [elastic(e1, 7_850.0, 50.0), elastic(e2, 2_700.0, 167.0)];
    // 10 mm -> 0.01 m; area 100 mm^2 -> 1e-4 m^2.
    let w = 0.01;
    let area = w * w;
    let h1 = 0.01;
    let h2 = 0.01;
    let (mesh, offset, lower_elements) = stacked_boxes(
        ([0.0, 0.0, 0.0], [w, w, h1]),
        ([0.0, 0.0, h1], [w, w, h2]),
        [3, 3, 2],
    )?;
    let n_nodes = mesh.node_count();
    let mut element_material = vec![0usize; lower_elements];
    element_material.resize(mesh.element_count(), 1);

    // k_n = 1e7 N/mm -> 1e10 N/m, frictionless.
    let pairs = stacked_pairs(&mesh, offset, h1, area, 1.0e10, 0.0)?;
    let supports = vec![
        SolidSupport::clamped(nodes_at_z(&mesh, 0..offset, 0.0).into_iter().collect()),
        SolidSupport {
            nodes: (offset..n_nodes).collect(),
            fixed: [true, true, false],
            prescribed_m: [0.0; 3],
        },
    ];
    // 100 MPa -> 100e6 Pa; F = 100 MPa * 100 mm^2 = 1e4 N.
    let sigma_0 = 100.0e6;
    let f_total = sigma_0 * area;
    let tractions = vec![SurfaceTraction {
        triangles: surface_tris_at_z(&mesh, offset..n_nodes, h1 + h2, 1.0),
        traction_pa: [0.0, 0.0, -sigma_0],
    }];
    let problem = TetStructuralProblem::new(&mesh, &materials[0], &supports)
        .with_loads(&[], &tractions)
        .with_materials(TetMaterials::PerElement {
            materials: &materials,
            element_material: &element_material,
        });

    let sol = solve_tet_pair_contact::<CpuRuntime>(
        &cpu(),
        &problem,
        &pairs,
        &PairContactConfig::default(),
        &SolveOptions::new(),
    )?;
    assert!(sol.converged);
    assert!(sol.pairs.iter().all(|p| p.state == ContactState::Stick));
    let top = nodes_at_z(&mesh, offset..n_nodes, h1 + h2);
    let mean_top = mean_uz(&sol.structural.displacements_m, &top);
    let expected = -f_total * (h1 / (e1 * area) + h2 / (e2 * area));
    assert!(
        (mean_top - expected).abs() / expected.abs() < 1e-3,
        "dissimilar contact top uz {mean_top} vs {expected}"
    );
    Ok(())
}

/// Clamped 10 x 10 x 20 mm cantilever (0.01 x 0.01 x 0.02 m, 1 x 1 x 2 cells) under a combined
/// axial and lateral tip traction.
fn cantilever() -> Result<(TetMesh, Vec<SolidSupport>, Vec<SurfaceTraction>), FemrError> {
    let mesh = box_mesh([0.0; 3], [0.01, 0.01, 0.02], [1, 1, 2])?;
    let n = mesh.node_count();
    let supports = vec![SolidSupport::clamped(
        nodes_at_z(&mesh, 0..n, 0.0).into_iter().collect(),
    )];
    let tractions = vec![SurfaceTraction {
        triangles: surface_tris_at_z(&mesh, 0..n, 0.02, 1.0),
        traction_pa: [2.0e6, -1.0e6, -5.0e6],
    }];
    Ok((mesh, supports, tractions))
}

fn max_rel_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let scale = b.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    let diff = a
        .iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    diff / scale
}

#[test]
fn no_contact_matches_linear_static_solver() -> TestResult {
    let client = cpu();
    let (mesh, supports, tractions) = cantilever()?;
    let material = elastic(200.0e9, 7850.0, 50.0);
    let problem =
        TetStructuralProblem::new(&mesh, &material, &supports).with_loads(&[], &tractions);
    let options = SolveOptions::new();
    let linear = solve_tet_static::<CpuRuntime>(
        &client,
        &problem,
        &TetStaticConfig {
            tolerance: 1e-12,
            ..TetStaticConfig::default()
        },
        &options,
    )?;

    // A wall 1 m below the part is never reached.
    let far_plane = RigidContactPlane {
        origin_m: [0.0, 0.0, -1.0],
        normal: [0.0, 0.0, 1.0],
        penalty_stiffness_n_per_m: 1.0e8,
    };
    let plane_config = PlaneContactConfig {
        tolerance: 1e-10,
        ..PlaneContactConfig::default()
    };
    let plane = solve_tet_plane_contact::<CpuRuntime>(
        &client,
        &problem,
        &[far_plane],
        &plane_config,
        &options,
    )?;
    assert!(plane.converged);
    assert!(plane.active_contact_nodes.is_empty());
    assert_eq!(plane.total_contact_reaction_n, 0.0);
    let plane_diff = max_rel_diff(&plane.displacements_m, &linear.displacements_m);
    assert!(
        plane_diff < 1e-9,
        "plane contact differs by {plane_diff:.3e}"
    );

    let pair = solve_tet_pair_contact::<CpuRuntime>(
        &client,
        &problem,
        &[],
        &PairContactConfig::default(),
        &options,
    )?;
    assert!(pair.converged);
    assert_eq!(pair.iterations, 1);
    let pair_diff = max_rel_diff(&pair.structural.displacements_m, &linear.displacements_m);
    assert!(pair_diff < 1e-9, "pair contact differs by {pair_diff:.3e}");
    for d in 0..3 {
        let r = pair.structural.total_reaction_n[d];
        let r_lin = linear.total_reaction_n[d];
        assert!((r - r_lin).abs() <= 1e-6 * r_lin.abs().max(1.0));
    }

    // The first pass of a step always reports a change so at least one tangent solve runs.
    let mut contact = PlaneContactProblem::new(&problem, &[far_plane], &options)?;
    let mut u = vec![0.0; contact.ndof()];
    contact.apply_prescribed(1.0, &mut u);
    contact.assemble(&u)?;
    assert!(contact.update_active_set(&u));
    contact.assemble(&u)?;
    assert!(!contact.update_active_set(&u));
    assert!(contact.active_pairs().is_empty());
    Ok(())
}

#[test]
fn cancellation_is_honoured() -> TestResult {
    let client = cpu();
    let (mesh, supports, tractions) = cantilever()?;
    let material = elastic(200.0e9, 7850.0, 50.0);
    let problem =
        TetStructuralProblem::new(&mesh, &material, &supports).with_loads(&[], &tractions);
    let cancelled = SolveOptions::with_cancel(Arc::new(AtomicBool::new(true)));
    let plane = RigidContactPlane {
        origin_m: [0.0; 3],
        normal: [0.0, 0.0, 1.0],
        penalty_stiffness_n_per_m: 1.0e8,
    };
    assert!(matches!(
        solve_tet_plane_contact::<CpuRuntime>(
            &client,
            &problem,
            &[plane],
            &PlaneContactConfig::default(),
            &cancelled
        ),
        Err(FemrError::Cancelled)
    ));
    assert!(matches!(
        solve_tet_pair_contact::<CpuRuntime>(
            &client,
            &problem,
            &[],
            &PairContactConfig::default(),
            &cancelled
        ),
        Err(FemrError::Cancelled)
    ));
    Ok(())
}

#[test]
fn invalid_inputs_are_rejected() -> TestResult {
    let client = cpu();
    let (mesh, supports, tractions) = cantilever()?;
    let material = elastic(200.0e9, 7850.0, 50.0);
    let problem =
        TetStructuralProblem::new(&mesh, &material, &supports).with_loads(&[], &tractions);
    let options = SolveOptions::new();
    let plane = RigidContactPlane {
        origin_m: [0.0; 3],
        normal: [0.0, 0.0, 1.0],
        penalty_stiffness_n_per_m: 1.0e8,
    };

    for config in [
        PlaneContactConfig {
            max_iterations: 0,
            ..PlaneContactConfig::default()
        },
        PlaneContactConfig {
            tolerance: 0.0,
            ..PlaneContactConfig::default()
        },
        PlaneContactConfig {
            tolerance: f64::NAN,
            ..PlaneContactConfig::default()
        },
    ] {
        assert!(
            matches!(
                solve_tet_plane_contact::<CpuRuntime>(
                    &client,
                    &problem,
                    &[plane],
                    &config,
                    &options
                ),
                Err(FemrError::InvalidParameter(_))
            ),
            "plane config {config:?} must be rejected"
        );
    }
    let bad_planes: [&[RigidContactPlane]; 4] = [
        &[],
        &[RigidContactPlane {
            normal: [0.0; 3],
            ..plane
        }],
        &[RigidContactPlane {
            penalty_stiffness_n_per_m: 0.0,
            ..plane
        }],
        &[RigidContactPlane {
            origin_m: [f64::NAN, 0.0, 0.0],
            ..plane
        }],
    ];
    for planes in bad_planes {
        assert!(
            matches!(
                solve_tet_plane_contact::<CpuRuntime>(
                    &client,
                    &problem,
                    planes,
                    &PlaneContactConfig::default(),
                    &options
                ),
                Err(FemrError::InvalidParameter(_))
            ),
            "planes {planes:?} must be rejected"
        );
    }

    for config in [
        PairContactConfig {
            max_iterations: 0,
            ..PairContactConfig::default()
        },
        PairContactConfig {
            gap_tolerance_m: 0.0,
            ..PairContactConfig::default()
        },
        PairContactConfig {
            force_tolerance: f64::NAN,
            ..PairContactConfig::default()
        },
    ] {
        assert!(
            matches!(
                solve_tet_pair_contact::<CpuRuntime>(&client, &problem, &[], &config, &options),
                Err(FemrError::InvalidParameter(_))
            ),
            "pair config {config:?} must be rejected"
        );
    }

    // Box nodes 0, 4, 8 lie on the x = y = 0 edge; node 1 is off it.
    let pair = ContactPair {
        slave_node: 1,
        master_face: [0, 2, 4],
        normal_stiffness_n_per_m: 1.0e9,
        friction_coefficient: 0.0,
        contact_area_m2: 1.0e-6,
    };
    let n_nodes = mesh.node_count();
    for bad in [
        ContactPair {
            slave_node: n_nodes,
            ..pair
        },
        ContactPair {
            master_face: [0, 2, n_nodes],
            ..pair
        },
        ContactPair {
            master_face: [0, 1, 4],
            ..pair
        },
        ContactPair {
            normal_stiffness_n_per_m: 0.0,
            ..pair
        },
        ContactPair {
            friction_coefficient: -0.1,
            ..pair
        },
        ContactPair {
            contact_area_m2: 0.0,
            ..pair
        },
    ] {
        assert!(
            matches!(
                solve_tet_pair_contact::<CpuRuntime>(
                    &client,
                    &problem,
                    &[bad],
                    &PairContactConfig::default(),
                    &options
                ),
                Err(FemrError::InvalidParameter(_))
            ),
            "pair {bad:?} must be rejected"
        );
    }
    let collinear = ContactPair {
        master_face: [0, 4, 8],
        ..pair
    };
    assert!(matches!(
        solve_tet_pair_contact::<CpuRuntime>(
            &client,
            &problem,
            &[collinear],
            &PairContactConfig::default(),
            &options
        ),
        Err(FemrError::DegenerateGeometry(_))
    ));

    let unsupported = TetStructuralProblem::new(&mesh, &material, &[]);
    assert!(matches!(
        solve_tet_pair_contact::<CpuRuntime>(
            &client,
            &unsupported,
            &[],
            &PairContactConfig::default(),
            &options
        ),
        Err(FemrError::InvalidParameter(_))
    ));
    Ok(())
}
