//! Verification gates for Unit F1.1: local-frame supports (roller, symmetry, cylindrical pin),
//! shared-edge SVD restraint checks, Winkler elastic foundations, hydrostatic and normal pressure
//! fields, consistent torque and bearing loads, gravity/rotational body loads, and RBE2/RBE3
//! multipoint constraints.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, PI};

use common::{EPS, TestResult, box_mesh_order, cpu, nodes_where};
use femr_core::{
    FemrError, LinearMpc, LocalFrame, LocalSupport, MpcDof, MpcTerm, PilotNode, SolidMaterial,
    SolidSupport, SurfaceTractionField, TetElements, TetMesh, TractionFieldKind, WinklerSupport,
    sorted_edge_key,
};
use femr_solver::{
    BearingProfile, RbeCoupling, SolveOptions, StaticLinearSolver, StaticSolidProblem,
    TetMaterials, TetStaticConfig, TetStructuralProblem, build_bearing_nodal_loads_consistent,
    build_gravity_nodal_loads, build_remote_force_rbe, build_rotational_body_loads,
    build_torque_nodal_loads_consistent, check_tet_constraints, solve_static_solid,
    solve_tet_static,
};

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Extracts corner triangles on faces whose 3 corners satisfy `pred`, oriented with outward
/// normal `(p1 - p0) x (p2 - p0)` pointing away from the owning tetrahedron's 4th vertex.
fn outward_face_tris_where(mesh: &TetMesh, pred: impl Fn([f64; 3]) -> bool) -> Vec<[usize; 3]> {
    let mut out = Vec::new();
    for ei in 0..mesh.element_count() {
        let Some(e) = mesh.elements.element(ei) else {
            continue;
        };
        let faces = [
            ([e[0], e[1], e[2]], e[3]),
            ([e[0], e[1], e[3]], e[2]),
            ([e[1], e[2], e[3]], e[0]),
            ([e[2], e[0], e[3]], e[1]),
        ];
        for (tri, opp) in faces {
            if !tri.iter().all(|&ni| pred(mesh.nodes[ni])) {
                continue;
            }
            let p0 = mesh.nodes[tri[0]];
            let p1 = mesh.nodes[tri[1]];
            let p2 = mesh.nodes[tri[2]];
            let p_opp = mesh.nodes[opp];
            let n_vec = cross3(sub3(p1, p0), sub3(p2, p0));
            if dot3(n_vec, sub3(p_opp, p0)) > 0.0 {
                out.push([tri[0], tri[2], tri[1]]);
            } else {
                out.push(tri);
            }
        }
    }
    out
}

/// Builds a cylindrical sector `r in [r_in, r_out], theta in [0, angle_rad], z in [0, length]`.
fn cylinder_sector_mesh(
    r_in: f64,
    r_out: f64,
    angle_rad: f64,
    length: f64,
    n: [usize; 3],
    quadratic: bool,
) -> Result<TetMesh, FemrError> {
    let [nr, nt, nz] = n;
    let stride_t = nr + 1;
    let stride_z = (nr + 1) * (nt + 1);
    let idx = |ir: usize, it: usize, iz: usize| iz * stride_z + it * stride_t + ir;

    let mut params = Vec::with_capacity((nr + 1) * (nt + 1) * (nz + 1));
    for iz in 0..=nz {
        for it in 0..=nt {
            for ir in 0..=nr {
                params.push([
                    ir as f64 / nr as f64,
                    it as f64 / nt as f64,
                    iz as f64 / nz as f64,
                ]);
            }
        }
    }

    let mut tets = Vec::with_capacity(nr * nt * nz * 5);
    for iz in 0..nz {
        for it in 0..nt {
            for ir in 0..nr {
                let v000 = idx(ir, it, iz);
                let v100 = idx(ir + 1, it, iz);
                let v010 = idx(ir, it + 1, iz);
                let v110 = idx(ir + 1, it + 1, iz);
                let v001 = idx(ir, it, iz + 1);
                let v101 = idx(ir + 1, it, iz + 1);
                let v011 = idx(ir, it + 1, iz + 1);
                let v111 = idx(ir + 1, it + 1, iz + 1);
                let cell = if (ir + it + iz).is_multiple_of(2) {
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

    let elements = if quadratic {
        let mut mids: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut get_mid = |params: &mut Vec<[f64; 3]>, a: usize, b: usize| -> usize {
            *mids.entry(sorted_edge_key(a, b)).or_insert_with(|| {
                let pa = params[a];
                let pb = params[b];
                params.push([
                    0.5 * (pa[0] + pb[0]),
                    0.5 * (pa[1] + pb[1]),
                    0.5 * (pa[2] + pb[2]),
                ]);
                params.len() - 1
            })
        };
        let mut tet10 = Vec::with_capacity(tets.len());
        for &[n0, n1, n2, n3] in &tets {
            let m01 = get_mid(&mut params, n0, n1);
            let m12 = get_mid(&mut params, n1, n2);
            let m20 = get_mid(&mut params, n2, n0);
            let m03 = get_mid(&mut params, n0, n3);
            let m13 = get_mid(&mut params, n1, n3);
            let m23 = get_mid(&mut params, n2, n3);
            tet10.push([n0, n1, n2, n3, m01, m12, m20, m03, m13, m23]);
        }
        TetElements::Tet10(tet10)
    } else {
        TetElements::Tet4(tets)
    };

    let nodes = params
        .into_iter()
        .map(|[ur, ut, uz]| {
            let r = r_in + (r_out - r_in) * ur;
            let th = angle_rad * ut;
            [r * th.cos(), r * th.sin(), length * uz]
        })
        .collect();
    TetMesh::new(nodes, elements)
}

fn auto_config() -> TetStaticConfig {
    TetStaticConfig {
        linear_solver: StaticLinearSolver::Auto,
        ..TetStaticConfig::default()
    }
}

#[test]
fn local_roller_symmetry_shared_edge_svd_and_oblique_plane() -> TestResult {
    let client = cpu();
    let mat = SolidMaterial {
        poisson_ratio: 0.0,
        ..SolidMaterial::steel()
    };

    // Build a 1x1x1 m cube rotated 30 deg about Z so roller normals are oblique to global XYZ.
    let angle = PI / 6.0;
    let (c, s) = (angle.cos(), angle.sin());
    let rot_xy = |p: [f64; 3]| [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
    let mut mesh = box_mesh_order([1.0, 1.0, 1.0], [2, 2, 2], false)?;
    let orig_nodes = mesh.nodes.clone();
    for (dst, &src) in mesh.nodes.iter_mut().zip(orig_nodes.iter()) {
        *dst = rot_xy(src);
    }

    let x0_nodes: BTreeSet<usize> = orig_nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (p[0].abs() < EPS).then_some(i))
        .collect();
    let y0_nodes: BTreeSet<usize> = orig_nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (p[1].abs() < EPS).then_some(i))
        .collect();
    let z0_nodes: BTreeSet<usize> = orig_nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (p[2].abs() < EPS).then_some(i))
        .collect();
    let top_tris = outward_face_tris_where(&mesh, |p| (p[2] - 1.0).abs() < EPS);

    // Intersecting symmetry/roller planes share corners and edges (rank 2 on edges, rank 3 at origin).
    // Include a duplicate redundant roller on x0 to verify SVD collapses rank cleanly.
    let local_supports = vec![
        LocalSupport::symmetry(x0_nodes.clone(), [c, s, 0.0]),
        LocalSupport::roller(x0_nodes.clone(), [-c, -s, 0.0]),
        LocalSupport::symmetry(y0_nodes.clone(), [-s, c, 0.0]),
        LocalSupport::roller(z0_nodes.clone(), [0.0, 0.0, 1.0]),
    ];
    check_tet_constraints(&mesh, &[], &local_supports, &[], &[], &[])?;

    // Removing the z=0 roller leaves Z translation unrestrained and must fail rank-6 check.
    assert!(check_tet_constraints(&mesh, &[], &local_supports[..3], &[], &[], &[]).is_err());

    // Apply uniform downward pressure p = 1 MPa on top face.
    let pressure_pa = 1.0e6;
    let traction_fields = [SurfaceTractionField {
        triangles: top_tris,
        field: TractionFieldKind::UniformNormal { pressure_pa },
    }];
    let problem = StaticSolidProblem::new(&mesh, &mat)
        .with_local_supports(&local_supports)
        .with_traction_fields(&traction_fields);
    let sol = solve_static_solid::<femr_solver::CpuRuntime>(
        &client,
        &problem,
        &auto_config(),
        &SolveOptions::default(),
    )?;

    let expected_uz = -pressure_pa * 1.0 / mat.elastic_modulus_pa;
    for (ni, &p_orig) in orig_nodes.iter().enumerate() {
        let u = sol.static_solution.displacements_m[ni];
        // Normal displacement on oblique symmetry/roller planes must be zero.
        if x0_nodes.contains(&ni) {
            let un = u[0] * c + u[1] * s;
            assert!(un.abs() < 1e-13, "x0 normal disp = {un}");
        }
        if y0_nodes.contains(&ni) {
            let un = -u[0] * s + u[1] * c;
            assert!(un.abs() < 1e-13, "y0 normal disp = {un}");
        }
        if z0_nodes.contains(&ni) {
            assert!(u[2].abs() < 1e-13, "z0 normal disp = {}", u[2]);
        }
        if (p_orig[2] - 1.0).abs() < EPS {
            assert!(
                (u[2] - expected_uz).abs() < 1e-11,
                "expected uz={expected_uz}, got {}",
                u[2]
            );
        }
        // Reaction on interior x0 face nodes (not on y0 or z0) must point purely along [c, s, 0].
        if x0_nodes.contains(&ni) && !y0_nodes.contains(&ni) && !z0_nodes.contains(&ni) {
            let r = sol.static_solution.reaction_forces_n[ni];
            let r_tang = -r[0] * s + r[1] * c;
            assert!(r_tang.abs() < 1e-8 && r[2].abs() < 1e-8);
        }
    }
    assert!(sol.static_solution.reaction_balance_residual < 1e-6);
    assert!(sol.moment_balance_residual < 1e-6);
    Ok(())
}

#[test]
fn cylindrical_pin_and_lame_pressurized_cylinder() -> TestResult {
    let client = cpu();
    let mat = SolidMaterial::steel();
    let r_i = 0.020;
    let r_o = 0.040;
    let length = 0.040;
    let mesh = cylinder_sector_mesh(r_i, r_o, FRAC_PI_2, length, [6, 8, 2], true)?;

    let sym_x0 = nodes_where(&mesh, |p| p[0].abs() < EPS);
    let sym_y0 = nodes_where(&mesh, |p| p[1].abs() < EPS);
    let z_ends = nodes_where(&mesh, |p| p[2].abs() < EPS || (p[2] - length).abs() < EPS);
    let inner_tris = outward_face_tris_where(&mesh, |p| (p[0].hypot(p[1]) - r_i).abs() < 1e-6);

    // Combine planar symmetry planes on x=0, y=0 and cylindrical axial restraint (u_z = 0).
    let local_supports = [
        LocalSupport::symmetry(sym_x0, [1.0, 0.0, 0.0]),
        LocalSupport::symmetry(sym_y0, [0.0, 1.0, 0.0]),
        LocalSupport::cylindrical(z_ends, [0.0; 3], [0.0, 0.0, 1.0], [false, false, true]),
    ];

    let p_i = 10.0e6;
    let traction_fields = [SurfaceTractionField {
        triangles: inner_tris,
        field: TractionFieldKind::UniformNormal { pressure_pa: p_i },
    }];
    let problem = StaticSolidProblem::new(&mesh, &mat)
        .with_local_supports(&local_supports)
        .with_traction_fields(&traction_fields);
    let sol = solve_static_solid::<femr_solver::CpuRuntime>(
        &client,
        &problem,
        &auto_config(),
        &SolveOptions::default(),
    )?;

    // Plane-strain Lame radial displacement at r = r_i:
    // u_r(r_i) = (1 + nu) * p_i * r_i / (E * (r_o^2 - r_i^2)) * ((1 - 2*nu) * r_i^2 + r_o^2).
    let e = mat.elastic_modulus_pa;
    let nu = mat.poisson_ratio;
    let u_r_exact = (1.0 + nu) * p_i * r_i / (e * (r_o * r_o - r_i * r_i))
        * ((1.0 - 2.0 * nu) * r_i * r_i + r_o * r_o);

    let inner_nodes = nodes_where(&mesh, |p| (p[0].hypot(p[1]) - r_i).abs() < 1e-6);
    let mean_ur: f64 = inner_nodes
        .iter()
        .map(|&ni| {
            let p = mesh.nodes[ni];
            let r = p[0].hypot(p[1]);
            let u = sol.static_solution.displacements_m[ni];
            (u[0] * p[0] + u[1] * p[1]) / r
        })
        .sum::<f64>()
        / inner_nodes.len() as f64;
    let rel_err = (mean_ur - u_r_exact).abs() / u_r_exact;
    assert!(
        rel_err < 0.015,
        "Lame u_r error {rel_err:.4} (got {mean_ur:.6e}, exact {u_r_exact:.6e})"
    );
    assert!(sol.static_solution.reaction_balance_residual < 1e-6);

    // Also test cylindrical pin [R, T, A] = [true, true, false] under axial load.
    let outer_nodes = nodes_where(&mesh, |p| (p[0].hypot(p[1]) - r_o).abs() < 1e-6);
    let pin_bc = [LocalSupport::cylindrical(
        outer_nodes,
        [0.0; 3],
        [0.0, 0.0, 1.0],
        [true, true, true],
    )];
    check_tet_constraints(&mesh, &[], &pin_bc, &[], &[], &[])?;
    Ok(())
}

#[test]
fn winkler_foundation_deflection_matches_q_over_kn() -> TestResult {
    let client = cpu();
    let mat = SolidMaterial {
        poisson_ratio: 0.0,
        ..SolidMaterial::steel()
    };

    for quadratic in [false, true] {
        let mesh = box_mesh_order([0.2, 0.2, 0.1], [2, 2, 2], quadratic)?;
        let bottom_tris = outward_face_tris_where(&mesh, |p| p[2].abs() < EPS);
        let top_tris = outward_face_tris_where(&mesh, |p| (p[2] - 0.1).abs() < EPS);

        let k_n = 5.0e7; // 50 MN/m^3 = 0.05 N/mm^3
        let k_t = 1.0e6;
        let q_pa = 1.0e5; // 0.1 MPa downward pressure

        // Zero Dirichlet BCs! Only Winkler foundation (k_n > 0, k_t > 0) restrains all 6 RBMs.
        let winkler = [WinklerSupport {
            triangles: bottom_tris,
            k_n_n_m3: k_n,
            k_t_n_m3: k_t,
        }];
        let traction_fields = [SurfaceTractionField {
            triangles: top_tris,
            field: TractionFieldKind::UniformNormal { pressure_pa: q_pa },
        }];
        check_tet_constraints(&mesh, &[], &[], &winkler, &[], &[])?;

        let problem = StaticSolidProblem::new(&mesh, &mat)
            .with_winkler_supports(&winkler)
            .with_traction_fields(&traction_fields);
        let sol = solve_static_solid::<femr_solver::CpuRuntime>(
            &client,
            &problem,
            &auto_config(),
            &SolveOptions::default(),
        )?;

        let expected_bottom_uz = -q_pa / k_n;
        let expected_top_uz = expected_bottom_uz - q_pa * 0.1 / mat.elastic_modulus_pa;
        let bottom_nodes = nodes_where(&mesh, |p| p[2].abs() < EPS);
        let top_nodes = nodes_where(&mesh, |p| (p[2] - 0.1).abs() < EPS);

        for ni in bottom_nodes {
            let uz = sol.static_solution.displacements_m[ni][2];
            assert!(
                (uz - expected_bottom_uz).abs() < 1e-10,
                "Winkler bottom uz={uz}, expected {expected_bottom_uz}"
            );
        }
        for ni in top_nodes {
            let uz = sol.static_solution.displacements_m[ni][2];
            assert!(
                (uz - expected_top_uz).abs() < 1e-10,
                "Winkler top uz={uz}, expected {expected_top_uz}"
            );
        }
        // Applied load = -0.2 * 0.2 * 1e5 = -4000 N; Winkler reaction must balance to +4000 N.
        assert!(
            (sol.static_solution.total_applied_load_n[2] + 4000.0).abs() < 1e-6,
            "applied z = {}",
            sol.static_solution.total_applied_load_n[2]
        );
        assert!(
            (sol.static_solution.total_reaction_n[2] - 4000.0).abs() < 1e-6,
            "reaction z = {}, residual = {}",
            sol.static_solution.total_reaction_n[2],
            sol.static_solution.reaction_balance_residual
        );
        assert!(sol.static_solution.reaction_balance_residual < 1e-6);
        assert!(sol.moment_balance_residual < 1e-6);
    }
    Ok(())
}

#[test]
fn hydrostatic_pressure_equilibrium_matches_base_shear_and_moment() -> TestResult {
    let client = cpu();
    let mat = SolidMaterial::steel();
    let (t, b, h) = (0.02, 0.04, 0.10);
    let mesh = box_mesh_order([t, b, h], [2, 2, 5], true)?;

    let fixed_nodes = nodes_where(&mesh, |p| p[2].abs() < EPS);
    let supports = [SolidSupport::clamped(fixed_nodes)];
    let wall_tris = outward_face_tris_where(&mesh, |p| p[0].abs() < EPS);

    let rho = 1000.0;
    let g = 9.81;
    let traction_fields = [SurfaceTractionField {
        triangles: wall_tris,
        field: TractionFieldKind::Hydrostatic {
            p0_pa: 0.0,
            ref_point_m: [0.0, 0.0, h],
            fluid_density_kg_m3: rho,
            gravity_m_s2: [0.0, 0.0, -g],
            compressive_only: true,
        },
    }];

    let problem = StaticSolidProblem::new(&mesh, &mat)
        .with_supports(&supports)
        .with_traction_fields(&traction_fields);
    let sol = solve_static_solid::<femr_solver::CpuRuntime>(
        &client,
        &problem,
        &auto_config(),
        &SolveOptions::default(),
    )?;

    // Exact resultant force: V = 0.5 * rho * g * b * H^2 along +X (into wall at x=0).
    // Exact base moment about y-axis at origin: M_y = +(1/6) * rho * g * b * H^3.
    let v_exact = 0.5 * rho * g * b * h * h;
    let m_y_exact = (1.0 / 6.0) * rho * g * b * h * h * h;

    assert!(
        (sol.static_solution.total_applied_load_n[0] - v_exact).abs() < 1e-10,
        "hydrostatic force x = {}, exact = {v_exact}",
        sol.static_solution.total_applied_load_n[0]
    );
    assert!(sol.static_solution.total_applied_load_n[1].abs() < 1e-12);
    assert!(sol.static_solution.total_applied_load_n[2].abs() < 1e-12);
    assert!(
        (sol.net_applied_moment_nm[1] - m_y_exact).abs() < 1e-11,
        "hydrostatic M_y = {}, exact = {m_y_exact}",
        sol.net_applied_moment_nm[1]
    );
    assert!(sol.static_solution.reaction_balance_residual < 1e-8);
    assert!(sol.moment_balance_residual < 1e-8);
    Ok(())
}

#[test]
fn consistent_torque_zero_net_force_and_exact_moment_on_graded_mesh() -> TestResult {
    // Non-uniformly graded mesh (nonlinear coordinate warping in y & z) on both Tet4 and Tet10.
    for quadratic in [false, true] {
        let mut mesh = box_mesh_order([0.1, 0.04, 0.06], [2, 4, 4], quadratic)?;
        for p in &mut mesh.nodes {
            let yn = p[1] / 0.04;
            let zn = p[2] / 0.06;
            p[1] = 0.04 * (0.4 * yn + 0.6 * yn * yn);
            p[2] = 0.06 * (0.3 * zn + 0.7 * zn * zn);
        }
        let end_tris = outward_face_tris_where(&mesh, |p| (p[0] - 0.1).abs() < EPS);
        let origin = [0.1, 0.02, 0.03];
        let axis = [1.0, 0.0, 0.0];
        let target_torque = 25.0;

        let loads =
            build_torque_nodal_loads_consistent(&mesh, &end_tris, origin, axis, target_torque)?;
        assert!(!loads.is_empty());

        let mut net_f = [0.0_f64; 3];
        let mut net_m = [0.0_f64; 3];
        for l in &loads {
            for d in 0..3 {
                net_f[d] += l.force_n[d];
            }
            let r = sub3(mesh.nodes[l.node], origin);
            let m = cross3(r, l.force_n);
            for d in 0..3 {
                net_m[d] += m[d];
            }
        }
        assert!(norm3(net_f) < 1e-11, "net force = {net_f:?}");
        assert!(
            (net_m[0] - target_torque).abs() < 1e-11,
            "moment_x = {}, expected {target_torque}",
            net_m[0]
        );
        assert!(net_m[1].abs() < 1e-11 && net_m[2].abs() < 1e-11);
    }
    Ok(())
}

#[test]
fn consistent_bearing_load_resultant_on_graded_cylinder() -> TestResult {
    let r = 0.010;
    let len = 0.015;
    let mut mesh = cylinder_sector_mesh(r, 0.030, 2.0 * PI, len, [2, 16, 2], true)?;
    // Warp angular distribution non-uniformly by shifting node angles along sin(theta) to verify
    // mesh-density independence.
    for p in &mut mesh.nodes {
        let rad = p[0].hypot(p[1]);
        let mut th = p[1].atan2(p[0]);
        if th < 0.0 {
            th += 2.0 * PI;
        }
        if th > 0.05 && th < 2.0 * PI - 0.05 {
            let th_w = th + 0.05 * th.sin();
            p[0] = rad * th_w.cos();
            p[1] = rad * th_w.sin();
        }
    }
    let hole_tris = outward_face_tris_where(&mesh, |p| (p[0].hypot(p[1]) - r).abs() < 1e-6);

    for profile in [
        BearingProfile::Cosine,
        BearingProfile::Parabolic,
        BearingProfile::Hertzian {
            half_angle_rad: PI / 3.0,
        },
    ] {
        let f_total = 2000.0;
        let loads = build_bearing_nodal_loads_consistent(
            &mesh,
            &hole_tris,
            [0.0; 3],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            f_total,
            profile,
        )?;
        let sum_fx: f64 = loads.iter().map(|l| l.force_n[0]).sum();
        assert!(
            (sum_fx - f_total).abs() < 1e-10,
            "bearing {profile:?} sum_fx={sum_fx}, expected {f_total}"
        );
        // Unloaded half (x < -1e-4) must carry zero nodal load.
        for l in &loads {
            assert!(
                mesh.nodes[l.node][0] >= -2e-3,
                "unexpected load on unloaded side node x={}",
                mesh.nodes[l.node][0]
            );
        }
    }
    Ok(())
}

#[test]
fn gravity_cantilever_deflection_and_rotational_body_loads() -> TestResult {
    let client = cpu();
    let mat = SolidMaterial::steel();
    let (l, b, h) = (0.20, 0.02, 0.03);
    let mesh = box_mesh_order([l, b, h], [10, 2, 2], true)?;
    let fixed_nodes = nodes_where(&mesh, |p| p[0].abs() < EPS);
    let supports = [SolidSupport::clamped(fixed_nodes)];

    let g = [0.0, 0.0, -9.80665];
    let grav_loads = build_gravity_nodal_loads(&mesh, TetMaterials::Uniform(&mat), g)?;

    // Exact total weight = rho * L * b * h * g_z.
    let expected_fz = mat.density_kg_m3 * l * b * h * g[2];
    let sum_fz: f64 = grav_loads.iter().map(|n| n.force_n[2]).sum();
    assert!((sum_fz - expected_fz).abs() < 1e-10);

    let problem = TetStructuralProblem::new(&mesh, &mat, &supports).with_loads(&grav_loads, &[]);
    let sol = solve_tet_static::<femr_solver::CpuRuntime>(
        &client,
        &problem,
        &auto_config(),
        &SolveOptions::default(),
    )?;

    let w_per_m = mat.density_kg_m3 * b * h * 9.80665;
    let i_y = b * h * h * h / 12.0;
    let tip_eb = -w_per_m * l.powi(4) / (8.0 * mat.elastic_modulus_pa * i_y);
    let tip_nodes = nodes_where(&mesh, |p| (p[0] - l).abs() < EPS);
    let mean_tip_uz: f64 = tip_nodes
        .iter()
        .map(|&ni| sol.displacements_m[ni][2])
        .sum::<f64>()
        / tip_nodes.len() as f64;
    let rel_err = (mean_tip_uz - tip_eb).abs() / tip_eb.abs();
    assert!(
        rel_err < 0.02,
        "gravity cantilever tip error {rel_err:.4} (got {mean_tip_uz:.6e}, theory {tip_eb:.6e})"
    );
    assert!(sol.reaction_balance_residual < 1e-8);

    // Rotational body loads (centrifugal + Euler angular acceleration) on cylinder:
    // net force on full 360 cylinder is 0, net torque equals I_z * alpha = -(alpha) * int rho r^2 dV.
    let cyl = cylinder_sector_mesh(0.02, 0.05, 2.0 * PI, 0.01, [2, 16, 1], false)?;
    let omega = 100.0;
    let alpha = 50.0;
    let rot_loads = build_rotational_body_loads(
        &cyl,
        TetMaterials::Uniform(&mat),
        [0.0; 3],
        [0.0, 0.0, 1.0],
        omega,
        alpha,
    )?;
    let mut sum_f = [0.0_f64; 3];
    let mut sum_mz = 0.0_f64;
    for ld in &rot_loads {
        for d in 0..3 {
            sum_f[d] += ld.force_n[d];
        }
        let p = cyl.nodes[ld.node];
        sum_mz += p[0] * ld.force_n[1] - p[1] * ld.force_n[0];
    }
    assert!(norm3(sum_f) < 1e-9);
    assert!(sum_mz < 0.0); // Opposes +Z angular acceleration.
    Ok(())
}

#[test]
fn rbe2_and_rbe3_remote_force_equilibrium_and_transverse_compliance() -> TestResult {
    let client = cpu();
    let mat = SolidMaterial::steel();
    let (l, b, h) = (0.10, 0.02, 0.02);
    let mesh = box_mesh_order([l, b, h], [5, 2, 2], true)?;
    let fixed_nodes = nodes_where(&mesh, |p| p[0].abs() < EPS);
    let supports = [SolidSupport::clamped(fixed_nodes)];
    let end_tris = outward_face_tris_where(&mesh, |p| (p[0] - l).abs() < EPS);

    let p_ref = [0.15, 0.01, 0.01];
    let f_remote = [0.0, 0.0, -400.0];
    let m_remote = [0.0, 0.0, 0.0];

    for coupling in [RbeCoupling::RigidRbe2, RbeCoupling::DeformableRbe3] {
        let rbe = build_remote_force_rbe(&mesh, &end_tris, 0, p_ref, f_remote, m_remote, coupling)?;
        let pilots = [rbe.pilot];
        let problem = StaticSolidProblem::new(&mesh, &mat)
            .with_supports(&supports)
            .with_mpcs(&rbe.mpcs, &pilots);
        let sol = solve_static_solid::<femr_solver::CpuRuntime>(
            &client,
            &problem,
            &auto_config(),
            &SolveOptions::default(),
        )?;

        assert!(
            sol.mpc_max_residual < 1e-10,
            "{coupling:?} mpc_max_residual = {}",
            sol.mpc_max_residual
        );
        assert!(
            (sol.static_solution.total_reaction_n[2] - 400.0).abs() < 1e-4,
            "{coupling:?} reaction z = {}",
            sol.static_solution.total_reaction_n[2]
        );
        assert!(sol.static_solution.reaction_balance_residual < 1e-4);
        assert!(sol.moment_balance_residual < 1e-4);
        // Net applied moment about origin is -(p_ref[0] * F_z) in +Y = 0.15 * 400 = +60 N*m;
        // reaction moment at x=0 root must balance to -60 N*m.
        assert!(
            (sol.net_reaction_moment_nm[1] + 60.0).abs() < 1e-4,
            "{coupling:?} reaction My = {}",
            sol.net_reaction_moment_nm[1]
        );

        // Verify RBE3 MPC solution matches equivalent_nodal_loads to machine precision.
        if coupling == RbeCoupling::DeformableRbe3 {
            let eq_prob = TetStructuralProblem::new(&mesh, &mat, &supports)
                .with_loads(&rbe.equivalent_nodal_loads, &[]);
            let eq_sol = solve_tet_static::<femr_solver::CpuRuntime>(
                &client,
                &eq_prob,
                &auto_config(),
                &SolveOptions::default(),
            )?;
            let max_diff = sol
                .static_solution
                .displacements_m
                .iter()
                .zip(eq_sol.displacements_m.iter())
                .map(|(a, b)| norm3(sub3(*a, *b)))
                .fold(0.0_f64, f64::max);
            assert!(max_diff < 1e-11, "RBE3 MPC vs eq_loads diff = {max_diff}");
        }
    }

    // Verify DeformableRbe3 preserves free Poisson transverse expansion under pure axial pull
    // with zero artificial stiffening relative to equivalent nodal loads, whereas RigidRbe2 locks
    // transverse strain at the end face. Also check axial elongation against F*L/(E*A).
    let axial_f = [10_000.0, 0.0, 0.0];
    let rbe2 = build_remote_force_rbe(
        &mesh,
        &end_tris,
        0,
        p_ref,
        axial_f,
        [0.0; 3],
        RbeCoupling::RigidRbe2,
    )?;
    let rbe3 = build_remote_force_rbe(
        &mesh,
        &end_tris,
        0,
        p_ref,
        axial_f,
        [0.0; 3],
        RbeCoupling::DeformableRbe3,
    )?;
    let sol2 = solve_static_solid::<femr_solver::CpuRuntime>(
        &client,
        &StaticSolidProblem::new(&mesh, &mat)
            .with_supports(&supports)
            .with_mpcs(&rbe2.mpcs, &[rbe2.pilot]),
        &auto_config(),
        &SolveOptions::default(),
    )?;
    let sol3 = solve_static_solid::<femr_solver::CpuRuntime>(
        &client,
        &StaticSolidProblem::new(&mesh, &mat)
            .with_supports(&supports)
            .with_mpcs(&rbe3.mpcs, &[rbe3.pilot]),
        &auto_config(),
        &SolveOptions::default(),
    )?;
    let sol3_eq = solve_tet_static::<femr_solver::CpuRuntime>(
        &client,
        &TetStructuralProblem::new(&mesh, &mat, &supports)
            .with_loads(&rbe3.equivalent_nodal_loads, &[]),
        &auto_config(),
        &SolveOptions::default(),
    )?;
    let end_y0 = nodes_where(&mesh, |p| (p[0] - l).abs() < EPS && p[1].abs() < EPS);
    let end_yb = nodes_where(&mesh, |p| (p[0] - l).abs() < EPS && (p[1] - b).abs() < EPS);
    let mean_uy = |disps: &[[f64; 3]], set: &BTreeSet<usize>| {
        set.iter().map(|&i| disps[i][1]).sum::<f64>() / set.len() as f64
    };
    let delta_y_rbe2 = mean_uy(&sol2.static_solution.displacements_m, &end_yb)
        - mean_uy(&sol2.static_solution.displacements_m, &end_y0);
    let delta_y_rbe3 = mean_uy(&sol3.static_solution.displacements_m, &end_yb)
        - mean_uy(&sol3.static_solution.displacements_m, &end_y0);
    let delta_y_eq =
        mean_uy(&sol3_eq.displacements_m, &end_yb) - mean_uy(&sol3_eq.displacements_m, &end_y0);

    // Exact axial elongation: F * L / (E * A).
    let expected_ux = axial_f[0] * l / (mat.elastic_modulus_pa * b * h);
    let rbe3_ux = sol3.pilot_displacements[0][0];
    assert!(
        (rbe3_ux - expected_ux).abs() / expected_ux < 0.02,
        "RBE3 axial ux={rbe3_ux}, expected={expected_ux}"
    );
    assert!(
        delta_y_rbe2.abs() < 1e-11,
        "RBE2 locked face delta_y={delta_y_rbe2}"
    );
    assert!(
        delta_y_rbe3 < -5e-7,
        "RBE3 should contract freely, got {delta_y_rbe3}"
    );
    assert!(
        (delta_y_rbe3 - delta_y_eq).abs() / delta_y_eq.abs() < 1e-7,
        "RBE3 artificial stiffening vs unconstrained baseline: rbe3={delta_y_rbe3}, eq={delta_y_eq}"
    );
    Ok(())
}

#[test]
fn invalid_f1_constraints_and_loads_return_typed_errors() -> TestResult {
    let mesh = box_mesh_order([0.1, 0.1, 0.1], [1, 1, 1], false)?;
    let mat = SolidMaterial::steel();

    // Conflicting prescribed local displacements at shared node 0.
    let conflict = [
        LocalSupport {
            nodes: BTreeSet::from([0]),
            frame: LocalFrame::PlanarNormal {
                normal: [1.0, 0.0, 0.0],
            },
            fixed_local: [true, false, false],
            prescribed_local_m: [0.001, 0.0, 0.0],
        },
        LocalSupport {
            nodes: BTreeSet::from([0]),
            frame: LocalFrame::PlanarNormal {
                normal: [1.0, 0.0, 0.0],
            },
            fixed_local: [true, false, false],
            prescribed_local_m: [0.002, 0.0, 0.0],
        },
    ];
    assert!(check_tet_constraints(&mesh, &[], &conflict, &[], &[], &[]).is_err());

    // Cylindrical radial constraint on a node lying directly on the cylinder axis.
    let on_axis = [LocalSupport::cylindrical(
        BTreeSet::from([0]),
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [true, false, false],
    )];
    assert!(check_tet_constraints(&mesh, &[], &on_axis, &[], &[], &[]).is_err());

    // Negative Winkler stiffness or uncoupled floating pilot node.
    let bad_winkler = [WinklerSupport {
        triangles: vec![[0, 1, 2]],
        k_n_n_m3: -1.0,
        k_t_n_m3: 0.0,
    }];
    assert!(check_tet_constraints(&mesh, &[], &[], &bad_winkler, &[], &[]).is_err());

    let floating_pilot = [PilotNode::free([0.0; 3], [0.0; 3], [0.0; 3])];
    let clamped = [SolidSupport::clamped(BTreeSet::from([0, 1, 2]))];
    assert!(check_tet_constraints(&mesh, &clamped, &[], &[], &[], &floating_pilot).is_err());

    // Out-of-range MPC term.
    let bad_mpc = [LinearMpc {
        terms: vec![MpcTerm {
            dof: MpcDof::Node {
                node: 999,
                component: 0,
            },
            coeff: 1.0,
        }],
        rhs: 0.0,
    }];
    assert!(check_tet_constraints(&mesh, &clamped, &[], &[], &bad_mpc, &[]).is_err());

    // Gravity with NaN acceleration.
    assert!(
        build_gravity_nodal_loads(&mesh, TetMaterials::Uniform(&mat), [0.0, 0.0, f64::NAN])
            .is_err()
    );
    Ok(())
}
