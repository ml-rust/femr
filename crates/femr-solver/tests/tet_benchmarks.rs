//! Analytical and NAFEMS verification gates for `Tet4`/`Tet10` solid static, modal, buckling,
//! thermal, reaction-equilibrium, and load-builder routines.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use common::{EPS, TestResult, cpu, face_tris_where, nodes_where};
use femr_core::{
    FemrError, FixedTemperature, SolidMaterial, SolidNodalLoad, SolidSupport, SurfaceTraction,
    TetElements, TetMesh, sorted_edge_key,
};
use femr_solver::{
    CpuRuntime, DType, SolveOptions, SparsePreconditioner, StaticLinearSolver, TetMaterials,
    TetStaticConfig, TetStructuralProblem, TetThermalProblem, assemble_tet_stiffness_csr,
    build_centrifugal_nodal_loads, build_torque_nodal_loads, check_tet_supports,
    solve_tet_buckling, solve_tet_modal, solve_tet_static, solve_tet_thermal, tet_mesh_quality,
    tet_reaction_equilibrium,
};

/// Builds a structured 5-tetrahedra-per-cell mesh on the unit parameter cube mapped through
/// `map`, returning the mesh and the parameter coordinates of every node. `Tet10` midside nodes
/// are placed at the mapped parameter-space edge midpoints.
fn mapped_tet_mesh(
    n: [usize; 3],
    quadratic: bool,
    map: &dyn Fn([f64; 3]) -> [f64; 3],
) -> Result<(TetMesh, Vec<[f64; 3]>), FemrError> {
    let [nx, ny, nz] = n;
    let stride_y = nx + 1;
    let stride_z = (nx + 1) * (ny + 1);
    let idx = |ix: usize, iy: usize, iz: usize| iz * stride_z + iy * stride_y + ix;

    let mut params = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    for iz in 0..=nz {
        for iy in 0..=ny {
            for ix in 0..=nx {
                params.push([
                    ix as f64 / nx as f64,
                    iy as f64 / ny as f64,
                    iz as f64 / nz as f64,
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

    let nodes = params.iter().map(|&p| map(p)).collect();
    Ok((TetMesh::new(nodes, elements)?, params))
}

fn box_mesh(dims: [f64; 3], n: [usize; 3], quadratic: bool) -> Result<TetMesh, FemrError> {
    let map = move |p: [f64; 3]| [dims[0] * p[0], dims[1] * p[1], dims[2] * p[2]];
    Ok(mapped_tet_mesh(n, quadratic, &map)?.0)
}

fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

#[test]
fn patch_test_linear_field_reproduced_exactly() -> TestResult {
    let client = cpu();
    let mat = SolidMaterial::steel();
    let size = 0.1;
    let grad = [
        [1e-4, 2e-5, -3e-5],
        [4e-5, -2e-4, 1e-5],
        [-1e-5, 3e-5, 5e-5],
    ];
    let field = |p: [f64; 3]| -> [f64; 3] {
        let mut u = [0.0; 3];
        for (ui, row) in u.iter_mut().zip(grad.iter()) {
            *ui = row[0] * p[0] + row[1] * p[1] + row[2] * p[2];
        }
        u
    };
    let on_boundary = |p: [f64; 3]| p.iter().any(|&c| c.abs() < EPS || (c - size).abs() < EPS);

    for quadratic in [false, true] {
        let mesh = box_mesh([size; 3], [2, 2, 2], quadratic)?;
        let supports: Vec<SolidSupport> = nodes_where(&mesh, on_boundary)
            .into_iter()
            .map(|ni| SolidSupport {
                nodes: BTreeSet::from([ni]),
                fixed: [true; 3],
                prescribed_m: field(mesh.nodes[ni]),
            })
            .collect();
        let interior = nodes_where(&mesh, |p| !on_boundary(p));
        assert!(!interior.is_empty());

        let problem = TetStructuralProblem::new(&mesh, &mat, &supports);
        let config = TetStaticConfig {
            tolerance: 1e-12,
            ..TetStaticConfig::default()
        };
        let sol = solve_tet_static::<CpuRuntime>(&client, &problem, &config, &SolveOptions::new())?;

        let u_scale = 2e-5;
        for (ni, (&p, u)) in mesh
            .nodes
            .iter()
            .zip(sol.displacements_m.iter())
            .enumerate()
        {
            let exact = field(p);
            for d in 0..3 {
                assert!(
                    (u[d] - exact[d]).abs() <= 1e-7 * u_scale,
                    "quadratic={quadratic} node {ni} dof {d}: {} vs {}",
                    u[d],
                    exact[d]
                );
            }
        }

        // Constant stress sigma = D eps everywhere.
        let e = mat.elastic_modulus_pa;
        let nu = mat.poisson_ratio;
        let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let mu = e / (2.0 * (1.0 + nu));
        let tr = grad[0][0] + grad[1][1] + grad[2][2];
        let exact_s = [
            lam * tr + 2.0 * mu * grad[0][0],
            lam * tr + 2.0 * mu * grad[1][1],
            lam * tr + 2.0 * mu * grad[2][2],
            mu * (grad[0][1] + grad[1][0]),
            mu * (grad[1][2] + grad[2][1]),
            mu * (grad[0][2] + grad[2][0]),
        ];
        let s_scale = exact_s.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        for s in &sol.nodal_stress_pa {
            for (v, ex) in s.iter().zip(exact_s.iter()) {
                assert!(
                    (v - ex).abs() <= 1e-5 * s_scale,
                    "quadratic={quadratic}: stress {v} vs {ex}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn cantilever_tet10_tip_deflection_matches_beam_theory_f64_and_f32() -> TestResult {
    let client = cpu();
    let (length, width, height) = (0.1, 0.01, 0.01);
    let force_n = 100.0;
    let mat = SolidMaterial::steel();
    let mesh = box_mesh([length, width, height], [8, 2, 2], true)?;
    let quality = tet_mesh_quality(&mesh);
    assert!(quality.is_valid);
    assert_eq!(quality.inverted_elements, 0);

    // Saint-Venant root: ux = 0 on the root plane, uy = 0 on its vertical centerline, uz = 0 on
    // its neutral axis.
    let root = nodes_where(&mesh, |p| p[0].abs() < EPS);
    let root_y_mid = nodes_where(&mesh, |p| {
        p[0].abs() < EPS && (p[1] - 0.5 * width).abs() < EPS
    });
    let root_z_mid = nodes_where(&mesh, |p| {
        p[0].abs() < EPS && (p[2] - 0.5 * height).abs() < EPS
    });
    let tip = nodes_where(&mesh, |p| (p[0] - length).abs() < EPS);
    let supports = vec![
        SolidSupport {
            nodes: root,
            fixed: [true, false, false],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: root_y_mid,
            fixed: [false, true, false],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: root_z_mid,
            fixed: [false, false, true],
            prescribed_m: [0.0; 3],
        },
    ];
    let tractions = vec![SurfaceTraction {
        triangles: face_tris_where(&mesh, |p| (p[0] - length).abs() < EPS),
        traction_pa: [0.0, 0.0, -force_n / (width * height)],
    }];
    assert!(!tractions[0].triangles.is_empty());

    let e = mat.elastic_modulus_pa;
    let i_yy = width * height.powi(3) / 12.0;
    let g = e / (2.0 * (1.0 + mat.poisson_ratio));
    let delta = force_n * length.powi(3) / (3.0 * e * i_yy)
        + force_n * length / (5.0 / 6.0 * g * width * height);

    let problem = TetStructuralProblem::new(&mesh, &mat, &supports).with_loads(&[], &tractions);
    for dtype in [DType::F64, DType::F32] {
        let config = TetStaticConfig {
            dtype,
            ..TetStaticConfig::default()
        };
        let sol = solve_tet_static::<CpuRuntime>(&client, &problem, &config, &SolveOptions::new())?;
        let res_ok = match dtype {
            DType::F64 => sol.equilibrium_residual < 1e-6,
            _ => sol.equilibrium_residual / force_n < 0.05,
        };
        assert!(
            res_ok,
            "residual {} for {dtype:?}",
            sol.equilibrium_residual
        );
        let tip_w = -tip.iter().map(|&n| sol.displacements_m[n][2]).sum::<f64>() / tip.len() as f64;
        let rel = (tip_w - delta).abs() / delta;
        assert!(
            rel < 0.01,
            "{dtype:?}: tip {tip_w:.6e} vs {delta:.6e} (err {rel:.4})"
        );
        assert!(sol.reaction_balance_residual < 1e-3 * force_n);
    }

    // Under-constrained supports are rejected.
    let one = [SolidSupport::clamped(BTreeSet::from([0]))];
    assert!(matches!(
        check_tet_supports(mesh.node_count(), &one),
        Err(FemrError::InvalidParameter(_))
    ));
    let two = [SolidSupport::clamped(BTreeSet::from([0, 1]))];
    assert!(check_tet_supports(mesh.node_count(), &two).is_err());
    Ok(())
}

#[test]
fn preconditioners_agree_and_cancellation_is_honoured() -> TestResult {
    let client = cpu();
    let (length, width, height) = (0.1, 0.01, 0.01);
    let mat = SolidMaterial::steel();
    let mesh = box_mesh([length, width, height], [8, 2, 2], true)?;
    let supports = vec![SolidSupport::clamped(nodes_where(&mesh, |p| {
        p[0].abs() < EPS
    }))];
    let tip: Vec<usize> = nodes_where(&mesh, |p| (p[0] - length).abs() < EPS)
        .into_iter()
        .collect();
    let total = -100.0;
    let loads: Vec<SolidNodalLoad> = tip
        .iter()
        .map(|&node| SolidNodalLoad {
            node,
            force_n: [0.0, 0.0, total / tip.len() as f64],
        })
        .collect();
    let problem = TetStructuralProblem::new(&mesh, &mat, &supports).with_loads(&loads, &[]);
    let tip_w = |d: &[[f64; 3]]| tip.iter().map(|&n| d[n][2]).sum::<f64>() / tip.len() as f64;

    let base = solve_tet_static::<CpuRuntime>(
        &client,
        &problem,
        &TetStaticConfig::default(),
        &SolveOptions::new(),
    )?;
    let base_w = tip_w(&base.displacements_m);
    let euler_w =
        total * length.powi(3) / (3.0 * mat.elastic_modulus_pa * width * height.powi(3) / 12.0);
    assert!(((base_w - euler_w) / euler_w).abs() < 0.05);

    for preconditioner in [
        SparsePreconditioner::Jacobi,
        SparsePreconditioner::Ic0,
        SparsePreconditioner::Chebyshev,
        SparsePreconditioner::Amg,
    ] {
        let config = TetStaticConfig {
            preconditioner,
            tolerance: 1e-9,
            max_iterations: 6_000,
            ..TetStaticConfig::default()
        };
        let sol = solve_tet_static::<CpuRuntime>(&client, &problem, &config, &SolveOptions::new())?;
        let rel = ((tip_w(&sol.displacements_m) - base_w) / base_w).abs();
        assert!(rel < 1e-4, "{preconditioner:?} differs by {rel:.3e}");
    }

    let cancelled = SolveOptions::with_cancel(Arc::new(AtomicBool::new(true)));
    let config = TetStaticConfig::default();
    assert!(matches!(
        solve_tet_static::<CpuRuntime>(&client, &problem, &config, &cancelled),
        Err(FemrError::Cancelled)
    ));
    assert!(matches!(
        solve_tet_modal::<CpuRuntime>(&client, &problem, 2, DType::F64, &cancelled),
        Err(FemrError::Cancelled)
    ));
    assert!(matches!(
        solve_tet_buckling::<CpuRuntime>(&client, &problem, 1, DType::F64, &cancelled),
        Err(FemrError::Cancelled)
    ));
    Ok(())
}

#[test]
fn auto_linear_solver_matches_preconditioned_and_ignores_cg_settings() -> TestResult {
    let client = cpu();
    let mat = SolidMaterial::steel();
    let length = 2.0;
    // 5 x 3 x 3 nodes (135 DOF) stays below the dense-direct threshold.
    let mesh = box_mesh([length, 0.2, 0.2], [4, 2, 2], false)?;
    let supports = vec![SolidSupport::clamped(nodes_where(&mesh, |p| {
        p[0].abs() < EPS
    }))];
    let tip: Vec<usize> = nodes_where(&mesh, |p| (p[0] - length).abs() < EPS)
        .into_iter()
        .collect();
    let loads: Vec<SolidNodalLoad> = tip
        .iter()
        .map(|&node| SolidNodalLoad {
            node,
            force_n: [0.0, 0.0, -100.0 / tip.len() as f64],
        })
        .collect();
    let problem = TetStructuralProblem::new(&mesh, &mat, &supports).with_loads(&loads, &[]);
    let run = |config: &TetStaticConfig| {
        solve_tet_static::<CpuRuntime>(&client, &problem, config, &SolveOptions::new())
    };

    // Default behaviour is the preconditioned solver.
    assert_eq!(
        TetStaticConfig::default().linear_solver,
        StaticLinearSolver::Preconditioned
    );
    let default_sol = run(&TetStaticConfig::default())?;
    let explicit = run(&TetStaticConfig {
        linear_solver: StaticLinearSolver::Preconditioned,
        ..TetStaticConfig::default()
    })?;
    assert_eq!(default_sol.displacements_m, explicit.displacements_m);

    // Auto agrees with a tightly converged PCG solve.
    let tight = run(&TetStaticConfig {
        tolerance: 1e-13,
        max_iterations: 20_000,
        ..TetStaticConfig::default()
    })?;
    let auto = run(&TetStaticConfig {
        linear_solver: StaticLinearSolver::Auto,
        ..TetStaticConfig::default()
    })?;
    let diff = auto
        .displacement_vector()
        .iter()
        .zip(tight.displacement_vector().iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let scale = norm_vec(&tight.displacement_vector());
    assert!(
        diff / scale < 1e-8,
        "auto vs PCG relative diff {}",
        diff / scale
    );
    assert!(auto.equilibrium_residual < 1e-6);
    assert!(auto.reaction_balance_residual < 1e-6);

    // Below the threshold Auto takes the direct path: it ignores tolerance and iteration cap,
    // so a one-iteration, loose-tolerance config gives bit-identical output.
    let crippled = run(&TetStaticConfig {
        linear_solver: StaticLinearSolver::Auto,
        tolerance: 0.5,
        max_iterations: 1,
        preconditioner: SparsePreconditioner::Amg,
        ..TetStaticConfig::default()
    })?;
    assert_eq!(auto.displacements_m, crippled.displacements_m);
    // The same crippled settings under the preconditioned solver do not converge.
    let pcg_crippled = run(&TetStaticConfig {
        tolerance: 0.5,
        max_iterations: 1,
        ..TetStaticConfig::default()
    });
    assert!(pcg_crippled.is_err() || pcg_crippled?.displacements_m != auto.displacements_m);

    // Cancellation is honoured by Auto.
    let cancelled = SolveOptions::with_cancel(Arc::new(AtomicBool::new(true)));
    assert!(matches!(
        solve_tet_static::<CpuRuntime>(
            &client,
            &problem,
            &TetStaticConfig {
                linear_solver: StaticLinearSolver::Auto,
                ..TetStaticConfig::default()
            },
            &cancelled
        ),
        Err(FemrError::Cancelled)
    ));
    Ok(())
}

fn norm_vec(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[test]
fn nafems_le10_elliptic_plate_sigma_yy_at_d() -> TestResult {
    let client = cpu();
    let thickness = 0.6;
    // s: radial from the elliptic hole (graded toward it), t: angle 0..pi/2, z: through thickness.
    let map = |p: [f64; 3]| -> [f64; 3] {
        let theta = 0.5 * PI * p[1];
        let (st, ct) = theta.sin_cos();
        let inner = [2.0 * ct, 1.0 * st];
        let outer = [3.25 * ct, 2.75 * st];
        let g = p[0].powf(1.5);
        [
            inner[0] + g * (outer[0] - inner[0]),
            inner[1] + g * (outer[1] - inner[1]),
            thickness * p[2],
        ]
    };
    let (mesh, params) = mapped_tet_mesh([8, 16, 4], true, &map)?;
    let quality = tet_mesh_quality(&mesh);
    assert!(quality.is_valid, "LE10 mesh quality {quality:?}");

    let by_param = |pred: &dyn Fn([f64; 3]) -> bool| -> BTreeSet<usize> {
        params
            .iter()
            .enumerate()
            .filter_map(|(i, &q)| pred(q).then_some(i))
            .collect()
    };
    let x_sym = by_param(&|q| (q[1] - 1.0).abs() < EPS);
    let y_sym = by_param(&|q| q[1].abs() < EPS);
    let outer = by_param(&|q| (q[0] - 1.0).abs() < EPS);
    let outer_mid = by_param(&|q| (q[0] - 1.0).abs() < EPS && (q[2] - 0.5).abs() < EPS);
    assert!(!outer_mid.is_empty());
    let supports = vec![
        SolidSupport {
            nodes: x_sym,
            fixed: [true, false, false],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: y_sym,
            fixed: [false, true, false],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: outer,
            fixed: [true, true, false],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: outer_mid,
            fixed: [false, false, true],
            prescribed_m: [0.0; 3],
        },
    ];
    let tractions = vec![SurfaceTraction {
        triangles: face_tris_where(&mesh, |p| (p[2] - thickness).abs() < EPS),
        traction_pa: [0.0, 0.0, -1.0e6],
    }];
    assert!(!tractions[0].triangles.is_empty());

    let node_d = mesh
        .nodes
        .iter()
        .enumerate()
        .min_by(|a, b| {
            norm([a.1[0] - 2.0, a.1[1], a.1[2] - thickness]).total_cmp(&norm([
                b.1[0] - 2.0,
                b.1[1],
                b.1[2] - thickness,
            ]))
        })
        .map(|(i, _)| i)
        .ok_or("missing point D")?;
    assert!(
        norm([
            mesh.nodes[node_d][0] - 2.0,
            mesh.nodes[node_d][1],
            mesh.nodes[node_d][2] - thickness
        ]) < 1e-9
    );

    let mat = SolidMaterial::steel();
    let problem = TetStructuralProblem::new(&mesh, &mat, &supports).with_loads(&[], &tractions);
    let config = TetStaticConfig {
        preconditioner: SparsePreconditioner::Jacobi,
        tolerance: 1e-10,
        max_iterations: 30_000,
        ..TetStaticConfig::default()
    };
    let sol = solve_tet_static::<CpuRuntime>(&client, &problem, &config, &SolveOptions::new())?;
    let sigma_yy_d = sol.nodal_stress_pa[node_d][1];
    let target = -5.38e6;
    let rel = (sigma_yy_d - target).abs() / target.abs();
    assert!(
        rel < 0.01,
        "LE10 sigma_yy(D) = {sigma_yy_d:.4e} Pa vs {target:.3e} (err {rel:.4})"
    );
    Ok(())
}

#[test]
fn modal_thermal_and_buckling_analytical_gates() -> TestResult {
    let client = cpu();
    let (length, width, height) = (0.1, 0.01, 0.01);
    let mat = SolidMaterial::steel();
    let opts = SolveOptions::new();

    let mesh = box_mesh([length, width, height], [6, 1, 1], true)?;
    let root = nodes_where(&mesh, |p| p[0].abs() < EPS);
    let tip = nodes_where(&mesh, |p| (p[0] - length).abs() < EPS);
    let supports = vec![SolidSupport::clamped(root.clone())];
    let problem = TetStructuralProblem::new(&mesh, &mat, &supports);

    let lambda1 = 1.875_104_068_711_961_1_f64;
    let i_m4 = width * height.powi(3) / 12.0;
    let area = width * height;
    let f1 = (lambda1 * lambda1 / (2.0 * PI * length * length))
        * (mat.elastic_modulus_pa * i_m4 / (mat.density_kg_m3 * area)).sqrt();

    let modal = solve_tet_modal::<CpuRuntime>(&client, &problem, 4, DType::F64, &opts)?;
    assert_eq!(modal.frequencies_hz.len(), 4);
    assert!(modal.frequencies_hz[0] <= modal.frequencies_hz[1]);
    let err = (modal.frequencies_hz[0] - f1).abs() / f1;
    assert!(
        err < 0.02,
        "modal f1 {} vs {f1} (err {err:.4})",
        modal.frequencies_hz[0]
    );

    let (t0, t1) = (300.0, 400.0);
    let fixed = [
        FixedTemperature {
            nodes: root,
            temperature_k: t0,
        },
        FixedTemperature {
            nodes: tip,
            temperature_k: t1,
        },
    ];
    let thermal = solve_tet_thermal::<CpuRuntime>(
        &client,
        &TetThermalProblem {
            mesh: &mesh,
            materials: TetMaterials::Uniform(&mat),
            fixed_temperatures: &fixed,
            heat_fluxes: &[],
            convections: &[],
        },
        DType::F64,
        &opts,
    )?;
    for (p, &temp) in mesh.nodes.iter().zip(thermal.temperatures_k.iter()) {
        let expected = t0 + (t1 - t0) * p[0] / length;
        assert!(
            (temp - expected).abs() < 1e-6,
            "thermal {temp} vs {expected}"
        );
    }
    assert!((thermal.min_temperature_k - t0).abs() < 1e-9);
    assert!((thermal.max_temperature_k - t1).abs() < 1e-9);

    // Tet4 compressive smoke check (dense path).
    let buck_mesh = box_mesh([length, width, height], [4, 1, 1], false)?;
    let buck_supports = vec![SolidSupport::clamped(nodes_where(&buck_mesh, |p| {
        p[0].abs() < EPS
    }))];
    let comp = vec![SurfaceTraction {
        triangles: face_tris_where(&buck_mesh, |p| (p[0] - length).abs() < EPS),
        traction_pa: [-1.0e6, 0.0, 0.0],
    }];
    let buck = solve_tet_buckling::<CpuRuntime>(
        &client,
        &TetStructuralProblem::new(&buck_mesh, &mat, &buck_supports).with_loads(&[], &comp),
        2,
        DType::F64,
        &opts,
    )?;
    assert!(!buck.load_factors.is_empty());
    assert!(buck.load_factors[0] > 0.0);
    Ok(())
}

#[test]
fn euler_column_buckling_matches_fixed_free_theory() -> TestResult {
    let client = cpu();
    let mat = SolidMaterial::steel();
    let (b, h) = (0.01, 0.01);
    let ref_load = 1_000.0;
    let blf = |length: f64| -> Result<f64, Box<dyn std::error::Error>> {
        let mesh = box_mesh([length, b, h], [8, 2, 2], true)?;
        let supports = vec![SolidSupport::clamped(nodes_where(&mesh, |p| {
            p[0].abs() < EPS
        }))];
        let tractions = vec![SurfaceTraction {
            triangles: face_tris_where(&mesh, |p| (p[0] - length).abs() < EPS),
            traction_pa: [-ref_load / (b * h), 0.0, 0.0],
        }];
        let problem = TetStructuralProblem::new(&mesh, &mat, &supports).with_loads(&[], &tractions);
        let sol = solve_tet_buckling::<CpuRuntime>(
            &client,
            &problem,
            1,
            DType::F64,
            &SolveOptions::new(),
        )?;
        sol.load_factors
            .first()
            .copied()
            .ok_or_else(|| "no buckling factor".into())
    };
    let (l1, l2) = (0.1, 0.15);
    let (blf1, blf2) = (blf(l1)?, blf(l2)?);
    assert!(blf1 > blf2 && blf2 > 0.0);
    let i_min = b * h.powi(3) / 12.0;
    for (l, f) in [(l1, blf1), (l2, blf2)] {
        let p_cr = PI * PI * mat.elastic_modulus_pa * i_min / (4.0 * l * l);
        let rel = ((f * ref_load - p_cr) / p_cr).abs();
        assert!(
            rel < 0.10,
            "L={l}: P_cr {} vs {p_cr} (err {rel:.3})",
            f * ref_load
        );
    }
    Ok(())
}

#[test]
fn sparse_modal_above_direct_threshold() -> TestResult {
    let client = cpu();
    let (length, width, height) = (0.1, 0.01, 0.01);
    let mat = SolidMaterial::steel();
    let mesh = box_mesh([length, width, height], [8, 2, 2], true)?;
    let root = nodes_where(&mesh, |p| p[0].abs() < EPS);
    assert!((mesh.node_count() - root.len()) * 3 > 600);
    let supports = vec![SolidSupport::clamped(root)];
    let problem = TetStructuralProblem::new(&mesh, &mat, &supports);
    let modal =
        solve_tet_modal::<CpuRuntime>(&client, &problem, 4, DType::F64, &SolveOptions::new())?;
    assert_eq!(modal.frequencies_hz.len(), 4);
    assert_eq!(modal.mode_shapes.len(), 4);
    for w in modal.frequencies_hz.windows(2) {
        assert!(w[0] <= w[1] + 1e-9);
    }
    let lambda1 = 1.875_104_068_711_961_1_f64;
    let f1 = (lambda1 * lambda1 / (2.0 * PI * length * length))
        * (mat.elastic_modulus_pa * (width * height.powi(3) / 12.0)
            / (mat.density_kg_m3 * width * height))
            .sqrt();
    let err = (modal.frequencies_hz[0] - f1).abs() / f1;
    assert!(
        err < 0.02,
        "sparse modal f1 {} vs {f1}",
        modal.frequencies_hz[0]
    );
    Ok(())
}

#[test]
fn high_dof_axial_bar_matches_exact_elongation() -> TestResult {
    let client = cpu();
    let (length, width, height) = (0.1, 0.02, 0.02);
    let sigma = 10.0e6;
    let mat = SolidMaterial::steel();
    let mesh = box_mesh([length, width, height], [24, 12, 11], false)?;
    let n_dof = mesh.node_count() * 3;
    assert!(n_dof >= 10_000);
    let csr = assemble_tet_stiffness_csr(&mesh, TetMaterials::Uniform(&mat))?;
    assert!(csr.nnz() * 50 < n_dof * n_dof);

    let supports = vec![
        SolidSupport {
            nodes: nodes_where(&mesh, |p| p[0].abs() < EPS),
            fixed: [true, false, false],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: nodes_where(&mesh, |p| p[0].abs() < EPS && p[1].abs() < EPS),
            fixed: [false, true, false],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: nodes_where(&mesh, |p| p[0].abs() < EPS && p[2].abs() < EPS),
            fixed: [false, false, true],
            prescribed_m: [0.0; 3],
        },
    ];
    let tractions = vec![SurfaceTraction {
        triangles: face_tris_where(&mesh, |p| (p[0] - length).abs() < EPS),
        traction_pa: [sigma, 0.0, 0.0],
    }];
    let problem = TetStructuralProblem::new(&mesh, &mat, &supports).with_loads(&[], &tractions);
    let sol = solve_tet_static::<CpuRuntime>(
        &client,
        &problem,
        &TetStaticConfig::default(),
        &SolveOptions::new(),
    )?;
    assert!(
        sol.equilibrium_residual < 1e-5,
        "residual {:.3e}",
        sol.equilibrium_residual
    );
    let tip = nodes_where(&mesh, |p| (p[0] - length).abs() < EPS);
    let mean_ux = tip.iter().map(|&n| sol.displacements_m[n][0]).sum::<f64>() / tip.len() as f64;
    let exact = sigma * length / mat.elastic_modulus_pa;
    let rel = (mean_ux - exact).abs() / exact;
    assert!(
        rel < 1e-4,
        "axial {mean_ux:.8e} vs {exact:.8e} (err {rel:.3e})"
    );
    Ok(())
}

#[test]
fn multimaterial_series_bar_matches_compliance_sum() -> TestResult {
    let client = cpu();
    let (length, width, height) = (0.1, 0.01, 0.01);
    let force = 1_000.0;
    let soft = SolidMaterial {
        elastic_modulus_pa: 70.0e9,
        ..SolidMaterial::steel()
    };
    let materials = [SolidMaterial::steel(), soft];
    let mesh = box_mesh([length, width, height], [8, 2, 2], true)?;
    let ids: Vec<usize> = (0..mesh.element_count())
        .map(|ei| {
            let e = mesh.elements.element(ei).unwrap_or(&[]);
            let cx = e.iter().take(4).map(|&n| mesh.nodes[n][0]).sum::<f64>() / 4.0;
            usize::from(cx > 0.5 * length)
        })
        .collect();
    let supports = vec![
        SolidSupport {
            nodes: nodes_where(&mesh, |p| p[0].abs() < EPS),
            fixed: [true, false, false],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: nodes_where(&mesh, |p| p[0].abs() < EPS && p[1].abs() < EPS),
            fixed: [false, true, false],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: nodes_where(&mesh, |p| p[0].abs() < EPS && p[2].abs() < EPS),
            fixed: [false, false, true],
            prescribed_m: [0.0; 3],
        },
    ];
    let tractions = vec![SurfaceTraction {
        triangles: face_tris_where(&mesh, |p| (p[0] - length).abs() < EPS),
        traction_pa: [force / (width * height), 0.0, 0.0],
    }];
    let problem = TetStructuralProblem::new(&mesh, &materials[0], &supports)
        .with_loads(&[], &tractions)
        .with_materials(TetMaterials::PerElement {
            materials: &materials,
            element_material: &ids,
        });
    let sol = solve_tet_static::<CpuRuntime>(
        &client,
        &problem,
        &TetStaticConfig::default(),
        &SolveOptions::new(),
    )?;
    let tip = nodes_where(&mesh, |p| (p[0] - length).abs() < EPS);
    let mean_ux = tip.iter().map(|&n| sol.displacements_m[n][0]).sum::<f64>() / tip.len() as f64;
    let area = width * height;
    let exact = force * 0.5 * length / (materials[0].elastic_modulus_pa * area)
        + force * 0.5 * length / (soft.elastic_modulus_pa * area);
    let rel = (mean_ux - exact).abs() / exact;
    assert!(
        rel < 0.01,
        "series bar {mean_ux:.6e} vs {exact:.6e} (err {rel:.4})"
    );

    let bad_ids = vec![0usize; mesh.element_count() - 1];
    assert!(
        assemble_tet_stiffness_csr(
            &mesh,
            TetMaterials::PerElement {
                materials: &materials,
                element_material: &bad_ids,
            },
        )
        .is_err()
    );
    let oob_ids = vec![2usize; mesh.element_count()];
    assert!(
        assemble_tet_stiffness_csr(
            &mesh,
            TetMaterials::PerElement {
                materials: &materials,
                element_material: &oob_ids,
            },
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn reaction_equilibrium_balances_off_axis_load_and_torque_couple() -> TestResult {
    let client = cpu();
    let (length, width, height) = (0.04, 0.01, 0.01);
    let mat = SolidMaterial::steel();
    let mesh = box_mesh([length, width, height], [4, 2, 2], true)?;
    let supports = vec![SolidSupport::clamped(nodes_where(&mesh, |p| {
        p[0].abs() < EPS
    }))];
    let corner = mesh
        .nodes
        .iter()
        .position(|p| {
            (p[0] - length).abs() < EPS && (p[1] - width).abs() < EPS && (p[2] - height).abs() < EPS
        })
        .ok_or("missing tip corner")?;
    let loads = vec![SolidNodalLoad {
        node: corner,
        force_n: [35.0, -45.0, 60.0],
    }];
    let tractions = vec![SurfaceTraction {
        triangles: face_tris_where(&mesh, |p| (p[0] - length).abs() < EPS),
        traction_pa: [1.5e6, 0.8e6, -1.2e6],
    }];
    let config = TetStaticConfig {
        tolerance: 1e-12,
        max_iterations: 8_000,
        ..TetStaticConfig::default()
    };
    let problem = TetStructuralProblem::new(&mesh, &mat, &supports).with_loads(&loads, &tractions);
    let sol = solve_tet_static::<CpuRuntime>(&client, &problem, &config, &SolveOptions::new())?;
    let rep = tet_reaction_equilibrium(&problem, &sol, [0.0125, -0.003, 0.007])?;
    assert!(
        rep.relative_force_imbalance < 1e-8,
        "{}",
        rep.relative_force_imbalance
    );
    assert!(
        rep.relative_moment_imbalance < 1e-8,
        "{}",
        rep.relative_moment_imbalance
    );
    assert!(
        rep.free_dof_residual_norm_n < 1e-7,
        "{}",
        rep.free_dof_residual_norm_n
    );
    assert!(norm(rep.net_applied_moment_nm) > 0.1);
    for (a, b) in rep
        .reaction_forces_n
        .iter()
        .zip(sol.reaction_forces_n.iter())
    {
        assert!(norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]]) < 1e-9 * (1.0 + norm(*b)));
    }

    // Pure torque couple about the bar axis: zero net force, exact net torque.
    let tip: Vec<usize> = nodes_where(&mesh, |p| (p[0] - length).abs() < EPS)
        .into_iter()
        .collect();
    let torque = 12.0;
    let torque_loads = build_torque_nodal_loads(
        &mesh,
        &tip,
        [length, 0.5 * width, 0.5 * height],
        [1.0, 0.0, 0.0],
        torque,
    );
    let torque_problem =
        TetStructuralProblem::new(&mesh, &mat, &supports).with_loads(&torque_loads, &[]);
    let torque_sol =
        solve_tet_static::<CpuRuntime>(&client, &torque_problem, &config, &SolveOptions::new())?;
    let trep = tet_reaction_equilibrium(
        &torque_problem,
        &torque_sol,
        [0.0, 0.5 * width, 0.5 * height],
    )?;
    assert!(norm(trep.net_applied_force_n) < 1e-9);
    assert!((trep.net_applied_moment_nm[0] - torque).abs() < 1e-9);
    assert!(trep.relative_force_imbalance < 1e-8);
    assert!(trep.relative_moment_imbalance < 1e-8);
    assert!(trep.free_dof_residual_norm_n < 1e-7);

    assert!(tet_reaction_equilibrium(&torque_problem, &torque_sol, [f64::NAN, 0.0, 0.0]).is_err());
    let mut truncated = torque_sol;
    truncated.displacements_m.pop();
    assert!(tet_reaction_equilibrium(&torque_problem, &truncated, [0.0; 3]).is_err());
    Ok(())
}

#[test]
fn centrifugal_loads_match_rigid_rotation_resultant() -> TestResult {
    let (length, width, height) = (0.1, 0.01, 0.01);
    let density = 7_850.0;
    let omega = 250.0;
    let axis = [0.0, 0.0, 1.0];
    let expected_fx = density * length * width * height * omega * omega * 0.5 * length;

    for quadratic in [false, true] {
        let map = move |p: [f64; 3]| [length * p[0], width * (p[1] - 0.5), height * (p[2] - 0.5)];
        let (mesh, _) = mapped_tet_mesh([4, 2, 2], quadratic, &map)?;
        let loads = build_centrifugal_nodal_loads(&mesh, density, [0.0; 3], axis, omega)?;
        assert!(!loads.is_empty());
        assert!(loads.windows(2).all(|w| w[0].node < w[1].node));
        let mut net_f = [0.0_f64; 3];
        let mut net_m = [0.0_f64; 3];
        for l in &loads {
            let r = mesh.nodes[l.node];
            let f = l.force_n;
            for d in 0..3 {
                net_f[d] += f[d];
            }
            net_m[0] += r[1] * f[2] - r[2] * f[1];
            net_m[1] += r[2] * f[0] - r[0] * f[2];
            net_m[2] += r[0] * f[1] - r[1] * f[0];
        }
        let rel = (net_f[0] - expected_fx).abs() / expected_fx;
        assert!(
            rel < 1e-6,
            "quadratic={quadratic}: Fx {} vs {expected_fx}",
            net_f[0]
        );
        assert!(net_f[1].abs() / expected_fx < 1e-9 && net_f[2].abs() / expected_fx < 1e-9);
        assert!(norm(net_m) / (expected_fx * length) < 1e-9);

        let neg = build_centrifugal_nodal_loads(&mesh, density, [0.0; 3], axis, -omega)?;
        assert_eq!(neg.len(), loads.len());
        assert!(build_centrifugal_nodal_loads(&mesh, 0.0, [0.0; 3], axis, omega)?.is_empty());
        assert!(build_centrifugal_nodal_loads(&mesh, -1.0, [0.0; 3], axis, omega).is_err());
        assert!(build_centrifugal_nodal_loads(&mesh, density, [0.0; 3], [0.0; 3], omega).is_err());
        assert!(build_centrifugal_nodal_loads(&mesh, density, [0.0; 3], axis, f64::NAN).is_err());
    }
    Ok(())
}
