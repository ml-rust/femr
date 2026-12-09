//! Analytical gates for the `Tet4`/`Tet10` J2 elastoplastic static solver: uniaxial yield and
//! hardening, bilinear stress-strain response, elastic equivalence with the linear solver,
//! monotonic plastic flow, cancellation, and input validation.
//!
//! Inputs ported from millimetre/MPa references are converted to SI: `1 mm = 1e-3 m`,
//! `1 MPa = 1e6 Pa`; forces (`MPa * mm^2 = N = Pa * m^2`) and strains are unchanged.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use femr_core::{
    FemrError, SolidMaterial, SolidSupport, SurfaceTraction, TetElements, TetMesh, sorted_edge_key,
};
use femr_material::J2Plasticity;
use femr_solver::{
    CpuDevice, CpuRuntime, NewtonConfig, NonlinearProblem, Runtime, SolveOptions,
    TetElastoplasticProblem, TetElastoplasticSolution, TetMaterials, TetStaticConfig,
    TetStructuralProblem, solve_tet_elastoplastic, solve_tet_static,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const EPS: f64 = 1e-9;

/// Structured 5-tetrahedra-per-cell box mesh `[0, dims]` with `n` cells per axis; `Tet10`
/// midside nodes sit at edge midpoints.
fn box_mesh(dims: [f64; 3], n: [usize; 3], quadratic: bool) -> Result<TetMesh, FemrError> {
    let [nx, ny, nz] = n;
    let stride_y = nx + 1;
    let stride_z = (nx + 1) * (ny + 1);
    let idx = |ix: usize, iy: usize, iz: usize| iz * stride_z + iy * stride_y + ix;

    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    for iz in 0..=nz {
        for iy in 0..=ny {
            for ix in 0..=nx {
                nodes.push([
                    dims[0] * ix as f64 / nx as f64,
                    dims[1] * iy as f64 / ny as f64,
                    dims[2] * iz as f64 / nz as f64,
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
        let mut get_mid = |nodes: &mut Vec<[f64; 3]>, a: usize, b: usize| -> usize {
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
            let m01 = get_mid(&mut nodes, n0, n1);
            let m12 = get_mid(&mut nodes, n1, n2);
            let m20 = get_mid(&mut nodes, n2, n0);
            let m03 = get_mid(&mut nodes, n0, n3);
            let m13 = get_mid(&mut nodes, n1, n3);
            let m23 = get_mid(&mut nodes, n2, n3);
            tet10.push([n0, n1, n2, n3, m01, m12, m20, m03, m13, m23]);
        }
        TetElements::Tet10(tet10)
    } else {
        TetElements::Tet4(tets)
    };
    TetMesh::new(nodes, elements)
}

fn nodes_where(mesh: &TetMesh, pred: impl Fn([f64; 3]) -> bool) -> BTreeSet<usize> {
    mesh.nodes
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| pred(p).then_some(i))
        .collect()
}

/// Corner triangles of element faces whose three corners all satisfy `pred`.
fn face_triangles(mesh: &TetMesh, pred: impl Fn([f64; 3]) -> bool) -> Vec<[usize; 3]> {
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

fn cpu() -> <CpuRuntime as Runtime>::Client {
    CpuRuntime::default_client(&CpuDevice::new())
}

/// Symmetry supports of a box with corner at the origin: `z = 0` in Z, `x = 0` in X, `y = 0`
/// in Y (statically determinate uniaxial restraint).
fn symmetry_supports(mesh: &TetMesh) -> Vec<SolidSupport> {
    vec![
        SolidSupport {
            nodes: nodes_where(mesh, |p| p[2].abs() < EPS),
            fixed: [false, false, true],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: nodes_where(mesh, |p| p[0].abs() < EPS),
            fixed: [true, false, false],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: nodes_where(mesh, |p| p[1].abs() < EPS),
            fixed: [false, true, false],
            prescribed_m: [0.0; 3],
        },
    ]
}

// Uniaxial bar of the reference test: 10 x 10 x 20 mm -> 0.01 x 0.01 x 0.02 m, `Tet4`
// 2 x 2 x 4 cells, E = 200 000 MPa -> 200e9 Pa, nu = 0.3, sigma_y = 250 MPa -> 250e6 Pa,
// H = 25 000 MPa -> 25e9 Pa.
const BAR_WIDTH_M: f64 = 0.01;
const BAR_LENGTH_M: f64 = 0.02;
const BAR_E_PA: f64 = 200.0e9;
const BAR_YIELD_PA: f64 = 250.0e6;
const BAR_H_PA: f64 = 25.0e9;

/// Solves the uniaxial bar under a uniform axial traction `sigma_pa` on `z = L` and returns the
/// solution and the mean axial displacement of the loaded face in m.
fn solve_uniaxial_bar(
    sigma_pa: f64,
    config: &NewtonConfig,
) -> Result<(TetElastoplasticSolution, f64), Box<dyn std::error::Error>> {
    let mesh = box_mesh([BAR_WIDTH_M, BAR_WIDTH_M, BAR_LENGTH_M], [2, 2, 4], false)?;
    let material = J2Plasticity::new(BAR_E_PA, 0.3, BAR_YIELD_PA, BAR_H_PA)?;
    let supports = symmetry_supports(&mesh);
    let on_top = |p: [f64; 3]| (p[2] - BAR_LENGTH_M).abs() < EPS;
    let tractions = vec![SurfaceTraction {
        triangles: face_triangles(&mesh, on_top),
        traction_pa: [0.0, 0.0, sigma_pa],
    }];
    let problem =
        TetStructuralProblem::new(&mesh, &material, &supports).with_loads(&[], &tractions);
    let sol =
        solve_tet_elastoplastic::<CpuRuntime>(&cpu(), &problem, config, &SolveOptions::new())?;
    let top = nodes_where(&mesh, on_top);
    let mean_uz = top.iter().map(|&n| sol.displacements_m[n][2]).sum::<f64>() / top.len() as f64;
    Ok((sol, mean_uz))
}

fn bar_config() -> NewtonConfig {
    NewtonConfig {
        load_steps: 8,
        max_iterations: 20,
        tolerance: 1e-9,
        ..NewtonConfig::default()
    }
}

#[test]
fn elastoplastic_uniaxial_bar_matches_analytical_plastic_strain() -> TestResult {
    let cfg = bar_config();

    // Below yield: 150 MPa -> 150e6 Pa gives the linear response u_z = sigma / E * L, eps_p = 0.
    let sigma_elastic = 150.0e6;
    let (elastic, uz_el) = solve_uniaxial_bar(sigma_elastic, &cfg)?;
    assert!(elastic.converged);
    assert_eq!(elastic.max_equivalent_plastic_strain, 0.0);
    let expected_uz_el = sigma_elastic / BAR_E_PA * BAR_LENGTH_M;
    assert!(
        ((uz_el - expected_uz_el) / expected_uz_el).abs() < 1e-6,
        "below-yield uz {uz_el} should match analytical {expected_uz_el}"
    );

    // Past yield: 350 MPa -> 350e6 Pa gives eps_p = (sigma - sigma_y) / H and
    // u_z = (sigma / E + eps_p) * L.
    let sigma_plastic = 350.0e6;
    let (plastic, uz_pl) = solve_uniaxial_bar(sigma_plastic, &cfg)?;
    assert!(plastic.converged);
    assert_eq!(plastic.load_step_residuals.len(), cfg.load_steps);
    assert_eq!(plastic.load_steps.len(), cfg.load_steps);

    let expected_eps_p = (sigma_plastic - BAR_YIELD_PA) / BAR_H_PA;
    let rel_eps_p =
        ((plastic.max_equivalent_plastic_strain - expected_eps_p) / expected_eps_p).abs();
    assert!(
        rel_eps_p < 0.01,
        "plastic strain {} differs from analytical {expected_eps_p} by {:.3}%",
        plastic.max_equivalent_plastic_strain,
        rel_eps_p * 100.0
    );
    let expected_uz_pl = (sigma_plastic / BAR_E_PA + expected_eps_p) * BAR_LENGTH_M;
    assert!(
        ((uz_pl - expected_uz_pl) / expected_uz_pl).abs() < 0.01,
        "post-yield uz {uz_pl} differs from analytical {expected_uz_pl}"
    );
    Ok(())
}

#[test]
fn elastoplastic_j2_uniaxial_bilinear_curve_exact() -> TestResult {
    // Bar 10 x 2 x 2 mm -> 0.01 x 0.002 x 0.002 m, one `Tet4` cell. E = 200 000 MPa -> 200e9 Pa,
    // sigma_y = 250 MPa -> 250e6 Pa, E_t = 20 000 MPa -> 20e9 Pa. Axial stretch
    // eps = 0.005 (4x yield strain) prescribed on x = L: 0.05 mm -> 5e-5 m.
    let (l, w) = (0.01, 0.002);
    let (e, nu, sigma_y, e_t) = (200.0e9, 0.3, 250.0e6, 20.0e9);
    let eps_y = sigma_y / e;
    let eps_target = 0.005;
    let material = J2Plasticity::from_tangent_modulus(e, nu, sigma_y, e_t)?;
    let mesh = box_mesh([l, w, w], [1, 1, 1], false)?;

    let mut supports = symmetry_supports(&mesh);
    supports.push(SolidSupport {
        nodes: nodes_where(&mesh, |p| (p[0] - l).abs() < EPS),
        fixed: [true, false, false],
        prescribed_m: [eps_target * l, 0.0, 0.0],
    });
    let config = NewtonConfig {
        load_steps: 10,
        max_iterations: 20,
        tolerance: 1e-10,
        ..NewtonConfig::default()
    };
    let client = cpu();
    let problem = TetStructuralProblem::new(&mesh, &material, &supports);
    let res =
        solve_tet_elastoplastic::<CpuRuntime>(&client, &problem, &config, &SolveOptions::new())?;
    assert!(res.converged, "elastoplastic solve did not converge");

    let sigma_exact = sigma_y + e_t * (eps_target - eps_y);
    let alpha_exact = (eps_target - eps_y) * (1.0 - e_t / e);
    for (ei, (&vm, &alpha)) in res
        .element_von_mises_pa
        .iter()
        .zip(res.element_equivalent_plastic_strain.iter())
        .enumerate()
    {
        let s_err = ((vm - sigma_exact) / sigma_exact).abs();
        assert!(
            s_err < 1e-6,
            "elem {ei} von Mises rel_err={s_err:.3e} (got {vm}, exact {sigma_exact})"
        );
        let a_err = ((alpha - alpha_exact) / alpha_exact).abs();
        assert!(
            a_err < 1e-6,
            "elem {ei} plastic strain rel_err={a_err:.3e} (got {alpha}, exact {alpha_exact})"
        );
    }
    let sxx = res
        .element_stress_pa
        .iter()
        .map(|s| s[0])
        .fold(f64::INFINITY, f64::min);
    assert!(((sxx - sigma_exact) / sigma_exact).abs() < 1e-6);

    // A per-element table of identical materials reproduces the uniform assignment.
    let table = [material, material];
    let ids: Vec<usize> = (0..mesh.element_count()).map(|ei| ei % 2).collect();
    let per_element = problem.with_materials(TetMaterials::PerElement {
        materials: &table,
        element_material: &ids,
    });
    let res_pe = solve_tet_elastoplastic::<CpuRuntime>(
        &client,
        &per_element,
        &config,
        &SolveOptions::new(),
    )?;
    assert_eq!(res_pe.displacements_m, res.displacements_m);
    assert_eq!(res_pe.gauss_states, res.gauss_states);
    Ok(())
}

#[test]
fn elastic_load_stays_elastic_and_matches_linear_static_solver() -> TestResult {
    let client = cpu();
    let (e, nu) = (210.0e9, 0.3);
    let elastic = SolidMaterial {
        elastic_modulus_pa: e,
        poisson_ratio: nu,
        density_kg_m3: 7850.0,
        thermal_conductivity_w_mk: 50.0,
    };
    let plastic = J2Plasticity::new(e, nu, 250.0e6, 1.0e9)?;
    let mesh = box_mesh([0.01, 0.01, 0.02], [1, 1, 2], true)?;
    let supports = vec![SolidSupport::clamped(nodes_where(&mesh, |p| {
        p[2].abs() < EPS
    }))];
    let tractions = vec![SurfaceTraction {
        triangles: face_triangles(&mesh, |p| (p[2] - 0.02).abs() < EPS),
        traction_pa: [5.0e6, 0.0, 10.0e6],
    }];

    let static_problem =
        TetStructuralProblem::new(&mesh, &elastic, &supports).with_loads(&[], &tractions);
    let static_config = TetStaticConfig {
        tolerance: 1e-13,
        max_iterations: 20_000,
        ..TetStaticConfig::default()
    };
    let linear = solve_tet_static::<CpuRuntime>(
        &client,
        &static_problem,
        &static_config,
        &SolveOptions::new(),
    )?;
    assert!(
        linear.max_von_mises_pa < 250.0e6,
        "load must stay below yield, got {} Pa",
        linear.max_von_mises_pa
    );

    let plastic_problem =
        TetStructuralProblem::new(&mesh, &plastic, &supports).with_loads(&[], &tractions);
    let config = NewtonConfig {
        load_steps: 2,
        max_iterations: 20,
        tolerance: 1e-13,
        ..NewtonConfig::default()
    };
    let sol = solve_tet_elastoplastic::<CpuRuntime>(
        &client,
        &plastic_problem,
        &config,
        &SolveOptions::new(),
    )?;
    assert!(sol.converged);
    assert_eq!(sol.gauss_points_per_element, 4);
    assert_eq!(sol.gauss_states.len(), 4 * mesh.element_count());
    assert_eq!(sol.max_equivalent_plastic_strain, 0.0);
    assert!(
        sol.gauss_states
            .iter()
            .all(|s| s.plastic_strain == [0.0; 6])
    );

    let (mut diff_sq, mut ref_sq) = (0.0_f64, 0.0_f64);
    for (a, b) in sol
        .displacements_m
        .iter()
        .zip(linear.displacements_m.iter())
    {
        for k in 0..3 {
            diff_sq += (a[k] - b[k]) * (a[k] - b[k]);
            ref_sq += b[k] * b[k];
        }
    }
    let rel = (diff_sq / ref_sq).sqrt();
    assert!(
        rel < 1e-9,
        "elastoplastic vs linear displacement rel diff {rel:.3e}"
    );
    let vm_rel = ((sol.max_von_mises_pa - linear.max_von_mises_pa) / linear.max_von_mises_pa).abs();
    assert!(vm_rel < 1e-7, "max von Mises rel diff {vm_rel:.3e}");
    Ok(())
}

#[test]
fn monotonic_loading_gives_non_decreasing_plastic_strain() -> TestResult {
    // 350 MPa -> 350e6 Pa in 8 steps: steps 1-5 stay elastic (lambda sigma <= 218.75 MPa),
    // steps 6-8 yield with eps_p = (lambda sigma - sigma_y) / H.
    let cfg = bar_config();
    let sigma = 350.0e6;
    let (sol, _) = solve_uniaxial_bar(sigma, &cfg)?;
    assert!(sol.converged);

    let mut prev = 0.0_f64;
    for (k, step) in sol.load_steps.iter().enumerate() {
        let lambda = (k + 1) as f64 / cfg.load_steps as f64;
        assert!((step.newton.load_factor - lambda).abs() < 1e-15);
        let eps_p = step.max_equivalent_plastic_strain;
        assert!(
            eps_p >= prev,
            "step {k}: plastic strain decreased from {prev} to {eps_p}"
        );
        prev = eps_p;
        let expected = ((lambda * sigma - BAR_YIELD_PA) / BAR_H_PA).max(0.0);
        if expected == 0.0 {
            assert_eq!(eps_p, 0.0, "step {k} should stay elastic");
        } else {
            assert!(
                ((eps_p - expected) / expected).abs() < 0.01,
                "step {k}: eps_p {eps_p} vs analytical {expected}"
            );
        }
        assert!(step.max_displacement_m > 0.0);
    }
    assert_eq!(prev, sol.max_equivalent_plastic_strain);
    Ok(())
}

#[test]
fn cancellation_is_honoured() -> TestResult {
    let mesh = box_mesh([BAR_WIDTH_M, BAR_WIDTH_M, BAR_LENGTH_M], [1, 1, 2], false)?;
    let material = J2Plasticity::new(BAR_E_PA, 0.3, BAR_YIELD_PA, BAR_H_PA)?;
    let supports = symmetry_supports(&mesh);
    let problem = TetStructuralProblem::new(&mesh, &material, &supports);
    let cancelled = SolveOptions::with_cancel(Arc::new(AtomicBool::new(true)));

    assert!(matches!(
        solve_tet_elastoplastic::<CpuRuntime>(&cpu(), &problem, &bar_config(), &cancelled),
        Err(FemrError::Cancelled)
    ));

    // The element loop polls the flag as well.
    let mut plastic = TetElastoplasticProblem::new(&problem, &cancelled)?;
    let u = vec![0.0; plastic.ndof()];
    assert!(matches!(plastic.assemble(&u), Err(FemrError::Cancelled)));
    Ok(())
}

#[test]
fn invalid_inputs_are_rejected() -> TestResult {
    let client = cpu();
    let mesh = box_mesh([BAR_WIDTH_M, BAR_WIDTH_M, BAR_LENGTH_M], [1, 1, 2], false)?;
    let material = J2Plasticity::new(BAR_E_PA, 0.3, BAR_YIELD_PA, BAR_H_PA)?;
    let supports = symmetry_supports(&mesh);
    let problem = TetStructuralProblem::new(&mesh, &material, &supports);
    let options = SolveOptions::new();

    for config in [
        NewtonConfig {
            load_steps: 0,
            ..NewtonConfig::default()
        },
        NewtonConfig {
            max_iterations: 0,
            ..NewtonConfig::default()
        },
        NewtonConfig {
            tolerance: 0.0,
            ..NewtonConfig::default()
        },
        NewtonConfig {
            tolerance: f64::NAN,
            ..NewtonConfig::default()
        },
    ] {
        assert!(
            matches!(
                solve_tet_elastoplastic::<CpuRuntime>(&client, &problem, &config, &options),
                Err(FemrError::InvalidParameter(_))
            ),
            "config {config:?} must be rejected"
        );
    }

    let table = [material];
    let bad_ids = vec![1; mesh.element_count()];
    let bad_index = problem.with_materials(TetMaterials::PerElement {
        materials: &table,
        element_material: &bad_ids,
    });
    assert!(matches!(
        solve_tet_elastoplastic::<CpuRuntime>(&client, &bad_index, &bar_config(), &options),
        Err(FemrError::InvalidParameter(_))
    ));
    let short_ids = vec![0; mesh.element_count() - 1];
    let short = problem.with_materials(TetMaterials::PerElement {
        materials: &table,
        element_material: &short_ids,
    });
    assert!(matches!(
        solve_tet_elastoplastic::<CpuRuntime>(&client, &short, &bar_config(), &options),
        Err(FemrError::InvalidParameter(_))
    ));

    let unsupported = TetStructuralProblem::new(&mesh, &material, &[]);
    assert!(matches!(
        solve_tet_elastoplastic::<CpuRuntime>(&client, &unsupported, &bar_config(), &options),
        Err(FemrError::InvalidParameter(_))
    ));
    Ok(())
}
