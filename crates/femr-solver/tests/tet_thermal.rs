//! Analytical gates for tetrahedral steady-state heat conduction with convection and linear
//! thermoelastic statics: 1D conduction between fixed temperatures (linear profile), a bar
//! cooled by a film at one end (Biot end temperature), flux-in/film-out balance, thermal stress
//! of an axially restrained bar, free expansion of statically determinate blocks (zero stress,
//! strain `alpha dT`), fully restrained blocks (`-E alpha dT / (1 - 2 nu)`), per-element
//! materials, cancellation, and input validation.
//!
//! Inputs ported from millimetre/MPa/degree-Celsius references are converted to SI:
//! `1 mm = 1e-3 m`, `1 MPa = 1e6 Pa`, `T[K] = T[C] + 273.15` (temperature differences are equal
//! in K and C); `W/(m*K)` and `W/(m^2*K)` are unchanged.

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use common::{EPS, TestResult, box_mesh_order, cpu, face_tris_where, nodes_where};
use femr_core::{
    FemrError, FixedTemperature, SolidMaterial, SolidSupport, SurfaceConvection, SurfaceHeatFlux,
    TetMesh,
};
use femr_material::ThermoelasticMaterial;
use femr_solver::{
    CpuRuntime, DType, SolveOptions, TetMaterials, TetStaticConfig, TetStructuralProblem,
    TetThermalProblem, solve_tet_thermal, solve_tet_thermoelastic,
};

/// Offset of the Kelvin scale from the Celsius scale: `T[K] = T[C] + 273.15`.
const C_TO_K: f64 = 273.15;

/// Bar `100 x 10 x 10 mm` -> `0.1 x 0.01 x 0.01 m`.
const BAR: [f64; 3] = [0.1, 0.01, 0.01];

/// Static solver settings with a tight conjugate-gradient tolerance for exact-solution gates.
fn tight() -> TetStaticConfig {
    TetStaticConfig {
        tolerance: 1e-12,
        ..TetStaticConfig::default()
    }
}

/// Restrains the `x = 0` face along X, and the `y = 0` and `z = 0` faces along Y and Z: no
/// rigid-body mode, and free axial and lateral expansion.
fn sliding_supports(mesh: &TetMesh, fix_far_end: Option<f64>) -> Vec<SolidSupport> {
    let roller = |nodes: BTreeSet<usize>, axis: usize| {
        let mut fixed = [false; 3];
        fixed[axis] = true;
        SolidSupport {
            nodes,
            fixed,
            prescribed_m: [0.0; 3],
        }
    };
    let mut supports = vec![
        roller(nodes_where(mesh, |p| p[0].abs() < EPS), 0),
        roller(nodes_where(mesh, |p| p[1].abs() < EPS), 1),
        roller(nodes_where(mesh, |p| p[2].abs() < EPS), 2),
    ];
    if let Some(length) = fix_far_end {
        supports.push(roller(
            nodes_where(mesh, |p| (p[0] - length).abs() < EPS),
            0,
        ));
    }
    supports
}

/// Statically determinate 3-2-1 supports on a block `[0, side]^3`: origin fixed in XYZ,
/// `(side, 0, 0)` in YZ, `(0, side, 0)` in Z.
fn three_two_one(mesh: &TetMesh, side: f64) -> Vec<SolidSupport> {
    let at = |q: [f64; 3]| {
        nodes_where(mesh, |p| {
            (p[0] - q[0]).abs() < EPS && (p[1] - q[1]).abs() < EPS && (p[2] - q[2]).abs() < EPS
        })
    };
    vec![
        SolidSupport {
            nodes: at([0.0; 3]),
            fixed: [true; 3],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: at([side, 0.0, 0.0]),
            fixed: [false, true, true],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: at([0.0, side, 0.0]),
            fixed: [false, false, true],
            prescribed_m: [0.0; 3],
        },
    ]
}

/// Clamps every node on the boundary of the block `[0, side]^3`.
fn clamp_boundary(mesh: &TetMesh, side: f64) -> Vec<SolidSupport> {
    let on_boundary = |p: [f64; 3]| p.iter().any(|&c| c.abs() < EPS || (c - side).abs() < EPS);
    vec![SolidSupport::clamped(nodes_where(mesh, on_boundary))]
}

#[test]
fn conduction_bar_between_fixed_temperatures_is_linear() -> TestResult {
    let client = cpu();
    let steel = SolidMaterial::steel();
    let length = BAR[0];
    // 20 C and 120 C ends.
    let (t0, t1) = (20.0 + C_TO_K, 120.0 + C_TO_K);
    for quadratic in [false, true] {
        let mesh = box_mesh_order(BAR, [6, 1, 1], quadratic)?;
        let fixed = [
            FixedTemperature {
                nodes: nodes_where(&mesh, |p| p[0].abs() < EPS),
                temperature_k: t0,
            },
            FixedTemperature {
                nodes: nodes_where(&mesh, |p| (p[0] - length).abs() < EPS),
                temperature_k: t1,
            },
        ];
        let sol = solve_tet_thermal::<CpuRuntime>(
            &client,
            &TetThermalProblem::new(&mesh, &steel, &fixed),
            DType::F64,
            &SolveOptions::new(),
        )?;
        // Reference tolerance: 1e-6 C absolute = 1e-6 K.
        for (ni, (p, &temp)) in mesh.nodes.iter().zip(&sol.temperatures_k).enumerate() {
            let expected = t0 + (t1 - t0) * p[0] / length;
            assert!(
                (temp - expected).abs() < 1e-6,
                "quadratic={quadratic} node {ni}: {temp} K vs {expected} K"
            );
        }
        // q_x = -k dT/dx; the heat entering at the hot end leaves at the cold end.
        let q_exact = -steel.thermal_conductivity_w_mk * (t1 - t0) / length;
        for q in &sol.element_heat_flux_w_m2 {
            assert!(((q[0] - q_exact) / q_exact).abs() < 1e-6, "flux {q:?}");
            assert!(q[1].abs() < 1e-6 * q_exact.abs() && q[2].abs() < 1e-6 * q_exact.abs());
        }
        assert!(((sol.max_heat_flux_w_m2 - q_exact.abs()) / q_exact).abs() < 1e-6);
        let heat_flow = q_exact.abs() * BAR[1] * BAR[2];
        let hot_in: f64 = mesh
            .nodes
            .iter()
            .zip(&sol.reaction_heat_w)
            .filter(|(p, _)| (p[0] - length).abs() < EPS)
            .map(|(_, &r)| r)
            .sum();
        assert!(
            ((hot_in - heat_flow) / heat_flow).abs() < 1e-6,
            "hot end {hot_in} W"
        );
        assert!(sol.total_reaction_heat_w.abs() < 1e-6 * heat_flow);
        assert!(sol.heat_balance_residual_w < 1e-6 * heat_flow);
        assert!(sol.convective_heat_loss_w.is_empty());
    }
    Ok(())
}

#[test]
fn convection_end_matches_biot_solution() -> TestResult {
    let client = cpu();
    let steel = SolidMaterial::steel();
    let length = BAR[0];
    let hot = 120.0 + C_TO_K;
    // h = 500 W/(m^2*K), ambient 20 C.
    let h_conv = 500.0;
    let t_amb_c = 20.0;
    let t_amb = t_amb_c + C_TO_K;
    // 1D series resistances: T_end = (k/L T_hot + h T_amb) / (k/L + h), in C as the reference.
    let k_over_l = steel.thermal_conductivity_w_mk / length;
    let exact_t_end_c = (k_over_l * (hot - C_TO_K) + h_conv * t_amb_c) / (k_over_l + h_conv);
    let exact_t_end = exact_t_end_c + C_TO_K;
    let heat_flow = h_conv * (exact_t_end - t_amb) * BAR[1] * BAR[2];

    for quadratic in [true, false] {
        let mesh = box_mesh_order(BAR, [6, 2, 2], quadratic)?;
        let x0 = nodes_where(&mesh, |p| p[0].abs() < EPS);
        let xl = nodes_where(&mesh, |p| (p[0] - length).abs() < EPS);
        let fixed = [FixedTemperature {
            nodes: x0,
            temperature_k: hot,
        }];
        let film = [SurfaceConvection {
            triangles: face_tris_where(&mesh, |p| (p[0] - length).abs() < EPS),
            film_coefficient_w_m2k: h_conv,
            ambient_temperature_k: t_amb,
        }];
        let sol = solve_tet_thermal::<CpuRuntime>(
            &client,
            &TetThermalProblem::new(&mesh, &steel, &fixed).with_convections(&film),
            DType::F64,
            &SolveOptions::new(),
        )?;

        // Reference gate: mean end temperature within 1e-5 relative, evaluated in C.
        let avg_end_c =
            xl.iter().map(|&n| sol.temperatures_k[n]).sum::<f64>() / xl.len() as f64 - C_TO_K;
        assert!(
            ((avg_end_c - exact_t_end_c) / exact_t_end_c).abs() < 1e-5,
            "quadratic={quadratic}: end {avg_end_c} C vs {exact_t_end_c} C"
        );
        // The 1D solution is linear, so every node matches it.
        for (p, &temp) in mesh.nodes.iter().zip(&sol.temperatures_k) {
            let expected = hot + (exact_t_end - hot) * p[0] / length;
            assert!((temp - expected).abs() < 1e-6, "{temp} K vs {expected} K");
        }
        assert_eq!(sol.convective_heat_loss_w.len(), 1);
        assert!(((sol.total_convective_heat_loss_w - heat_flow) / heat_flow).abs() < 1e-6);
        assert!(((sol.total_reaction_heat_w - heat_flow) / heat_flow).abs() < 1e-6);
        assert!(sol.heat_balance_residual_w < 1e-6 * heat_flow);
    }
    Ok(())
}

#[test]
fn heat_flux_in_and_film_out_without_fixed_temperatures() -> TestResult {
    let client = cpu();
    let steel = SolidMaterial::steel();
    let length = BAR[0];
    let (q_in, h_conv, t_amb) = (1.0e4, 200.0, 300.0);
    // Film: T_end = T_amb + q / h; conduction: T_0 = T_end + q L / k.
    let t_end = t_amb + q_in / h_conv;
    let t_0 = t_end + q_in * length / steel.thermal_conductivity_w_mk;
    for quadratic in [false, true] {
        let mesh = box_mesh_order(BAR, [5, 1, 1], quadratic)?;
        let flux = [SurfaceHeatFlux {
            triangles: face_tris_where(&mesh, |p| p[0].abs() < EPS),
            flux_w_m2: q_in,
        }];
        let film = [SurfaceConvection {
            triangles: face_tris_where(&mesh, |p| (p[0] - length).abs() < EPS),
            film_coefficient_w_m2k: h_conv,
            ambient_temperature_k: t_amb,
        }];
        let sol = solve_tet_thermal::<CpuRuntime>(
            &client,
            &TetThermalProblem::new(&mesh, &steel, &[])
                .with_heat_fluxes(&flux)
                .with_convections(&film),
            DType::F64,
            &SolveOptions::new(),
        )?;
        for (p, &temp) in mesh.nodes.iter().zip(&sol.temperatures_k) {
            let expected = t_0 + (t_end - t_0) * p[0] / length;
            assert!(
                (temp - expected).abs() < 1e-6,
                "quadratic={quadratic}: {temp} K vs {expected} K"
            );
        }
        let heat_flow = q_in * BAR[1] * BAR[2];
        assert!(((sol.total_applied_heat_w - heat_flow) / heat_flow).abs() < 1e-9);
        assert!(((sol.total_convective_heat_loss_w - heat_flow) / heat_flow).abs() < 1e-6);
        assert_eq!(sol.total_reaction_heat_w, 0.0);
        assert!(sol.heat_balance_residual_w < 1e-6 * heat_flow);
    }
    Ok(())
}

#[test]
fn restrained_and_free_bar_match_exact_thermal_stress() -> TestResult {
    let client = cpu();
    let opts = SolveOptions::new();
    let config = tight();
    let length = BAR[0];
    let mesh = box_mesh_order(BAR, [6, 2, 2], true)?;
    let steel = SolidMaterial::steel();
    let cte = 12e-6;
    let mat = ThermoelasticMaterial::new(steel, cte)?;
    // Reference 20 C; both ends held at 120 C give uniform heating dT = 100 K.
    let ref_k = 20.0 + C_TO_K;
    let delta_t = 100.0;
    let hot = ref_k + delta_t;
    let x0 = nodes_where(&mesh, |p| p[0].abs() < EPS);
    let xl = nodes_where(&mesh, |p| (p[0] - length).abs() < EPS);
    let fixed = [
        FixedTemperature {
            nodes: x0,
            temperature_k: hot,
        },
        FixedTemperature {
            nodes: xl.clone(),
            temperature_k: hot,
        },
    ];
    let thermal = solve_tet_thermal::<CpuRuntime>(
        &client,
        &TetThermalProblem::new(&mesh, &steel, &fixed),
        DType::F64,
        &opts,
    )?;

    // 1. Axially restrained at both ends, laterally free.
    let restrained = sliding_supports(&mesh, Some(length));
    let res = solve_tet_thermoelastic::<CpuRuntime>(
        &client,
        &TetStructuralProblem::new(&mesh, &mat, &restrained),
        &thermal.temperatures_k,
        ref_k,
        &config,
        &opts,
    )?;
    let exact_sigma_x = -steel.elastic_modulus_pa * cte * delta_t;
    for (ei, s) in res.element_stress_pa.iter().enumerate() {
        let rel_err = ((s[0] - exact_sigma_x) / exact_sigma_x).abs();
        assert!(
            rel_err < 1e-5,
            "element {ei} axial stress {} Pa vs {exact_sigma_x} Pa (rel_err={rel_err:.3e})",
            s[0]
        );
        // Reference: 1e-4 MPa -> 100 Pa.
        assert!(s[1].abs() < 100.0 && s[2].abs() < 100.0, "lateral {s:?}");
    }
    for eps in &res.element_thermal_strain {
        assert!(((eps[0] - cte * delta_t) / (cte * delta_t)).abs() < 1e-9);
    }

    // 2. Free axially: end displacement alpha dT L, no mechanical stress.
    let free = sliding_supports(&mesh, None);
    let res_free = solve_tet_thermoelastic::<CpuRuntime>(
        &client,
        &TetStructuralProblem::new(&mesh, &mat, &free),
        &thermal.temperatures_k,
        ref_k,
        &config,
        &opts,
    )?;
    let exact_dl = cte * delta_t * length;
    for &ni in &xl {
        let ux = res_free.displacements_m[ni][0];
        let rel_err = ((ux - exact_dl) / exact_dl).abs();
        assert!(rel_err < 1e-5, "node {ni}: {ux} m vs {exact_dl} m");
    }
    // Reference: 1e-4 MPa -> 100 Pa.
    assert!(
        res_free.max_von_mises_pa < 100.0,
        "{}",
        res_free.max_von_mises_pa
    );
    Ok(())
}

#[test]
fn free_block_expands_without_stress() -> TestResult {
    let client = cpu();
    let side = 0.02;
    let cte = 1.2e-5;
    let delta_t = 80.0;
    let ref_k = 293.15;
    let steel = SolidMaterial::steel();
    let mat = ThermoelasticMaterial::new(steel, cte)?;
    let sigma_scale = steel.elastic_modulus_pa * cte * delta_t;
    for quadratic in [false, true] {
        let mesh = box_mesh_order([side; 3], [2, 2, 2], quadratic)?;
        let supports = three_two_one(&mesh, side);
        let temps = vec![ref_k + delta_t; mesh.node_count()];
        let sol = solve_tet_thermoelastic::<CpuRuntime>(
            &client,
            &TetStructuralProblem::new(&mesh, &mat, &supports),
            &temps,
            ref_k,
            &tight(),
            &SolveOptions::new(),
        )?;
        // Unrestrained expansion: u = alpha dT x, strain alpha dT, zero stress.
        let tol_u = 1e-6 * cte * delta_t * side;
        for (p, u) in mesh.nodes.iter().zip(&sol.displacements_m) {
            for (&ud, &pd) in u.iter().zip(p.iter()) {
                assert!(
                    (ud - cte * delta_t * pd).abs() < tol_u,
                    "quadratic={quadratic} {p:?}: {u:?}"
                );
            }
        }
        assert!(
            sol.max_von_mises_pa < 1e-6 * sigma_scale,
            "{}",
            sol.max_von_mises_pa
        );
        for eps in &sol.element_thermal_strain {
            assert!((eps[0] - cte * delta_t).abs() < 1e-12 && eps[3] == 0.0);
        }
        assert!(sol.reaction_balance_residual < 1e-6 * sigma_scale * side * side);
    }
    Ok(())
}

#[test]
fn tet10_free_block_with_linear_temperature_has_no_stress() -> TestResult {
    let client = cpu();
    let side = 0.02;
    let cte = 1.2e-5;
    let steel = SolidMaterial::steel();
    let mat = ThermoelasticMaterial::new(steel, cte)?;
    let mesh = box_mesh_order([side; 3], [2, 2, 2], true)?;
    let (t0, t1) = (300.0, 400.0);
    let fixed = [
        FixedTemperature {
            nodes: nodes_where(&mesh, |p| p[0].abs() < EPS),
            temperature_k: t0,
        },
        FixedTemperature {
            nodes: nodes_where(&mesh, |p| (p[0] - side).abs() < EPS),
            temperature_k: t1,
        },
    ];
    let thermal = solve_tet_thermal::<CpuRuntime>(
        &client,
        &TetThermalProblem::new(&mesh, &steel, &fixed),
        DType::F64,
        &SolveOptions::new(),
    )?;
    // A linear temperature field is compatible: u_x = a(x^2 - y^2 - z^2)/2, u_y = a x y,
    // u_z = a x z with a = alpha dT/dx is quadratic, so Tet10 reproduces it with zero stress.
    let supports = three_two_one(&mesh, side);
    let sol = solve_tet_thermoelastic::<CpuRuntime>(
        &client,
        &TetStructuralProblem::new(&mesh, &mat, &supports),
        &thermal.temperatures_k,
        t0,
        &tight(),
        &SolveOptions::new(),
    )?;
    let sigma_scale = steel.elastic_modulus_pa * cte * (t1 - t0);
    assert!(
        sol.max_von_mises_pa < 1e-6 * sigma_scale,
        "{}",
        sol.max_von_mises_pa
    );
    Ok(())
}

#[test]
fn fully_restrained_block_matches_hydrostatic_thermal_stress() -> TestResult {
    let client = cpu();
    let side = 0.02;
    let cte = 1.2e-5;
    let delta_t = 50.0;
    let ref_k = 293.15;
    let steel = SolidMaterial::steel();
    let mat = ThermoelasticMaterial::new(steel, cte)?;
    // 3D full restraint: sigma_ii = -E alpha dT / (1 - 2 nu), no shear.
    let exact = -steel.elastic_modulus_pa * cte * delta_t / (1.0 - 2.0 * steel.poisson_ratio);
    for quadratic in [false, true] {
        let mesh = box_mesh_order([side; 3], [2, 2, 2], quadratic)?;
        let supports = clamp_boundary(&mesh, side);
        let temps = vec![ref_k + delta_t; mesh.node_count()];
        let sol = solve_tet_thermoelastic::<CpuRuntime>(
            &client,
            &TetStructuralProblem::new(&mesh, &mat, &supports),
            &temps,
            ref_k,
            &tight(),
            &SolveOptions::new(),
        )?;
        for s in sol.element_stress_pa.iter().chain(&sol.nodal_stress_pa) {
            for (k, &v) in s.iter().enumerate() {
                if k < 3 {
                    assert!(
                        ((v - exact) / exact).abs() < 1e-6,
                        "quadratic={quadratic} {s:?}"
                    );
                } else {
                    assert!(v.abs() < 1e-6 * exact.abs(), "quadratic={quadratic} {s:?}");
                }
            }
        }
        assert!(sol.max_displacement_m < 1e-6 * cte * delta_t * side);
        let force_scale = exact.abs() * side * side;
        assert!(
            sol.total_reaction_n
                .iter()
                .all(|r| r.abs() < 1e-6 * force_scale),
            "{:?}",
            sol.total_reaction_n
        );
    }
    Ok(())
}

#[test]
fn per_element_materials_give_their_own_restrained_stress() -> TestResult {
    let client = cpu();
    let side = 0.01;
    let delta_t = 40.0;
    let steel = SolidMaterial::steel();
    // Aluminium-like second material: E = 70 GPa, nu = 0.33, alpha = 23e-6 1/K.
    let aluminium = SolidMaterial {
        elastic_modulus_pa: 70.0e9,
        poisson_ratio: 0.33,
        density_kg_m3: 2700.0,
        thermal_conductivity_w_mk: 167.0,
    };
    let table = [
        ThermoelasticMaterial::new(steel, 12e-6)?,
        ThermoelasticMaterial::new(aluminium, 23e-6)?,
    ];
    // One cell: every node lies on the clamped boundary, so u = 0 exactly.
    let mesh = box_mesh_order([side; 3], [1, 1, 1], false)?;
    let ids: Vec<usize> = (0..mesh.element_count()).map(|ei| ei % 2).collect();
    let supports = clamp_boundary(&mesh, side);
    let temps = vec![300.0 + delta_t; mesh.node_count()];
    let problem = TetStructuralProblem::new(&mesh, &table[0], &supports).with_materials(
        TetMaterials::PerElement {
            materials: &table,
            element_material: &ids,
        },
    );
    let sol = solve_tet_thermoelastic::<CpuRuntime>(
        &client,
        &problem,
        &temps,
        300.0,
        &tight(),
        &SolveOptions::new(),
    )?;
    for (s, &mi) in sol.element_stress_pa.iter().zip(&ids) {
        let m = table[mi].solid();
        let exact = -m.elastic_modulus_pa * table[mi].thermal_expansion_per_k() * delta_t
            / (1.0 - 2.0 * m.poisson_ratio);
        assert!(
            ((s[0] - exact) / exact).abs() < 1e-9,
            "material {mi}: {s:?}"
        );
    }
    Ok(())
}

#[test]
fn cancellation_is_honoured() -> TestResult {
    let client = cpu();
    let steel = SolidMaterial::steel();
    let mat = ThermoelasticMaterial::new(steel, 1.2e-5)?;
    let mesh = box_mesh_order(BAR, [2, 1, 1], false)?;
    let fixed = [FixedTemperature {
        nodes: nodes_where(&mesh, |p| p[0].abs() < EPS),
        temperature_k: 300.0,
    }];
    let cancelled = SolveOptions::with_cancel(Arc::new(AtomicBool::new(true)));
    assert!(matches!(
        solve_tet_thermal::<CpuRuntime>(
            &client,
            &TetThermalProblem::new(&mesh, &steel, &fixed),
            DType::F64,
            &cancelled,
        ),
        Err(FemrError::Cancelled)
    ));
    let supports = sliding_supports(&mesh, None);
    assert!(matches!(
        solve_tet_thermoelastic::<CpuRuntime>(
            &client,
            &TetStructuralProblem::new(&mesh, &mat, &supports),
            &vec![300.0; mesh.node_count()],
            300.0,
            &tight(),
            &cancelled,
        ),
        Err(FemrError::Cancelled)
    ));
    Ok(())
}

/// Solves `problem` on the CPU in `F64` and returns the error, if any.
fn thermal_error(problem: &TetThermalProblem<'_>) -> Option<FemrError> {
    solve_tet_thermal::<CpuRuntime>(&cpu(), problem, DType::F64, &SolveOptions::new()).err()
}

#[test]
fn invalid_thermal_inputs_are_rejected() -> TestResult {
    let client = cpu();
    let opts = SolveOptions::new();
    let steel = SolidMaterial::steel();
    let length = BAR[0];
    let mesh = box_mesh_order(BAR, [2, 1, 1], false)?;
    let end_tris = face_tris_where(&mesh, |p| (p[0] - length).abs() < EPS);

    // Neither a fixed temperature nor a positive film: singular.
    let zero_film = [SurfaceConvection {
        triangles: end_tris.clone(),
        film_coefficient_w_m2k: 0.0,
        ambient_temperature_k: 300.0,
    }];
    assert!(matches!(
        thermal_error(&TetThermalProblem::new(&mesh, &steel, &[]).with_convections(&zero_film)),
        Some(FemrError::InvalidParameter(_))
    ));
    for (h, t_amb, tri) in [
        (-1.0, 300.0, end_tris.clone()),
        (f64::NAN, 300.0, end_tris.clone()),
        (10.0, f64::INFINITY, end_tris.clone()),
        (10.0, 300.0, vec![[0, 1, mesh.node_count()]]),
    ] {
        let film = [SurfaceConvection {
            triangles: tri,
            film_coefficient_w_m2k: h,
            ambient_temperature_k: t_amb,
        }];
        assert!(matches!(
            thermal_error(&TetThermalProblem::new(&mesh, &steel, &[]).with_convections(&film)),
            Some(FemrError::InvalidParameter(_))
        ));
    }

    let mat = ThermoelasticMaterial::new(steel, 1.2e-5)?;
    let supports = sliding_supports(&mesh, None);
    let problem = TetStructuralProblem::new(&mesh, &mat, &supports);
    let config = tight();
    let n = mesh.node_count();
    for (temps, reference) in [
        (vec![300.0; n - 1], 300.0),
        (vec![300.0; n + 1], 300.0),
        (vec![f64::NAN; n], 300.0),
        (vec![300.0; n], f64::NAN),
    ] {
        assert!(matches!(
            solve_tet_thermoelastic::<CpuRuntime>(
                &client, &problem, &temps, reference, &config, &opts
            ),
            Err(FemrError::InvalidParameter(_))
        ));
    }
    Ok(())
}
