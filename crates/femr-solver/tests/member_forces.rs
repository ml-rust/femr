//! Beam post-processing sign-convention gates: simply supported UDL, cantilever tip load,
//! `dM/dx = V`, axial tension, self-weight, closed-form span moment peaks, and chord drift.

use femr_core::{
    BeamDistributedLoad, BeamSection, DofMask, Element, ElementId, ElementKind, FemrError,
    LoadCase, LoadCaseId, Material, MaterialId, NodalLoad, Node, NodeId, Section, SectionId,
    StructuralModel,
};
use femr_solver::{SolverConfig, StaticSolution, max_abs_span_moment, solve_static_cpu};

fn beam_model(
    section: BeamSection,
    nodes: &[(u32, [f64; 3], DofMask)],
    elements: &[(u32, u32, u32)],
) -> Result<StructuralModel, FemrError> {
    let mut model = StructuralModel::new();
    model.add_material(Material::steel_s355(MaterialId(1)))?;
    model.add_section(Section::beam(SectionId(1), "Rect", section)?)?;
    for &(id, coords, mask) in nodes {
        model.add_node(Node::with_restraint(NodeId(id), coords, mask))?;
    }
    for &(eid, n0, n1) in elements {
        model.add_element(Element::new(
            ElementId(eid),
            ElementKind::Beam2 {
                nodes: [NodeId(n0), NodeId(n1)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;
    }
    Ok(model)
}

const fn mask(ux: bool, uy: bool, uz: bool, rx: bool) -> DofMask {
    DofMask {
        ux,
        uy,
        uz,
        rx,
        ry: false,
        rz: false,
    }
}

/// Two-element simply supported `+X` span of `span_m` (pin at 0, roller at `L`).
fn simply_supported(span_m: f64) -> Result<StructuralModel, FemrError> {
    beam_model(
        BeamSection::rectangular(0.30, 0.50)?,
        &[
            (1, [0.0, 0.0, 0.0], mask(true, true, true, true)),
            (2, [0.5 * span_m, 0.0, 0.0], DofMask::default()),
            (3, [span_m, 0.0, 0.0], mask(false, true, true, false)),
        ],
        &[(1, 1, 2), (2, 2, 3)],
    )
}

fn assert_dm_dx_equals_v(
    sol: &StaticSolution,
    model: &StructuralModel,
    lc: &LoadCase,
    element: ElementId,
    x_m: f64,
) -> Result<(), FemrError> {
    let h = 1.0e-4_f64;
    let mid = sol.beam_station_forces(model, lc, element, x_m)?;
    let lo = sol.beam_station_forces(model, lc, element, x_m - h)?;
    let hi = sol.beam_station_forces(model, lc, element, x_m + h)?;
    let dmy_dx = (hi.moment_y_nm - lo.moment_y_nm) / (2.0 * h);
    let dmz_dx = (hi.moment_z_nm - lo.moment_z_nm) / (2.0 * h);
    assert!(
        (dmy_dx - mid.shear_z_n).abs() < 1.0e-3,
        "dMy/dx ({dmy_dx}) must match Vz ({})",
        mid.shear_z_n
    );
    assert!(
        (dmz_dx - mid.shear_y_n).abs() < 1.0e-3,
        "dMz/dx ({dmz_dx}) must match Vy ({})",
        mid.shear_y_n
    );
    Ok(())
}

#[test]
fn simply_supported_udl_shear_sagging_moment_and_derivative() -> Result<(), FemrError> {
    let span_m = 6.0_f64;
    let half_span = 0.5 * span_m;
    let w_n_per_m = 12_000.0_f64;
    let model = simply_supported(span_m)?;

    let mut lc = LoadCase::new(LoadCaseId(1), "DownwardUDL");
    for eid in [1_u32, 2] {
        lc.beam_loads.push(BeamDistributedLoad {
            element: ElementId(eid),
            local_force_n_per_m: [0.0, 0.0, -w_n_per_m],
        });
    }
    let sol = solve_static_cpu(&model, &lc, &SolverConfig::default())?;
    assert!(sol.equilibrium_residual < 1.0e-7);

    let s0 = sol.beam_station_forces(&model, &lc, ElementId(1), 0.0)?;
    let s_mid_left = sol.beam_station_forces(&model, &lc, ElementId(1), half_span)?;
    let s_mid_right = sol.beam_station_forces(&model, &lc, ElementId(2), 0.0)?;
    let s_l = sol.beam_station_forces(&model, &lc, ElementId(2), half_span)?;

    let v_expected = 0.5 * w_n_per_m * span_m;
    let m_expected = w_n_per_m * span_m * span_m / 8.0;

    assert!(
        s0.shear_z_n > 0.0,
        "left support shear V(0) must be positive"
    );
    assert!(
        s_l.shear_z_n < 0.0,
        "right support shear V(L) must be negative"
    );
    assert!((s0.shear_z_n - v_expected).abs() / v_expected < 1.0e-9);
    assert!((s_l.shear_z_n + v_expected).abs() / v_expected < 1.0e-9);
    assert!(s_mid_left.shear_z_n.abs() < 1.0e-6);
    assert!(s_mid_right.shear_z_n.abs() < 1.0e-6);

    assert!(
        s_mid_left.moment_y_nm > 0.0,
        "midspan sagging moment must be positive"
    );
    assert!((s_mid_left.moment_y_nm - m_expected).abs() / m_expected < 1.0e-9);
    assert!((s_mid_right.moment_y_nm - m_expected).abs() / m_expected < 1.0e-9);
    assert!(s0.moment_y_nm.abs() < 1.0e-6);
    assert!(s_l.moment_y_nm.abs() < 1.0e-6);

    for frac in [0.25_f64, 0.50, 0.75] {
        assert_dm_dx_equals_v(&sol, &model, &lc, ElementId(1), frac * half_span)?;
        assert_dm_dx_equals_v(&sol, &model, &lc, ElementId(2), frac * half_span)?;
    }

    // Each half-span peaks at its midspan end: |M| = wL^2/8.
    for eid in [1_u32, 2] {
        let peaks = sol.beam_span_moments(&model, &lc, ElementId(eid))?;
        assert!((peaks.moment_y_max_abs_nm - m_expected).abs() / m_expected < 1.0e-9);
        assert!(peaks.moment_z_max_abs_nm < 1.0e-6);
    }
    Ok(())
}

#[test]
fn single_element_udl_span_peak_uses_interior_critical_point() -> Result<(), FemrError> {
    let span_m = 6.0_f64;
    let w_n_per_m = 12_000.0_f64;
    let model = beam_model(
        BeamSection::rectangular(0.30, 0.50)?,
        &[
            (1, [0.0, 0.0, 0.0], mask(true, true, true, true)),
            (2, [span_m, 0.0, 0.0], mask(false, true, true, false)),
        ],
        &[(1, 1, 2)],
    )?;
    let mut lc = LoadCase::new(LoadCaseId(1), "UDL");
    lc.beam_loads.push(BeamDistributedLoad {
        element: ElementId(1),
        local_force_n_per_m: [0.0, 0.0, -w_n_per_m],
    });
    let sol = solve_static_cpu(&model, &lc, &SolverConfig::default())?;

    let m_expected = w_n_per_m * span_m * span_m / 8.0;
    let peaks = sol.beam_span_moments(&model, &lc, ElementId(1))?;
    assert!((peaks.moment_y_max_abs_nm - m_expected).abs() / m_expected < 1.0e-9);

    let f = sol.beam_end_force(ElementId(1))?;
    let app = app_max_span_moment(f[4], f[10], f[2], -w_n_per_m, span_m);
    assert!((peaks.moment_y_max_abs_nm - app).abs() <= 1.0e-12 * app);
    Ok(())
}

#[test]
fn cantilever_tip_load_hogging_moment_and_constant_shear() -> Result<(), FemrError> {
    let length_m = 4.0_f64;
    let tip_load_n = 15_000.0_f64;
    let model = beam_model(
        BeamSection::rectangular(0.25, 0.40)?,
        &[
            (1, [0.0, 0.0, 0.0], DofMask::fixed()),
            (2, [length_m, 0.0, 0.0], DofMask::default()),
        ],
        &[(1, 1, 2)],
    )?;
    let mut lc = LoadCase::new(LoadCaseId(1), "TipLoad");
    lc.nodal_loads.push(NodalLoad {
        node: NodeId(2),
        forces_nm: [0.0, 0.0, -tip_load_n, 0.0, 0.0, 0.0],
    });
    let sol = solve_static_cpu(&model, &lc, &SolverConfig::default())?;
    assert!(sol.equilibrium_residual < 1.0e-7);

    let s0 = sol.beam_station_forces(&model, &lc, ElementId(1), 0.0)?;
    let s_mid = sol.beam_station_forces(&model, &lc, ElementId(1), 0.5 * length_m)?;
    let s_tip = sol.beam_station_forces(&model, &lc, ElementId(1), length_m)?;

    let m_root_expected = -tip_load_n * length_m;
    assert!(
        s0.moment_y_nm < 0.0,
        "cantilever root moment must be hogging"
    );
    assert!((s0.moment_y_nm - m_root_expected).abs() / m_root_expected.abs() < 1.0e-9);
    assert!(s_mid.moment_y_nm < 0.0);
    assert!((s_mid.moment_y_nm - 0.5 * m_root_expected).abs() / m_root_expected.abs() < 1.0e-9);
    assert!(s_tip.moment_y_nm.abs() < 1.0e-6);

    for s in [s0, s_mid, s_tip] {
        assert!((s.shear_z_n - tip_load_n).abs() / tip_load_n < 1.0e-9);
    }
    assert_dm_dx_equals_v(&sol, &model, &lc, ElementId(1), 2.0)?;

    let peaks = sol.beam_span_moments(&model, &lc, ElementId(1))?;
    assert!(
        (peaks.moment_y_max_abs_nm - m_root_expected.abs()).abs() / m_root_expected.abs() < 1.0e-9
    );

    assert!(matches!(
        sol.beam_station_forces(&model, &lc, ElementId(1), 1.01 * length_m),
        Err(FemrError::InvalidParameter(_))
    ));
    Ok(())
}

#[test]
fn weak_axis_udl_moment_z_sagging_and_derivative() -> Result<(), FemrError> {
    let span_m = 5.0_f64;
    let w_n_per_m = 8_000.0_f64;
    let model = beam_model(
        BeamSection::rectangular(0.30, 0.50)?,
        &[
            (1, [0.0, 0.0, 0.0], mask(true, true, true, true)),
            (2, [span_m, 0.0, 0.0], mask(false, true, true, false)),
        ],
        &[(1, 1, 2)],
    )?;
    let mut lc = LoadCase::new(LoadCaseId(1), "LateralUDL");
    lc.beam_loads.push(BeamDistributedLoad {
        element: ElementId(1),
        local_force_n_per_m: [0.0, -w_n_per_m, 0.0],
    });
    let sol = solve_static_cpu(&model, &lc, &SolverConfig::default())?;

    let v_expected = 0.5 * w_n_per_m * span_m;
    let m_expected = w_n_per_m * span_m * span_m / 8.0;
    let s0 = sol.beam_station_forces(&model, &lc, ElementId(1), 0.0)?;
    let s_mid = sol.beam_station_forces(&model, &lc, ElementId(1), 0.5 * span_m)?;
    assert!((s0.shear_y_n - v_expected).abs() / v_expected < 1.0e-9);
    assert!(
        s_mid.moment_z_nm > 0.0,
        "load along -y must sag (tension on -y face)"
    );
    assert!((s_mid.moment_z_nm - m_expected).abs() / m_expected < 1.0e-9);
    for frac in [0.25_f64, 0.50, 0.75] {
        assert_dm_dx_equals_v(&sol, &model, &lc, ElementId(1), frac * span_m)?;
    }

    let peaks = sol.beam_span_moments(&model, &lc, ElementId(1))?;
    assert!((peaks.moment_z_max_abs_nm - m_expected).abs() / m_expected < 1.0e-9);
    Ok(())
}

#[test]
fn axial_tension_positive_and_self_weight_included() -> Result<(), FemrError> {
    let length_m = 3.0_f64;
    let force_n = 250_000.0_f64;
    let model = beam_model(
        BeamSection::rectangular(0.20, 0.20)?,
        &[
            (1, [0.0, 0.0, 0.0], DofMask::fixed()),
            (2, [length_m, 0.0, 0.0], DofMask::default()),
        ],
        &[(1, 1, 2)],
    )?;
    let mut lc = LoadCase::new(LoadCaseId(1), "Axial");
    lc.nodal_loads.push(NodalLoad {
        node: NodeId(2),
        forces_nm: [force_n, 0.0, 0.0, 0.0, 0.0, 0.0],
    });
    let sol = solve_static_cpu(&model, &lc, &SolverConfig::default())?;
    let s0 = sol.beam_station_forces(&model, &lc, ElementId(1), 0.0)?;
    assert!(s0.axial_n > 0.0, "axial tension must be positive");
    assert!((s0.axial_n - force_n).abs() / force_n < 1.0e-9);

    lc.nodal_loads[0].forces_nm[0] = -force_n;
    let sol_c = solve_static_cpu(&model, &lc, &SolverConfig::default())?;
    let c0 = sol_c.beam_station_forces(&model, &lc, ElementId(1), 0.0)?;
    assert!((c0.axial_n + force_n).abs() / force_n < 1.0e-9);

    // Self-weight cantilever: root moment -w L^2 / 2 with w = rho A g.
    let mut lc_g = LoadCase::new(LoadCaseId(2), "SelfWeight");
    lc_g.gravity_m_s2 = Some([0.0, 0.0, -9.80665]);
    let sol_g = solve_static_cpu(&model, &lc_g, &SolverConfig::default())?;
    let w = 7850.0 * 0.04 * 9.80665;
    let q = femr_solver::beam_local_distributed_load(&model, &lc_g, ElementId(1))?;
    assert!((q[2] + w).abs() / w < 1.0e-9);
    let g0 = sol_g.beam_station_forces(&model, &lc_g, ElementId(1), 0.0)?;
    let root = -0.5 * w * length_m * length_m;
    assert!((g0.moment_y_nm - root).abs() / root.abs() < 1.0e-9);
    assert!((g0.shear_z_n - w * length_m).abs() / (w * length_m) < 1.0e-9);
    Ok(())
}

/// Reference copy of the application's span-moment scan (parity oracle).
fn app_max_span_moment(m1: f64, m2: f64, shear_slope: f64, q_load: f64, length_m: f64) -> f64 {
    let eval = |x: f64| -> f64 { (m1 + shear_slope * x + 0.5 * q_load * x * x).abs() };
    let mut best = m1.abs().max(m2.abs()).max(eval(length_m));
    if q_load.abs() > 1.0e-12 {
        let x_crit = -shear_slope / q_load;
        if x_crit > 0.0 && x_crit < length_m {
            best = best.max(eval(x_crit));
        }
    }
    best
}

#[test]
fn max_abs_span_moment_matches_application_scan() -> Result<(), FemrError> {
    let cases = [
        (0.0, 0.0, 36_000.0, -12_000.0, 6.0),
        (-50_000.0, 20_000.0, 30_000.0, -10_000.0, 7.5),
        (10_000.0, -80_000.0, -5_000.0, 0.0, 4.0),
        (0.0, 0.0, 1_000.0, 1.0e-13, 3.0),
        (25_000.0, 25_000.0, 100.0, 40_000.0, 2.0),
    ];
    for (m1, m2, v, q, l) in cases {
        let ours = max_abs_span_moment(m1, m2, v, q, l)?;
        let app = app_max_span_moment(m1, m2, v, q, l);
        assert!(
            (ours - app).abs() <= 1.0e-12 * app.abs().max(1.0),
            "ours {ours} != app {app}"
        );
    }
    assert!(matches!(
        max_abs_span_moment(0.0, 0.0, 0.0, 0.0, 0.0),
        Err(FemrError::InvalidParameter(_))
    ));
    Ok(())
}

#[test]
fn member_chord_drift_ratio_column_and_horizontal_member() -> Result<(), FemrError> {
    let height_m = 3.0_f64;
    let model = beam_model(
        BeamSection::rectangular(0.40, 0.40)?,
        &[
            (1, [0.0, 0.0, 0.0], DofMask::fixed()),
            (2, [0.0, 0.0, height_m], DofMask::default()),
            (3, [4.0, 0.0, height_m], DofMask::default()),
        ],
        &[(1, 1, 2), (2, 2, 3)],
    )?;
    let mut lc = LoadCase::new(LoadCaseId(1), "Lateral");
    lc.nodal_loads.push(NodalLoad {
        node: NodeId(2),
        forces_nm: [20_000.0, 10_000.0, 0.0, 0.0, 0.0, 0.0],
    });
    let sol = solve_static_cpu(&model, &lc, &SolverConfig::default())?;

    let u2 = sol.displacement(NodeId(2))?;
    let u3 = sol.displacement(NodeId(3))?;
    let column = sol.member_chord_drift_ratio(&model, NodeId(1), NodeId(2))?;
    assert!(column > 0.0);
    assert!((column - u2[0].hypot(u2[1]) / height_m).abs() < 1.0e-15);

    // |dz| <= 1 mm falls back to the chord length (4 m).
    let beam = sol.member_chord_drift_ratio(&model, NodeId(2), NodeId(3))?;
    assert!((beam - (u3[0] - u2[0]).hypot(u3[1] - u2[1]) / 4.0).abs() < 1.0e-15);

    assert!(matches!(
        sol.member_chord_drift_ratio(&model, NodeId(2), NodeId(2)),
        Err(FemrError::DegenerateGeometry(_))
    ));
    Ok(())
}

#[test]
fn beam_span_envelope_simply_supported_udl() -> Result<(), FemrError> {
    let span_m = 6.0_f64;
    let w_n_per_m = 12_000.0_f64;
    let model = beam_model(
        BeamSection::rectangular(0.30, 0.50)?,
        &[
            (1, [0.0, 0.0, 0.0], mask(true, true, true, true)),
            (2, [span_m, 0.0, 0.0], mask(false, true, true, false)),
        ],
        &[(1, 1, 2)],
    )?;
    let mut lc = LoadCase::new(LoadCaseId(1), "UDL");
    lc.beam_loads.push(BeamDistributedLoad {
        element: ElementId(1),
        local_force_n_per_m: [0.0, 0.0, -w_n_per_m],
    });
    let sol = solve_static_cpu(&model, &lc, &SolverConfig::default())?;

    let m_expected = w_n_per_m * span_m * span_m / 8.0;
    let v_expected = 0.5 * w_n_per_m * span_m;
    let env = sol.beam_span_envelope(&model, &lc, ElementId(1))?;
    let peaks = sol.beam_span_moments(&model, &lc, ElementId(1))?;

    assert!((env.moment_y_max_nm - m_expected).abs() / m_expected < 1.0e-9);
    assert!(env.moment_y_min_nm.abs() < 1.0e-6);
    assert!((env.shear_z_max_abs_n - v_expected).abs() / v_expected < 1.0e-9);
    assert!(env.shear_y_max_abs_n < 1.0e-6);
    assert_eq!(
        peaks.moment_y_max_abs_nm,
        env.moment_y_max_nm.abs().max(env.moment_y_min_nm.abs())
    );
    assert_eq!(
        peaks.moment_z_max_abs_nm,
        env.moment_z_max_nm.abs().max(env.moment_z_min_nm.abs())
    );
    Ok(())
}

#[test]
fn beam_span_envelope_fixed_fixed_udl_hogging_and_sagging() -> Result<(), FemrError> {
    let span_m = 6.0_f64;
    let w_n_per_m = 12_000.0_f64;
    let model = beam_model(
        BeamSection::rectangular(0.30, 0.50)?,
        &[
            (1, [0.0, 0.0, 0.0], DofMask::fixed()),
            (2, [span_m, 0.0, 0.0], DofMask::fixed()),
        ],
        &[(1, 1, 2)],
    )?;
    let mut lc = LoadCase::new(LoadCaseId(1), "FixedUDL");
    lc.beam_loads.push(BeamDistributedLoad {
        element: ElementId(1),
        local_force_n_per_m: [0.0, 0.0, -w_n_per_m],
    });
    let sol = solve_static_cpu(&model, &lc, &SolverConfig::default())?;

    let m_hog_expected = -w_n_per_m * span_m * span_m / 12.0;
    let m_sag_expected = w_n_per_m * span_m * span_m / 24.0;
    let v_expected = 0.5 * w_n_per_m * span_m;
    let env = sol.beam_span_envelope(&model, &lc, ElementId(1))?;
    let peaks = sol.beam_span_moments(&model, &lc, ElementId(1))?;

    assert!(env.moment_y_min_nm < 0.0, "support moment must be hogging");
    assert!(env.moment_y_max_nm > 0.0, "midspan moment must be sagging");
    assert!((env.moment_y_min_nm - m_hog_expected).abs() / m_hog_expected.abs() < 1.0e-9);
    assert!((env.moment_y_max_nm - m_sag_expected).abs() / m_sag_expected < 1.0e-9);
    assert!((env.shear_z_max_abs_n - v_expected).abs() / v_expected < 1.0e-9);
    assert_eq!(
        peaks.moment_y_max_abs_nm,
        env.moment_y_max_nm.abs().max(env.moment_y_min_nm.abs())
    );
    Ok(())
}
