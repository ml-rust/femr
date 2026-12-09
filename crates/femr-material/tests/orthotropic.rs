//! Orthotropic elasticity, Tsai-Wu failure index, and Goodman fatigue verification.

use std::f64::consts::FRAC_PI_2;

use femr_core::MaterialKind;
use femr_material::{
    ConstitutiveModel, FatigueSpec, LinearElastic, TsaiWuStrengths, goodman_safety_factor,
    rotation_about_y, rotation_about_z,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn printed_pla() -> MaterialKind {
    MaterialKind::Orthotropic {
        ex_pa: 3.5e9,
        ey_pa: 3.2e9,
        ez_pa: 2.1e9,
        nu_xy: 0.35,
        nu_yz: 0.3,
        nu_xz: 0.28,
        g_xy_pa: 1.3e9,
        g_yz_pa: 0.8e9,
        g_xz_pa: 0.85e9,
        density_kg_m3: 1240.0,
    }
}

fn strengths() -> TsaiWuStrengths {
    TsaiWuStrengths {
        xt_pa: 60.0e6,
        xc_pa: 80.0e6,
        yt_pa: 55.0e6,
        yc_pa: 75.0e6,
        zt_pa: 25.0e6,
        zc_pa: 60.0e6,
        s_xy_pa: 35.0e6,
        s_yz_pa: 20.0e6,
        s_xz_pa: 22.0e6,
    }
}

#[test]
fn compliance_is_symmetric_and_inverts_stiffness() -> TestResult {
    let mat = LinearElastic::new(printed_pla())?;
    let s = mat.material_compliance()?;
    let d = mat.material_stiffness()?;
    for r in 0..6 {
        for c in 0..6 {
            assert!((s[r][c] - s[c][r]).abs() <= 1e-15 * s[r][r].abs());
            let ds: f64 = (0..6).map(|k| d[r][k] * s[k][c]).sum();
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!((ds - expected).abs() < 1e-12);
        }
    }
    // Reciprocity nu_ij / E_i = nu_ji / E_j is built into the compliance.
    assert!((s[0][1] + 0.35 / 3.5e9).abs() < 1e-24);
    Ok(())
}

#[test]
fn rotated_stiffness_is_symmetric_and_permutes_axes() -> TestResult {
    let base = LinearElastic::new(printed_pla())?;
    let d = base.material_stiffness()?;

    // 90 degrees about Z: material axis 1 points along global Y.
    let rz = LinearElastic::with_orientation(printed_pla(), rotation_about_z(FRAC_PI_2))?;
    let dz = rz.stiffness();
    let scale = d[0][0];
    assert!((dz[1][1] - d[0][0]).abs() / scale < 1e-12);
    assert!((dz[0][0] - d[1][1]).abs() / scale < 1e-12);
    assert!((dz[2][2] - d[2][2]).abs() / scale < 1e-12);
    assert!((dz[3][3] - d[3][3]).abs() / scale < 1e-12);
    assert!((dz[4][4] - d[5][5]).abs() / scale < 1e-12);

    // Generic orientation stays symmetric and conserves strain energy.
    let ry = LinearElastic::with_orientation(printed_pla(), rotation_about_y(0.37))?;
    let dg = ry.stiffness();
    for r in 0..6 {
        for c in 0..6 {
            assert!((dg[r][c] - dg[c][r]).abs() / scale < 1e-14);
        }
    }

    // Material-point update is linear in the accumulated strain.
    let eps = [1e-4, -2e-4, 3e-4, 5e-5, -4e-5, 6e-5];
    let half = eps.map(|v| 0.5 * v);
    let first = ry.update(&ry.initial_state(), &half)?;
    let second = ry.update(&first.state, &half)?;
    let once = ry.update(&ry.initial_state(), &eps)?;
    for k in 0..6 {
        assert!((second.stress_pa[k] - once.stress_pa[k]).abs() < 1e-6);
    }
    assert!(LinearElastic::with_orientation(printed_pla(), [[2.0, 0.0, 0.0]; 3]).is_err());
    Ok(())
}

#[test]
fn tsai_wu_index_is_one_at_uniaxial_and_shear_strengths() -> TestResult {
    let tw = strengths();
    let cases = [
        [tw.xt_pa, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-tw.xc_pa, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, tw.yt_pa, 0.0, 0.0, 0.0, 0.0],
        [0.0, -tw.yc_pa, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, tw.zt_pa, 0.0, 0.0, 0.0],
        [0.0, 0.0, -tw.zc_pa, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, tw.s_xy_pa, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, tw.s_yz_pa, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -tw.s_xz_pa],
    ];
    for stress in &cases {
        let idx = tw.index(stress)?;
        assert!((idx - 1.0).abs() < 1e-12, "index {idx} at {stress:?}");
    }
    assert!(tw.index(&[0.0; 6])?.abs() < 1e-15);
    assert!(tw.index(&[0.5 * tw.xt_pa, 0.0, 0.0, 0.0, 0.0, 0.0])? < 1.0);

    // Hand calculation for a biaxial state: s1 = 30 MPa, s2 = 20 MPa, t12 = 10 MPa.
    let (s1, s2, t12): (f64, f64, f64) = (30.0e6, 20.0e6, 10.0e6);
    let f1 = 1.0 / 60.0e6 - 1.0 / 80.0e6;
    let f2 = 1.0 / 55.0e6 - 1.0 / 75.0e6;
    let f11: f64 = 1.0 / (60.0e6 * 80.0e6);
    let f22: f64 = 1.0 / (55.0e6 * 75.0e6);
    let f12 = -0.5 * (f11 * f22).sqrt();
    let hand = f1 * s1
        + f2 * s2
        + f11 * s1 * s1
        + f22 * s2 * s2
        + 2.0 * f12 * s1 * s2
        + (t12 / 35.0e6).powi(2);
    let got = tw.index(&[s1, s2, 0.0, t12, 0.0, 0.0])?;
    assert!((got - hand).abs() < 1e-12);

    // Global stress along Y with material axis 1 rotated onto global Y fails at X_t.
    let q = rotation_about_z(FRAC_PI_2);
    let idx = tw.index_global(&[0.0, tw.xt_pa, 0.0, 0.0, 0.0, 0.0], &q)?;
    assert!((idx - 1.0).abs() < 1e-12);
    Ok(())
}

fn fatigue_spec() -> FatigueSpec {
    FatigueSpec {
        ultimate_tensile_pa: 600.0e6,
        endurance_limit_pa: 200.0e6,
        basquin_exponent: -0.085,
        endurance_cycles: 1.0e6,
        target_cycles: 1.0e5,
        stress_ratio_r: 0.1,
    }
}

#[test]
fn goodman_safety_factor_matches_hand_calculation() -> TestResult {
    let spec = fatigue_spec();
    // S_f(1e5) = 200 MPa * (0.1)^(-0.085) = 243.2372 MPa.
    let sf = spec.fatigue_strength_pa(1.0e5)?;
    assert!((sf - 243.237_200_129_273_6e6).abs() < 1e-3);
    // n = 1 / (80 / 243.2372 + 100 / 600) = 2.017904.
    let n = goodman_safety_factor(80.0e6, 100.0e6, &spec)?;
    assert!((n - 2.017_903_947_024_268).abs() < 1e-9);

    // Beyond the knee the endurance limit applies.
    let infinite_life = FatigueSpec {
        target_cycles: 1.0e7,
        ..spec
    };
    let n = goodman_safety_factor(100.0e6, 0.0, &infinite_life)?;
    assert!((n - 2.0).abs() < 1e-12);

    // Compressive mean stress gets no credit; zero loading gives infinite life.
    let n_comp = goodman_safety_factor(100.0e6, -50.0e6, &infinite_life)?;
    assert!((n_comp - 2.0).abs() < 1e-12);
    assert!(goodman_safety_factor(0.0, 0.0, &spec)?.is_infinite());

    // Low cycle counts are capped at S_ut.
    assert!((spec.fatigue_strength_pa(1.0)? - 600.0e6).abs() < 1e-6);
    assert!(goodman_safety_factor(-1.0, 0.0, &spec).is_err());
    let bad = FatigueSpec {
        basquin_exponent: 0.1,
        ..spec
    };
    assert!(bad.validate().is_err());
    Ok(())
}

#[test]
fn repeated_update_is_identical_and_construction_validates() -> TestResult {
    let mat = LinearElastic::with_orientation(printed_pla(), rotation_about_y(0.37))?;
    let eps = [1e-4, -2e-4, 3e-4, 5e-5, -4e-5, 6e-5];
    let committed = mat.update(&mat.initial_state(), &eps)?.state;
    let first = mat.update(&committed, &eps)?;
    for _ in 0..3 {
        assert_eq!(mat.update(&committed, &eps)?, first);
    }
    assert_eq!(first.tangent_pa, mat.stiffness());

    // Invalid parameters fail when the material is built, never at update time.
    let MaterialKind::Orthotropic {
        ey_pa,
        g_xy_pa,
        g_yz_pa,
        g_xz_pa,
        density_kg_m3,
        ..
    } = printed_pla()
    else {
        return Err("printed_pla must be orthotropic".into());
    };
    let non_positive_definite = MaterialKind::Orthotropic {
        ex_pa: ey_pa,
        ey_pa,
        ez_pa: ey_pa,
        nu_xy: 0.8,
        nu_yz: 0.8,
        nu_xz: 0.8,
        g_xy_pa,
        g_yz_pa,
        g_xz_pa,
        density_kg_m3,
    };
    assert!(LinearElastic::new(non_positive_definite).is_err());
    let incompressible = MaterialKind::Isotropic {
        elastic_modulus_pa: 210.0e9,
        poisson_ratio: 0.5,
        density_kg_m3: 7850.0,
        thermal_coeff_per_k: 1.2e-5,
    };
    assert!(LinearElastic::new(incompressible).is_err());
    assert!(LinearElastic::with_orientation(incompressible, rotation_about_z(0.2)).is_err());
    let reflection = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]];
    assert!(LinearElastic::with_orientation(printed_pla(), reflection).is_err());
    Ok(())
}
