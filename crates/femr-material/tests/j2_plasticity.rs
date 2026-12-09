//! Analytical verification of J2 radial-return elastoplasticity at a single material point.

use femr_material::{
    ConstitutiveModel, J2Plasticity, J2State, MaterialPointUpdate, Matrix6, Vector6,
    bond_stress_matrix, rotation_about_y, rotation_about_z, von_mises_stress,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const E: f64 = 200.0e9;
const NU: f64 = 0.3;
const SIGMA_Y: f64 = 250.0e6;
const E_T: f64 = 20.0e9;

fn bilinear() -> Result<J2Plasticity, Box<dyn std::error::Error>> {
    Ok(J2Plasticity::from_tangent_modulus(E, NU, SIGMA_Y, E_T)?)
}

/// Solves `A x = b` (5x5) by Gaussian elimination with partial pivoting.
fn solve5(mut a: [[f64; 5]; 5], mut b: [f64; 5]) -> Result<[f64; 5], Box<dyn std::error::Error>> {
    for col in 0..5 {
        let mut piv = col;
        for r in (col + 1)..5 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-300 {
            return Err("singular lateral tangent".into());
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for r in (col + 1)..5 {
            let f = a[r][col] / a[col][col];
            for c in col..5 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0_f64; 5];
    for r in (0..5).rev() {
        let s: f64 = ((r + 1)..5).map(|c| a[r][c] * x[c]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Ok(x)
}

/// Uniaxial-stress increment: prescribes `d_eps11` and solves the five remaining strain
/// increments by Newton iteration on the consistent tangent so that all other stresses vanish.
/// Returns the update and the final lateral stress residual (Pa).
fn uniaxial_step(
    model: &J2Plasticity,
    committed: &J2State,
    d_eps11: f64,
) -> Result<(MaterialPointUpdate<J2State>, f64), Box<dyn std::error::Error>> {
    let mut de: Vector6 = [d_eps11, 0.0, 0.0, 0.0, 0.0, 0.0];
    for _ in 0..30 {
        let upd = model.update(committed, &de)?;
        let r: [f64; 5] = core::array::from_fn(|k| upd.stress_pa[k + 1]);
        let res = r.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if res <= 1e-9 * SIGMA_Y {
            return Ok((upd, res));
        }
        let a: [[f64; 5]; 5] =
            core::array::from_fn(|i| core::array::from_fn(|j| upd.tangent_pa[i + 1][j + 1]));
        let dx = solve5(a, r.map(|v| -v))?;
        for k in 0..5 {
            de[k + 1] += dx[k];
        }
    }
    Err("uniaxial lateral Newton did not converge".into())
}

/// Exact 1D bilinear isotropic-hardening return map (reference solution).
fn reference_1d(sigma_n: f64, alpha_n: f64, d_eps: f64, h: f64) -> (f64, f64) {
    let sig_tr = sigma_n + E * d_eps;
    let f = sig_tr.abs() - (SIGMA_Y + h * alpha_n);
    if f <= 0.0 {
        (sig_tr, alpha_n)
    } else {
        let d_alpha = f / (E + h);
        (sig_tr - sig_tr.signum() * E * d_alpha, alpha_n + d_alpha)
    }
}

#[test]
fn uniaxial_bilinear_curve_matches_closed_form() -> TestResult {
    let model = bilinear()?;
    let eps_y = SIGMA_Y / E;
    let eps_target = 0.005;
    let steps = 10;
    let mut state = model.initial_state();
    let mut eps = 0.0;
    for _ in 0..steps {
        let d = eps_target / steps as f64;
        let (upd, res) = uniaxial_step(&model, &state, d)?;
        assert!(res < 1e-6 * SIGMA_Y);
        state = upd.state;
        eps += d;
    }
    let sigma_exact = SIGMA_Y + E_T * (eps - eps_y);
    let alpha_exact = (eps - eps_y) * (1.0 - E_T / E);
    let vm = von_mises_stress(&state.stress_pa);
    assert!(((state.stress_pa[0] - sigma_exact) / sigma_exact).abs() < 1e-6);
    assert!(((vm - sigma_exact) / sigma_exact).abs() < 1e-6);
    assert!(((state.equivalent_plastic_strain - alpha_exact) / alpha_exact).abs() < 1e-6);
    // Plastic incompressibility.
    let tr_ep: f64 = state.plastic_strain[..3].iter().sum();
    assert!(tr_ep.abs() < 1e-12);
    Ok(())
}

#[test]
fn hardening_modulus_parameterization_gives_exact_plastic_strain() -> TestResult {
    // E = 200 GPa, sigma_y = 250 MPa, H = 25 GPa: at sigma = 350 MPa, alpha = (sigma - sigma_y) / H.
    let h = 25.0e9;
    let model = J2Plasticity::new(E, NU, SIGMA_Y, h)?;
    let sigma_target = 350.0e6;
    let alpha_target = (sigma_target - SIGMA_Y) / h;
    let eps_target = sigma_target / E + alpha_target;
    let mut state = model.initial_state();
    let steps = 8;
    for _ in 0..steps {
        let (upd, _) = uniaxial_step(&model, &state, eps_target / steps as f64)?;
        state = upd.state;
    }
    assert!(((state.stress_pa[0] - sigma_target) / sigma_target).abs() < 1e-6);
    assert!(((state.equivalent_plastic_strain - alpha_target) / alpha_target).abs() < 1e-6);
    assert!(((state.plastic_strain[0] - alpha_target) / alpha_target).abs() < 1e-6);

    // Tangent-modulus parameterization with E_t = E H / (E + H) is the same material.
    let from_et = J2Plasticity::from_tangent_modulus(E, NU, SIGMA_Y, model.tangent_modulus_pa())?;
    assert!(((from_et.hardening_modulus_pa() - h) / h).abs() < 1e-12);
    Ok(())
}

#[test]
fn uniaxial_loading_unloading_hysteresis_matches_1d_return_map() -> TestResult {
    let model = bilinear()?;
    let h = model.hardening_modulus_pa();
    let eps_y = SIGMA_Y / E;

    // Yield point: elastic just below eps_y, plastic with slope E_t just above it.
    let (below, _) = uniaxial_step(&model, &model.initial_state(), 0.999 * eps_y)?;
    assert!(((below.stress_pa[0] - 0.999 * SIGMA_Y) / SIGMA_Y).abs() < 1e-9);
    assert_eq!(below.state.equivalent_plastic_strain, 0.0);
    let (above, _) = uniaxial_step(&model, &model.initial_state(), 1.001 * eps_y)?;
    let sigma_above = SIGMA_Y + E_T * 0.001 * eps_y;
    assert!(((above.stress_pa[0] - sigma_above) / SIGMA_Y).abs() < 1e-9);
    assert!(above.state.equivalent_plastic_strain > 0.0);

    // Path: 0 -> +0.005 -> -0.005 -> +0.003 in 0.00025 increments.
    let path = [0.005_f64, -0.005, 0.003];
    let de_mag = 0.00025;
    let mut state = model.initial_state();
    let (mut sig_ref, mut alpha_ref) = (0.0_f64, 0.0_f64);
    let mut eps = 0.0_f64;
    let mut max_err = 0.0_f64;
    let mut max_res = 0.0_f64;
    let mut reverse_yield_checked = false;
    for &target in &path {
        let n = ((target - eps).abs() / de_mag).round() as usize;
        let d = (target - eps) / n as f64;
        let mut prev_plastic = false;
        for _ in 0..n {
            let (upd, res) = uniaxial_step(&model, &state, d)?;
            let (s_ref, a_ref) = reference_1d(sig_ref, alpha_ref, d, h);
            max_res = max_res.max(res);
            max_err = max_err.max((upd.stress_pa[0] - s_ref).abs() / SIGMA_Y);
            max_err = max_err.max((upd.state.equivalent_plastic_strain - a_ref).abs());

            let plastic = a_ref > alpha_ref;
            let slope = (upd.stress_pa[0] - state.stress_pa[0]) / d;
            if !plastic {
                // Elastic (un)loading slope is exactly E.
                assert!(((slope - E) / E).abs() < 1e-6, "elastic slope {slope}");
            } else if prev_plastic {
                // Fully plastic step: hardening slope is exactly E_t.
                assert!(((slope - E_T) / E_T).abs() < 1e-6, "plastic slope {slope}");
            } else if d < 0.0 {
                // First reverse-yield step: isotropic hardening puts reverse yield at
                // -(sigma_y + H alpha_n).
                let reverse_yield = -(SIGMA_Y + h * alpha_ref);
                let elastic_part = (reverse_yield - sig_ref) / E;
                let expected = reverse_yield + E_T * (d - elastic_part);
                assert!(((upd.stress_pa[0] - expected) / SIGMA_Y).abs() < 1e-6);
                reverse_yield_checked = true;
            }
            prev_plastic = plastic;
            sig_ref = s_ref;
            alpha_ref = a_ref;
            state = upd.state;
            eps += d;
        }
    }
    assert!(reverse_yield_checked);
    assert!(max_res < 1e-6 * SIGMA_Y, "lateral residual {max_res}");
    assert!(max_err < 1e-6, "hysteresis error {max_err}");
    let q = von_mises_stress(&state.stress_pa);
    assert!(q <= model.current_yield_stress_pa(state.equivalent_plastic_strain) * (1.0 + 1e-9));
    Ok(())
}

fn finite_difference_tangent(
    model: &J2Plasticity,
    state: &J2State,
    de: &Vector6,
    h: f64,
) -> Result<Matrix6, Box<dyn std::error::Error>> {
    let mut fd = [[0.0_f64; 6]; 6];
    for q in 0..6 {
        let mut plus = *de;
        let mut minus = *de;
        plus[q] += h;
        minus[q] -= h;
        let sp = model.update(state, &plus)?.stress_pa;
        let sm = model.update(state, &minus)?.stress_pa;
        for p in 0..6 {
            fd[p][q] = (sp[p] - sm[p]) / (2.0 * h);
        }
    }
    Ok(fd)
}

#[test]
fn consistent_tangent_matches_finite_difference() -> TestResult {
    for model in [bilinear()?, J2Plasticity::new(E, NU, SIGMA_Y, 0.0)?] {
        // Pre-strain plastically, then take a multiaxial plastic increment.
        let pre: Vector6 = [0.002, -0.0004, -0.0006, 0.0012, -0.0005, 0.0008];
        let committed = model.update(&model.initial_state(), &pre)?.state;
        assert!(committed.equivalent_plastic_strain > 0.0);
        // Mostly proportional to the pre-strain (continued plastic loading) plus a
        // non-proportional perturbation.
        let de: Vector6 = [0.00065, -0.00009, -0.00022, 0.00038, -0.00018, 0.00025];
        let upd = model.update(&committed, &de)?;
        assert!(upd.state.equivalent_plastic_strain > committed.equivalent_plastic_strain);
        let fd = finite_difference_tangent(&model, &committed, &de, 1e-9)?;
        let scale = upd
            .tangent_pa
            .iter()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        for p in 0..6 {
            for q in 0..6 {
                let err = (upd.tangent_pa[p][q] - fd[p][q]).abs() / scale;
                assert!(err < 1e-6, "tangent[{p}][{q}] rel err {err:.3e}");
                assert!((upd.tangent_pa[p][q] - upd.tangent_pa[q][p]).abs() / scale < 1e-12);
            }
        }

        // Elastic unloading returns the elastic stiffness.
        let back = de.map(|v| -0.1 * v);
        let unload = model.update(&upd.state, &back)?;
        assert_eq!(unload.tangent_pa, model.elastic_stiffness());
    }
    Ok(())
}

fn voigt_strain_to_tensor(e: &Vector6) -> [[f64; 3]; 3] {
    [
        [e[0], 0.5 * e[3], 0.5 * e[5]],
        [0.5 * e[3], e[1], 0.5 * e[4]],
        [0.5 * e[5], 0.5 * e[4], e[2]],
    ]
}

fn rotate_strain(q: &[[f64; 3]; 3], e: &Vector6) -> Vector6 {
    let t = voigt_strain_to_tensor(e);
    let r: [[f64; 3]; 3] = core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            (0..3)
                .flat_map(|k| (0..3).map(move |l| (k, l)))
                .map(|(k, l)| q[i][k] * t[k][l] * q[j][l])
                .sum()
        })
    });
    [
        r[0][0],
        r[1][1],
        r[2][2],
        2.0 * r[0][1],
        2.0 * r[1][2],
        2.0 * r[0][2],
    ]
}

fn mat_vec(m: &Matrix6, v: &Vector6) -> Vector6 {
    core::array::from_fn(|i| (0..6).map(|j| m[i][j] * v[j]).sum())
}

#[test]
fn return_mapping_is_objective_under_rigid_rotation() -> TestResult {
    let model = bilinear()?;
    let a = rotation_about_z(0.7);
    let b = rotation_about_y(-0.4);
    let q: [[f64; 3]; 3] =
        core::array::from_fn(|i| core::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()));
    let m = bond_stress_matrix(&q);
    let de: Vector6 = [0.003, -0.001, 0.0005, 0.002, -0.0015, 0.0007];
    let base = model.update(&model.initial_state(), &de)?;
    let rot = model.update(&model.initial_state(), &rotate_strain(&q, &de))?;
    assert!(base.state.equivalent_plastic_strain > 0.0);

    let expected_stress = mat_vec(&m, &base.stress_pa);
    for k in 0..6 {
        assert!((rot.stress_pa[k] - expected_stress[k]).abs() < 1e-6 * SIGMA_Y);
    }
    assert!(
        (rot.state.equivalent_plastic_strain - base.state.equivalent_plastic_strain).abs() < 1e-14
    );
    // Tangent rotates as M D M^T.
    let scale = base
        .tangent_pa
        .iter()
        .flatten()
        .fold(0.0_f64, |a, v| a.max(v.abs()));
    for i in 0..6 {
        for j in 0..6 {
            let mdm: f64 = (0..6)
                .flat_map(|k| (0..6).map(move |l| (k, l)))
                .map(|(k, l)| m[i][k] * base.tangent_pa[k][l] * m[j][l])
                .sum();
            assert!((rot.tangent_pa[i][j] - mdm).abs() / scale < 1e-10);
        }
    }
    Ok(())
}

#[test]
fn rejects_invalid_parameters() {
    assert!(J2Plasticity::new(E, NU, 0.0, 1.0e9).is_err());
    assert!(J2Plasticity::new(E, NU, SIGMA_Y, -1.0).is_err());
    assert!(J2Plasticity::new(E, 0.5, SIGMA_Y, 1.0e9).is_err());
    assert!(J2Plasticity::from_tangent_modulus(E, NU, SIGMA_Y, E).is_err());
    let Ok(model) = bilinear() else {
        return;
    };
    assert!(
        model
            .update(&model.initial_state(), &[f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0])
            .is_err()
    );
}

#[test]
fn repeated_update_is_identical_and_construction_validates() -> TestResult {
    let model = bilinear()?;
    let pre: Vector6 = [0.002, -0.0004, -0.0006, 0.0012, -0.0005, 0.0008];
    let committed = model.update(&model.initial_state(), &pre)?.state;
    let de: Vector6 = [0.00065, -0.00009, -0.00022, 0.00038, -0.00018, 0.00025];
    let first = model.update(&committed, &de)?;
    for _ in 0..3 {
        assert_eq!(model.update(&committed, &de)?, first);
    }

    // Invalid parameters fail when the material is built, never at update time.
    assert!(J2Plasticity::new(f64::NAN, NU, SIGMA_Y, 1.0e9).is_err());
    assert!(J2Plasticity::new(E, -1.0, SIGMA_Y, 1.0e9).is_err());
    assert!(J2Plasticity::new(E, NU, f64::INFINITY, 1.0e9).is_err());
    assert!(J2Plasticity::new(E, NU, SIGMA_Y, f64::NAN).is_err());
    assert!(J2Plasticity::from_tangent_modulus(E, 0.5, SIGMA_Y, E_T).is_err());
    assert!(J2Plasticity::from_tangent_modulus(-E, NU, SIGMA_Y, E_T).is_err());
    Ok(())
}
