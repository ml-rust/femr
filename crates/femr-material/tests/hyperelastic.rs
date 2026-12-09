//! Closed-form verification of Neo-Hookean, Mooney-Rivlin, and Ogden hyperelasticity.

use femr_core::MaterialKind;
use femr_material::{
    ConstitutiveModel, FiniteStrainModel, HyperelasticModel, LinearElastic, Matrix6, VOIGT_PAIRS,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const MU: f64 = 1.5e6;
const KAPPA: f64 = 50.0e6;
const C10: f64 = 0.55e6;
const C01: f64 = 0.20e6;
/// Absolute stress tolerance (Pa) for moduli of order 1 MPa.
const TOL_PA: f64 = 1e-2;

fn ogden_terms() -> Vec<(f64, f64)> {
    vec![(0.63e6, 1.3), (0.0012e6, 5.0), (-0.01e6, -2.0)]
}

fn models() -> [HyperelasticModel; 3] {
    [
        HyperelasticModel::NeoHookean {
            mu_pa: MU,
            kappa_pa: KAPPA,
        },
        HyperelasticModel::MooneyRivlin {
            c10_pa: C10,
            c01_pa: C01,
            kappa_pa: KAPPA,
        },
        HyperelasticModel::Ogden {
            terms: ogden_terms(),
            kappa_pa: KAPPA,
        },
    ]
}

#[test]
fn incompressible_uniaxial_extension_matches_closed_form() -> TestResult {
    let [nh, mr, og] = models();
    for lam in [0.75_f64, 1.35, 1.85] {
        let lat = lam.powf(-0.5);
        let f = [[lam, 0.0, 0.0], [0.0, lat, 0.0], [0.0, 0.0, lat]];

        let r = nh.evaluate(&f)?;
        let exact = MU * (lam * lam - lam.recip());
        assert!((r.cauchy_stress_pa[0] - r.cauchy_stress_pa[1] - exact).abs() < TOL_PA);

        let r = mr.evaluate(&f)?;
        let exact = 2.0 * (C10 + C01 / lam) * (lam * lam - lam.recip());
        assert!((r.cauchy_stress_pa[0] - r.cauchy_stress_pa[1] - exact).abs() < TOL_PA);

        let r = og.evaluate(&f)?;
        let exact: f64 = ogden_terms()
            .iter()
            .map(|&(mp, ap)| mp * (lam.powf(ap) - lam.powf(-0.5 * ap)))
            .sum();
        assert!((r.cauchy_stress_pa[0] - r.cauchy_stress_pa[1] - exact).abs() < TOL_PA);
    }
    Ok(())
}

#[test]
fn simple_shear_matches_closed_form() -> TestResult {
    let [nh, mr, og] = models();
    for gamma in [0.15_f64, 0.55] {
        let f = [[1.0, gamma, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

        let r = nh.evaluate(&f)?;
        assert!((r.cauchy_stress_pa[3] - MU * gamma).abs() < TOL_PA);
        assert!(
            (r.cauchy_stress_pa[0] - r.cauchy_stress_pa[1] - MU * gamma * gamma).abs() < TOL_PA
        );

        let r_mr = mr.evaluate(&f)?;
        assert!((r_mr.cauchy_stress_pa[3] - 2.0 * (C10 + C01) * gamma).abs() < TOL_PA);

        // Ogden: principal stretches of simple shear and the Eulerian rotation angle.
        let r = og.evaluate(&f)?;
        let l1 = 0.5 * (gamma + (gamma * gamma + 4.0).sqrt());
        let l2 = l1.recip();
        let tau1: f64 = ogden_terms().iter().map(|&(mp, ap)| mp * l1.powf(ap)).sum();
        let tau2: f64 = ogden_terms().iter().map(|&(mp, ap)| mp * l2.powf(ap)).sum();
        let exact_s12 = (tau1 - tau2) / (l1 + l2);
        assert!((r.cauchy_stress_pa[3] - exact_s12).abs() < TOL_PA);

        // Ogden with terms [(2 c10, 2), (-2 c01, -2)] is Mooney-Rivlin.
        let og_mr = HyperelasticModel::Ogden {
            terms: vec![(2.0 * C10, 2.0), (-2.0 * C01, -2.0)],
            kappa_pa: KAPPA,
        };
        let r = og_mr.evaluate(&f)?;
        for k in 0..6 {
            assert!((r.cauchy_stress_pa[k] - r_mr.cauchy_stress_pa[k]).abs() < TOL_PA);
        }
    }
    Ok(())
}

fn sym_sqrt(c: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3], Box<dyn std::error::Error>> {
    // Newton-Schulz-free route: Denman-Beavers iteration for the SPD square root.
    let mut y = *c;
    let mut z = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..60 {
        let yi = inv3(&y)?;
        let zi = inv3(&z)?;
        let y_next: [[f64; 3]; 3] =
            core::array::from_fn(|i| core::array::from_fn(|j| 0.5 * (y[i][j] + zi[i][j])));
        let z_next: [[f64; 3]; 3] =
            core::array::from_fn(|i| core::array::from_fn(|j| 0.5 * (z[i][j] + yi[i][j])));
        y = y_next;
        z = z_next;
    }
    Ok(y)
}

fn inv3(m: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3], Box<dyn std::error::Error>> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1e-300 {
        return Err("singular matrix".into());
    }
    let cof =
        |r0: usize, r1: usize, c0: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    Ok([
        [
            cof(1, 2, 1, 2) / det,
            -cof(0, 2, 1, 2) / det,
            cof(0, 1, 1, 2) / det,
        ],
        [
            -cof(1, 2, 0, 2) / det,
            cof(0, 2, 0, 2) / det,
            -cof(0, 1, 0, 2) / det,
        ],
        [
            cof(1, 2, 0, 1) / det,
            -cof(0, 2, 0, 1) / det,
            cof(0, 1, 0, 1) / det,
        ],
    ])
}

/// Central finite-difference material tangent `2 dS/dC` using `F = sqrt(C)`.
fn fd_material_tangent(
    model: &HyperelasticModel,
    f: &[[f64; 3]; 3],
    eps: f64,
) -> Result<Matrix6, Box<dyn std::error::Error>> {
    let c: [[f64; 3]; 3] =
        core::array::from_fn(|i| core::array::from_fn(|j| (0..3).map(|k| f[k][i] * f[k][j]).sum()));
    let mut out = [[0.0_f64; 6]; 6];
    for (q, &(m, n)) in VOIGT_PAIRS.iter().enumerate() {
        let mut cp = c;
        let mut cm = c;
        if m == n {
            cp[m][m] += 2.0 * eps;
            cm[m][m] -= 2.0 * eps;
        } else {
            cp[m][n] += eps;
            cp[n][m] += eps;
            cm[m][n] -= eps;
            cm[n][m] -= eps;
        }
        let sp = model.evaluate(&sym_sqrt(&cp)?)?.second_pk_stress_pa;
        let sm = model.evaluate(&sym_sqrt(&cm)?)?.second_pk_stress_pa;
        for p in 0..6 {
            out[p][q] = (sp[p] - sm[p]) / (2.0 * eps);
        }
    }
    Ok(out)
}

#[test]
fn material_tangent_matches_finite_difference_and_is_symmetric() -> TestResult {
    let f_gen = [[1.18, 0.14, -0.06], [0.05, 0.94, 0.11], [-0.03, 0.07, 1.09]];
    let f_id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for f in [&f_gen, &f_id] {
        for model in &models() {
            let r = model.evaluate(f)?;
            let fd = fd_material_tangent(model, f, 1e-6)?;
            let scale = r
                .material_tangent_pa
                .iter()
                .flatten()
                .fold(1.0_f64, |m, v| m.max(v.abs()));
            for p in 0..6 {
                for q in 0..6 {
                    let err = (r.material_tangent_pa[p][q] - fd[p][q]).abs() / scale;
                    assert!(err < 1e-6, "{model:?} tangent[{p}][{q}] rel err {err:.3e}");
                    let sym_m = (r.material_tangent_pa[p][q] - r.material_tangent_pa[q][p]).abs();
                    let sym_s = (r.spatial_tangent_pa[p][q] - r.spatial_tangent_pa[q][p]).abs();
                    assert!(sym_m / scale < 1e-12 && sym_s / scale < 1e-12);
                }
            }
        }
    }
    Ok(())
}

fn isotropic_from_mu_kappa(
    mu: f64,
    kappa: f64,
) -> Result<LinearElastic, Box<dyn std::error::Error>> {
    let e = 9.0 * kappa * mu / (3.0 * kappa + mu);
    let nu = (3.0 * kappa - 2.0 * mu) / (2.0 * (3.0 * kappa + mu));
    Ok(LinearElastic::new(MaterialKind::Isotropic {
        elastic_modulus_pa: e,
        poisson_ratio: nu,
        density_kg_m3: 0.0,
        thermal_coeff_per_k: 0.0,
    })?)
}

#[test]
fn small_strain_limit_equals_linear_elasticity() -> TestResult {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let h = 1e-7;
    let grad = [[0.8, 0.3, -0.2], [0.1, -0.5, 0.4], [-0.6, 0.2, 0.9]];
    for model in &models() {
        let lin =
            isotropic_from_mu_kappa(model.initial_shear_modulus_pa(), model.bulk_modulus_pa())?;
        let d = lin.stiffness()?;
        let scale = d.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));

        // Tangents at F = I equal the isotropic elasticity matrix.
        let r0 = model.evaluate(&identity)?;
        for p in 0..6 {
            for q in 0..6 {
                assert!((r0.material_tangent_pa[p][q] - d[p][q]).abs() / scale < 1e-10);
                assert!((r0.spatial_tangent_pa[p][q] - d[p][q]).abs() / scale < 1e-10);
            }
        }
        assert!(r0.cauchy_stress_pa.iter().all(|s| s.abs() < 1e-6));
        assert!(r0.strain_energy_j_m3.abs() < 1e-6);

        // Cauchy stress for F = I + h * grad matches sigma = D eps to O(h).
        let f: [[f64; 3]; 3] =
            core::array::from_fn(|i| core::array::from_fn(|j| identity[i][j] + h * grad[i][j]));
        let eps = [
            h * grad[0][0],
            h * grad[1][1],
            h * grad[2][2],
            h * (grad[0][1] + grad[1][0]),
            h * (grad[1][2] + grad[2][1]),
            h * (grad[0][2] + grad[2][0]),
        ];
        let r = model.evaluate(&f)?;
        let lin_upd = lin.update(&lin.initial_state(), &eps)?;
        let s_scale = lin_upd
            .stress_pa
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        for k in 0..6 {
            let err = (r.cauchy_stress_pa[k] - lin_upd.stress_pa[k]).abs() / s_scale;
            assert!(err < 1e-5, "{model:?} component {k} rel err {err:.3e}");
        }
    }
    Ok(())
}

#[test]
fn rejects_inadmissible_inputs() {
    let nh = HyperelasticModel::NeoHookean {
        mu_pa: MU,
        kappa_pa: KAPPA,
    };
    let inverted = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(nh.evaluate(&inverted).is_err());
    let bad = HyperelasticModel::Ogden {
        terms: vec![(1.0e6, 0.0)],
        kappa_pa: KAPPA,
    };
    assert!(bad.validate().is_err());
    let bad_mr = HyperelasticModel::MooneyRivlin {
        c10_pa: -1.0,
        c01_pa: 0.0,
        kappa_pa: KAPPA,
    };
    assert!(bad_mr.validate().is_err());
}
