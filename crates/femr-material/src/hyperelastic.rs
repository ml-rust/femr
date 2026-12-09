//! Decoupled compressible hyperelasticity (Neo-Hookean, Mooney-Rivlin, Ogden) with exact
//! 2nd Piola-Kirchhoff and Cauchy stresses and consistent material and spatial tangents.
//!
//! Strain energy `Psi(F) = Psi_iso(C_bar) + Psi_vol(J)` with `C_bar = J^(-2/3) C` and volumetric
//! penalty `Psi_vol(J) = 0.5 * kappa * (0.5 * (J^2 - 1) - ln J)`. In the small-strain limit every
//! model reduces to isotropic linear elasticity with shear modulus `mu` and bulk modulus `kappa`.

use crate::error::{MaterialError, check_finite_slice, check_positive};
use crate::model::FiniteStrainModel;
use crate::tensor3::{
    Mat3, det3, frobenius_sq, invert_symmetric, jacobi_eigen_sym, kron, push_forward_stress,
    push_forward_tangent, sym_to_voigt, transpose_mul,
};
use crate::voigt::{Matrix6, VOIGT_PAIRS, Vector6};

/// Hyperelastic strain-energy model. All moduli in Pa.
#[derive(Debug, Clone, PartialEq)]
pub enum HyperelasticModel {
    /// Compressible Neo-Hookean: `Psi_iso = 0.5 * mu * (I1_bar - 3)`.
    NeoHookean {
        /// Initial shear modulus `mu` in Pa (`> 0`).
        mu_pa: f64,
        /// Initial bulk modulus `kappa` in Pa (`> 0`).
        kappa_pa: f64,
    },
    /// Two-parameter Mooney-Rivlin: `Psi_iso = c10 (I1_bar - 3) + c01 (I2_bar - 3)`.
    /// Initial shear modulus is `mu = 2 (c10 + c01)`.
    MooneyRivlin {
        /// First isochoric invariant coefficient `c10` in Pa (`>= 0`).
        c10_pa: f64,
        /// Second isochoric invariant coefficient `c01` in Pa (`>= 0`).
        c01_pa: f64,
        /// Initial bulk modulus `kappa` in Pa (`> 0`).
        kappa_pa: f64,
    },
    /// Multi-term Ogden in principal isochoric stretches:
    /// `Psi_iso = sum_p (mu_p / alpha_p) (l1_bar^alpha_p + l2_bar^alpha_p + l3_bar^alpha_p - 3)`.
    /// Initial shear modulus is `mu = 0.5 * sum_p mu_p alpha_p`.
    Ogden {
        /// Terms `(mu_p_pa, alpha_p)` with `alpha_p != 0` and `mu_p * alpha_p > 0`.
        terms: Vec<(f64, f64)>,
        /// Initial bulk modulus `kappa` in Pa (`> 0`).
        kappa_pa: f64,
    },
}

/// Constitutive response at a deformation gradient `F`.
#[derive(Debug, Clone, PartialEq)]
pub struct HyperelasticResponse {
    /// Strain energy density `Psi(F)` in J/m^3.
    pub strain_energy_j_m3: f64,
    /// Volume ratio `J = det(F) > 0`.
    pub jacobian: f64,
    /// 2nd Piola-Kirchhoff stress `S` in Pa (Voigt).
    pub second_pk_stress_pa: Vector6,
    /// Cauchy stress `sigma = (1/J) F S F^T` in Pa (Voigt).
    pub cauchy_stress_pa: Vector6,
    /// Material tangent `C = 2 dS/dC` in Pa (Voigt 6x6, engineering Green-Lagrange shears).
    pub material_tangent_pa: Matrix6,
    /// Spatial tangent `c = (1/J) (F ox F) : C : (F ox F)^T` in Pa (Voigt 6x6).
    pub spatial_tangent_pa: Matrix6,
}

impl HyperelasticModel {
    /// Checks parameter admissibility (positive initial shear and bulk moduli).
    pub fn validate(&self) -> Result<(), MaterialError> {
        match self {
            Self::NeoHookean { mu_pa, kappa_pa } => {
                check_positive(*mu_pa, "NeoHookean mu_pa")?;
                check_positive(*kappa_pa, "hyperelastic kappa_pa")?;
            }
            Self::MooneyRivlin {
                c10_pa,
                c01_pa,
                kappa_pa,
            } => {
                if !(c10_pa.is_finite() && c01_pa.is_finite()) {
                    return Err(MaterialError::InvalidParameter(
                        "MooneyRivlin c10_pa and c01_pa must be finite".to_string(),
                    ));
                }
                if *c10_pa < 0.0 || *c01_pa < 0.0 || (*c10_pa + *c01_pa) <= 0.0 {
                    return Err(MaterialError::InvalidParameter(format!(
                        "MooneyRivlin requires c10 >= 0, c01 >= 0, and c10 + c01 > 0, got ({c10_pa}, {c01_pa})"
                    )));
                }
                check_positive(*kappa_pa, "hyperelastic kappa_pa")?;
            }
            Self::Ogden { terms, kappa_pa } => {
                if terms.is_empty() {
                    return Err(MaterialError::InvalidParameter(
                        "Ogden model requires at least one (mu_p, alpha_p) term".to_string(),
                    ));
                }
                for (idx, &(mu_p, alpha_p)) in terms.iter().enumerate() {
                    if !(mu_p.is_finite() && alpha_p.is_finite()) {
                        return Err(MaterialError::InvalidParameter(format!(
                            "Ogden term {idx} contains a non-finite parameter ({mu_p}, {alpha_p})"
                        )));
                    }
                    if alpha_p == 0.0 || mu_p * alpha_p <= 0.0 {
                        return Err(MaterialError::InvalidParameter(format!(
                            "Ogden term {idx} must satisfy alpha_p != 0 and mu_p * alpha_p > 0, got ({mu_p}, {alpha_p})"
                        )));
                    }
                }
                check_positive(*kappa_pa, "hyperelastic kappa_pa")?;
            }
        }
        Ok(())
    }

    /// Initial (small-strain) shear modulus `mu` in Pa.
    #[must_use]
    pub fn initial_shear_modulus_pa(&self) -> f64 {
        match self {
            Self::NeoHookean { mu_pa, .. } => *mu_pa,
            Self::MooneyRivlin { c10_pa, c01_pa, .. } => 2.0 * (c10_pa + c01_pa),
            Self::Ogden { terms, .. } => 0.5 * terms.iter().map(|(m, a)| m * a).sum::<f64>(),
        }
    }

    /// Initial bulk modulus `kappa` in Pa.
    #[must_use]
    pub fn bulk_modulus_pa(&self) -> f64 {
        match self {
            Self::NeoHookean { kappa_pa, .. }
            | Self::MooneyRivlin { kappa_pa, .. }
            | Self::Ogden { kappa_pa, .. } => *kappa_pa,
        }
    }
}

impl FiniteStrainModel for HyperelasticModel {
    fn evaluate(&self, f: &Mat3) -> Result<HyperelasticResponse, MaterialError> {
        self.validate()?;
        check_finite_slice(f.as_flattened(), "deformation gradient F")?;

        let j = det3(f);
        if !j.is_finite() || j <= 0.0 {
            return Err(MaterialError::InadmissibleDeformation(format!(
                "deformation gradient F must satisfy det(F) > 0, got {j}"
            )));
        }

        let c = transpose_mul(f, f);
        let c_inv = invert_symmetric(&c, j * j)?;
        let kappa = self.bulk_modulus_pa();

        // Volumetric part: Psi_vol = 0.5 kappa (0.5 (J^2 - 1) - ln J), J Psi_vol' = 0.5 kappa (J^2 - 1).
        let j2 = j * j;
        let psi_vol = 0.5 * kappa * (0.5 * (j2 - 1.0) - j.ln());
        let jp = 0.5 * kappa * (j2 - 1.0);
        let s_vol: Mat3 = core::array::from_fn(|i| core::array::from_fn(|k| jp * c_inv[i][k]));

        let mut c_vol = [[0.0_f64; 6]; 6];
        let bulk_coeff = kappa * j2;
        let geom_coeff = kappa * (j2 - 1.0);
        for (p, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
            for (q, &(m, n)) in VOIGT_PAIRS.iter().enumerate() {
                let i_cinv = 0.5 * (c_inv[i][m] * c_inv[k][n] + c_inv[i][n] * c_inv[k][m]);
                c_vol[p][q] = bulk_coeff * c_inv[i][k] * c_inv[m][n] - geom_coeff * i_cinv;
            }
        }

        let (psi_iso, s_iso, c_iso) = match self {
            Self::NeoHookean { mu_pa, .. } => {
                eval_mooney_rivlin_iso(0.5 * *mu_pa, 0.0, &c, &c_inv, j)
            }
            Self::MooneyRivlin { c10_pa, c01_pa, .. } => {
                eval_mooney_rivlin_iso(*c10_pa, *c01_pa, &c, &c_inv, j)
            }
            Self::Ogden { terms, .. } => eval_ogden_iso(terms, &c, j)?,
        };

        let s_tot: Mat3 =
            core::array::from_fn(|i| core::array::from_fn(|k| s_iso[i][k] + s_vol[i][k]));
        let c_mat: Matrix6 =
            core::array::from_fn(|p| core::array::from_fn(|q| c_iso[p][q] + c_vol[p][q]));

        let sigma = push_forward_stress(f, &s_tot, j);
        let c_spat = push_forward_tangent(f, &c_mat, j);

        Ok(HyperelasticResponse {
            strain_energy_j_m3: psi_iso + psi_vol,
            jacobian: j,
            second_pk_stress_pa: sym_to_voigt(&s_tot),
            cauchy_stress_pa: sym_to_voigt(&sigma),
            material_tangent_pa: c_mat,
            spatial_tangent_pa: c_spat,
        })
    }
}

type IsochoricEval = (f64, Mat3, [[f64; 6]; 6]);

fn eval_mooney_rivlin_iso(c10: f64, c01: f64, c: &Mat3, c_inv: &Mat3, j: f64) -> IsochoricEval {
    let jm23 = j.powf(-2.0 / 3.0);
    let jm43 = jm23 * jm23;

    let mut c_bar = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            c_bar[i][k] = jm23 * c[i][k];
        }
    }

    let i1 = c[0][0] + c[1][1] + c[2][2];
    let tr_c2 = frobenius_sq(c);
    let i1_bar = jm23 * i1;
    let tr_cbar2 = jm43 * tr_c2;
    let i2_bar = 0.5 * (i1_bar * i1_bar - tr_cbar2);

    let psi_iso = c10 * (i1_bar - 3.0) + c01 * (i2_bar - 3.0);

    // Fictitious 2nd PK stress S_bar = 2 dPsi_iso/dC_bar = 2((c10 + c01 I1_bar) I - c01 C_bar).
    let a_id = 2.0 * (c10 + c01 * i1_bar);
    let b_cb = -2.0 * c01;
    let mut s_bar = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            let delta = kron(i, k);
            s_bar[i][k] = a_id * delta + b_cb * c_bar[i][k];
        }
    }

    // Scalar contraction alpha = S_bar : C_bar.
    let mut alpha = 0.0_f64;
    for i in 0..3 {
        for k in 0..3 {
            alpha += s_bar[i][k] * c_bar[i][k];
        }
    }

    // Projected isochoric 2nd PK stress: S_iso = J^(-2/3) S_bar - (1/3) alpha C^{-1}.
    let mut s_iso = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            s_iso[i][k] = jm23 * s_bar[i][k] - (alpha / 3.0) * c_inv[i][k];
        }
    }

    // DEV(I) = I - (1/3) I1 C^{-1}.
    let mut dev_id = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            let delta = kron(i, k);
            dev_id[i][k] = delta - (i1 / 3.0) * c_inv[i][k];
        }
    }

    let mut c_iso = [[0.0_f64; 6]; 6];
    let four_c01_jm43 = 4.0 * c01 * jm43;
    let two_thirds_alpha = (2.0 / 3.0) * alpha;
    let two_thirds = 2.0 / 3.0;

    for (p, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
        for (q, &(m, n)) in VOIGT_PAIRS.iter().enumerate() {
            let i_sym = 0.5 * (kron(i, m) * kron(k, n) + kron(i, n) * kron(k, m));
            let i_cinv = 0.5 * (c_inv[i][m] * c_inv[k][n] + c_inv[i][n] * c_inv[k][m]);

            // P : (I ox I - I_sym) : P^T
            let p_id_pt = dev_id[i][k] * dev_id[m][n];
            let p_isym_pt = i_sym - (1.0 / 3.0) * (c_inv[i][k] * c[m][n] + c[i][k] * c_inv[m][n])
                + (tr_c2 / 9.0) * c_inv[i][k] * c_inv[m][n];
            let term_fict = four_c01_jm43 * (p_id_pt - p_isym_pt);

            let term_geom = two_thirds_alpha * (i_cinv - (1.0 / 3.0) * c_inv[i][k] * c_inv[m][n]);
            let term_cross = -two_thirds * (c_inv[i][k] * s_iso[m][n] + s_iso[i][k] * c_inv[m][n]);

            c_iso[p][q] = term_fict + term_geom + term_cross;
        }
    }

    (psi_iso, s_iso, c_iso)
}

fn eval_ogden_iso(terms: &[(f64, f64)], c: &Mat3, j: f64) -> Result<IsochoricEval, MaterialError> {
    let (eigvals, eigvecs) = jacobi_eigen_sym(c)?;
    let mut lam = [0.0_f64; 3];
    let mut lam2 = [0.0_f64; 3];
    for a in 0..3 {
        if !eigvals[a].is_finite() || eigvals[a] <= 0.0 {
            return Err(MaterialError::Numerical(format!(
                "right Cauchy-Green tensor C has non-positive eigenvalue {}",
                eigvals[a]
            )));
        }
        lam2[a] = eigvals[a];
        lam[a] = eigvals[a].sqrt();
    }

    let jm13 = j.powf(-1.0 / 3.0);
    let lam_bar = [lam[0] * jm13, lam[1] * jm13, lam[2] * jm13];

    let mut psi_iso = 0.0_f64;
    let mut tau_bar = [0.0_f64; 3];
    let mut gamma_bar = [0.0_f64; 3];

    for &(mu_p, alpha_p) in terms {
        let mut sum_pow = 0.0_f64;
        for a in 0..3 {
            let lp = lam_bar[a].powf(alpha_p);
            sum_pow += lp;
            tau_bar[a] += mu_p * lp;
            gamma_bar[a] += mu_p * alpha_p * lp;
        }
        psi_iso += (mu_p / alpha_p) * (sum_pow - 3.0);
    }

    let mean_tau_bar = (tau_bar[0] + tau_bar[1] + tau_bar[2]) / 3.0;
    let sum_gamma_bar = gamma_bar[0] + gamma_bar[1] + gamma_bar[2];

    let mut tau_iso = [0.0_f64; 3];
    let mut s_prin = [0.0_f64; 3];
    for a in 0..3 {
        tau_iso[a] = tau_bar[a] - mean_tau_bar;
        s_prin[a] = tau_iso[a] / lam2[a];
    }

    // Structural tensors M_A = N_A ox N_A in Voigt order.
    let mut m_voigt = [[0.0_f64; 6]; 3];
    let mut s_iso = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        let na = eigvecs[a];
        for (p, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
            m_voigt[a][p] = na[i] * na[k];
        }
        for i in 0..3 {
            for k in 0..3 {
                s_iso[i][k] += s_prin[a] * na[i] * na[k];
            }
        }
    }

    // Principal modulus matrix c_AB = (1 / (lam_A^2 lam_B^2)) (H_AB - 2 delta_AB tau_iso_A).
    let mut c_ab = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let delta = kron(a, b);
            let h_ab =
                delta * gamma_bar[a] - (gamma_bar[a] + gamma_bar[b]) / 3.0 + sum_gamma_bar / 9.0;
            c_ab[a][b] = (h_ab - 2.0 * delta * tau_iso[a]) / (lam2[a] * lam2[b]);
        }
    }

    let mut c_iso = [[0.0_f64; 6]; 6];
    for a in 0..3 {
        for b in 0..3 {
            let cab = c_ab[a][b];
            for p in 0..6 {
                for q in 0..6 {
                    c_iso[p][q] += cab * m_voigt[a][p] * m_voigt[b][q];
                }
            }
        }
    }

    // Eigenbasis rotation terms for unordered pairs (a < b).
    for (a, b) in [(0usize, 1usize), (1, 2), (0, 2)] {
        let diff = lam2[a] - lam2[b];
        let scale = lam2[a].max(lam2[b]);
        let g_ab = if diff.abs() > 1e-8 * scale {
            2.0 * (s_prin[a] - s_prin[b]) / diff
        } else {
            // Exact L'Hopital limit as lam_b -> lam_a.
            c_ab[a][a] - c_ab[a][b]
        };
        let coeff = 2.0 * g_ab;
        let na = eigvecs[a];
        let nb = eigvecs[b];
        let mut mab = [0.0_f64; 6];
        for (p, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
            mab[p] = 0.5 * (na[i] * nb[k] + nb[i] * na[k]);
        }
        for p in 0..6 {
            for q in 0..6 {
                c_iso[p][q] += coeff * mab[p] * mab[q];
            }
        }
    }

    Ok((psi_iso, s_iso, c_iso))
}
