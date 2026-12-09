//! J2 (von Mises) small-strain elastoplasticity with linear isotropic hardening, closest-point
//! radial return, and the consistent algorithmic tangent.

use femr_core::MaterialKind;

use crate::error::{MaterialError, check_finite_slice, check_positive};
use crate::model::{ConstitutiveModel, MaterialPointUpdate};
use crate::voigt::{Matrix6, Vector6, deviatoric_norm_sq, mat_vec, split_deviatoric};

/// Trial von Mises stress (Pa) below which the deviatoric direction is undefined and the
/// update is treated as elastic.
const Q_TRIAL_FLOOR_PA: f64 = 1e-12;

/// J2 von Mises elastoplastic material with linear isotropic hardening.
///
/// Yield function `f = q - (sigma_y + H * alpha)` with von Mises stress `q = sqrt(3/2 s:s)`
/// and equivalent plastic strain `alpha`. Uniaxial post-yield tangent is
/// `E_t = E * H / (E + H)`.
///
/// Construction validates the parameters once and caches the isotropic elastic stiffness, so
/// [`ConstitutiveModel::update`] neither re-validates nor rebuilds it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct J2Plasticity {
    elastic_modulus_pa: f64,
    poisson_ratio: f64,
    yield_stress_pa: f64,
    hardening_modulus_pa: f64,
    elastic_stiffness_pa: Matrix6,
}

/// History of a J2 material point.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct J2State {
    /// Total strain (Voigt, engineering shear strains).
    pub strain: Vector6,
    /// Plastic strain (Voigt, engineering shear strains).
    pub plastic_strain: Vector6,
    /// Equivalent plastic strain `alpha` (dimensionless, `>= 0`).
    pub equivalent_plastic_strain: f64,
    /// Cauchy stress in Pa (Voigt).
    pub stress_pa: Vector6,
}

impl J2Plasticity {
    /// Creates a material from the isotropic hardening modulus `H`.
    ///
    /// Fails unless `E > 0`, `-1 < nu < 0.5`, `sigma_y > 0`, and `H >= 0` (all finite).
    pub fn new(
        elastic_modulus_pa: f64,
        poisson_ratio: f64,
        yield_stress_pa: f64,
        hardening_modulus_pa: f64,
    ) -> Result<Self, MaterialError> {
        let elastic_stiffness_pa =
            elastic_kind(elastic_modulus_pa, poisson_ratio).elasticity_matrix()?;
        check_positive(yield_stress_pa, "yield_stress_pa")?;
        if !(hardening_modulus_pa.is_finite() && hardening_modulus_pa >= 0.0) {
            return Err(MaterialError::InvalidParameter(format!(
                "hardening_modulus_pa must be finite and >= 0, got {hardening_modulus_pa}"
            )));
        }
        Ok(Self {
            elastic_modulus_pa,
            poisson_ratio,
            yield_stress_pa,
            hardening_modulus_pa,
            elastic_stiffness_pa,
        })
    }

    /// Creates a bilinear material from the uniaxial post-yield tangent modulus
    /// `E_t` (`0 <= E_t < E`), using `H = E * E_t / (E - E_t)`.
    pub fn from_tangent_modulus(
        elastic_modulus_pa: f64,
        poisson_ratio: f64,
        yield_stress_pa: f64,
        tangent_modulus_pa: f64,
    ) -> Result<Self, MaterialError> {
        check_positive(elastic_modulus_pa, "elastic_modulus_pa")?;
        if !(tangent_modulus_pa.is_finite()
            && tangent_modulus_pa >= 0.0
            && tangent_modulus_pa < elastic_modulus_pa)
        {
            return Err(MaterialError::InvalidParameter(format!(
                "tangent_modulus_pa must lie in [0, E), got {tangent_modulus_pa} (E = {elastic_modulus_pa})"
            )));
        }
        let h = elastic_modulus_pa * tangent_modulus_pa / (elastic_modulus_pa - tangent_modulus_pa);
        Self::new(elastic_modulus_pa, poisson_ratio, yield_stress_pa, h)
    }

    /// Young's modulus `E` in Pa.
    #[must_use]
    pub const fn elastic_modulus_pa(&self) -> f64 {
        self.elastic_modulus_pa
    }

    /// Poisson's ratio `nu` (dimensionless).
    #[must_use]
    pub const fn poisson_ratio(&self) -> f64 {
        self.poisson_ratio
    }

    /// Initial uniaxial yield stress `sigma_y` in Pa.
    #[must_use]
    pub const fn yield_stress_pa(&self) -> f64 {
        self.yield_stress_pa
    }

    /// Linear isotropic hardening modulus `H = d(sigma_y)/d(alpha)` in Pa.
    #[must_use]
    pub const fn hardening_modulus_pa(&self) -> f64 {
        self.hardening_modulus_pa
    }

    /// Uniaxial post-yield tangent modulus `E_t = E * H / (E + H)` in Pa.
    #[must_use]
    pub fn tangent_modulus_pa(&self) -> f64 {
        let e = self.elastic_modulus_pa;
        let h = self.hardening_modulus_pa;
        e * h / (e + h)
    }

    /// Shear modulus `G = E / (2 (1 + nu))` in Pa.
    #[must_use]
    pub fn shear_modulus_pa(&self) -> f64 {
        self.elastic_modulus_pa / (2.0 * (1.0 + self.poisson_ratio))
    }

    /// Bulk modulus `K = E / (3 (1 - 2 nu))` in Pa.
    #[must_use]
    pub fn bulk_modulus_pa(&self) -> f64 {
        self.elastic_modulus_pa / (3.0 * (1.0 - 2.0 * self.poisson_ratio))
    }

    /// Current yield stress `sigma_y + H * alpha` in Pa.
    #[must_use]
    pub fn current_yield_stress_pa(&self, equivalent_plastic_strain: f64) -> f64 {
        self.yield_stress_pa + self.hardening_modulus_pa * equivalent_plastic_strain
    }

    /// Isotropic elastic stiffness (Pa), computed once at construction.
    #[must_use]
    pub const fn elastic_stiffness(&self) -> Matrix6 {
        self.elastic_stiffness_pa
    }
}

/// Isotropic [`MaterialKind`] carrying only the elastic constants (no density or thermal strain).
fn elastic_kind(elastic_modulus_pa: f64, poisson_ratio: f64) -> MaterialKind {
    MaterialKind::Isotropic {
        elastic_modulus_pa,
        poisson_ratio,
        density_kg_m3: 0.0,
        thermal_coeff_per_k: 0.0,
    }
}

impl ConstitutiveModel for J2Plasticity {
    type State = J2State;

    fn initial_state(&self) -> Self::State {
        J2State::default()
    }

    fn update(
        &self,
        state: &Self::State,
        strain_increment: &Vector6,
    ) -> Result<MaterialPointUpdate<Self::State>, MaterialError> {
        check_finite_slice(strain_increment, "strain_increment")?;
        let d_elastic = self.elastic_stiffness_pa;

        let mut strain = state.strain;
        for (e, de) in strain.iter_mut().zip(strain_increment.iter()) {
            *e += de;
        }
        let mut eps_e = strain;
        for (e, ep) in eps_e.iter_mut().zip(state.plastic_strain.iter()) {
            *e -= ep;
        }
        let sig_tr = mat_vec(&d_elastic, &eps_e);

        let (p, s_tr) = split_deviatoric(&sig_tr);
        let s_norm_sq = deviatoric_norm_sq(&s_tr);
        let q_tr = (1.5 * s_norm_sq).sqrt();
        let alpha = state.equivalent_plastic_strain;
        let h = self.hardening_modulus_pa;
        let f_tr = q_tr - self.current_yield_stress_pa(alpha);

        if f_tr <= 0.0 || q_tr <= Q_TRIAL_FLOOR_PA {
            return Ok(MaterialPointUpdate {
                stress_pa: sig_tr,
                tangent_pa: d_elastic,
                state: J2State {
                    strain,
                    plastic_strain: state.plastic_strain,
                    equivalent_plastic_strain: alpha,
                    stress_pa: sig_tr,
                },
            });
        }

        // Closest-point return: linear hardening gives the consistency condition in closed form.
        let g = self.shear_modulus_pa();
        let k_bulk = self.bulk_modulus_pa();
        let d_gamma = f_tr / (3.0 * g + h);
        let factor = 1.0 - 3.0 * g * d_gamma / q_tr;

        let mut stress = [0.0_f64; 6];
        for (k, (sig, s)) in stress.iter_mut().zip(s_tr.iter()).enumerate() {
            let vol = if k < 3 { p } else { 0.0 };
            *sig = vol + factor * s;
        }

        // Flow direction 3/2 s/q; engineering shear components carry a factor 2.
        let flow_scale = 1.5 * d_gamma / q_tr;
        let mut plastic_strain = state.plastic_strain;
        for (k, (ep, s)) in plastic_strain.iter_mut().zip(s_tr.iter()).enumerate() {
            let eng = if k < 3 { 1.0 } else { 2.0 };
            *ep += eng * flow_scale * s;
        }

        // Consistent tangent: D = K 1x1 + 2G theta I_dev - 2G theta_bar n x n.
        let s_norm = s_norm_sq.sqrt();
        let n_hat = s_tr.map(|s| s / s_norm);
        let theta = factor;
        let theta_bar = (1.0 + h / (3.0 * g)).recip() - (1.0 - theta);
        let two_g_theta = 2.0 * g * theta;
        let two_g_theta_bar = 2.0 * g * theta_bar;
        let mut tangent = [[0.0_f64; 6]; 6];
        for (r, (row, nr)) in tangent.iter_mut().zip(n_hat.iter()).enumerate() {
            for (c, (val, nc)) in row.iter_mut().zip(n_hat.iter()).enumerate() {
                let vol = if r < 3 && c < 3 { k_bulk } else { 0.0 };
                let i_dev = if r < 3 && c < 3 {
                    (if r == c { 1.0 } else { 0.0 }) - 1.0 / 3.0
                } else if r == c {
                    0.5
                } else {
                    0.0
                };
                *val = vol + two_g_theta * i_dev - two_g_theta_bar * nr * nc;
            }
        }

        Ok(MaterialPointUpdate {
            stress_pa: stress,
            tangent_pa: tangent,
            state: J2State {
                strain,
                plastic_strain,
                equivalent_plastic_strain: alpha + d_gamma,
                stress_pa: stress,
            },
        })
    }
}
