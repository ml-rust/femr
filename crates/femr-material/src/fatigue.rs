//! High-cycle fatigue: Basquin S-N curve with endurance limit and modified Goodman mean-stress
//! correction.

use crate::error::{MaterialError, check_finite, check_positive};

/// Basquin S-N and modified Goodman fatigue specification (stresses in Pa).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FatigueSpec {
    /// Ultimate tensile strength `S_ut` in Pa (`> 0`).
    pub ultimate_tensile_pa: f64,
    /// Fully reversed endurance limit `S_e` in Pa reached at `endurance_cycles` (`> 0`).
    pub endurance_limit_pa: f64,
    /// Basquin finite-life slope exponent `b` (`< 0`).
    pub basquin_exponent: f64,
    /// Knee cycle count `N_e` at which the endurance limit begins (`> 0`).
    pub endurance_cycles: f64,
    /// Design cycle count `N` (`> 0`).
    pub target_cycles: f64,
    /// Stress ratio `R = sigma_min / sigma_max` (`<= 1`).
    pub stress_ratio_r: f64,
}

impl FatigueSpec {
    /// Checks physical validity of the S-N and Goodman parameters.
    pub fn validate(&self) -> Result<(), MaterialError> {
        check_positive(self.ultimate_tensile_pa, "ultimate_tensile_pa")?;
        check_positive(self.endurance_limit_pa, "endurance_limit_pa")?;
        if !(self.basquin_exponent.is_finite() && self.basquin_exponent < 0.0) {
            return Err(MaterialError::InvalidParameter(format!(
                "basquin_exponent must be finite and < 0, got {}",
                self.basquin_exponent
            )));
        }
        check_positive(self.endurance_cycles, "endurance_cycles")?;
        check_positive(self.target_cycles, "target_cycles")?;
        if !(self.stress_ratio_r.is_finite() && self.stress_ratio_r <= 1.0) {
            return Err(MaterialError::InvalidParameter(format!(
                "stress_ratio_r must be finite and <= 1, got {}",
                self.stress_ratio_r
            )));
        }
        Ok(())
    }

    /// S-N fatigue strength `S_f(N)` in Pa: `S_e (N / N_e)^b` capped at `S_ut`, and `S_e`
    /// for `N >= N_e`.
    pub fn fatigue_strength_pa(&self, cycles: f64) -> Result<f64, MaterialError> {
        self.validate()?;
        check_positive(cycles, "cycles")?;
        if cycles >= self.endurance_cycles {
            Ok(self.endurance_limit_pa)
        } else {
            let sn = self.endurance_limit_pa
                * (cycles / self.endurance_cycles).powf(self.basquin_exponent);
            Ok(sn.min(self.ultimate_tensile_pa))
        }
    }
}

/// Modified Goodman safety factor `n_f = 1 / (sigma_a / S_f(N) + max(sigma_m, 0) / S_ut)` at
/// the spec's target cycle count. Compressive mean stress gives no credit. Returns
/// `f64::INFINITY` when both damage terms vanish.
pub fn goodman_safety_factor(
    alternating_stress_pa: f64,
    mean_stress_pa: f64,
    spec: &FatigueSpec,
) -> Result<f64, MaterialError> {
    spec.validate()?;
    if !(alternating_stress_pa.is_finite() && alternating_stress_pa >= 0.0) {
        return Err(MaterialError::InvalidParameter(format!(
            "alternating_stress_pa must be finite and >= 0, got {alternating_stress_pa}"
        )));
    }
    check_finite(mean_stress_pa, "mean_stress_pa")?;
    let sf_n = spec.fatigue_strength_pa(spec.target_cycles)?;
    let damage = alternating_stress_pa / sf_n + mean_stress_pa.max(0.0) / spec.ultimate_tensile_pa;
    if damage <= 0.0 {
        Ok(f64::INFINITY)
    } else {
        Ok(damage.recip())
    }
}
