//! Config-driven structural design code packs loaded from JSON.
//!
//! Partial safety factors, rectangular concrete stress-block parameters, strength reduction
//! factors, and load combination factors are parameterized externally so engineers can switch
//! between generic ISO, Eurocode, ACI/AISC, or custom national annex JSON configs.

use serde::{Deserialize, Serialize};

use crate::error::{
    check_pack_at_least, check_pack_non_negative, check_pack_positive, check_pack_unit_interval,
    DesignError,
};

const BUILTIN_PACK_IDS: [&str; 3] = ["iso-baseline", "eurocode-generic", "aci-generic"];

const ISO_BASELINE_JSON: &str = r#"{
  "id": "iso-baseline",
  "name": "ISO Generic Structural Baseline",
  "gamma_c": 1.5,
  "gamma_s": 1.15,
  "gamma_m0": 1.0,
  "alpha_cc": 0.85,
  "lambda_stress_block": 0.8,
  "eta_stress_block": 1.0,
  "min_rebar_ratio": 0.0015,
  "max_rebar_ratio": 0.04,
  "phi_flexure": 1.0,
  "phi_shear": 1.0,
  "phi_axial": 1.0,
  "uls_dead_factor": 1.35,
  "uls_live_factor": 1.5
}"#;

const EUROCODE_GENERIC_JSON: &str = r#"{
  "id": "eurocode-generic",
  "name": "Eurocode Generic Baseline (EN 1990 / 1992 / 1993)",
  "gamma_c": 1.5,
  "gamma_s": 1.15,
  "gamma_m0": 1.0,
  "alpha_cc": 0.85,
  "lambda_stress_block": 0.8,
  "eta_stress_block": 1.0,
  "min_rebar_ratio": 0.0013,
  "max_rebar_ratio": 0.04,
  "phi_flexure": 1.0,
  "phi_shear": 1.0,
  "phi_axial": 1.0,
  "uls_dead_factor": 1.35,
  "uls_live_factor": 1.5
}"#;

const ACI_GENERIC_JSON: &str = r#"{
  "id": "aci-generic",
  "name": "ACI / AISC LRFD Generic Baseline",
  "gamma_c": 1.0,
  "gamma_s": 1.0,
  "gamma_m0": 1.0,
  "alpha_cc": 0.85,
  "lambda_stress_block": 0.85,
  "eta_stress_block": 1.0,
  "min_rebar_ratio": 0.0028,
  "max_rebar_ratio": 0.04,
  "phi_flexure": 0.9,
  "phi_shear": 0.75,
  "phi_axial": 0.65,
  "uls_dead_factor": 1.2,
  "uls_live_factor": 1.6
}"#;

/// Returns the canonical list of built-in design code pack identifiers.
#[must_use]
pub fn builtin_ids() -> &'static [&'static str] {
    &BUILTIN_PACK_IDS
}

/// Config-driven structural code parameters loaded from JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignCodePack {
    /// Machine-readable identifier for this design pack (for example, `"iso-baseline"`).
    pub id: String,
    /// Human-readable title of the design code or national annex.
    pub name: String,
    /// Partial safety factor for concrete in compression (`>= 1.0`).
    pub gamma_c: f64,
    /// Partial safety factor for reinforcing steel (`>= 1.0`).
    pub gamma_s: f64,
    /// Partial safety factor for structural steel yield (`>= 1.0`).
    pub gamma_m0: f64,
    /// Long-term / sustained concrete compressive strength coefficient (`0 < alpha_cc <= 1.0`).
    pub alpha_cc: f64,
    /// Rectangular compressive stress-block depth ratio `lambda = s / x` (`0 < lambda <= 1.0`).
    pub lambda_stress_block: f64,
    /// Rectangular compressive stress-block intensity factor `eta` (`0 < eta <= 1.0`).
    pub eta_stress_block: f64,
    /// Minimum longitudinal reinforcement ratio (`0 <= min_rebar_ratio < max_rebar_ratio`).
    pub min_rebar_ratio: f64,
    /// Maximum longitudinal reinforcement ratio relative to gross section (`<= 1.0`).
    pub max_rebar_ratio: f64,
    /// Resistance / strength reduction factor for flexure (`0 < phi_flexure <= 1.0`).
    pub phi_flexure: f64,
    /// Resistance / strength reduction factor for shear (`0 < phi_shear <= 1.0`).
    pub phi_shear: f64,
    /// Resistance / strength reduction factor for axial compression (`0 < phi_axial <= 1.0`).
    pub phi_axial: f64,
    /// Ultimate limit state (ULS) permanent / dead load combination factor (`> 0`).
    pub uls_dead_factor: f64,
    /// Ultimate limit state (ULS) variable / live load combination factor (`>= 0`).
    pub uls_live_factor: f64,
}

impl DesignCodePack {
    /// Returns the canonical list of built-in design code pack identifiers.
    #[must_use]
    pub fn builtin_ids() -> &'static [&'static str] {
        builtin_ids()
    }

    /// Loads one of the built-in JSON design code packs by identifier.
    ///
    /// Canonical identifiers are `"iso-baseline"`, `"eurocode-generic"`, and `"aci-generic"`.
    /// Also accepts `"eurocode2-generic"` and `"aci318-generic"` as aliases.
    pub fn builtin(id: &str) -> Result<Self, DesignError> {
        match id {
            "iso-baseline" => Self::from_json_str(ISO_BASELINE_JSON),
            "eurocode-generic" => Self::from_json_str(EUROCODE_GENERIC_JSON),
            "eurocode2-generic" => {
                let mut pack = Self::from_json_str(EUROCODE_GENERIC_JSON)?;
                pack.id = id.to_string();
                Ok(pack)
            }
            "aci-generic" => Self::from_json_str(ACI_GENERIC_JSON),
            "aci318-generic" => {
                let mut pack = Self::from_json_str(ACI_GENERIC_JSON)?;
                pack.id = id.to_string();
                Ok(pack)
            }
            _ => Err(DesignError::UnknownPack(id.to_string())),
        }
    }

    /// Parses and validates a [`DesignCodePack`] from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, DesignError> {
        let pack: Self = serde_json::from_str(json)?;
        pack.validate()?;
        Ok(pack)
    }

    /// Validates and serializes this [`DesignCodePack`] to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, DesignError> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Validates all identifiers, partial safety factors, stress-block factors, and ratios.
    pub fn validate(&self) -> Result<(), DesignError> {
        if self.id.trim().is_empty() {
            return Err(DesignError::InvalidPack("id must not be empty".to_string()));
        }
        if self.name.trim().is_empty() {
            return Err(DesignError::InvalidPack(
                "name must not be empty".to_string(),
            ));
        }

        check_pack_at_least(self.gamma_c, 1.0, "gamma_c")?;
        check_pack_at_least(self.gamma_s, 1.0, "gamma_s")?;
        check_pack_at_least(self.gamma_m0, 1.0, "gamma_m0")?;

        check_pack_unit_interval(self.alpha_cc, false, "alpha_cc")?;
        check_pack_unit_interval(self.lambda_stress_block, false, "lambda_stress_block")?;
        check_pack_unit_interval(self.eta_stress_block, false, "eta_stress_block")?;
        check_pack_unit_interval(self.min_rebar_ratio, true, "min_rebar_ratio")?;
        check_pack_unit_interval(self.max_rebar_ratio, false, "max_rebar_ratio")?;

        if self.min_rebar_ratio >= self.max_rebar_ratio {
            return Err(DesignError::InvalidPack(format!(
                "min_rebar_ratio ({}) must be < max_rebar_ratio ({})",
                self.min_rebar_ratio, self.max_rebar_ratio
            )));
        }

        check_pack_unit_interval(self.phi_flexure, false, "phi_flexure")?;
        check_pack_unit_interval(self.phi_shear, false, "phi_shear")?;
        check_pack_unit_interval(self.phi_axial, false, "phi_axial")?;
        check_pack_positive(self.uls_dead_factor, "uls_dead_factor")?;
        check_pack_non_negative(self.uls_live_factor, "uls_live_factor")?;

        Ok(())
    }

    /// Computes the factored ULS demand `uls_dead_factor * dead + uls_live_factor * live`.
    pub fn uls_combined_load(&self, dead: f64, live: f64) -> Result<f64, DesignError> {
        self.validate()?;
        if !dead.is_finite() {
            return Err(DesignError::InvalidInput(format!(
                "dead load must be finite, got {dead}"
            )));
        }
        if !live.is_finite() {
            return Err(DesignError::InvalidInput(format!(
                "live load must be finite, got {live}"
            )));
        }
        Ok(self.uls_dead_factor * dead + self.uls_live_factor * live)
    }

    /// Computes the design concrete compressive stress `alpha_cc * fck / gamma_c` in Pa.
    #[must_use]
    pub fn fcd_pa(&self, fck_pa: f64) -> f64 {
        self.alpha_cc * fck_pa / self.gamma_c
    }

    /// Computes the design reinforcing steel yield strength `fyk / gamma_s` in Pa.
    #[must_use]
    pub fn fyd_pa(&self, fyk_pa: f64) -> f64 {
        fyk_pa / self.gamma_s
    }
}

#[cfg(test)]
mod tests {
    use super::{builtin_ids, DesignCodePack};
    use crate::error::DesignError;

    #[test]
    fn loads_all_builtin_packs_and_aliases() -> Result<(), DesignError> {
        let ids = builtin_ids();
        assert_eq!(ids, ["iso-baseline", "eurocode-generic", "aci-generic"]);
        assert_eq!(DesignCodePack::builtin_ids(), ids);

        for id in ids {
            let pack = DesignCodePack::builtin(id)?;
            assert_eq!(pack.id, *id);
            pack.validate()?;

            let json = pack.to_json()?;
            let roundtrip = DesignCodePack::from_json_str(&json)?;
            assert_eq!(roundtrip, pack);
        }

        let ec2 = DesignCodePack::builtin("eurocode2-generic")?;
        assert_eq!(ec2.id, "eurocode2-generic");
        assert!((ec2.gamma_c - 1.5).abs() < 1e-12);

        let aci318 = DesignCodePack::builtin("aci318-generic")?;
        assert_eq!(aci318.id, "aci318-generic");
        assert!((aci318.phi_flexure - 0.9).abs() < 1e-12);

        assert!(matches!(
            DesignCodePack::builtin("nonexistent-pack"),
            Err(DesignError::UnknownPack(_))
        ));
        Ok(())
    }

    #[test]
    fn loads_custom_national_annex_json_and_rejects_invalid() -> Result<(), DesignError> {
        let custom_json = r#"{
            "id": "custom-national-annex",
            "name": "Custom National Annex",
            "gamma_c": 1.4,
            "gamma_s": 1.1,
            "gamma_m0": 1.05,
            "alpha_cc": 0.9,
            "lambda_stress_block": 0.8,
            "eta_stress_block": 1.0,
            "min_rebar_ratio": 0.0018,
            "max_rebar_ratio": 0.05,
            "phi_flexure": 0.95,
            "phi_shear": 0.9,
            "phi_axial": 0.85,
            "uls_dead_factor": 1.3,
            "uls_live_factor": 1.5
        }"#;

        let pack = DesignCodePack::from_json_str(custom_json)?;
        assert_eq!(pack.id, "custom-national-annex");
        assert!((pack.gamma_c - 1.4).abs() < 1e-12);
        let combined = pack.uls_combined_load(100.0, 50.0)?;
        assert!((combined - 205.0).abs() < 1e-12);

        let bad_gamma = custom_json.replace("\"gamma_c\": 1.4", "\"gamma_c\": 0.9");
        assert!(matches!(
            DesignCodePack::from_json_str(&bad_gamma),
            Err(DesignError::InvalidPack(_))
        ));

        let bad_ratio =
            custom_json.replace("\"min_rebar_ratio\": 0.0018", "\"min_rebar_ratio\": 0.06");
        assert!(matches!(
            DesignCodePack::from_json_str(&bad_ratio),
            Err(DesignError::InvalidPack(_))
        ));

        let bad_phi = custom_json.replace("\"phi_flexure\": 0.95", "\"phi_flexure\": 1.1");
        assert!(matches!(
            DesignCodePack::from_json_str(&bad_phi),
            Err(DesignError::InvalidPack(_))
        ));
        Ok(())
    }
}
