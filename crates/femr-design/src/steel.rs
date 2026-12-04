//! Structural steel beam-column member checks (Euler buckling, Perry-Robertson reduction,
//! von Mises shear, and biaxial `N-My-Mz` interaction).

use std::f64::consts::PI;

use femr_core::BeamSection;
use serde::{Deserialize, Serialize};

use crate::error::{DesignError, check_input_finite, check_input_positive};
use crate::pack::DesignCodePack;

/// Eurocode 3 / Perry-Robertson curve `b` imperfection factor for structural sections.
const PERRY_ROBERTSON_ALPHA: f64 = 0.34;

/// Input specification for a structural steel beam-column member check in SI units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SteelMemberInput {
    /// Cross-sectional geometric properties (`A`, `I_y`, `I_z`, `Z_y`, `Z_z`, shear factors).
    pub section: BeamSection,
    /// Nominal yield strength `f_y` in Pa (`> 0`).
    pub fy_pa: f64,
    /// Young's modulus `E` in Pa (`> 0`).
    pub elastic_modulus_pa: f64,
    /// Unsupported member length `L` in meters (`> 0`).
    pub length_m: f64,
    /// Effective buckling length factor `k_y` about the local `y` axis (`> 0`).
    pub effective_length_factor_y: f64,
    /// Effective buckling length factor `k_z` about the local `z` axis (`> 0`).
    pub effective_length_factor_z: f64,
    /// Design axial force `N_Ed` in N (positive for compression, negative for tension).
    pub n_ed_n: f64,
    /// Design bending moment `M_y,Ed` about the local `y` axis in N*m.
    pub my_ed_nm: f64,
    /// Design bending moment `M_z,Ed` about the local `z` axis in N*m.
    pub mz_ed_nm: f64,
    /// Design shear force `V_y,Ed` along the local `y` axis in N.
    pub vy_ed_n: f64,
    /// Design shear force `V_z,Ed` along the local `z` axis in N.
    pub vz_ed_n: f64,
}

/// Output utilization ratios and critical buckling loads from a steel member check.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SteelCheckResult {
    /// Governing compression buckling utilization `N_Ed / N_b,Rd` (`0.0` in tension).
    pub axial_buckling_ratio: f64,
    /// Major-axis bending utilization `|M_y,Ed| / M_y,Rd`.
    pub bending_y_ratio: f64,
    /// Minor-axis bending utilization `|M_z,Ed| / M_z,Rd`.
    pub bending_z_ratio: f64,
    /// Governing shear utilization `max(|V_y,Ed|/V_y,Rd, |V_z,Ed|/V_z,Rd)`.
    pub shear_ratio: f64,
    /// Combined `N-My-Mz` interaction utilization including second-order amplification.
    pub combined_interaction_ratio: f64,
    /// Elastic Euler critical buckling load about the local `y` axis in N.
    pub n_cr_y_n: f64,
    /// Elastic Euler critical buckling load about the local `z` axis in N.
    pub n_cr_z_n: f64,
    /// `true` when all individual and combined utilization ratios are `<= 1.0`.
    pub passed: bool,
}

/// Checks a structural steel beam-column member under combined axial, biaxial bending, and shear.
///
/// Computes exact Euler critical loads `N_cr = pi^2 * E * I / L_e^2` about both principal axes,
/// applies the Perry-Robertson / Eurocode buckling reduction factor `chi`, checks von Mises shear
/// resistance using `ky_shear * A` and `kz_shear * A`, and evaluates second-order amplified
/// `N-My-Mz` interaction under `pack`.
pub fn check_steel_member(
    input: &SteelMemberInput,
    pack: &DesignCodePack,
) -> Result<SteelCheckResult, DesignError> {
    pack.validate()?;
    input
        .section
        .validate()
        .map_err(|err| DesignError::InvalidInput(err.to_string()))?;

    check_input_positive(input.fy_pa, "fy_pa")?;
    check_input_positive(input.elastic_modulus_pa, "elastic_modulus_pa")?;
    check_input_positive(input.length_m, "length_m")?;
    check_input_positive(input.effective_length_factor_y, "effective_length_factor_y")?;
    check_input_positive(input.effective_length_factor_z, "effective_length_factor_z")?;
    check_input_finite(input.n_ed_n, "n_ed_n")?;
    check_input_finite(input.my_ed_nm, "my_ed_nm")?;
    check_input_finite(input.mz_ed_nm, "mz_ed_nm")?;
    check_input_finite(input.vy_ed_n, "vy_ed_n")?;
    check_input_finite(input.vz_ed_n, "vz_ed_n")?;

    let l_ey = input.effective_length_factor_y * input.length_m;
    let l_ez = input.effective_length_factor_z * input.length_m;
    let n_cr_y_n = PI * PI * input.elastic_modulus_pa * input.section.iy_m4 / (l_ey * l_ey);
    let n_cr_z_n = PI * PI * input.elastic_modulus_pa * input.section.iz_m4 / (l_ez * l_ez);

    let n_pl = input.section.area_m2 * input.fy_pa;
    let chi_y = perry_robertson_chi(n_pl, n_cr_y_n);
    let chi_z = perry_robertson_chi(n_pl, n_cr_z_n);
    let chi = chi_y.min(chi_z);

    let n_rd_axial = pack.phi_axial * n_pl / pack.gamma_m0;
    let n_b_rd = chi * n_rd_axial;

    let m_y_rd = pack.phi_flexure * input.section.zy_m3 * input.fy_pa / pack.gamma_m0;
    let m_z_rd = pack.phi_flexure * input.section.zz_m3 * input.fy_pa / pack.gamma_m0;
    let bending_y_ratio = input.my_ed_nm.abs() / m_y_rd;
    let bending_z_ratio = input.mz_ed_nm.abs() / m_z_rd;

    let tau_y = (input.fy_pa / 3.0_f64.sqrt()) / pack.gamma_m0;
    let v_y_rd = pack.phi_shear * input.section.ky_shear * input.section.area_m2 * tau_y;
    let v_z_rd = pack.phi_shear * input.section.kz_shear * input.section.area_m2 * tau_y;
    let shear_ratio = (input.vy_ed_n.abs() / v_y_rd).max(input.vz_ed_n.abs() / v_z_rd);

    let (axial_buckling_ratio, combined_interaction_ratio) = if input.n_ed_n >= 0.0 {
        let axial_ratio = input.n_ed_n / n_b_rd;
        let amp_y = if input.my_ed_nm == 0.0 {
            1.0
        } else {
            1.0 / (1.0 - input.n_ed_n / n_cr_y_n).max(1.0e-6)
        };
        let amp_z = if input.mz_ed_nm == 0.0 {
            1.0
        } else {
            1.0 / (1.0 - input.n_ed_n / n_cr_z_n).max(1.0e-6)
        };
        let combined = axial_ratio + amp_y * bending_y_ratio + amp_z * bending_z_ratio;
        (axial_ratio, combined)
    } else {
        let tension_ratio = input.n_ed_n.abs() / n_rd_axial;
        (0.0, tension_ratio + bending_y_ratio + bending_z_ratio)
    };

    let tol = 1.0e-12;
    let passed = axial_buckling_ratio <= 1.0 + tol
        && bending_y_ratio <= 1.0 + tol
        && bending_z_ratio <= 1.0 + tol
        && shear_ratio <= 1.0 + tol
        && combined_interaction_ratio <= 1.0 + tol;

    Ok(SteelCheckResult {
        axial_buckling_ratio,
        bending_y_ratio,
        bending_z_ratio,
        shear_ratio,
        combined_interaction_ratio,
        n_cr_y_n,
        n_cr_z_n,
        passed,
    })
}

fn perry_robertson_chi(n_pl: f64, n_cr: f64) -> f64 {
    let lambda_bar = (n_pl / n_cr).sqrt();
    if lambda_bar <= 0.2 {
        return 1.0;
    }
    let phi = 0.5 * (1.0 + PERRY_ROBERTSON_ALPHA * (lambda_bar - 0.2) + lambda_bar * lambda_bar);
    let disc = (phi * phi - lambda_bar * lambda_bar).max(0.0);
    (1.0 / (phi + disc.sqrt())).min(1.0)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use femr_core::BeamSection;

    use super::{PERRY_ROBERTSON_ALPHA, SteelMemberInput, check_steel_member};
    use crate::error::DesignError;
    use crate::pack::DesignCodePack;

    #[test]
    fn steel_column_exact_euler_buckling_and_perry_robertson() -> Result<(), DesignError> {
        let pack = DesignCodePack::builtin("eurocode-generic")?;
        let section = BeamSection::rectangular(0.20, 0.20)
            .map_err(|err| DesignError::InvalidInput(err.to_string()))?;

        let fy_pa = 355.0e6;
        let e_pa = 210.0e9;
        let length_m = 6.0;
        let expected_n_cr = PI * PI * e_pa * section.iy_m4 / (length_m * length_m);
        let n_pl = section.area_m2 * fy_pa;
        let lambda_bar = (n_pl / expected_n_cr).sqrt();
        let phi =
            0.5 * (1.0 + PERRY_ROBERTSON_ALPHA * (lambda_bar - 0.2) + lambda_bar * lambda_bar);
        let chi = 1.0 / (phi + (phi * phi - lambda_bar * lambda_bar).sqrt());
        let n_b_rd = chi * n_pl;

        let half_load = 0.5 * n_b_rd;
        let input = SteelMemberInput {
            section,
            fy_pa,
            elastic_modulus_pa: e_pa,
            length_m,
            effective_length_factor_y: 1.0,
            effective_length_factor_z: 1.0,
            n_ed_n: half_load,
            my_ed_nm: 0.0,
            mz_ed_nm: 0.0,
            vy_ed_n: 0.0,
            vz_ed_n: 0.0,
        };

        let res = check_steel_member(&input, &pack)?;
        assert!(res.passed);
        assert!((res.n_cr_y_n - expected_n_cr).abs() < 1.0e-6);
        assert!((res.n_cr_z_n - expected_n_cr).abs() < 1.0e-6);
        assert!((res.axial_buckling_ratio - 0.5).abs() < 1.0e-12);
        assert!((res.combined_interaction_ratio - 0.5).abs() < 1.0e-12);

        // Overloaded column above buckling resistance must fail.
        let overloaded = SteelMemberInput {
            n_ed_n: 1.05 * n_b_rd,
            ..input
        };
        let fail = check_steel_member(&overloaded, &pack)?;
        assert!(!fail.passed);
        assert!(fail.axial_buckling_ratio > 1.0);
        Ok(())
    }

    #[test]
    fn steel_i_section_biaxial_nm_interaction_and_shear() -> Result<(), DesignError> {
        let pack = DesignCodePack::builtin("iso-baseline")?;
        let ipe300 = BeamSection::i_section(0.300, 0.150, 0.0107, 0.0071)
            .map_err(|err| DesignError::InvalidInput(err.to_string()))?;

        let input = SteelMemberInput {
            section: ipe300,
            fy_pa: 355.0e6,
            elastic_modulus_pa: 210.0e9,
            length_m: 4.0,
            effective_length_factor_y: 1.0,
            effective_length_factor_z: 0.5,
            n_ed_n: 250.0e3,
            my_ed_nm: 60.0e3,
            mz_ed_nm: 6.0e3,
            vy_ed_n: 40.0e3,
            vz_ed_n: 120.0e3,
        };

        let res = check_steel_member(&input, &pack)?;
        assert!(res.passed);
        assert!(res.n_cr_y_n > res.n_cr_z_n);
        assert!(res.shear_ratio > 0.0 && res.shear_ratio < 1.0);
        assert!(
            res.combined_interaction_ratio
                > res.axial_buckling_ratio + res.bending_y_ratio + res.bending_z_ratio
        );

        // High biaxial moment triggers combined failure even though individual checks pass.
        let high_combined = SteelMemberInput {
            my_ed_nm: 120.0e3,
            mz_ed_nm: 15.0e3,
            ..input
        };
        let combined_res = check_steel_member(&high_combined, &pack)?;
        assert!(combined_res.bending_y_ratio < 1.0);
        assert!(combined_res.bending_z_ratio < 1.0);
        assert!(combined_res.combined_interaction_ratio > 1.0);
        assert!(!combined_res.passed);

        // Tension member reports zero buckling ratio.
        let tension = SteelMemberInput {
            n_ed_n: -400.0e3,
            my_ed_nm: 20.0e3,
            mz_ed_nm: 0.0,
            ..input
        };
        let tension_res = check_steel_member(&tension, &pack)?;
        assert!(tension_res.axial_buckling_ratio.abs() < 1.0e-12);
        assert!(tension_res.passed);
        Ok(())
    }
}
