//! Reinforced concrete rectangular beam flexural/shear design and column `P-M` interaction checks.
//!
//! All section checks operate in canonical SI units (`m`, `N`, `Pa`) and parameterize safety
//! factors and rectangular concrete stress-block geometry from [`DesignCodePack`].

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::error::{
    DesignError, check_input_finite, check_input_non_negative, check_input_positive,
};
use crate::pack::DesignCodePack;

const REBAR_MODULUS_PA: f64 = 200.0e9;
const CONCRETE_ULTIMATE_STRAIN: f64 = 0.0035;
const ACI_TENSION_CONTROLLED_STRAIN: f64 = 0.005;
const MAX_SINGLY_NEUTRAL_AXIS_RATIO: f64 = 0.45;
const MAX_STIRRUP_SPACING_M: f64 = 0.30;

/// Input specification for rectangular reinforced concrete beam design in SI units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RcBeamInput {
    /// Section width `b` in meters (`> 0`).
    pub width_m: f64,
    /// Overall section depth `h` in meters (`> 0`).
    pub depth_m: f64,
    /// Clear concrete cover to outer shear links in meters (`>= 0`).
    pub cover_m: f64,
    /// Characteristic concrete cylinder compressive strength `f_ck` / `f'_c` in Pa (`> 0`).
    pub fck_pa: f64,
    /// Characteristic reinforcing steel yield strength `f_yk` / `f_y` in Pa (`> 0`).
    pub fyk_pa: f64,
    /// Factored design bending moment `M_Ed` in N*m (signed; magnitude governs symmetric check).
    pub m_ed_nm: f64,
    /// Factored design shear force `V_Ed` in N (signed; magnitude governs).
    pub v_ed_n: f64,
    /// Stirrup / link bar diameter in millimeters (`> 0`).
    pub link_dia_mm: f64,
    /// Longitudinal main reinforcement bar diameter in millimeters (`> 0`).
    pub main_bar_dia_mm: f64,
}

/// Output summary of reinforced concrete rectangular beam flexural and shear design.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RcBeamDesignResult {
    /// Required tension steel cross-sectional area `A_s,req` in `m^2`.
    pub as_req_m2: f64,
    /// Code minimum longitudinal tension steel area `A_s,min` in `m^2`.
    pub as_min_m2: f64,
    /// Provided tension steel area `A_s,prov` from integer bar count in `m^2`.
    pub as_prov_m2: f64,
    /// Selected integer number of main tension bars (`>= 2`).
    pub bar_count: u32,
    /// Selected main longitudinal bar diameter in millimeters.
    pub bar_dia_mm: f64,
    /// Flexural utilization ratio `M_Ed / M_Rd,prov` (`<= 1.0` when satisfied).
    pub utilization_flexure: f64,
    /// Required closed stirrup spacing along the span in meters.
    pub shear_link_spacing_m: f64,
    /// `true` when `M_Ed` exceeds the singly reinforced ductility limit and compression bars carry excess.
    pub compression_steel_needed: bool,
    /// `true` when flexure, reinforcement limits, and shear truss checks all pass.
    pub passed: bool,
}

/// Input specification for rectangular reinforced concrete column axial-moment (`P-M`) check.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RcColumnInput {
    /// Column width `b` perpendicular to the bending plane in meters (`> 0`).
    pub width_m: f64,
    /// Column overall depth `h` in the plane of bending in meters (`> 0`).
    pub depth_m: f64,
    /// Distance from concrete compression/tension face to longitudinal bar centroid `d'` in meters (`> 0`).
    pub cover_m: f64,
    /// Characteristic concrete cylinder compressive strength `f_ck` in Pa (`> 0`).
    pub fck_pa: f64,
    /// Characteristic reinforcing steel yield strength `f_yk` in Pa (`> 0`).
    pub fyk_pa: f64,
    /// Total longitudinal reinforcement area `A_s` split symmetrically on opposite faces in `m^2` (`>= 0`).
    pub as_total_m2: f64,
    /// Factored design axial load `N_Ed` in N (compression positive, tension negative).
    pub n_ed_n: f64,
    /// Factored design uniaxial bending moment `M_Ed` in N*m.
    pub m_ed_nm: f64,
}

/// Result of rectangular reinforced concrete column `P-M` interaction check.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RcColumnCheckResult {
    /// Design pure axial compression capacity `N_Rd,max` in N.
    pub n_rd_max_n: f64,
    /// Design pure axial tension capacity `N_Rd,min` in N (`<= 0`).
    pub n_rd_min_n: f64,
    /// Design flexural capacity `M_Rd` evaluated at `N_Ed` in N*m (`0.0` if `N_Ed` is outside `[N_Rd,min, N_Rd,max]`).
    pub m_rd_at_n_ed_nm: f64,
    /// Axial demand-to-capacity ratio relative to pure compression or pure tension capacity.
    pub axial_ratio: f64,
    /// Bending demand-to-capacity ratio `|M_Ed| / M_Rd(N_Ed)` at constant `N_Ed`.
    pub moment_ratio: f64,
    /// Radial `P-M` interaction utilization ratio from `(0, 0)` to the `P-M` envelope (`<= 1.0` inside envelope).
    pub interaction_ratio: f64,
    /// Gross longitudinal reinforcement ratio `A_s / (b * h)`.
    pub rebar_ratio: f64,
    /// `true` when `(M_Ed, N_Ed)` lies inside the `P-M` envelope and rebar ratio is within pack limits.
    pub passed: bool,
}

/// Designs a rectangular reinforced concrete beam for flexure and shear under `pack`.
///
/// Flexure uses exact rectangular concrete stress-block equilibrium (`eta * f_cd` over depth
/// `s = lambda * x`) capped at a ductile neutral-axis ratio `x / d <= 0.45`, switching to doubly
/// reinforced equilibrium above the singly reinforced limit. Shear uses a 45-degree truss analogy
/// with 2-leg closed stirrups bounded by concrete strut crushing `V_Rd,max` and geometric/minimum
/// spacing limits.
pub fn design_rc_beam(
    input: &RcBeamInput,
    pack: &DesignCodePack,
) -> Result<RcBeamDesignResult, DesignError> {
    pack.validate()?;
    validate_beam_input(input)?;

    let link_dia_m = input.link_dia_mm * 1.0e-3;
    let main_dia_m = input.main_bar_dia_mm * 1.0e-3;
    let d_prime = input.cover_m + link_dia_m + 0.5 * main_dia_m;
    let d = input.depth_m - d_prime;
    if d <= 0.0 {
        return Err(DesignError::InvalidInput(format!(
            "effective depth must be > 0, got {d} (depth_m={}, cover_m={}, link_dia_mm={}, main_bar_dia_mm={})",
            input.depth_m, input.cover_m, input.link_dia_mm, input.main_bar_dia_mm
        )));
    }

    let min_width = 2.0 * (input.cover_m + link_dia_m);
    if input.width_m <= min_width {
        return Err(DesignError::InvalidInput(format!(
            "width_m ({}) must exceed 2 * (cover_m + link_dia) ({min_width})",
            input.width_m
        )));
    }

    let m_ed = input.m_ed_nm.abs();
    let v_ed = input.v_ed_n.abs();
    let f_cd = pack.fcd_pa(input.fck_pa);
    let sigma_cd = pack.eta_stress_block * f_cd;
    let f_yd = pack.fyd_pa(input.fyk_pa);

    let x_max = MAX_SINGLY_NEUTRAL_AXIS_RATIO * d;
    let s_max = (pack.lambda_stress_block * x_max).min(d);
    let m_lim = pack.phi_flexure * sigma_cd * input.width_m * s_max * (d - 0.5 * s_max);

    let as_min_m2 = pack.min_rebar_ratio * input.width_m * d;
    let as_max_m2 = pack.max_rebar_ratio * input.width_m * input.depth_m;

    let mut compression_steel_needed = false;
    let mut flexure_feasible = true;
    let as_req_m2 = if m_ed == 0.0 {
        0.0
    } else if m_ed <= m_lim {
        let k0 = m_ed / (pack.phi_flexure * sigma_cd * input.width_m * d * d);
        let disc = (1.0 - 2.0 * k0).max(0.0);
        let s = d * (1.0 - disc.sqrt());
        let z = d - 0.5 * s;
        m_ed / (pack.phi_flexure * f_yd * z)
    } else {
        compression_steel_needed = true;
        let as1 = sigma_cd * input.width_m * s_max / f_yd;
        let lever_comp = d - d_prime;
        if lever_comp <= 0.0 || d_prime >= x_max {
            flexure_feasible = false;
            as1
        } else {
            let dm = m_ed - m_lim;
            as1 + dm / (pack.phi_flexure * f_yd * lever_comp)
        }
    };

    let bar_area_m2 = PI * main_dia_m * main_dia_m * 0.25;
    let as_target = as_req_m2.max(as_min_m2);
    let raw_count = (as_target / bar_area_m2).ceil();
    if !raw_count.is_finite() || raw_count > f64::from(u32::MAX) {
        return Err(DesignError::InvalidInput(
            "required bar count overflows u32".to_string(),
        ));
    }
    let bar_count = (raw_count as u32).max(2);
    let as_prov_m2 = f64::from(bar_count) * bar_area_m2;

    let m_rd_prov = if !flexure_feasible {
        m_lim
    } else {
        let t_prov = as_prov_m2 * f_yd;
        let s_prov = t_prov / (sigma_cd * input.width_m);
        if s_prov <= s_max {
            pack.phi_flexure * t_prov * (d - 0.5 * s_prov)
        } else {
            let t_concrete = sigma_cd * input.width_m * s_max;
            let t_excess = t_prov - t_concrete;
            m_lim + pack.phi_flexure * t_excess * (d - d_prime)
        }
    };

    let utilization_flexure = if m_ed == 0.0 { 0.0 } else { m_ed / m_rd_prov };

    let a_sw_m2 = 2.0 * (PI * link_dia_m * link_dia_m * 0.25);
    let z_shear = 0.9 * d;
    let fck_mpa = input.fck_pa * 1.0e-6;
    let fyk_mpa = input.fyk_pa * 1.0e-6;
    let nu1 = (0.6 * (1.0 - fck_mpa / 250.0)).max(0.25);
    let v_rd_max = 0.5 * pack.phi_shear * input.width_m * z_shear * nu1 * f_cd;

    let s_max_geom = (0.75 * d).min(MAX_STIRRUP_SPACING_M);
    let rho_w_min = 0.08 * fck_mpa.sqrt() / fyk_mpa;
    let s_max_rho = a_sw_m2 / (input.width_m * rho_w_min);
    let s_max_shear = s_max_geom.min(s_max_rho);

    let shear_link_spacing_m = if v_ed == 0.0 {
        s_max_shear
    } else {
        (pack.phi_shear * a_sw_m2 * z_shear * f_yd / v_ed).min(s_max_shear)
    };

    let tol = 1.0e-12;
    let flexure_ok = flexure_feasible
        && utilization_flexure <= 1.0 + tol
        && as_prov_m2 >= as_req_m2 - tol
        && as_prov_m2 >= as_min_m2 - tol
        && as_prov_m2 <= as_max_m2 + tol;
    let shear_ok = v_ed <= v_rd_max + tol && shear_link_spacing_m >= 2.0 * link_dia_m;

    Ok(RcBeamDesignResult {
        as_req_m2,
        as_min_m2,
        as_prov_m2,
        bar_count,
        bar_dia_mm: input.main_bar_dia_mm,
        utilization_flexure,
        shear_link_spacing_m,
        compression_steel_needed,
        passed: flexure_ok && shear_ok,
    })
}

/// Checks a rectangular reinforced concrete column for combined axial force and uniaxial bending
/// (`P-M` interaction) using strain compatibility and the rectangular stress block from `pack`.
pub fn check_rc_column_pm(
    input: &RcColumnInput,
    pack: &DesignCodePack,
) -> Result<RcColumnCheckResult, DesignError> {
    pack.validate()?;
    validate_column_input(input)?;

    let b = input.width_m;
    let h = input.depth_m;
    let d_prime = input.cover_m;
    let d = h - d_prime;
    if d <= d_prime {
        return Err(DesignError::InvalidInput(format!(
            "cover_m ({d_prime}) must be < 0.5 * depth_m ({})",
            0.5 * h
        )));
    }

    let gross_area = b * h;
    if input.as_total_m2 >= gross_area {
        return Err(DesignError::InvalidInput(format!(
            "as_total_m2 ({}) must be < gross area ({gross_area})",
            input.as_total_m2
        )));
    }

    let f_cd = pack.fcd_pa(input.fck_pa);
    let sigma_cd = pack.eta_stress_block * f_cd;
    let f_yd = pack.fyd_pa(input.fyk_pa);
    let eps_yd = f_yd / REBAR_MODULUS_PA;

    let n_rd_max_n =
        pack.phi_axial * (sigma_cd * (gross_area - input.as_total_m2) + f_yd * input.as_total_m2);
    let n_rd_min_n = -pack.phi_flexure * f_yd * input.as_total_m2;

    let envelope = build_pm_envelope(input, pack, sigma_cd, f_yd, eps_yd, n_rd_min_n, n_rd_max_n);

    let m_ed = input.m_ed_nm.abs();
    let n_ed = input.n_ed_n;

    let m_rd_at_n_ed_nm = horizontal_moment_capacity(&envelope, n_ed);
    let axial_ratio = if n_ed > 0.0 {
        n_ed / n_rd_max_n
    } else if n_ed < 0.0 {
        if n_rd_min_n < 0.0 {
            n_ed / n_rd_min_n
        } else {
            f64::INFINITY
        }
    } else {
        0.0
    };

    let moment_ratio = if m_ed == 0.0 {
        0.0
    } else if m_rd_at_n_ed_nm > 0.0 {
        m_ed / m_rd_at_n_ed_nm
    } else {
        f64::INFINITY
    };

    let interaction_ratio = ray_interaction_ratio(&envelope, m_ed, n_ed, n_rd_min_n, n_rd_max_n);
    let rebar_ratio = input.as_total_m2 / gross_area;

    let tol = 1.0e-9;
    let rebar_ok = rebar_ratio >= pack.min_rebar_ratio - 1.0e-12
        && rebar_ratio <= pack.max_rebar_ratio + 1.0e-12;
    let passed = interaction_ratio.is_finite() && interaction_ratio <= 1.0 + tol && rebar_ok;

    Ok(RcColumnCheckResult {
        n_rd_max_n,
        n_rd_min_n,
        m_rd_at_n_ed_nm,
        axial_ratio,
        moment_ratio,
        interaction_ratio,
        rebar_ratio,
        passed,
    })
}

fn validate_beam_input(input: &RcBeamInput) -> Result<(), DesignError> {
    check_input_positive(input.width_m, "width_m")?;
    check_input_positive(input.depth_m, "depth_m")?;
    check_input_non_negative(input.cover_m, "cover_m")?;
    check_input_positive(input.fck_pa, "fck_pa")?;
    check_input_positive(input.fyk_pa, "fyk_pa")?;
    check_input_finite(input.m_ed_nm, "m_ed_nm")?;
    check_input_finite(input.v_ed_n, "v_ed_n")?;
    check_input_positive(input.link_dia_mm, "link_dia_mm")?;
    check_input_positive(input.main_bar_dia_mm, "main_bar_dia_mm")?;
    Ok(())
}

fn validate_column_input(input: &RcColumnInput) -> Result<(), DesignError> {
    check_input_positive(input.width_m, "width_m")?;
    check_input_positive(input.depth_m, "depth_m")?;
    check_input_positive(input.cover_m, "cover_m")?;
    check_input_positive(input.fck_pa, "fck_pa")?;
    check_input_positive(input.fyk_pa, "fyk_pa")?;
    check_input_non_negative(input.as_total_m2, "as_total_m2")?;
    check_input_finite(input.n_ed_n, "n_ed_n")?;
    check_input_finite(input.m_ed_nm, "m_ed_nm")?;
    Ok(())
}

fn interpolate_phi(pack: &DesignCodePack, eps_tension_signed: f64, eps_yd: f64) -> f64 {
    // `eps_tension_signed` uses compression-positive sign convention; tension is negative.
    let eps_t = -eps_tension_signed;
    if eps_t <= eps_yd {
        pack.phi_axial
    } else if eps_t >= ACI_TENSION_CONTROLLED_STRAIN || ACI_TENSION_CONTROLLED_STRAIN <= eps_yd {
        pack.phi_flexure
    } else {
        let t = (eps_t - eps_yd) / (ACI_TENSION_CONTROLLED_STRAIN - eps_yd);
        pack.phi_axial + t * (pack.phi_flexure - pack.phi_axial)
    }
}

fn build_pm_envelope(
    input: &RcColumnInput,
    pack: &DesignCodePack,
    sigma_cd: f64,
    f_yd: f64,
    eps_yd: f64,
    n_rd_min_n: f64,
    n_rd_max_n: f64,
) -> Vec<(f64, f64)> {
    let b = input.width_m;
    let h = input.depth_m;
    let d1 = input.cover_m;
    let d = h - d1;
    let as_half = 0.5 * input.as_total_m2;
    let y_s1 = 0.5 * h - d1;
    let y_s2 = -y_s1;

    let mut c_samples = Vec::with_capacity(220);
    let c_min = 1.0e-4 * h;
    let c_max = 20.0 * h;
    let log_min = c_min.ln();
    let log_max = c_max.ln();
    let grid_count = 200_usize;
    for idx in 0..=grid_count {
        let frac = (idx as f64) / (grid_count as f64);
        c_samples.push((log_min + frac * (log_max - log_min)).exp());
    }

    c_samples.push(d1);
    c_samples.push(d);
    c_samples.push(d * CONCRETE_ULTIMATE_STRAIN / (CONCRETE_ULTIMATE_STRAIN + eps_yd));
    c_samples.push(
        d * CONCRETE_ULTIMATE_STRAIN / (CONCRETE_ULTIMATE_STRAIN + ACI_TENSION_CONTROLLED_STRAIN),
    );
    c_samples.push(h / pack.lambda_stress_block);
    if eps_yd < CONCRETE_ULTIMATE_STRAIN {
        let ratio = 1.0 - eps_yd / CONCRETE_ULTIMATE_STRAIN;
        c_samples.push(d1 / ratio);
        c_samples.push(d / ratio);
    }

    c_samples.sort_by(f64::total_cmp);

    let mut points = Vec::with_capacity(c_samples.len() + 2);
    points.push((0.0, n_rd_min_n));

    for c in c_samples {
        let a = (pack.lambda_stress_block * c).min(h);
        let c_conc = sigma_cd * b * a;
        let y_conc = 0.5 * h - 0.5 * a;

        let eps_s1 = CONCRETE_ULTIMATE_STRAIN * (c - d1) / c;
        let eps_s2 = CONCRETE_ULTIMATE_STRAIN * (c - d) / c;
        let sigma_s1 = (REBAR_MODULUS_PA * eps_s1).clamp(-f_yd, f_yd);
        let sigma_s2 = (REBAR_MODULUS_PA * eps_s2).clamp(-f_yd, f_yd);

        // Subtract displaced concrete stress where steel lies within the rectangular stress block.
        let disp_1 = if a >= d1 { sigma_cd } else { 0.0 };
        let disp_2 = if a >= d { sigma_cd } else { 0.0 };
        let f_s1 = (sigma_s1 - disp_1) * as_half;
        let f_s2 = (sigma_s2 - disp_2) * as_half;

        let p_n = c_conc + f_s1 + f_s2;
        let m_n = (c_conc * y_conc + f_s1 * y_s1 + f_s2 * y_s2).max(0.0);

        let phi = interpolate_phi(pack, eps_s2, eps_yd);
        points.push((phi * m_n, phi * p_n));
    }

    points.push((0.0, n_rd_max_n));
    points
}

fn horizontal_moment_capacity(envelope: &[(f64, f64)], n_ed: f64) -> f64 {
    let mut max_m = 0.0_f64;
    for seg in envelope.windows(2) {
        let (m0, n0) = seg[0];
        let (m1, n1) = seg[1];
        let min_n = n0.min(n1);
        let max_n = n0.max(n1);
        if n_ed < min_n - 1.0e-9 || n_ed > max_n + 1.0e-9 {
            continue;
        }
        let dn = n1 - n0;
        if dn.abs() <= 1.0e-12 {
            max_m = max_m.max(m0).max(m1);
        } else {
            let u = ((n_ed - n0) / dn).clamp(0.0, 1.0);
            max_m = max_m.max(m0 + u * (m1 - m0));
        }
    }
    max_m
}

fn ray_interaction_ratio(
    envelope: &[(f64, f64)],
    m_d: f64,
    n_d: f64,
    n_rd_min_n: f64,
    n_rd_max_n: f64,
) -> f64 {
    if m_d == 0.0 && n_d == 0.0 {
        return 0.0;
    }
    if m_d == 0.0 {
        return if n_d > 0.0 {
            n_d / n_rd_max_n
        } else if n_rd_min_n < 0.0 {
            n_d / n_rd_min_n
        } else {
            f64::INFINITY
        };
    }

    let mut best_t = 0.0_f64;
    let mut found = false;
    for seg in envelope.windows(2) {
        let (m0, n0) = seg[0];
        let (m1, n1) = seg[1];
        let dm = m1 - m0;
        let dn = n1 - n0;
        let denom = dm * n_d - dn * m_d;
        if denom.abs() <= 1.0e-18 {
            continue;
        }
        let u = (n0 * m_d - m0 * n_d) / denom;
        let t = (n0 * dm - m0 * dn) / denom;
        if (-1.0e-9..=1.0 + 1.0e-9).contains(&u) && t > 0.0 {
            best_t = best_t.max(t);
            found = true;
        }
    }

    if found && best_t > 0.0 {
        1.0 / best_t
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::{RcBeamInput, RcColumnInput, check_rc_column_pm, design_rc_beam};
    use crate::error::DesignError;
    use crate::pack::DesignCodePack;

    #[test]
    fn textbook_rc_beam_300x500_c30_b500_180knm() -> Result<(), DesignError> {
        let pack = DesignCodePack::builtin("eurocode-generic")?;
        let input = RcBeamInput {
            width_m: 0.30,
            depth_m: 0.50,
            cover_m: 0.030,
            fck_pa: 30.0e6,
            fyk_pa: 500.0e6,
            m_ed_nm: 180.0e3,
            v_ed_n: 120.0e3,
            link_dia_mm: 8.0,
            main_bar_dia_mm: 20.0,
        };

        let res = design_rc_beam(&input, &pack)?;
        assert!(res.passed);
        assert!(!res.compression_steel_needed);

        // Hand-calculated equilibrium: d = 0.452 m, fcd = 17 MPa, fyd = 500/1.15 MPa.
        let d: f64 = 0.50 - 0.030 - 0.008 - 0.010;
        let sigma_cd = 0.85 * 30.0e6 / 1.5;
        let f_yd = 500.0e6 / 1.15;
        let k0 = 180.0e3 / (sigma_cd * 0.30 * d * d);
        let s = d * (1.0 - (1.0 - 2.0 * k0).sqrt());
        let expected_as_req = 180.0e3 / (f_yd * (d - 0.5 * s));

        assert!((res.as_req_m2 - expected_as_req).abs() < 1.0e-9);
        assert!((res.as_req_m2 * 1.0e6 - 1012.628).abs() < 0.05);
        assert_eq!(res.bar_count, 4);
        assert!((res.bar_dia_mm - 20.0).abs() < 1.0e-12);
        assert!((res.as_prov_m2 - 4.0 * PI * 0.020 * 0.020 * 0.25).abs() < 1.0e-12);
        assert!(res.utilization_flexure > 0.80 && res.utilization_flexure < 0.86);

        // Shear truss spacing: 2-leg 8 mm links at fyd = 434.78 MPa, z = 0.9 d.
        let a_sw = 2.0 * PI * 0.008 * 0.008 * 0.25;
        let expected_spacing = a_sw * (0.9 * d) * f_yd / 120.0e3;
        assert!((res.shear_link_spacing_m - expected_spacing).abs() < 1.0e-9);
        Ok(())
    }

    #[test]
    fn doubly_reinforced_beam_and_shear_crushing_limit() -> Result<(), DesignError> {
        let pack = DesignCodePack::builtin("iso-baseline")?;
        let high_moment = RcBeamInput {
            width_m: 0.30,
            depth_m: 0.50,
            cover_m: 0.030,
            fck_pa: 30.0e6,
            fyk_pa: 500.0e6,
            m_ed_nm: 360.0e3,
            v_ed_n: 100.0e3,
            link_dia_mm: 10.0,
            main_bar_dia_mm: 25.0,
        };
        let res = design_rc_beam(&high_moment, &pack)?;
        assert!(res.compression_steel_needed);
        assert!(res.passed);
        assert!(res.utilization_flexure <= 1.0);

        let crushed_strut = RcBeamInput {
            v_ed_n: 800.0e3,
            ..high_moment
        };
        let crushed_res = design_rc_beam(&crushed_strut, &pack)?;
        assert!(!crushed_res.passed);
        Ok(())
    }

    #[test]
    fn rc_column_pm_interaction_envelope_and_aci_phi_factor() -> Result<(), DesignError> {
        let ec = DesignCodePack::builtin("eurocode-generic")?;
        let as_8t20 = 8.0 * PI * 0.020 * 0.020 * 0.25;
        let base_col = RcColumnInput {
            width_m: 0.40,
            depth_m: 0.40,
            cover_m: 0.050,
            fck_pa: 30.0e6,
            fyk_pa: 500.0e6,
            as_total_m2: as_8t20,
            n_ed_n: 1_000.0e3,
            m_ed_nm: 200.0e3,
        };

        let safe = check_rc_column_pm(&base_col, &ec)?;
        assert!(safe.passed);
        assert!(safe.interaction_ratio < 1.0);
        assert!(safe.m_rd_at_n_ed_nm > 200.0e3);

        let expected_n_max = (0.85 * 30.0e6 / 1.5) * (0.16 - as_8t20) + (500.0e6 / 1.15) * as_8t20;
        assert!((safe.n_rd_max_n - expected_n_max).abs() < 1.0);

        // Pure axial overload must fail.
        let overload_axial = RcColumnInput {
            n_ed_n: expected_n_max + 250.0e3,
            m_ed_nm: 0.0,
            ..base_col
        };
        let fail_axial = check_rc_column_pm(&overload_axial, &ec)?;
        assert!(!fail_axial.passed);
        assert!(fail_axial.interaction_ratio > 1.0);

        // Pure bending capacity check.
        let overload_moment = RcColumnInput {
            n_ed_n: 0.0,
            m_ed_nm: 250.0e3,
            ..base_col
        };
        let fail_moment = check_rc_column_pm(&overload_moment, &ec)?;
        assert!(!fail_moment.passed);
        assert!(fail_moment.interaction_ratio > 1.0);

        // ACI pack applies lower phi_axial (0.65), reducing compression squash capacity.
        let aci = DesignCodePack::builtin("aci-generic")?;
        let aci_res = check_rc_column_pm(&base_col, &aci)?;
        let expected_aci_max = 0.65 * (0.85 * 30.0e6 * (0.16 - as_8t20) + 500.0e6 * as_8t20);
        assert!((aci_res.n_rd_max_n - expected_aci_max).abs() < 1.0);

        // Invalid input check.
        let bad_col = RcColumnInput {
            cover_m: 0.25,
            ..base_col
        };
        assert!(matches!(
            check_rc_column_pm(&bad_col, &ec),
            Err(DesignError::InvalidInput(_))
        ));
        Ok(())
    }
}
