//! Reinforced concrete rectangular beam flexural/shear design and capacity, and column `P-M`
//! interaction checks.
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

/// Rectangular reinforced concrete beam section with closed shear links, in SI units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RcBeamSection {
    /// Section width `b` in meters (`> 0`).
    pub width_m: f64,
    /// Overall section depth `h` in meters (`> 0`).
    pub depth_m: f64,
    /// Clear concrete cover to the outer shear links in meters (`>= 0`).
    pub cover_m: f64,
    /// Shear link bar diameter in millimeters (`> 0`).
    pub link_dia_mm: f64,
    /// Shear link spacing `s` along the span in meters (`> 0`).
    pub link_spacing_m: f64,
    /// Number of vertical link legs crossing a shear plane (`>= 1`, `2` for a closed link).
    pub link_legs: u32,
}

/// One face of longitudinal reinforcement: `count` bars of equal diameter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RcBarLayer {
    /// Number of bars in the layer (`0` gives zero flexural resistance on that face).
    pub count: u32,
    /// Bar diameter in millimeters (`> 0`).
    pub dia_mm: f64,
}

/// Input for the design resistance of an existing (already detailed) rectangular RC beam.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RcBeamCapacityInput {
    /// Section geometry and shear links.
    pub section: RcBeamSection,
    /// Bottom bars: tension steel for sagging, compression steel for hogging.
    pub bottom: RcBarLayer,
    /// Top bars: tension steel for hogging, compression steel for sagging.
    pub top: RcBarLayer,
    /// Characteristic concrete cylinder compressive strength `f_ck` in Pa (`> 0`).
    pub fck_pa: f64,
    /// Characteristic reinforcing steel yield strength `f_yk` in Pa (`> 0`).
    pub fyk_pa: f64,
}

/// Flexural equilibrium branch that produced a face's design moment resistance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RcFlexureRegime {
    /// Stress-block depth `s` is within the ductility cap `s <= lambda * 0.45 * d`; the tension
    /// steel yields and `M_Rd = A_s f_yd (d - s / 2)`.
    SinglyReinforced,
    /// Tension steel exceeds the ductility cap and no effective compression bars exist; the
    /// resistance is held at the capped stress block `M_Rd = M_lim`.
    CappedStressBlock,
    /// Tension steel exceeds the ductility cap; compression bars at `f_yd` balance the excess
    /// tension (up to their own capacity) at lever arm `d - d'`, added to `M_lim`.
    CompressionSteel,
}

/// Design moment resistance of one bending direction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RcFlexureCapacity {
    /// Design moment resistance `M_Rd` in N*m (`>= 0`).
    pub m_rd_nm: f64,
    /// Effective depth `d` to the tension bar centroid in meters.
    pub effective_depth_m: f64,
    /// Uncapped neutral-axis ratio `x / d = A_s f_yd / (eta f_cd b lambda d)`.
    pub neutral_axis_ratio: f64,
    /// Equilibrium branch used for `m_rd_nm`.
    pub regime: RcFlexureRegime,
}

/// Design resistances of a detailed rectangular RC beam section.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RcBeamCapacity {
    /// Sagging resistance `M_Rd` (bottom bars in tension).
    pub sagging: RcFlexureCapacity,
    /// Hogging resistance `M_Rd,neg` (top bars in tension), reported as a magnitude.
    pub hogging: RcFlexureCapacity,
    /// Link shear resistance `V_Rd,s = phi_shear (A_sw / s) z f_yd cot(theta)` in N, with
    /// `cot(theta) = 1` and `z = 0.9 d` from the sagging effective depth.
    pub v_rd_s_n: f64,
    /// Strut crushing limit `V_Rd,max = 0.5 phi_shear b z nu_1 f_cd` in N (`cot(theta) = 1`).
    pub v_rd_max_n: f64,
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

    let limit = stress_block_limit(pack, sigma_cd, input.width_m, d);
    let x_max = limit.x_max;
    let s_max = limit.s_max;
    let m_lim = limit.m_lim;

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

    // `design_rc_beam` sizes its own compression bars, so the excess tension is never capped.
    let m_rd_prov = if !flexure_feasible {
        m_lim
    } else {
        let lever = FlexureLever {
            width_m: input.width_m,
            d,
            d_prime,
        };
        provided_flexural_resistance(
            pack,
            sigma_cd,
            &lever,
            &limit,
            as_prov_m2 * f_yd,
            f64::INFINITY,
        )
        .0
    };

    let utilization_flexure = if m_ed == 0.0 { 0.0 } else { m_ed / m_rd_prov };

    let a_sw_m2 = 2.0 * (PI * link_dia_m * link_dia_m * 0.25);
    let z_shear = 0.9 * d;
    let fck_mpa = input.fck_pa * 1.0e-6;
    let fyk_mpa = input.fyk_pa * 1.0e-6;
    let v_rd_max = strut_crushing_resistance(pack, input.width_m, z_shear, input.fck_pa);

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

/// Computes the design resistances of a detailed rectangular RC beam under `pack`.
///
/// Flexure uses the same rectangular stress block and ductility cap (`x / d <= 0.45`, so
/// `s <= lambda * 0.45 * d`) as [`design_rc_beam`]. Above the cap the excess tension is carried by
/// the opposite-face bars at `f_yd` when they sit inside the capped compression zone (`d' < 0.45 d`),
/// limited to their own yield force; otherwise the resistance stays at the capped stress block.
/// [`RcFlexureCapacity::regime`] reports which branch applies. Shear uses a 45-degree truss
/// (`cot(theta) = 1`) with `link_legs` legs per link.
pub fn rc_beam_capacity(
    input: &RcBeamCapacityInput,
    pack: &DesignCodePack,
) -> Result<RcBeamCapacity, DesignError> {
    pack.validate()?;
    validate_capacity_input(input)?;

    let sec = &input.section;
    let link_dia_m = sec.link_dia_mm * 1.0e-3;
    let min_width = 2.0 * (sec.cover_m + link_dia_m);
    if sec.width_m <= min_width {
        return Err(DesignError::InvalidInput(format!(
            "width_m ({}) must exceed 2 * (cover_m + link_dia) ({min_width})",
            sec.width_m
        )));
    }

    let sigma_cd = pack.eta_stress_block * pack.fcd_pa(input.fck_pa);
    let f_yd = pack.fyd_pa(input.fyk_pa);
    let sagging = face_flexural_capacity(
        pack,
        sec,
        &input.bottom,
        &input.top,
        sigma_cd,
        f_yd,
        "bottom",
    )?;
    let hogging =
        face_flexural_capacity(pack, sec, &input.top, &input.bottom, sigma_cd, f_yd, "top")?;

    let z_shear = 0.9 * sagging.effective_depth_m;
    let a_sw_m2 = f64::from(sec.link_legs) * (PI * link_dia_m * link_dia_m * 0.25);
    let v_rd_s_n = pack.phi_shear * (a_sw_m2 / sec.link_spacing_m) * z_shear * f_yd;
    let v_rd_max_n = strut_crushing_resistance(pack, sec.width_m, z_shear, input.fck_pa);

    Ok(RcBeamCapacity {
        sagging,
        hogging,
        v_rd_s_n,
        v_rd_max_n,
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

/// Ductility-capped rectangular stress block for one effective depth.
#[derive(Debug, Clone, Copy)]
struct StressBlockLimit {
    /// Neutral-axis depth cap `0.45 d` in meters.
    x_max: f64,
    /// Stress-block depth cap `min(lambda x_max, d)` in meters.
    s_max: f64,
    /// Singly reinforced limiting moment at `s_max` in N*m.
    m_lim: f64,
}

/// Section lever geometry: width, tension effective depth, and compression bar depth `d'`.
#[derive(Debug, Clone, Copy)]
struct FlexureLever {
    width_m: f64,
    d: f64,
    d_prime: f64,
}

fn stress_block_limit(
    pack: &DesignCodePack,
    sigma_cd: f64,
    width_m: f64,
    d: f64,
) -> StressBlockLimit {
    let x_max = MAX_SINGLY_NEUTRAL_AXIS_RATIO * d;
    let s_max = (pack.lambda_stress_block * x_max).min(d);
    let m_lim = pack.phi_flexure * sigma_cd * width_m * s_max * (d - 0.5 * s_max);
    StressBlockLimit {
        x_max,
        s_max,
        m_lim,
    }
}

/// Returns `(M_Rd, regime)` for tension force `t_prov = A_s f_yd`. Above the ductility cap the
/// excess tension is balanced by compression bars at lever `d - d'`, limited to
/// `max_compression_force_n` (`f64::INFINITY` when the bars are sized to suit).
fn provided_flexural_resistance(
    pack: &DesignCodePack,
    sigma_cd: f64,
    lever: &FlexureLever,
    limit: &StressBlockLimit,
    t_prov: f64,
    max_compression_force_n: f64,
) -> (f64, RcFlexureRegime) {
    let s_prov = t_prov / (sigma_cd * lever.width_m);
    if s_prov <= limit.s_max {
        let m_rd = pack.phi_flexure * t_prov * (lever.d - 0.5 * s_prov);
        return (m_rd, RcFlexureRegime::SinglyReinforced);
    }
    let t_concrete = sigma_cd * lever.width_m * limit.s_max;
    let t_excess = (t_prov - t_concrete).min(max_compression_force_n);
    let regime = if t_excess > 0.0 {
        RcFlexureRegime::CompressionSteel
    } else {
        RcFlexureRegime::CappedStressBlock
    };
    let m_rd = limit.m_lim + pack.phi_flexure * t_excess * (lever.d - lever.d_prime);
    (m_rd, regime)
}

/// Strut crushing resistance `0.5 phi_shear b z nu_1 f_cd` (N) for `cot(theta) = 1`.
fn strut_crushing_resistance(pack: &DesignCodePack, width_m: f64, z_m: f64, fck_pa: f64) -> f64 {
    let f_cd = pack.fcd_pa(fck_pa);
    let fck_mpa = fck_pa * 1.0e-6;
    let nu1 = (0.6 * (1.0 - fck_mpa / 250.0)).max(0.25);
    0.5 * pack.phi_shear * width_m * z_m * nu1 * f_cd
}

fn face_flexural_capacity(
    pack: &DesignCodePack,
    sec: &RcBeamSection,
    tension: &RcBarLayer,
    compression: &RcBarLayer,
    sigma_cd: f64,
    f_yd: f64,
    face: &str,
) -> Result<RcFlexureCapacity, DesignError> {
    let link_dia_m = sec.link_dia_mm * 1.0e-3;
    let d = sec.depth_m - (sec.cover_m + link_dia_m + 0.5 * tension.dia_mm * 1.0e-3);
    if d <= 0.0 {
        return Err(DesignError::InvalidInput(format!(
            "{face} effective depth must be > 0, got {d} (depth_m={}, cover_m={}, link_dia_mm={}, bar dia_mm={})",
            sec.depth_m, sec.cover_m, sec.link_dia_mm, tension.dia_mm
        )));
    }
    let lever = FlexureLever {
        width_m: sec.width_m,
        d,
        d_prime: sec.cover_m + link_dia_m + 0.5 * compression.dia_mm * 1.0e-3,
    };
    let limit = stress_block_limit(pack, sigma_cd, sec.width_m, d);
    let compression_effective =
        compression.count > 0 && lever.d_prime < limit.x_max && lever.d - lever.d_prime > 0.0;
    let max_compression_force_n = if compression_effective {
        layer_area_m2(compression) * f_yd
    } else {
        0.0
    };

    let t_prov = layer_area_m2(tension) * f_yd;
    let (m_rd_nm, regime) = provided_flexural_resistance(
        pack,
        sigma_cd,
        &lever,
        &limit,
        t_prov,
        max_compression_force_n,
    );
    let neutral_axis_ratio = t_prov / (sigma_cd * sec.width_m * pack.lambda_stress_block * d);
    Ok(RcFlexureCapacity {
        m_rd_nm,
        effective_depth_m: d,
        neutral_axis_ratio,
        regime,
    })
}

fn layer_area_m2(layer: &RcBarLayer) -> f64 {
    let dia_m = layer.dia_mm * 1.0e-3;
    f64::from(layer.count) * PI * dia_m * dia_m * 0.25
}

fn validate_capacity_input(input: &RcBeamCapacityInput) -> Result<(), DesignError> {
    let sec = &input.section;
    check_input_positive(sec.width_m, "width_m")?;
    check_input_positive(sec.depth_m, "depth_m")?;
    check_input_non_negative(sec.cover_m, "cover_m")?;
    check_input_positive(sec.link_dia_mm, "link_dia_mm")?;
    check_input_positive(sec.link_spacing_m, "link_spacing_m")?;
    if sec.link_legs == 0 {
        return Err(DesignError::InvalidInput(
            "link_legs must be >= 1".to_string(),
        ));
    }
    check_input_positive(input.bottom.dia_mm, "bottom.dia_mm")?;
    check_input_positive(input.top.dia_mm, "top.dia_mm")?;
    check_input_positive(input.fck_pa, "fck_pa")?;
    check_input_positive(input.fyk_pa, "fyk_pa")?;
    Ok(())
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

    use super::{
        RcBarLayer, RcBeamCapacityInput, RcBeamInput, RcBeamSection, RcColumnInput,
        RcFlexureRegime, check_rc_column_pm, design_rc_beam, rc_beam_capacity,
    };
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

    /// Studio schedule section: 300x550 mm, 40 mm cover, B10 links at 200 mm, C30/37, B500B.
    fn studio_capacity_input(bottom: RcBarLayer, top: RcBarLayer) -> RcBeamCapacityInput {
        RcBeamCapacityInput {
            section: RcBeamSection {
                width_m: 0.300,
                depth_m: 0.550,
                cover_m: 0.040,
                link_dia_mm: 10.0,
                link_spacing_m: 0.200,
                link_legs: 2,
            },
            bottom,
            top,
            fck_pa: 30.0e6,
            fyk_pa: 500.0e6,
        }
    }

    #[test]
    fn rc_beam_capacity_matches_studio_3b25_3b20_b10_at_200() -> Result<(), DesignError> {
        let pack = DesignCodePack::builtin("eurocode-generic")?;
        assert!((pack.alpha_cc - 0.85).abs() < 1.0e-12);
        assert!((pack.gamma_c - 1.5).abs() < 1.0e-12);
        assert!((pack.gamma_s - 1.15).abs() < 1.0e-12);
        assert!((pack.eta_stress_block - 1.0).abs() < 1.0e-12);
        assert!((pack.lambda_stress_block - 0.8).abs() < 1.0e-12);
        assert!((pack.phi_flexure - 1.0).abs() < 1.0e-12);
        assert!((pack.phi_shear - 1.0).abs() < 1.0e-12);

        let input = studio_capacity_input(
            RcBarLayer {
                count: 3,
                dia_mm: 25.0,
            },
            RcBarLayer {
                count: 3,
                dia_mm: 20.0,
            },
        );
        let cap = rc_beam_capacity(&input, &pack)?;

        // Studio: M_Rd = 271.941 kN*m, V_Rd,s = 149.823 kN, M_Rd,neg = 184.327 kN*m.
        assert!((cap.sagging.m_rd_nm - 271.941e3).abs() < 0.05e3);
        assert!((cap.v_rd_s_n - 149.823e3).abs() < 0.1e3);
        assert!((cap.hogging.m_rd_nm - 184.327e3).abs() < 0.05e3);

        // Neither face reaches the x/d = 0.45 cap, so the studio's s <= 0.36 d cap is inactive.
        assert_eq!(cap.sagging.regime, RcFlexureRegime::SinglyReinforced);
        assert_eq!(cap.hogging.regime, RcFlexureRegime::SinglyReinforced);
        assert!(cap.sagging.neutral_axis_ratio < 0.45);
        assert!(cap.hogging.neutral_axis_ratio < 0.45);
        assert!((cap.sagging.effective_depth_m - 0.4875).abs() < 1.0e-12);
        assert!((cap.hogging.effective_depth_m - 0.4900).abs() < 1.0e-12);

        // V_Rd,max = 0.5 b z nu1 f_cd with z = 0.9 d and nu1 = 0.6 (1 - 30 / 250).
        let expected_v_max = 0.5 * 0.300 * (0.9 * 0.4875) * (0.6 * (1.0 - 30.0 / 250.0)) * 17.0e6;
        assert!((cap.v_rd_max_n - expected_v_max).abs() < 1.0e-6);
        Ok(())
    }

    #[test]
    fn rc_beam_capacity_above_ductility_cap_reports_regime() -> Result<(), DesignError> {
        let pack = DesignCodePack::builtin("eurocode-generic")?;
        let heavy = RcBarLayer {
            count: 6,
            dia_mm: 32.0,
        };
        let no_top = RcBarLayer {
            count: 0,
            dia_mm: 20.0,
        };
        let capped = rc_beam_capacity(&studio_capacity_input(heavy, no_top), &pack)?;
        assert_eq!(capped.sagging.regime, RcFlexureRegime::CappedStressBlock);
        assert!(capped.sagging.neutral_axis_ratio > 0.45);

        // Studio formula with s capped at 0.36 d (lambda * 0.45 = 0.8 * 0.45 = 0.36).
        let d = 0.550 - 0.040 - 0.010 - 0.016;
        let f_cd = 0.85 * 30.0e6 / 1.5;
        let s_cap = 0.36 * d;
        let studio_m = s_cap * f_cd * 0.300 * (d - 0.5 * s_cap);
        assert!((capped.sagging.m_rd_nm - studio_m).abs() < 1.0e-6 * studio_m);
        assert_eq!(capped.hogging.regime, RcFlexureRegime::SinglyReinforced);
        assert!(capped.hogging.m_rd_nm.abs() < 1.0e-9);

        let top = RcBarLayer {
            count: 3,
            dia_mm: 20.0,
        };
        let doubly = rc_beam_capacity(&studio_capacity_input(heavy, top), &pack)?;
        assert_eq!(doubly.sagging.regime, RcFlexureRegime::CompressionSteel);
        let f_yd = 500.0e6 / 1.15;
        let a_top = 3.0 * PI * 0.020 * 0.020 * 0.25;
        let d_prime = 0.040 + 0.010 + 0.010;
        let expected = studio_m + a_top * f_yd * (d - d_prime);
        assert!((doubly.sagging.m_rd_nm - expected).abs() < 1.0e-6 * expected);

        let bad = RcBeamCapacityInput {
            section: RcBeamSection {
                link_legs: 0,
                ..studio_capacity_input(heavy, top).section
            },
            ..studio_capacity_input(heavy, top)
        };
        assert!(matches!(
            rc_beam_capacity(&bad, &pack),
            Err(DesignError::InvalidInput(_))
        ));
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
