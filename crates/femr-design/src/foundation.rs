//! Shallow footing (Meyerhof / Eurocode 7 bearing, sliding, overturning, and EC2 / ACI 318
//! punching shear) and rigid-cap pile group foundation checks.
//!
//! # Coordinate & Sign Convention
//!
//! All foundation checks use a right-handed 3D coordinate system with `+X` along footing width
//! `B_x`, `+Y` along footing length `L_y`, and `+Z` vertical upward from the base (`z = 0`) to
//! the top of the footing (`z = +h`):
//!
//! - Axial force `N` (`axial_n_kn`) is **compression positive** (downward force `-N` along `Z`).
//! - Horizontal shears `V_x`, `V_y` act at the top of the footing (`z = +h`) along `+X` and `+Y`.
//! - Moments `M_x`, `M_y` follow the right-hand rule about `+X` and `+Y`:
//!   - `+M_y` compresses the `+X` edge.
//!   - `+M_x` lifts the `+Y` edge and compresses the `-Y` edge.
//! - Transferring top-of-footing shears to the base (`r = (0, 0, +h)`, `r x F = (-h V_y, +h V_x, 0)`):
//!   - `M_base_y = M_y + h * V_x` -> `e_x = +M_base_y / N_total` (`+V_x` shifts pressure toward `+X`).
//!   - `M_base_x = M_x - h * V_y` -> `e_y = -M_base_x / N_total` (`+V_y` shifts pressure toward `+Y`).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::error::{
    DesignError, check_input_finite, check_input_non_negative, check_input_positive,
};
use crate::pack::DesignCodePack;

/// Characteristic reinforced concrete unit weight used for footing self-weight in `kN/m^3`.
pub const CONCRETE_UNIT_WEIGHT_KN_M3: f64 = 25.0;

/// Maximum supported internal soil friction angle in degrees (strictly below `90` deg).
const MAX_FRICTION_ANGLE_DEG: f64 = 85.0;

/// Interior column perimeter constant `alpha_s` in ACI 318-19 Table 22.6.5.2.
const ACI_INTERIOR_ALPHA_S: f64 = 40.0;

/// Punching shear code branch selected from the active [`DesignCodePack`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PunchingShearCode {
    /// Eurocode 2 (EN 1992-1-1 §6.4.4) check at the `2d` control perimeter.
    Eurocode2,
    /// ACI 318-19 (§22.6) two-way shear check at the `d/2` critical perimeter.
    Aci318,
}

/// Input specification for an isolated rectangular shallow footing check.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShallowFootingInput {
    /// Footing width `B_x` along global `X` in meters (`> 0`).
    pub width_bx_m: f64,
    /// Footing length `L_y` along global `Y` in meters (`> 0`).
    pub length_ly_m: f64,
    /// Footing slab thickness `h` in meters (`> 0`).
    pub thickness_h_m: f64,
    /// Embedment depth `D_f` from ground surface to footing base in meters (`>= 0`).
    pub embedment_d_m: f64,
    /// Supported column dimension `c_x` along `X` in meters (`0 < c_x <= width_bx_m`).
    pub column_cx_m: f64,
    /// Supported column dimension `c_y` along `Y` in meters (`0 < c_y <= length_ly_m`).
    pub column_cy_m: f64,
    /// Effective slab flexural/shear depth `d` in meters (`0 < d < thickness_h_m`).
    pub effective_depth_d_m: f64,
    /// Effective soil cohesion `c'` (or undrained shear strength `c_u` when `phi = 0`) in kPa (`>= 0`).
    pub cohesion_kpa: f64,
    /// Effective soil internal friction angle `phi'` in degrees (`0 <= phi < 85`).
    pub friction_angle_deg: f64,
    /// Effective soil unit weight `gamma` in `kN/m^3` (`> 0`).
    pub unit_weight_kn_m3: f64,
    /// Footing-base to soil sliding friction coefficient `mu` (`>= 0`).
    pub base_friction_coeff: f64,
    /// Global bearing safety factor `FS` applied to `q_ult` (`> 0`).
    pub bearing_safety_factor: f64,
    /// Vertical axial force `N` at top of footing in kN (compression positive).
    pub axial_n_kn: f64,
    /// Horizontal shear force `V_x` at top of footing along `+X` in kN.
    pub shear_vx_kn: f64,
    /// Horizontal shear force `V_y` at top of footing along `+Y` in kN.
    pub shear_vy_kn: f64,
    /// Bending moment `M_x` at top of footing about `+X` (right-hand rule) in kN*m.
    pub moment_mx_knm: f64,
    /// Bending moment `M_y` at top of footing about `+Y` (right-hand rule) in kN*m.
    pub moment_my_knm: f64,
    /// Characteristic concrete cylinder compressive strength `f_ck` / `f'_c` in MPa (`> 0`).
    pub fck_mpa: f64,
}

/// Output summary of a shallow footing geotechnical and punching shear check.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShallowFootingResult {
    /// Total vertical load at footing base (column axial plus concrete self-weight) in kN.
    pub n_total_kn: f64,
    /// Total base moment about `+X` (`M_x - h * V_y`) in kN*m.
    pub m_base_x_knm: f64,
    /// Total base moment about `+Y` (`M_y + h * V_x`) in kN*m.
    pub m_base_y_knm: f64,
    /// Signed base resultant eccentricity along `X` (`e_x = M_base_y / N_total`) in meters.
    pub eccentricity_x_m: f64,
    /// Signed base resultant eccentricity along `Y` (`e_y = -M_base_x / N_total`) in meters.
    pub eccentricity_y_m: f64,
    /// Meyerhof effective width `B'_x = max(B_x - 2|e_x|, 0)` in meters.
    pub effective_width_m: f64,
    /// Meyerhof effective length `L'_y = max(L_y - 2|e_y|, 0)` in meters.
    pub effective_length_m: f64,
    /// `true` when `|e_x| / B_x + |e_y| / L_y <= 1/6` (no base uplift).
    pub in_kernel: bool,
    /// Uniform effective bearing pressure `q_eff = N_total / (B'_x * L'_y)` in kPa.
    pub q_eff_kpa: f64,
    /// Ultimate bearing capacity `q_ult` from Meyerhof / EC7 factors in kPa.
    pub q_ult_kpa: f64,
    /// Allowable bearing capacity `q_allow = q_ult / FS` in kPa.
    pub q_allow_kpa: f64,
    /// Bearing demand-to-capacity ratio `q_eff / q_allow`.
    pub bearing_utilization: f64,
    /// Sliding demand-to-capacity ratio `H_ed / (N_total * mu)`.
    pub sliding_utilization: f64,
    /// Governing overturning ratio `M_ot / M_res` across the `X` and `Y` axes.
    pub overturning_utilization: f64,
    /// Punching shear code branch applied based on `code_pack`.
    pub punching_shear_code: PunchingShearCode,
    /// Punching shear demand-to-capacity ratio.
    pub punching_shear_utilization: f64,
    /// Governing utilization across bearing, sliding, overturning, and punching shear.
    pub overall_utilization: f64,
    /// `true` when `in_kernel` holds and `overall_utilization <= 1.0`.
    pub passed: bool,
}

/// Plan coordinate of an individual pile relative to the pile-cap load reference point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PileCoordinate {
    /// Pile center `X` coordinate in meters.
    pub x_m: f64,
    /// Pile center `Y` coordinate in meters.
    pub y_m: f64,
}

/// Input specification for a rigid-cap pile group check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PileGroupInput {
    /// Plan coordinates of each pile in the group (must be non-empty).
    pub piles: Vec<PileCoordinate>,
    /// Single-pile design axial compression capacity in kN (`> 0`).
    pub axial_capacity_kn: f64,
    /// Single-pile design axial tension (uplift) capacity in kN (`>= 0`).
    pub tension_capacity_kn: f64,
    /// Single-pile design lateral shear capacity in kN (`> 0`).
    pub lateral_capacity_kn: f64,
    /// Single-pile elastic axial stiffness `k_p` in `kN/m` (`> 0`).
    pub pile_axial_stiffness_kn_m: f64,
    /// Pile group efficiency factor `eta_g` (`0 < eta_g <= 1.0`).
    pub group_efficiency: f64,
    /// Total vertical axial load `N` on the pile cap in kN (compression positive).
    pub axial_n_kn: f64,
    /// Total horizontal shear `V_x` along `+X` in kN.
    pub shear_vx_kn: f64,
    /// Total horizontal shear `V_y` along `+Y` in kN.
    pub shear_vy_kn: f64,
    /// Total bending moment `M_x` about `+X` (right-hand rule: `+M_x` compresses `-Y`) in kN*m.
    pub moment_mx_knm: f64,
    /// Total bending moment `M_y` about `+Y` (right-hand rule: `+M_y` compresses `+X`) in kN*m.
    pub moment_my_knm: f64,
}

/// Individual pile force distribution and utilization ratios in a rigid-cap pile group.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PileReaction {
    /// Zero-based index of this pile in [`PileGroupInput::piles`].
    pub pile_index: usize,
    /// Pile `X` coordinate in meters.
    pub x_m: f64,
    /// Pile `Y` coordinate in meters.
    pub y_m: f64,
    /// Axial pile reaction `P_i` in kN (compression positive, tension negative).
    pub axial_load_kn: f64,
    /// Lateral shear force `H_i` carried by this pile in kN.
    pub lateral_load_kn: f64,
    /// Axial compression demand-to-capacity ratio (using `group_efficiency`).
    pub compression_utilization: f64,
    /// Axial tension demand-to-capacity ratio (using `group_efficiency`).
    pub tension_utilization: f64,
    /// Lateral shear demand-to-capacity ratio.
    pub lateral_utilization: f64,
    /// Governing utilization for this pile across compression, tension, and lateral checks.
    pub governing_utilization: f64,
}

/// Output summary of a rigid-cap pile group check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PileGroupResult {
    /// Per-pile reactions and utilization ratios.
    pub pile_reactions: Vec<PileReaction>,
    /// Maximum axial compression force among all piles in kN.
    pub max_compression_kn: f64,
    /// Minimum axial force among all piles in kN (negative indicates tension/uplift).
    pub min_axial_kn: f64,
    /// Maximum axial compression utilization across all piles.
    pub max_compression_utilization: f64,
    /// Maximum axial tension utilization across all piles.
    pub max_tension_utilization: f64,
    /// Maximum lateral shear utilization across all piles.
    pub max_lateral_utilization: f64,
    /// Elastic group settlement `(N / (n * k_p)) / group_efficiency` in millimeters.
    pub settlement_mm: f64,
    /// Governing utilization across all piles and failure modes.
    pub overall_utilization: f64,
    /// `true` when `overall_utilization <= 1.0`.
    pub passed: bool,
}

/// Checks an isolated rectangular shallow footing for bearing capacity, sliding, overturning,
/// base-kernel uplift, and punching shear under `code_pack`.
///
/// Bearing capacity uses Meyerhof (1963) shape and depth factors (`s_c, s_q, s_gamma`,
/// `d_c, d_q, d_gamma`) with `N_q = exp(pi * tan(phi)) * tan^2(pi/4 + phi/2)`,
/// `N_c = (N_q - 1) / tan(phi)` (Prandtl limit `2 + pi` at `phi = 0`), and Eurocode 7 Annex D
/// `N_gamma = 2 * (N_q - 1) * tan(phi)`.
///
/// Punching shear dispatches to ACI 318-19 §22.6 (`d/2` critical perimeter) when `code_pack.id`
/// contains `"aci"` (case-insensitive), and to Eurocode 2 EN 1992-1-1 §6.4.4 (`2d` control
/// perimeter) otherwise.
pub fn check_shallow_footing(
    input: &ShallowFootingInput,
    code_pack: &DesignCodePack,
) -> Result<ShallowFootingResult, DesignError> {
    code_pack.validate()?;
    validate_shallow_footing_input(input)?;

    let footing_area = input.width_bx_m * input.length_ly_m;
    let self_weight_kn = CONCRETE_UNIT_WEIGHT_KN_M3 * footing_area * input.thickness_h_m;
    let n_total_kn = input.axial_n_kn + self_weight_kn;
    if n_total_kn <= 0.0 {
        return Err(DesignError::InvalidInput(format!(
            "total vertical load at footing base must be > 0, got {n_total_kn} kN"
        )));
    }

    // Strict right-hand-rule transfer from top of footing (z = +h) to base (z = 0):
    // r x F = (0, 0, h) x (V_x, V_y, -N) = (-h * V_y, +h * V_x, 0).
    let m_base_y_knm = input.moment_my_knm + input.thickness_h_m * input.shear_vx_kn;
    let m_base_x_knm = input.moment_mx_knm - input.thickness_h_m * input.shear_vy_kn;

    // Upward soil resultant +N_total at (e_x, e_y, 0) produces moment (+e_y * N_total, -e_x * N_total, 0).
    // Equilibrium requires e_x = +M_base_y / N_total and e_y = -M_base_x / N_total.
    let eccentricity_x_m = m_base_y_knm / n_total_kn;
    let eccentricity_y_m = -m_base_x_knm / n_total_kn;

    let kernel_ratio =
        eccentricity_x_m.abs() / input.width_bx_m + eccentricity_y_m.abs() / input.length_ly_m;
    let in_kernel = kernel_ratio <= (1.0 / 6.0) + 1.0e-12;

    let effective_width_m = (input.width_bx_m - 2.0 * eccentricity_x_m.abs()).max(0.0);
    let effective_length_m = (input.length_ly_m - 2.0 * eccentricity_y_m.abs()).max(0.0);

    let (q_eff_kpa, q_ult_kpa, q_allow_kpa, bearing_utilization) =
        if effective_width_m > 0.0 && effective_length_m > 0.0 {
            let q_eff = n_total_kn / (effective_width_m * effective_length_m);
            let q_ult = meyerhof_ec7_bearing_capacity_kpa(
                effective_width_m,
                effective_length_m,
                input.embedment_d_m,
                input.cohesion_kpa,
                input.friction_angle_deg,
                input.unit_weight_kn_m3,
            );
            let q_allow = q_ult / input.bearing_safety_factor;
            let util = if q_allow > 0.0 {
                q_eff / q_allow
            } else {
                f64::INFINITY
            };
            (q_eff, q_ult, q_allow, util)
        } else {
            (f64::INFINITY, 0.0, 0.0, f64::INFINITY)
        };

    // Sliding check: H_ed = sqrt(V_x^2 + V_y^2), H_res = N_total * mu.
    let h_ed_kn = input.shear_vx_kn.hypot(input.shear_vy_kn);
    let h_res_kn = n_total_kn * input.base_friction_coeff;
    let sliding_utilization = if h_ed_kn == 0.0 {
        0.0
    } else if h_res_kn > 0.0 {
        h_ed_kn / h_res_kn
    } else {
        f64::INFINITY
    };

    // Overturning check: M_res_y = N_total * B_x / 2, M_res_x = N_total * L_y / 2.
    let m_res_y = n_total_kn * 0.5 * input.width_bx_m;
    let m_res_x = n_total_kn * 0.5 * input.length_ly_m;
    let ot_util_y = m_base_y_knm.abs() / m_res_y;
    let ot_util_x = m_base_x_knm.abs() / m_res_x;
    let overturning_utilization = ot_util_x.max(ot_util_y);

    // Punching shear check (EC2 §6.4.4 vs ACI 318-19 §22.6).
    let (punching_shear_code, punching_shear_utilization) =
        if code_pack.id.to_ascii_lowercase().contains("aci") {
            (
                PunchingShearCode::Aci318,
                aci318_punching_shear_utilization(input, code_pack),
            )
        } else {
            (
                PunchingShearCode::Eurocode2,
                ec2_punching_shear_utilization(input, code_pack),
            )
        };

    let overall_utilization = bearing_utilization
        .max(sliding_utilization)
        .max(overturning_utilization)
        .max(punching_shear_utilization);
    let passed = in_kernel && overall_utilization.is_finite() && overall_utilization <= 1.0;

    Ok(ShallowFootingResult {
        n_total_kn,
        m_base_x_knm,
        m_base_y_knm,
        eccentricity_x_m,
        eccentricity_y_m,
        effective_width_m,
        effective_length_m,
        in_kernel,
        q_eff_kpa,
        q_ult_kpa,
        q_allow_kpa,
        bearing_utilization,
        sliding_utilization,
        overturning_utilization,
        punching_shear_code,
        punching_shear_utilization,
        overall_utilization,
        passed,
    })
}

/// Checks a rigid-cap pile group using Navier biaxial axial load distribution, uniform lateral
/// shear sharing, and elastic group settlement.
///
/// Axial load on pile `i` relative to the pile-group centroid `(x_c, y_c)` follows the right-hand
/// rule (`+M_y` compresses `+X`, `+M_x` compresses `-Y`):
///
/// `P_i = N / n + M_y * (x_i - x_c) / sum((x_j - x_c)^2) - M_x * (y_i - y_c) / sum((y_j - y_c)^2)`
pub fn check_pile_group(input: &PileGroupInput) -> Result<PileGroupResult, DesignError> {
    validate_pile_group_input(input)?;

    let n_piles = input.piles.len();
    let n_f = n_piles as f64;

    let x_c = input.piles.iter().map(|p| p.x_m).sum::<f64>() / n_f;
    let y_c = input.piles.iter().map(|p| p.y_m).sum::<f64>() / n_f;

    let sum_dx2: f64 = input.piles.iter().map(|p| (p.x_m - x_c).powi(2)).sum();
    let sum_dy2: f64 = input.piles.iter().map(|p| (p.y_m - y_c).powi(2)).sum();

    if sum_dx2 == 0.0 && input.moment_my_knm.abs() > 0.0 {
        return Err(DesignError::InvalidInput(
            "pile group has zero X-inertia (sum(dx^2) = 0) and cannot resist non-zero moment_my_knm"
                .to_string(),
        ));
    }
    if sum_dy2 == 0.0 && input.moment_mx_knm.abs() > 0.0 {
        return Err(DesignError::InvalidInput(
            "pile group has zero Y-inertia (sum(dy^2) = 0) and cannot resist non-zero moment_mx_knm"
                .to_string(),
        ));
    }

    let eff_comp_cap = input.axial_capacity_kn * input.group_efficiency;
    let eff_tens_cap = input.tension_capacity_kn * input.group_efficiency;
    let lateral_per_pile = input.shear_vx_kn.hypot(input.shear_vy_kn) / n_f;
    let lateral_util = lateral_per_pile / input.lateral_capacity_kn;

    let mut pile_reactions = Vec::with_capacity(n_piles);
    let mut max_compression_kn = f64::NEG_INFINITY;
    let mut min_axial_kn = f64::INFINITY;
    let mut max_compression_utilization: f64 = 0.0;
    let mut max_tension_utilization: f64 = 0.0;
    let mut max_lateral_utilization: f64 = 0.0;

    for (idx, pile) in input.piles.iter().enumerate() {
        let dx = pile.x_m - x_c;
        let dy = pile.y_m - y_c;

        let term_my = if sum_dx2 > 0.0 {
            input.moment_my_knm * dx / sum_dx2
        } else {
            0.0
        };
        let term_mx = if sum_dy2 > 0.0 {
            -input.moment_mx_knm * dy / sum_dy2
        } else {
            0.0
        };
        let axial_load_kn = input.axial_n_kn / n_f + term_my + term_mx;

        let (compression_utilization, tension_utilization) = if axial_load_kn >= 0.0 {
            (axial_load_kn / eff_comp_cap, 0.0)
        } else {
            let tens_util = if eff_tens_cap > 0.0 {
                (-axial_load_kn) / eff_tens_cap
            } else {
                f64::INFINITY
            };
            (0.0, tens_util)
        };

        let governing_utilization = compression_utilization
            .max(tension_utilization)
            .max(lateral_util);

        max_compression_kn = max_compression_kn.max(axial_load_kn);
        min_axial_kn = min_axial_kn.min(axial_load_kn);
        max_compression_utilization = max_compression_utilization.max(compression_utilization);
        max_tension_utilization = max_tension_utilization.max(tension_utilization);
        max_lateral_utilization = max_lateral_utilization.max(lateral_util);

        pile_reactions.push(PileReaction {
            pile_index: idx,
            x_m: pile.x_m,
            y_m: pile.y_m,
            axial_load_kn,
            lateral_load_kn: lateral_per_pile,
            compression_utilization,
            tension_utilization,
            lateral_utilization: lateral_util,
            governing_utilization,
        });
    }

    let settlement_mm = ((input.axial_n_kn / (n_f * input.pile_axial_stiffness_kn_m))
        / input.group_efficiency)
        * 1000.0;

    let overall_utilization = max_compression_utilization
        .max(max_tension_utilization)
        .max(max_lateral_utilization);
    let passed = overall_utilization.is_finite() && overall_utilization <= 1.0;

    Ok(PileGroupResult {
        pile_reactions,
        max_compression_kn,
        min_axial_kn,
        max_compression_utilization,
        max_tension_utilization,
        max_lateral_utilization,
        settlement_mm,
        overall_utilization,
        passed,
    })
}

fn validate_shallow_footing_input(input: &ShallowFootingInput) -> Result<(), DesignError> {
    check_input_positive(input.width_bx_m, "width_bx_m")?;
    check_input_positive(input.length_ly_m, "length_ly_m")?;
    check_input_positive(input.thickness_h_m, "thickness_h_m")?;
    check_input_non_negative(input.embedment_d_m, "embedment_d_m")?;
    check_input_positive(input.column_cx_m, "column_cx_m")?;
    check_input_positive(input.column_cy_m, "column_cy_m")?;
    check_input_positive(input.effective_depth_d_m, "effective_depth_d_m")?;

    if input.column_cx_m > input.width_bx_m {
        return Err(DesignError::InvalidInput(format!(
            "column_cx_m ({}) must be <= width_bx_m ({})",
            input.column_cx_m, input.width_bx_m
        )));
    }
    if input.column_cy_m > input.length_ly_m {
        return Err(DesignError::InvalidInput(format!(
            "column_cy_m ({}) must be <= length_ly_m ({})",
            input.column_cy_m, input.length_ly_m
        )));
    }
    if input.effective_depth_d_m >= input.thickness_h_m {
        return Err(DesignError::InvalidInput(format!(
            "effective_depth_d_m ({}) must be < thickness_h_m ({})",
            input.effective_depth_d_m, input.thickness_h_m
        )));
    }

    check_input_non_negative(input.cohesion_kpa, "cohesion_kpa")?;
    check_input_non_negative(input.friction_angle_deg, "friction_angle_deg")?;
    if input.friction_angle_deg >= MAX_FRICTION_ANGLE_DEG {
        return Err(DesignError::InvalidInput(format!(
            "friction_angle_deg must be < {MAX_FRICTION_ANGLE_DEG}, got {}",
            input.friction_angle_deg
        )));
    }
    check_input_positive(input.unit_weight_kn_m3, "unit_weight_kn_m3")?;
    check_input_non_negative(input.base_friction_coeff, "base_friction_coeff")?;
    check_input_positive(input.bearing_safety_factor, "bearing_safety_factor")?;

    check_input_finite(input.axial_n_kn, "axial_n_kn")?;
    check_input_finite(input.shear_vx_kn, "shear_vx_kn")?;
    check_input_finite(input.shear_vy_kn, "shear_vy_kn")?;
    check_input_finite(input.moment_mx_knm, "moment_mx_knm")?;
    check_input_finite(input.moment_my_knm, "moment_my_knm")?;
    check_input_positive(input.fck_mpa, "fck_mpa")?;

    Ok(())
}

fn validate_pile_group_input(input: &PileGroupInput) -> Result<(), DesignError> {
    if input.piles.is_empty() {
        return Err(DesignError::InvalidInput(
            "pile group must contain at least one pile".to_string(),
        ));
    }
    for (idx, pile) in input.piles.iter().enumerate() {
        if !pile.x_m.is_finite() || !pile.y_m.is_finite() {
            return Err(DesignError::InvalidInput(format!(
                "pile[{idx}] coordinates must be finite, got ({}, {})",
                pile.x_m, pile.y_m
            )));
        }
    }

    check_input_positive(input.axial_capacity_kn, "axial_capacity_kn")?;
    check_input_non_negative(input.tension_capacity_kn, "tension_capacity_kn")?;
    check_input_positive(input.lateral_capacity_kn, "lateral_capacity_kn")?;
    check_input_positive(input.pile_axial_stiffness_kn_m, "pile_axial_stiffness_kn_m")?;

    if !(input.group_efficiency.is_finite()
        && input.group_efficiency > 0.0
        && input.group_efficiency <= 1.0)
    {
        return Err(DesignError::InvalidInput(format!(
            "group_efficiency must be finite and in (0, 1], got {}",
            input.group_efficiency
        )));
    }

    check_input_finite(input.axial_n_kn, "axial_n_kn")?;
    check_input_finite(input.shear_vx_kn, "shear_vx_kn")?;
    check_input_finite(input.shear_vy_kn, "shear_vy_kn")?;
    check_input_finite(input.moment_mx_knm, "moment_mx_knm")?;
    check_input_finite(input.moment_my_knm, "moment_my_knm")?;

    Ok(())
}

/// Computes ultimate bearing capacity `q_ult` (kPa) using Meyerhof (1963) shape and depth factors
/// with Eurocode 7 Annex D bearing capacity factors `N_q`, `N_c`, and `N_gamma`.
fn meyerhof_ec7_bearing_capacity_kpa(
    effective_width_x: f64,
    effective_length_y: f64,
    embedment_d_m: f64,
    cohesion_kpa: f64,
    friction_angle_deg: f64,
    unit_weight_kn_m3: f64,
) -> f64 {
    let b_prime = effective_width_x.min(effective_length_y);
    let l_prime = effective_width_x.max(effective_length_y);
    let b_over_l = b_prime / l_prime;
    let depth_ratio = (embedment_d_m / b_prime).min(1.0);

    let phi = friction_angle_deg.to_radians();
    let (n_c, n_q, n_gamma, s_c, s_q, s_gamma, d_c, d_q, d_gamma) = if phi <= 1.0e-12 {
        let s_c = 1.0 + 0.2 * b_over_l;
        let d_c = 1.0 + 0.2 * depth_ratio;
        (2.0 + PI, 1.0, 0.0, s_c, 1.0, 1.0, d_c, 1.0, 1.0)
    } else {
        let tan_phi = phi.tan();
        let sqrt_kp = (0.25 * PI + 0.5 * phi).tan();
        let k_p = sqrt_kp * sqrt_kp;
        let n_q = (PI * tan_phi).exp() * k_p;
        let n_c = (n_q - 1.0) / tan_phi;
        let n_gamma = 2.0 * (n_q - 1.0) * tan_phi;

        let s_c = 1.0 + 0.2 * k_p * b_over_l;
        let s_q = 1.0 + 0.1 * k_p * b_over_l;
        let s_gamma = s_q;

        let d_c = 1.0 + 0.2 * sqrt_kp * depth_ratio;
        let d_q = 1.0 + 0.1 * sqrt_kp * depth_ratio;
        let d_gamma = d_q;

        (n_c, n_q, n_gamma, s_c, s_q, s_gamma, d_c, d_q, d_gamma)
    };

    let q_surcharge = unit_weight_kn_m3 * embedment_d_m;
    cohesion_kpa * n_c * s_c * d_c
        + q_surcharge * n_q * s_q * d_q
        + 0.5 * unit_weight_kn_m3 * b_prime * n_gamma * s_gamma * d_gamma
}

/// Eurocode 2 (EN 1992-1-1 §6.4.4) punching shear utilization at control distance `a <= 2d`.
fn ec2_punching_shear_utilization(input: &ShallowFootingInput, pack: &DesignCodePack) -> f64 {
    if input.axial_n_kn <= 0.0 {
        return 0.0;
    }

    let d = input.effective_depth_d_m;
    let overhang_x = 0.5 * (input.width_bx_m - input.column_cx_m);
    let overhang_y = 0.5 * (input.length_ly_m - input.column_cy_m);
    let a_eff = (2.0 * d).min(overhang_x).min(overhang_y);
    if a_eff <= 0.0 {
        return 0.0;
    }

    let u_a = 2.0 * (input.column_cx_m + input.column_cy_m) + 2.0 * PI * a_eff;
    let a_ctrl = (input.column_cx_m * input.column_cy_m
        + 2.0 * (input.column_cx_m + input.column_cy_m) * a_eff
        + PI * a_eff * a_eff)
        .min(input.width_bx_m * input.length_ly_m);
    let a_footing = input.width_bx_m * input.length_ly_m;

    let v_ed_red_kn = (input.axial_n_kn * (1.0 - a_ctrl / a_footing)).max(0.0);
    if v_ed_red_kn == 0.0 {
        return 0.0;
    }

    let v_ed_mpa = (v_ed_red_kn * 1.0e-3) / (u_a * d);

    let d_mm = d * 1000.0;
    let k = (1.0 + (200.0 / d_mm).sqrt()).min(2.0);
    let c_rd_c = 0.18 / pack.gamma_c;
    let rho_l = pack.min_rebar_ratio.clamp(0.0, 0.02);
    let v_min = 0.035 * k.powf(1.5) * input.fck_mpa.sqrt();
    let v_rd_c_base = (c_rd_c * k * (100.0 * rho_l * input.fck_mpa).cbrt()).max(v_min);
    let v_rd_c = v_rd_c_base * (2.0 * d / a_eff);

    v_ed_mpa / v_rd_c
}

/// ACI 318-19 (§22.6) two-way punching shear utilization at the `d/2` critical perimeter.
fn aci318_punching_shear_utilization(input: &ShallowFootingInput, pack: &DesignCodePack) -> f64 {
    if input.axial_n_kn <= 0.0 {
        return 0.0;
    }

    let d = input.effective_depth_d_m;
    let b_x_crit = (input.column_cx_m + d).min(input.width_bx_m);
    let b_y_crit = (input.column_cy_m + d).min(input.length_ly_m);
    let b_0 = 2.0 * (b_x_crit + b_y_crit);
    let a_ctrl = b_x_crit * b_y_crit;
    let a_footing = input.width_bx_m * input.length_ly_m;

    let v_u_kn = (input.axial_n_kn * (1.0 - a_ctrl / a_footing)).max(0.0);
    if v_u_kn == 0.0 {
        return 0.0;
    }

    let beta_c =
        input.column_cx_m.max(input.column_cy_m) / input.column_cx_m.min(input.column_cy_m);
    let d_mm = d * 1000.0;
    let lambda_s = (2.0 / (1.0 + 0.004 * d_mm)).sqrt().min(1.0);
    let sqrt_fc = input.fck_mpa.sqrt();

    let v_c1 = 0.33 * lambda_s * sqrt_fc;
    let v_c2 = 0.17 * (1.0 + 2.0 / beta_c) * lambda_s * sqrt_fc;
    let v_c3 = 0.083 * (2.0 + ACI_INTERIOR_ALPHA_S * d / b_0) * lambda_s * sqrt_fc;
    let v_c_mpa = v_c1.min(v_c2).min(v_c3);

    let phi_v_c_kn = pack.phi_shear * v_c_mpa * b_0 * d * 1.0e3;
    v_u_kn / phi_v_c_kn
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::{
        CONCRETE_UNIT_WEIGHT_KN_M3, PileCoordinate, PileGroupInput, PunchingShearCode,
        ShallowFootingInput, check_pile_group, check_shallow_footing,
    };
    use crate::error::DesignError;
    use crate::pack::DesignCodePack;

    fn sample_footing() -> ShallowFootingInput {
        ShallowFootingInput {
            width_bx_m: 3.0,
            length_ly_m: 3.0,
            thickness_h_m: 0.6,
            embedment_d_m: 1.2,
            column_cx_m: 0.4,
            column_cy_m: 0.4,
            effective_depth_d_m: 0.52,
            cohesion_kpa: 10.0,
            friction_angle_deg: 30.0,
            unit_weight_kn_m3: 18.0,
            base_friction_coeff: 0.5,
            bearing_safety_factor: 3.0,
            axial_n_kn: 1200.0,
            shear_vx_kn: 100.0,
            shear_vy_kn: 0.0,
            moment_mx_knm: 0.0,
            moment_my_knm: 150.0,
            fck_mpa: 30.0,
        }
    }

    #[test]
    fn shallow_footing_ec7_meyerhof_and_ec2_punching_analytical_parity() -> Result<(), DesignError>
    {
        let pack = DesignCodePack::builtin("eurocode-generic")?;
        let input = sample_footing();
        let res = check_shallow_footing(&input, &pack)?;

        // Analytical hand calculation.
        let n_total = 1200.0 + CONCRETE_UNIT_WEIGHT_KN_M3 * 3.0 * 3.0 * 0.6;
        let m_base_y = 150.0 + 0.6 * 100.0;
        let e_x = m_base_y / n_total;
        let b_eff = 3.0 - 2.0 * e_x;
        let l_eff = 3.0;
        let q_eff = n_total / (b_eff * l_eff);

        let phi = 30.0_f64.to_radians();
        let tan_phi = phi.tan();
        let sqrt_kp = (0.25 * PI + 0.5 * phi).tan();
        let k_p = sqrt_kp * sqrt_kp;
        let n_q = (PI * tan_phi).exp() * k_p;
        let n_c = (n_q - 1.0) / tan_phi;
        let n_gamma = 2.0 * (n_q - 1.0) * tan_phi;
        let s_c = 1.0 + 0.2 * k_p * (b_eff / l_eff);
        let s_q = 1.0 + 0.1 * k_p * (b_eff / l_eff);
        let d_ratio = (1.2 / b_eff).min(1.0);
        let d_c = 1.0 + 0.2 * sqrt_kp * d_ratio;
        let d_q = 1.0 + 0.1 * sqrt_kp * d_ratio;
        let q_ult = 10.0 * n_c * s_c * d_c
            + (18.0 * 1.2) * n_q * s_q * d_q
            + 0.5 * 18.0 * b_eff * n_gamma * s_q * d_q;
        let q_allow = q_ult / 3.0;
        let bearing_util = q_eff / q_allow;

        let sliding_util = 100.0 / (n_total * 0.5);
        let overturning_util = m_base_y / (n_total * 1.5);

        // EC2 punching shear at 2d = 1.04 m.
        let u_1 = 2.0 * (0.4 + 0.4) + 2.0 * PI * 1.04;
        let a_ctrl = 0.4 * 0.4 + 2.0 * (0.4 + 0.4) * 1.04 + PI * 1.04 * 1.04;
        let v_ed_red = 1200.0 * (1.0 - a_ctrl / 9.0);
        let v_ed_mpa = (v_ed_red * 1.0e-3) / (u_1 * 0.52);
        let k = (1.0 + (200.0_f64 / 520.0).sqrt()).min(2.0);
        let v_min = 0.035 * k.powf(1.5) * 30.0_f64.sqrt();
        let v_rd_c = ((0.18 / 1.5) * k * (100.0 * pack.min_rebar_ratio * 30.0).cbrt()).max(v_min);
        let ec2_punch_util = v_ed_mpa / v_rd_c;

        assert!(res.passed);
        assert!(res.in_kernel);
        assert_eq!(res.punching_shear_code, PunchingShearCode::Eurocode2);
        assert!((res.n_total_kn - n_total).abs() / n_total < 1.0e-9);
        assert!((res.q_ult_kpa - q_ult).abs() / q_ult < 5.0e-3);
        assert!((res.bearing_utilization - bearing_util).abs() / bearing_util < 5.0e-3);
        assert!((res.sliding_utilization - sliding_util).abs() / sliding_util < 5.0e-3);
        assert!((res.overturning_utilization - overturning_util).abs() / overturning_util < 5.0e-3);
        assert!((res.punching_shear_utilization - ec2_punch_util).abs() / ec2_punch_util < 5.0e-3);
        Ok(())
    }

    #[test]
    fn shallow_footing_aci318_punching_shear_analytical_parity() -> Result<(), DesignError> {
        let pack = DesignCodePack::builtin("aci-generic")?;
        let input = sample_footing();
        let res = check_shallow_footing(&input, &pack)?;

        let b_crit = 0.4 + 0.52;
        let b_0 = 4.0 * b_crit;
        let a_ctrl = b_crit * b_crit;
        let v_u = 1200.0 * (1.0 - a_ctrl / 9.0);
        let lambda_s = (2.0_f64 / (1.0 + 0.004 * 520.0)).sqrt().min(1.0);
        let v_c = 0.33 * lambda_s * 30.0_f64.sqrt();
        let phi_v_c = 0.75 * v_c * b_0 * 0.52 * 1.0e3;
        let aci_punch_util = v_u / phi_v_c;

        assert_eq!(res.punching_shear_code, PunchingShearCode::Aci318);
        assert!((res.punching_shear_utilization - aci_punch_util).abs() / aci_punch_util < 5.0e-3);
        Ok(())
    }

    #[test]
    fn shallow_footing_biaxial_shear_sign_convention_gate() -> Result<(), DesignError> {
        let pack = DesignCodePack::builtin("eurocode-generic")?;

        // Pure +Vx must shift center of pressure toward +X (e_x > 0, e_y = 0).
        let mut vx_only = sample_footing();
        vx_only.shear_vx_kn = 200.0;
        vx_only.shear_vy_kn = 0.0;
        vx_only.moment_mx_knm = 0.0;
        vx_only.moment_my_knm = 0.0;
        let res_vx = check_shallow_footing(&vx_only, &pack)?;
        assert!(res_vx.m_base_y_knm > 0.0);
        assert!(res_vx.eccentricity_x_m > 0.0);
        assert!(res_vx.eccentricity_y_m.abs() < 1.0e-12);
        let expected_ex = (vx_only.thickness_h_m * vx_only.shear_vx_kn) / res_vx.n_total_kn;
        assert!((res_vx.eccentricity_x_m - expected_ex).abs() < 1.0e-12);

        // Pure +Vy must produce negative M_base_x (-h * Vy) and shift pressure toward +Y (e_y > 0, e_x = 0).
        let mut vy_only = sample_footing();
        vy_only.shear_vx_kn = 0.0;
        vy_only.shear_vy_kn = 200.0;
        vy_only.moment_mx_knm = 0.0;
        vy_only.moment_my_knm = 0.0;
        let res_vy = check_shallow_footing(&vy_only, &pack)?;
        assert!(res_vy.m_base_x_knm < 0.0);
        assert!(res_vy.eccentricity_y_m > 0.0);
        assert!(res_vy.eccentricity_x_m.abs() < 1.0e-12);
        let expected_ey = (vy_only.thickness_h_m * vy_only.shear_vy_kn) / res_vy.n_total_kn;
        assert!((res_vy.eccentricity_y_m - expected_ey).abs() < 1.0e-12);

        // Combined +Vx and +Vy shifts pressure into the (+X, +Y) quadrant.
        let mut biaxial = sample_footing();
        biaxial.shear_vx_kn = 180.0;
        biaxial.shear_vy_kn = 150.0;
        biaxial.moment_mx_knm = 0.0;
        biaxial.moment_my_knm = 0.0;
        let res_bi = check_shallow_footing(&biaxial, &pack)?;
        assert!(res_bi.eccentricity_x_m > 0.0);
        assert!(res_bi.eccentricity_y_m > 0.0);
        Ok(())
    }

    #[test]
    fn four_pile_symmetric_cap_matches_analytical_navier_reactions() -> Result<(), DesignError> {
        let input = PileGroupInput {
            piles: vec![
                PileCoordinate {
                    x_m: -1.0,
                    y_m: -1.5,
                },
                PileCoordinate {
                    x_m: 1.0,
                    y_m: -1.5,
                },
                PileCoordinate {
                    x_m: -1.0,
                    y_m: 1.5,
                },
                PileCoordinate { x_m: 1.0, y_m: 1.5 },
            ],
            axial_capacity_kn: 1000.0,
            tension_capacity_kn: 300.0,
            lateral_capacity_kn: 100.0,
            pile_axial_stiffness_kn_m: 100_000.0,
            group_efficiency: 0.8,
            axial_n_kn: 2000.0,
            shear_vx_kn: 120.0,
            shear_vy_kn: 160.0,
            moment_mx_knm: -600.0,
            moment_my_knm: 400.0,
        };

        let res = check_pile_group(&input)?;

        // Analytical Navier distribution:
        // P_i = 2000/4 + 400 * x_i / 4 - (-600) * y_i / 9 = 500 + 100*x_i + (200/3)*y_i.
        let expected_p = [300.0, 500.0, 500.0, 700.0];
        assert_eq!(res.pile_reactions.len(), 4);
        for (reaction, &p_exp) in res.pile_reactions.iter().zip(&expected_p) {
            assert!((reaction.axial_load_kn - p_exp).abs() / p_exp < 1.0e-3);
            assert!((reaction.lateral_load_kn - 50.0).abs() / 50.0 < 1.0e-3);
        }

        // Verify exact global equilibrium of pile reactions.
        let sum_p: f64 = res.pile_reactions.iter().map(|r| r.axial_load_kn).sum();
        let sum_my: f64 = res
            .pile_reactions
            .iter()
            .map(|r| r.x_m * r.axial_load_kn)
            .sum();
        let sum_mx_react: f64 = res
            .pile_reactions
            .iter()
            .map(|r| r.y_m * r.axial_load_kn)
            .sum();
        assert!((sum_p - input.axial_n_kn).abs() < 1.0e-9);
        assert!((sum_my - input.moment_my_knm).abs() < 1.0e-9);
        assert!((sum_mx_react + input.moment_mx_knm).abs() < 1.0e-9);

        // Max compression = 700 kN against effective capacity 1000 * 0.8 = 800 kN -> util = 0.875.
        assert!((res.max_compression_kn - 700.0).abs() < 1.0e-9);
        assert!((res.min_axial_kn - 300.0).abs() < 1.0e-9);
        assert!((res.max_compression_utilization - 0.875).abs() < 1.0e-3);
        assert!(res.max_tension_utilization.abs() < 1.0e-12);
        assert!((res.max_lateral_utilization - 0.5).abs() < 1.0e-3);
        assert!((res.settlement_mm - 6.25).abs() / 6.25 < 1.0e-3);
        assert!((res.overall_utilization - 0.875).abs() < 1.0e-3);
        assert!(res.passed);
        Ok(())
    }

    #[test]
    fn foundation_rejects_invalid_inputs() -> Result<(), DesignError> {
        let pack = DesignCodePack::builtin("eurocode-generic")?;

        let mut bad_depth = sample_footing();
        bad_depth.effective_depth_d_m = bad_depth.thickness_h_m;
        assert!(matches!(
            check_shallow_footing(&bad_depth, &pack),
            Err(DesignError::InvalidInput(_))
        ));

        let empty_piles = PileGroupInput {
            piles: Vec::new(),
            axial_capacity_kn: 1000.0,
            tension_capacity_kn: 200.0,
            lateral_capacity_kn: 100.0,
            pile_axial_stiffness_kn_m: 100_000.0,
            group_efficiency: 0.85,
            axial_n_kn: 500.0,
            shear_vx_kn: 0.0,
            shear_vy_kn: 0.0,
            moment_mx_knm: 0.0,
            moment_my_knm: 0.0,
        };
        assert!(matches!(
            check_pile_group(&empty_piles),
            Err(DesignError::InvalidInput(_))
        ));
        Ok(())
    }
}
