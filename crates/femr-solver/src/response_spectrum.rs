//! Seismic response-spectrum analysis with Eurocode 8 and ASCE 7-22 design spectra
//! and SRSS / Der Kiureghian (1981) CQC modal combination.

use std::collections::BTreeMap;

use femr_core::{FemrError, NodeId, StructuralModel};

use crate::modal::ModalSolution;

/// Standard gravitational acceleration `g` in `m/s^2`.
const STANDARD_GRAVITY_M_S2: f64 = 9.806_65;

/// Minimum allowable Euclidean norm for a seismic excitation direction vector.
const MIN_DIRECTION_NORM: f64 = 1e-12;

/// Seismic horizontal elastic/design acceleration response spectrum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DesignSpectrum {
    /// Eurocode 8 (EN 1998-1 §3.2.2.2 elastic / §3.2.2.5 design) 4-branch horizontal spectrum.
    Eurocode8 {
        /// Reference peak ground acceleration `a_gR` on type A ground in `m/s^2`.
        ag_m_s2: f64,
        /// Soil factor `S` (`> 0`).
        soil_s: f64,
        /// Lower limit of the constant spectral acceleration branch `T_B` in seconds.
        tb_s: f64,
        /// Upper limit of the constant spectral acceleration branch `T_C` in seconds.
        tc_s: f64,
        /// Beginning of the constant displacement response range `T_D` in seconds.
        td_s: f64,
        /// Behavior factor `q` (`>= 1.0`; `1.0` selects the elastic spectrum).
        behavior_q: f64,
        /// Importance factor `gamma_I` (`> 0`).
        importance_gamma_i: f64,
    },
    /// ASCE 7-22 (§11.4.5) 4-branch horizontal design response spectrum.
    Asce7 {
        /// Design spectral response acceleration parameter at short periods `S_DS` in `g`.
        sds_g: f64,
        /// Design spectral response acceleration parameter at 1-second period `S_D1` in `g`.
        sd1_g: f64,
        /// Long-period transition period `T_L` in seconds.
        tl_s: f64,
        /// Response modification coefficient `R` (`>= 1.0`).
        r_factor: f64,
        /// Seismic importance factor `I_e` (`> 0`).
        importance_ie: f64,
    },
}

impl DesignSpectrum {
    /// Eurocode 8 Type 1 elastic/design spectrum for Ground Type B
    /// (`S = 1.2`, `T_B = 0.15 s`, `T_C = 0.50 s`, `T_D = 2.00 s`, EN 1998-1 Table 3.2).
    #[must_use]
    pub const fn ec8_type1_soil_b(ag_m_s2: f64, behavior_q: f64, importance_gamma_i: f64) -> Self {
        Self::Eurocode8 {
            ag_m_s2,
            soil_s: 1.2,
            tb_s: 0.15,
            tc_s: 0.50,
            td_s: 2.00,
            behavior_q,
            importance_gamma_i,
        }
    }

    /// Eurocode 8 Type 2 elastic/design spectrum for Ground Type B
    /// (`S = 1.35`, `T_B = 0.05 s`, `T_C = 0.25 s`, `T_D = 1.20 s`, EN 1998-1 Table 3.3).
    #[must_use]
    pub const fn ec8_type2_soil_b(ag_m_s2: f64, behavior_q: f64, importance_gamma_i: f64) -> Self {
        Self::Eurocode8 {
            ag_m_s2,
            soil_s: 1.35,
            tb_s: 0.05,
            tc_s: 0.25,
            td_s: 1.20,
            behavior_q,
            importance_gamma_i,
        }
    }

    /// Validates all spectrum parameters for physical consistency and finiteness.
    pub fn validate(&self) -> Result<(), FemrError> {
        match *self {
            Self::Eurocode8 {
                ag_m_s2,
                soil_s,
                tb_s,
                tc_s,
                td_s,
                behavior_q,
                importance_gamma_i,
            } => {
                check_non_negative(ag_m_s2, "ag_m_s2")?;
                check_positive(soil_s, "soil_s")?;
                check_positive(tb_s, "tb_s")?;
                check_positive(tc_s, "tc_s")?;
                check_positive(td_s, "td_s")?;
                if tc_s < tb_s {
                    return Err(FemrError::InvalidParameter(format!(
                        "Eurocode 8 tc_s ({tc_s}) must be >= tb_s ({tb_s})"
                    )));
                }
                if td_s < tc_s {
                    return Err(FemrError::InvalidParameter(format!(
                        "Eurocode 8 td_s ({td_s}) must be >= tc_s ({tc_s})"
                    )));
                }
                if !(behavior_q.is_finite() && behavior_q >= 1.0) {
                    return Err(FemrError::InvalidParameter(format!(
                        "Eurocode 8 behavior_q must be finite and >= 1.0, got {behavior_q}"
                    )));
                }
                check_positive(importance_gamma_i, "importance_gamma_i")?;
                Ok(())
            }
            Self::Asce7 {
                sds_g,
                sd1_g,
                tl_s,
                r_factor,
                importance_ie,
            } => {
                check_positive(sds_g, "sds_g")?;
                check_positive(sd1_g, "sd1_g")?;
                check_positive(tl_s, "tl_s")?;
                let ts_s = sd1_g / sds_g;
                if tl_s < ts_s {
                    return Err(FemrError::InvalidParameter(format!(
                        "ASCE 7 tl_s ({tl_s}) must be >= T_S = sd1_g / sds_g ({ts_s})"
                    )));
                }
                if !(r_factor.is_finite() && r_factor >= 1.0) {
                    return Err(FemrError::InvalidParameter(format!(
                        "ASCE 7 r_factor must be finite and >= 1.0, got {r_factor}"
                    )));
                }
                check_positive(importance_ie, "importance_ie")?;
                Ok(())
            }
        }
    }

    /// Returns the corner period `T_C` (Eurocode 8) or `T_S = S_D1 / S_DS` (ASCE 7) in seconds.
    pub fn corner_period_s(&self) -> Result<f64, FemrError> {
        self.validate()?;
        match *self {
            Self::Eurocode8 { tc_s, .. } => Ok(tc_s),
            Self::Asce7 { sds_g, sd1_g, .. } => Ok(sd1_g / sds_g),
        }
    }

    /// Evaluates the design spectral acceleration `S_d(T)` in `m/s^2` at vibration period `period_s`.
    pub fn spectral_acceleration_m_s2(&self, period_s: f64) -> Result<f64, FemrError> {
        self.validate()?;
        check_non_negative(period_s, "period_s")?;

        match *self {
            Self::Eurocode8 {
                ag_m_s2,
                soil_s,
                tb_s,
                tc_s,
                td_s,
                behavior_q,
                importance_gamma_i,
            } => {
                let ag = ag_m_s2 * importance_gamma_i;
                if (behavior_q - 1.0).abs() <= 1e-12 {
                    Ok(ec8_elastic_sa(ag, soil_s, tb_s, tc_s, td_s, period_s))
                } else {
                    Ok(ec8_design_sa(
                        ag, soil_s, tb_s, tc_s, td_s, behavior_q, period_s,
                    ))
                }
            }
            Self::Asce7 {
                sds_g,
                sd1_g,
                tl_s,
                r_factor,
                importance_ie,
            } => {
                let sa_g = asce7_base_sa_g(sds_g, sd1_g, tl_s, period_s);
                Ok(sa_g * STANDARD_GRAVITY_M_S2 * (importance_ie / r_factor))
            }
        }
    }

    /// Evaluates the 5%-damped elastic spectral acceleration `S_e(T)` in `m/s^2` (`q = 1` / `R = 1`),
    /// used for elastic demand spectra and the Eurocode 8 Annex B N2 target displacement method.
    pub fn elastic_spectral_acceleration_m_s2(&self, period_s: f64) -> Result<f64, FemrError> {
        self.validate()?;
        check_non_negative(period_s, "period_s")?;

        match *self {
            Self::Eurocode8 {
                ag_m_s2,
                soil_s,
                tb_s,
                tc_s,
                td_s,
                importance_gamma_i,
                ..
            } => {
                let ag = ag_m_s2 * importance_gamma_i;
                Ok(ec8_elastic_sa(ag, soil_s, tb_s, tc_s, td_s, period_s))
            }
            Self::Asce7 {
                sds_g,
                sd1_g,
                tl_s,
                importance_ie,
                ..
            } => {
                let sa_g = asce7_base_sa_g(sds_g, sd1_g, tl_s, period_s);
                Ok(sa_g * STANDARD_GRAVITY_M_S2 * importance_ie)
            }
        }
    }
}

/// Modal combination rule for response-spectrum peak response aggregation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModalCombinationRule {
    /// Square Root of Sum of Squares (SRSS).
    Srss,
    /// Complete Quadratic Combination (Der Kiureghian, 1981) with uniform modal damping ratio.
    Cqc {
        /// Viscous modal damping ratio `zeta` in `(0, 1)` (typically `0.05`).
        damping_ratio: f64,
    },
}

impl ModalCombinationRule {
    /// Validates the modal combination rule parameters.
    pub fn validate(&self) -> Result<(), FemrError> {
        match *self {
            Self::Srss => Ok(()),
            Self::Cqc { damping_ratio } => {
                if !(damping_ratio.is_finite() && damping_ratio > 0.0 && damping_ratio < 1.0) {
                    return Err(FemrError::InvalidParameter(format!(
                        "CQC damping_ratio must be finite and in (0, 1), got {damping_ratio}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Input configuration for linear modal response-spectrum analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResponseSpectrumConfig {
    /// Horizontal design or elastic acceleration spectrum.
    pub spectrum: DesignSpectrum,
    /// Seismic excitation direction vector `[dx, dy, dz]` (automatically normalized to unit length).
    pub direction: [f64; 3],
    /// Modal response combination rule (SRSS or CQC).
    pub combination: ModalCombinationRule,
}

/// Peak modal response-spectrum analysis output.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseSpectrumSolution {
    /// Combined peak base shear `[Vx, Vy, Vz]` in Newtons along global axes.
    pub base_shear_n: [f64; 3],
    /// Combined peak nodal displacements `[ux, uy, uz, rx, ry, rz]` keyed by [`NodeId`].
    pub max_node_displacements: BTreeMap<NodeId, [f64; 6]>,
    /// Individual modal base shears `V_n = M_eff,n * S_a(T_n)` in Newtons along the excitation axis.
    pub modal_base_shears_n: Vec<f64>,
    /// Cumulative effective modal mass ratio along the excitation direction in `[0, 1]`.
    pub effective_mass_ratio: f64,
}

/// Computes the Der Kiureghian (1981) CQC modal cross-correlation coefficient `rho_ij`
/// for circular frequencies `omega_i`, `omega_j` (rad/s) and uniform damping ratio `damping_ratio`.
pub fn cqc_correlation(omega_i: f64, omega_j: f64, damping_ratio: f64) -> Result<f64, FemrError> {
    check_positive(omega_i, "omega_i")?;
    check_positive(omega_j, "omega_j")?;
    if !(damping_ratio.is_finite() && damping_ratio > 0.0 && damping_ratio < 1.0) {
        return Err(FemrError::InvalidParameter(format!(
            "CQC damping_ratio must be finite and in (0, 1), got {damping_ratio}"
        )));
    }
    Ok(cqc_correlation_unchecked(omega_i, omega_j, damping_ratio))
}

/// Performs modal response-spectrum analysis using a precomputed [`ModalSolution`] and
/// [`ResponseSpectrumConfig`].
pub fn solve_response_spectrum(
    model: &StructuralModel,
    modal: &ModalSolution,
    config: &ResponseSpectrumConfig,
) -> Result<ResponseSpectrumSolution, FemrError> {
    model.validate()?;
    config.spectrum.validate()?;
    config.combination.validate()?;

    let dir = normalize_direction(config.direction)?;
    if modal.modes.is_empty() {
        return Err(FemrError::InvalidParameter(
            "modal solution must contain at least one vibration mode".to_string(),
        ));
    }

    let n_modes = modal.modes.len();
    let mut omegas = Vec::with_capacity(n_modes);
    let mut gammas = Vec::with_capacity(n_modes);
    let mut sd_values = Vec::with_capacity(n_modes);
    let mut modal_base_shears_n = Vec::with_capacity(n_modes);
    let mut modal_vx = Vec::with_capacity(n_modes);
    let mut modal_vy = Vec::with_capacity(n_modes);
    let mut modal_vz = Vec::with_capacity(n_modes);

    let mut effective_mass_dir = 0.0_f64;

    for (idx, mode) in modal.modes.iter().enumerate() {
        if !(mode.omega_rad_s.is_finite() && mode.omega_rad_s > 0.0) {
            return Err(FemrError::InvalidParameter(format!(
                "mode {idx} omega_rad_s must be finite and > 0, got {}",
                mode.omega_rad_s
            )));
        }
        if !(mode.period_s.is_finite() && mode.period_s > 0.0) {
            return Err(FemrError::InvalidParameter(format!(
                "mode {idx} period_s must be finite and > 0, got {}",
                mode.period_s
            )));
        }

        let gamma_dir = dir[0] * mode.participation_factors[0]
            + dir[1] * mode.participation_factors[1]
            + dir[2] * mode.participation_factors[2];
        let sa = config.spectrum.spectral_acceleration_m_s2(mode.period_s)?;
        let sd = sa / (mode.omega_rad_s * mode.omega_rad_s);

        omegas.push(mode.omega_rad_s);
        gammas.push(gamma_dir);
        sd_values.push(sd);

        effective_mass_dir += gamma_dir * gamma_dir;
        modal_base_shears_n.push(gamma_dir * gamma_dir * sa);
        modal_vx.push(mode.participation_factors[0] * gamma_dir * sa);
        modal_vy.push(mode.participation_factors[1] * gamma_dir * sa);
        modal_vz.push(mode.participation_factors[2] * gamma_dir * sa);
    }

    let base_shear_n = [
        combine_modal_values(&modal_vx, &omegas, config.combination),
        combine_modal_values(&modal_vy, &omegas, config.combination),
        combine_modal_values(&modal_vz, &omegas, config.combination),
    ];

    let total_mass_dir = dir[0] * dir[0] * modal.total_free_mass[0]
        + dir[1] * dir[1] * modal.total_free_mass[1]
        + dir[2] * dir[2] * modal.total_free_mass[2];
    let effective_mass_ratio = if total_mass_dir > 0.0 {
        (effective_mass_dir / total_mass_dir).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut max_node_displacements = BTreeMap::new();
    let mut modal_dof_buf = vec![0.0_f64; n_modes];

    for &node_id in model.nodes.keys() {
        let mut peak_dofs = [0.0_f64; 6];
        for (dof, peak_val) in peak_dofs.iter_mut().enumerate() {
            for (m_idx, mode) in modal.modes.iter().enumerate() {
                let phi = mode.displacements.get(&node_id).map_or(0.0, |arr| arr[dof]);
                modal_dof_buf[m_idx] = gammas[m_idx] * sd_values[m_idx] * phi;
            }
            *peak_val = combine_modal_values(&modal_dof_buf, &omegas, config.combination);
        }
        max_node_displacements.insert(node_id, peak_dofs);
    }

    Ok(ResponseSpectrumSolution {
        base_shear_n,
        max_node_displacements,
        modal_base_shears_n,
        effective_mass_ratio,
    })
}

fn ec8_elastic_sa(
    ag_m_s2: f64,
    soil_s: f64,
    tb_s: f64,
    tc_s: f64,
    td_s: f64,
    period_s: f64,
) -> f64 {
    if period_s < tb_s {
        ag_m_s2 * soil_s * (1.0 + 1.5 * (period_s / tb_s))
    } else if period_s <= tc_s {
        ag_m_s2 * soil_s * 2.5
    } else if period_s <= td_s {
        ag_m_s2 * soil_s * 2.5 * (tc_s / period_s)
    } else {
        ag_m_s2 * soil_s * 2.5 * (tc_s * td_s / (period_s * period_s))
    }
}

fn ec8_design_sa(
    ag_m_s2: f64,
    soil_s: f64,
    tb_s: f64,
    tc_s: f64,
    td_s: f64,
    behavior_q: f64,
    period_s: f64,
) -> f64 {
    let lower_bound = 0.2 * ag_m_s2;
    let plateau = 2.5 / behavior_q;
    if period_s < tb_s {
        ag_m_s2 * soil_s * (2.0 / 3.0 + (period_s / tb_s) * (plateau - 2.0 / 3.0))
    } else if period_s <= tc_s {
        ag_m_s2 * soil_s * plateau
    } else if period_s <= td_s {
        (ag_m_s2 * soil_s * plateau * (tc_s / period_s)).max(lower_bound)
    } else {
        (ag_m_s2 * soil_s * plateau * (tc_s * td_s / (period_s * period_s))).max(lower_bound)
    }
}

fn asce7_base_sa_g(sds_g: f64, sd1_g: f64, tl_s: f64, period_s: f64) -> f64 {
    let ts_s = sd1_g / sds_g;
    let t0_s = 0.2 * ts_s;
    if period_s < t0_s {
        sds_g * (0.4 + 0.6 * (period_s / t0_s))
    } else if period_s <= ts_s {
        sds_g
    } else if period_s <= tl_s {
        sd1_g / period_s
    } else {
        sd1_g * tl_s / (period_s * period_s)
    }
}

fn cqc_correlation_unchecked(omega_i: f64, omega_j: f64, damping_ratio: f64) -> f64 {
    let r = omega_j / omega_i;
    let z2 = damping_ratio * damping_ratio;
    let one_plus_r = 1.0 + r;
    let one_minus_r2 = 1.0 - r * r;
    let num = 8.0 * z2 * one_plus_r * r * r.sqrt();
    let den = one_minus_r2 * one_minus_r2 + 4.0 * z2 * r * one_plus_r * one_plus_r;
    if den <= 0.0 { 1.0 } else { num / den }
}

fn combine_modal_values(
    modal_responses: &[f64],
    omegas: &[f64],
    rule: ModalCombinationRule,
) -> f64 {
    match rule {
        ModalCombinationRule::Srss => {
            let sum_sq: f64 = modal_responses.iter().map(|&r| r * r).sum();
            sum_sq.max(0.0).sqrt()
        }
        ModalCombinationRule::Cqc { damping_ratio } => {
            let mut sum = 0.0_f64;
            for (i, &ri) in modal_responses.iter().enumerate() {
                for (j, &rj) in modal_responses.iter().enumerate() {
                    let rho = if i == j {
                        1.0
                    } else {
                        cqc_correlation_unchecked(omegas[i], omegas[j], damping_ratio)
                    };
                    sum += rho * ri * rj;
                }
            }
            sum.max(0.0).sqrt()
        }
    }
}

fn normalize_direction(direction: [f64; 3]) -> Result<[f64; 3], FemrError> {
    for (idx, c) in direction.iter().enumerate() {
        if !c.is_finite() {
            return Err(FemrError::InvalidParameter(format!(
                "seismic direction[{idx}] must be finite, got {c}"
            )));
        }
    }
    let norm =
        (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
            .sqrt();
    if !(norm.is_finite() && norm > MIN_DIRECTION_NORM) {
        return Err(FemrError::InvalidParameter(
            "seismic direction vector must have non-zero length".to_string(),
        ));
    }
    Ok([
        direction[0] / norm,
        direction[1] / norm,
        direction[2] / norm,
    ])
}

fn check_positive(value: f64, field: &str) -> Result<(), FemrError> {
    if !(value.is_finite() && value > 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "{field} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

fn check_non_negative(value: f64, field: &str) -> Result<(), FemrError> {
    if !(value.is_finite() && value >= 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "{field} must be finite and >= 0, got {value}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use femr_core::{
        BeamSection, DofMask, Element, ElementId, ElementKind, FemrError, Material, MaterialId,
        Node, NodeId, Section, SectionId, StructuralModel,
    };
    use numr::dtype::DType;

    use super::{
        DesignSpectrum, ModalCombinationRule, ResponseSpectrumConfig, cqc_correlation,
        solve_response_spectrum,
    };
    use crate::assembly::MassFormulation;
    use crate::modal::{ModalConfig, solve_modal_cpu};

    #[test]
    fn three_dof_shear_building_cqc_vs_srss_analytical_benchmark() -> Result<(), FemrError> {
        let e_pa = 210.0e9_f64;
        let width_m = 0.25_f64;
        let depth_m = 0.25_f64;
        let story_h_m = 3.0_f64;
        let story_mass_kg = 50_000.0_f64;

        let mut model = StructuralModel::new();
        let mat = Material::new(
            MaterialId(1),
            "Steel",
            femr_core::MaterialKind::Isotropic {
                elastic_modulus_pa: e_pa,
                poisson_ratio: 0.3,
                density_kg_m3: 7850.0,
                thermal_coeff_per_k: 1.2e-5,
            },
        )?;
        let sec = BeamSection::rectangular(width_m, depth_m)?;
        let elem_mass_kg = mat.density_kg_m3() * sec.area_m2 * story_h_m;
        model.add_material(mat)?;
        model.add_section(Section::beam(SectionId(1), "Col", sec)?)?;

        let shear_dof = DofMask {
            ux: false,
            uy: true,
            uz: true,
            rx: true,
            ry: true,
            rz: true,
        };

        model.add_node(Node::with_restraint(
            NodeId(1),
            [0.0, 0.0, 0.0],
            DofMask::fixed(),
        ))?;
        for story in 1..=3_u32 {
            let mut node = Node::with_restraint(
                NodeId(story + 1),
                [0.0, 0.0, f64::from(story) * story_h_m],
                shear_dof,
            );
            let beam_contrib = if story < 3 {
                elem_mass_kg
            } else {
                0.5 * elem_mass_kg
            };
            node.lumped_mass_kg = [story_mass_kg - beam_contrib, 0.0, 0.0, 0.0, 0.0, 0.0];
            model.add_node(node)?;
            model.add_element(Element::new(
                ElementId(story),
                ElementKind::Beam2 {
                    nodes: [NodeId(story), NodeId(story + 1)],
                    section: SectionId(1),
                    material: MaterialId(1),
                    ref_vector: None,
                    timoshenko: false,
                },
            ))?;
        }

        let modal = solve_modal_cpu(
            &model,
            &ModalConfig {
                dtype: DType::F64,
                num_modes: 3,
                mass_formulation: MassFormulation::Lumped,
            },
        )?;
        assert_eq!(modal.modes.len(), 3);

        let spectrum = DesignSpectrum::ec8_type1_soil_b(2.5, 1.0, 1.0);
        let zeta = 0.05_f64;

        let sol_srss = solve_response_spectrum(
            &model,
            &modal,
            &ResponseSpectrumConfig {
                spectrum,
                direction: [1.0, 0.0, 0.0],
                combination: ModalCombinationRule::Srss,
            },
        )?;
        let sol_cqc = solve_response_spectrum(
            &model,
            &modal,
            &ResponseSpectrumConfig {
                spectrum,
                direction: [1.0, 0.0, 0.0],
                combination: ModalCombinationRule::Cqc {
                    damping_ratio: zeta,
                },
            },
        )?;

        // Exact analytical 3-DOF uniform shear building: k = 12 E I / h^3, m = story_mass_kg.
        let k_story = 12.0 * e_pa * sec.iy_m4 / (story_h_m * story_h_m * story_h_m);
        let mut omegas_ref = [0.0_f64; 3];
        let mut vb_modes_ref = [0.0_f64; 3];
        let mut u3_modes_ref = [0.0_f64; 3];

        for r in 0..3_usize {
            let theta = (2 * r + 1) as f64 * PI / 7.0;
            let omega = 2.0 * (k_story / story_mass_kg).sqrt() * (0.5 * theta).sin();
            let period = 2.0 * PI / omega;

            let raw = [theta.sin(), (2.0 * theta).sin(), (3.0 * theta).sin()];
            let norm =
                (story_mass_kg * (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2])).sqrt();
            let phi = [raw[0] / norm, raw[1] / norm, raw[2] / norm];
            let gamma = story_mass_kg * (phi[0] + phi[1] + phi[2]);
            let sa = spectrum.spectral_acceleration_m_s2(period)?;
            let sd = sa / (omega * omega);

            omegas_ref[r] = omega;
            vb_modes_ref[r] = gamma * gamma * sa;
            u3_modes_ref[r] = gamma * sd * phi[2];
        }

        for r in 0..3_usize {
            let rel_err =
                (sol_srss.modal_base_shears_n[r] - vb_modes_ref[r]).abs() / vb_modes_ref[r].abs();
            assert!(rel_err < 0.005, "mode {r} base shear rel_err = {rel_err}");
        }

        let vb_srss_ref =
            (vb_modes_ref[0].powi(2) + vb_modes_ref[1].powi(2) + vb_modes_ref[2].powi(2)).sqrt();
        let u3_srss_ref =
            (u3_modes_ref[0].powi(2) + u3_modes_ref[1].powi(2) + u3_modes_ref[2].powi(2)).sqrt();

        let mut vb_cqc_sq = 0.0_f64;
        let mut u3_cqc_sq = 0.0_f64;
        for i in 0..3_usize {
            for j in 0..3_usize {
                let rho = cqc_correlation(omegas_ref[i], omegas_ref[j], zeta)?;
                vb_cqc_sq += rho * vb_modes_ref[i] * vb_modes_ref[j];
                u3_cqc_sq += rho * u3_modes_ref[i] * u3_modes_ref[j];
            }
        }
        let vb_cqc_ref = vb_cqc_sq.sqrt();
        let u3_cqc_ref = u3_cqc_sq.sqrt();

        let rel_vb_srss = (sol_srss.base_shear_n[0] - vb_srss_ref).abs() / vb_srss_ref;
        let rel_vb_cqc = (sol_cqc.base_shear_n[0] - vb_cqc_ref).abs() / vb_cqc_ref;
        assert!(
            rel_vb_srss < 0.005,
            "SRSS base shear rel_err = {rel_vb_srss}"
        );
        assert!(rel_vb_cqc < 0.005, "CQC base shear rel_err = {rel_vb_cqc}");

        let u3_srss = sol_srss
            .max_node_displacements
            .get(&NodeId(4))
            .ok_or(FemrError::NodeNotFound(NodeId(4)))?[0];
        let u3_cqc = sol_cqc
            .max_node_displacements
            .get(&NodeId(4))
            .ok_or(FemrError::NodeNotFound(NodeId(4)))?[0];

        let rel_u3_srss = (u3_srss - u3_srss_ref).abs() / u3_srss_ref;
        let rel_u3_cqc = (u3_cqc - u3_cqc_ref).abs() / u3_cqc_ref;
        assert!(rel_u3_srss < 0.005, "SRSS top disp rel_err = {rel_u3_srss}");
        assert!(rel_u3_cqc < 0.005, "CQC top disp rel_err = {rel_u3_cqc}");
        assert!((sol_cqc.effective_mass_ratio - 1.0).abs() < 1e-6);

        // Verify ASCE 7-22 spectrum branches and EC8 Type 2 preset.
        let asce = DesignSpectrum::Asce7 {
            sds_g: 1.0,
            sd1_g: 0.6,
            tl_s: 8.0,
            r_factor: 5.0,
            importance_ie: 1.0,
        };
        let sa_t0 = asce.spectral_acceleration_m_s2(0.0)?;
        let sa_plateau = asce.spectral_acceleration_m_s2(0.3)?;
        let sa_desc = asce.spectral_acceleration_m_s2(1.2)?;
        let sa_long = asce.spectral_acceleration_m_s2(10.0)?;
        assert!((sa_t0 / sa_plateau - 0.4).abs() < 1e-12);
        assert!((sa_desc / sa_plateau - 0.5).abs() < 1e-12);
        assert!(sa_long < sa_desc);

        let ec8_t2 = DesignSpectrum::ec8_type2_soil_b(2.0, 2.0, 1.0);
        assert!(ec8_t2.spectral_acceleration_m_s2(0.15)? > 0.0);

        Ok(())
    }
}
