use std::f64::consts::PI;

use femr_core::FemrError;

use super::{PerformancePoint, PushoverConfig, PushoverStep};
use crate::modal::ModalSolution;
use crate::response_spectrum::DesignSpectrum;

pub(super) fn compute_n2_performance_point(
    config: &PushoverConfig,
    capacity_curve: &[PushoverStep],
    modal: &ModalSolution,
    spectrum: &DesignSpectrum,
) -> Result<PerformancePoint, FemrError> {
    spectrum.validate()?;
    if modal.modes.is_empty() {
        return Err(FemrError::InvalidParameter(
            "modal solution must contain at least one mode for N2 performance point".to_string(),
        ));
    }
    if config.control_dof >= 3 {
        return Err(FemrError::InvalidParameter(format!(
            "N2 performance point requires a translational control_dof in 0..3, got {}",
            config.control_dof
        )));
    }
    if capacity_curve.len() < 2 {
        return Err(FemrError::InvalidParameter(
            "pushover capacity curve must have at least two points for N2 method".to_string(),
        ));
    }

    let d = config.control_dof;
    // Select the dominant translational mode along the pushover direction.
    let mode = modal
        .modes
        .iter()
        .max_by(|a, b| a.effective_mass[d].total_cmp(&b.effective_mass[d]))
        .ok_or_else(|| {
            FemrError::InvalidParameter("modal solution contains no modes".to_string())
        })?;

    let phi_ctrl = mode
        .displacements
        .get(&config.control_node)
        .ok_or(FemrError::NodeNotFound(config.control_node))?[d];
    let gamma_modal = mode.participation_factors[d];
    if !phi_ctrl.is_finite() || phi_ctrl.abs() <= 1e-12 {
        return Err(FemrError::InvalidParameter(format!(
            "dominant mode has zero displacement at control node {} DOF {d}",
            config.control_node
        )));
    }
    if !gamma_modal.is_finite() || gamma_modal.abs() <= 1e-12 {
        return Err(FemrError::InvalidParameter(format!(
            "dominant mode has zero modal participation factor along DOF {d}"
        )));
    }

    // EN 1998-1 Annex B: normalize mode shape to Phi_control = 1.0.
    // Gamma_N2 = Gamma_modal * phi_ctrl, m^* = Gamma_modal / phi_ctrl.
    let gamma_n2 = (gamma_modal * phi_ctrl).abs();
    let m_star = (gamma_modal / phi_ctrl).abs();

    let mut d_star = Vec::with_capacity(capacity_curve.len());
    let mut f_star = Vec::with_capacity(capacity_curve.len());
    for step in capacity_curve {
        d_star.push(step.control_displacement_m.abs() / gamma_n2);
        f_star.push(step.base_shear_n.abs() / gamma_n2);
    }

    let d_m_star = d_star
        .last()
        .copied()
        .ok_or_else(|| FemrError::InvalidParameter("empty capacity curve".to_string()))?;
    let f_y_star = f_star.iter().copied().fold(0.0_f64, f64::max);
    if !(d_m_star > 0.0 && f_y_star > 0.0) {
        return Err(FemrError::InvalidParameter(
            "pushover capacity curve must have positive displacement and base shear for N2 method"
                .to_string(),
        ));
    }

    // Equal-energy bilinear idealization (EN 1998-1 Eq. B.3).
    let mut energy_star = 0.0_f64;
    for pair in d_star.windows(2).zip(f_star.windows(2)) {
        let dd = (pair.0[1] - pair.0[0]).max(0.0);
        energy_star += 0.5 * (pair.1[0] + pair.1[1]) * dd;
    }
    let d_y_star = (2.0 * (d_m_star - energy_star / f_y_star)).clamp(1e-12 * d_m_star, d_m_star);

    // Equivalent SDOF period (EN 1998-1 Eq. B.4).
    let t_star = 2.0 * PI * (m_star * d_y_star / f_y_star).sqrt();
    let se_t_star = spectrum.elastic_spectral_acceleration_m_s2(t_star)?;
    let tc_s = spectrum.corner_period_s()?;

    // Elastic target displacement of equivalent SDOF (EN 1998-1 Eq. B.5).
    let omega_star = 2.0 * PI / t_star;
    let d_et_star = se_t_star / (omega_star * omega_star);
    let q_u = (se_t_star * m_star) / f_y_star;

    // Inelastic target displacement (EN 1998-1 §B.5, Eq. B.6-B.7).
    let d_t_star = if t_star >= tc_s || q_u <= 1.0 {
        d_et_star
    } else {
        (d_et_star / q_u) * (1.0 + (q_u - 1.0) * (tc_s / t_star))
    };

    let target_displacement_m = gamma_n2 * d_t_star;
    let ductility_demand = d_t_star / d_y_star;
    let base_shear_n = interpolate_base_shear(capacity_curve, target_displacement_m);

    Ok(PerformancePoint {
        target_displacement_m,
        base_shear_n,
        ductility_demand,
        equivalent_period_s: t_star,
    })
}

fn interpolate_base_shear(curve: &[PushoverStep], disp_abs: f64) -> f64 {
    if curve.is_empty() {
        return 0.0;
    }
    for pair in curve.windows(2) {
        let d0 = pair[0].control_displacement_m.abs();
        let d1 = pair[1].control_displacement_m.abs();
        let v0 = pair[0].base_shear_n.abs();
        let v1 = pair[1].base_shear_n.abs();
        if disp_abs >= d0 && disp_abs <= d1 {
            let span = d1 - d0;
            if span <= 1e-18 {
                return v1;
            }
            let t = (disp_abs - d0) / span;
            return v0 + t * (v1 - v0);
        }
    }
    // Linear extrapolation beyond the final segment if target displacement exceeds capacity curve.
    let n = curve.len();
    if n >= 2 {
        let d0 = curve[n - 2].control_displacement_m.abs();
        let d1 = curve[n - 1].control_displacement_m.abs();
        let v0 = curve[n - 2].base_shear_n.abs();
        let v1 = curve[n - 1].base_shear_n.abs();
        let span = d1 - d0;
        if span > 1e-18 {
            return (v1 + ((v1 - v0) / span) * (disp_abs - d1)).max(0.0);
        }
    }
    curve[n - 1].base_shear_n.abs()
}
