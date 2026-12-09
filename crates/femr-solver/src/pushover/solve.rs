use std::collections::{BTreeMap, BTreeSet};

use femr_core::{ElementId, ElementKind, FemrError, NodeId, StructuralModel};

use super::elements::{ElasticElement, assemble_tangent_and_internal, build_pushover_elements};
use super::hinge::{HingedBeamElement, HingedBeamState, detect_next_yield_event, summarize_hinges};
use super::n2::compute_n2_performance_point;
use crate::assembly::GlobalDofMap;
use crate::ldlt::{LdltConfig, factorize_symmetric_ldlt};
use crate::modal::ModalSolution;
use crate::response_spectrum::DesignSpectrum;

/// Minimum strictly enforced post-yield flexural hardening ratio `alpha` to guarantee
/// non-singular tangent stiffness matrices when all hinges yield.
pub const MIN_POST_YIELD_HARDENING_ALPHA: f64 = 1.0e-3;

/// Concentrated flexural plastic-hinge specification for a 2-node beam-column element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlasticHingeSpec {
    /// Target [`ElementKind::Beam2`] element identifier.
    pub element_id: ElementId,
    /// Flexural yield moment capacity `M_y` in `N*m` (`> 0`).
    pub yield_moment_n_m: f64,
    /// Post-yield flexural hardening ratio `alpha` (`>= 1.0e-3` and `<= 1.0`).
    pub post_yield_hardening_alpha: f64,
    /// Ultimate plastic hinge rotation capacity `theta_u` in radians (`> 0`).
    pub ultimate_rotation_rad: f64,
}

impl PlasticHingeSpec {
    /// Validates hinge capacity and hardening parameters.
    pub fn validate(&self) -> Result<(), FemrError> {
        check_positive(self.yield_moment_n_m, "yield_moment_n_m")?;
        if !(self.post_yield_hardening_alpha.is_finite()
            && self.post_yield_hardening_alpha >= MIN_POST_YIELD_HARDENING_ALPHA
            && self.post_yield_hardening_alpha <= 1.0)
        {
            return Err(FemrError::InvalidParameter(format!(
                "post_yield_hardening_alpha must be finite and in [{MIN_POST_YIELD_HARDENING_ALPHA}, 1.0], got {}",
                self.post_yield_hardening_alpha
            )));
        }
        check_positive(self.ultimate_rotation_rad, "ultimate_rotation_rad")?;
        Ok(())
    }
}

/// Configuration for displacement-controlled inelastic plastic-hinge pushover analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct PushoverConfig {
    /// Control node whose displacement drives the pushover load factor.
    pub control_node: NodeId,
    /// Local DOF index (`0..6` for `[ux, uy, uz, rx, ry, rz]`) on `control_node`.
    pub control_dof: usize,
    /// Target displacement of `(control_node, control_dof)` in meters (or radians if rotational).
    pub target_displacement_m: f64,
    /// Initial number of equal displacement increments (`>= 1`).
    pub initial_steps: usize,
    /// Maximum tangent-stiffness Newton-Raphson iterations per increment (`>= 1`).
    pub max_newton_iters: usize,
    /// Euclidean force residual convergence tolerance `||g||_2` in Newtons (`> 0`).
    pub force_tol_n: f64,
    /// Maximum automatic step halvings allowed on a non-converging increment.
    pub max_step_halvings: usize,
    /// Reference invariant lateral load pattern keyed by [`NodeId`] (`[Fx, Fy, Fz, Mx, My, Mz]`).
    pub lateral_pattern: BTreeMap<NodeId, [f64; 6]>,
    /// Concentrated plastic hinges assigned to beam-column elements.
    pub hinges: Vec<PlasticHingeSpec>,
}

/// Single equilibrium state along the pushover capacity curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PushoverStep {
    /// Zero-based sequential step index along the capacity curve.
    pub step_index: usize,
    /// Control-node displacement at this step in meters.
    pub control_displacement_m: f64,
    /// Total resisting base shear in Newtons along the pushover direction.
    pub base_shear_n: f64,
    /// Total number of yielded beam ends across all hinged elements.
    pub active_hinge_count: usize,
    /// Maximum accumulated plastic hinge rotation magnitude in radians.
    pub max_hinge_rotation_rad: f64,
    /// Whether Newton-Raphson equilibrium converged at this step.
    pub converged: bool,
}

/// Seismic performance point computed via the Eurocode 8 Annex B (N2) method.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerformancePoint {
    /// Target MDOF control displacement `d_t` in meters.
    pub target_displacement_m: f64,
    /// Resisting MDOF base shear `V_b(d_t)` at the performance point in Newtons.
    pub base_shear_n: f64,
    /// Equivalent SDOF displacement ductility demand `mu = d_t^* / d_y^*`.
    pub ductility_demand: f64,
    /// Equivalent SDOF elastic vibration period `T^*` in seconds.
    pub equivalent_period_s: f64,
}

/// Complete output of a displacement-controlled nonlinear pushover analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct PushoverSolution {
    /// Ordered capacity curve states from the unloaded origin to `target_displacement_m`.
    pub capacity_curve: Vec<PushoverStep>,
    /// Control displacement at first plastic hinge formation in meters.
    pub yield_displacement_m: f64,
    /// Base shear at first plastic hinge formation in Newtons.
    pub yield_base_shear_n: f64,
    /// Peak resisting base shear magnitude reached along the capacity curve in Newtons.
    pub peak_base_shear_n: f64,
    /// Optional Eurocode 8 Annex B (N2) performance point when modal and spectrum inputs are given.
    pub performance_point: Option<PerformancePoint>,
}

/// Runs displacement-controlled nonlinear plastic-hinge pushover analysis using tangent-stiffness
/// Newton-Raphson with event-to-event yield detection and automatic step halving.
///
/// When `modal_and_spectrum` is `Some((modal, spectrum))`, also evaluates the Eurocode 8 Annex B
/// (N2) target displacement [`PerformancePoint`].
pub fn solve_pushover(
    model: &StructuralModel,
    config: &PushoverConfig,
    modal_and_spectrum: Option<(&ModalSolution, &DesignSpectrum)>,
) -> Result<PushoverSolution, FemrError> {
    model.validate()?;
    if model.elements.is_empty() {
        return Err(FemrError::InvalidParameter(
            "structural model contains no elements".to_string(),
        ));
    }

    let dof_map = GlobalDofMap::from_model(model)?;
    let control_free_idx = validate_pushover_config(model, &dof_map, config)?;
    let f_ref_free = build_reference_load_free(&dof_map, &config.lateral_pattern)?;

    let (hinged_beams, elastic_elements) =
        build_pushover_elements(model, &dof_map, &config.hinges)?;
    let n_free = dof_map.n_free();
    let n_dof = dof_map.n_dof();

    let mut u_free = vec![0.0_f64; n_free];
    let mut lambda = 0.0_f64;
    let mut hinge_states: Vec<HingedBeamState> =
        vec![HingedBeamState::default(); hinged_beams.len()];

    let mut capacity_curve = Vec::with_capacity(config.initial_steps + config.hinges.len() * 2 + 2);
    capacity_curve.push(PushoverStep {
        step_index: 0,
        control_displacement_m: 0.0,
        base_shear_n: 0.0,
        active_hinge_count: 0,
        max_hinge_rotation_rad: 0.0,
        converged: true,
    });

    let base_du = config.target_displacement_m / (config.initial_steps as f64);
    let target = config.target_displacement_m;
    let target_sign = if target >= 0.0 { 1.0 } else { -1.0 };
    let target_tol = 1e-11 * target.abs().max(1.0);

    let max_total_steps = config
        .initial_steps
        .saturating_mul(1_usize << config.max_step_halvings.min(10))
        .saturating_add(config.hinges.len().saturating_mul(8))
        .saturating_add(64);

    let mut u_control_curr = 0.0_f64;
    let mut current_du = base_du;
    let mut yield_point: Option<(f64, f64)> = None;
    let mut step_counter = 0_usize;

    while (target - u_control_curr) * target_sign > target_tol {
        if step_counter >= max_total_steps {
            return Err(FemrError::InvalidParameter(format!(
                "pushover analysis exceeded maximum substep limit ({max_total_steps})"
            )));
        }
        step_counter += 1;

        let remaining = target - u_control_curr;
        let mut step_du = if remaining.abs() < current_du.abs() {
            remaining
        } else {
            current_du
        };

        // Event-to-event yield detection along the tangent predictor.
        let (k_tan_curr, _, _) = assemble_tangent_and_internal(
            &dof_map,
            &hinged_beams,
            &elastic_elements,
            &u_free,
            &hinge_states,
        )?;
        let ldlt_curr = factorize_symmetric_ldlt(&k_tan_curr, &LdltConfig::default())?;
        let du_q_curr = ldlt_curr.solve(&f_ref_free)?;
        let du_q_ctrl = du_q_curr[control_free_idx];
        if !du_q_ctrl.is_finite() || du_q_ctrl.abs() <= 1e-30 {
            return Err(FemrError::InvalidParameter(
                "lateral load pattern produces zero tangent displacement at control DOF"
                    .to_string(),
            ));
        }

        let du_pred: Vec<f64> = du_q_curr
            .iter()
            .map(|&v| v * (step_du / du_q_ctrl))
            .collect();
        let event_gamma = detect_next_yield_event(
            &dof_map,
            &hinged_beams,
            &u_free,
            &du_pred,
            &hinge_states,
            n_dof,
        );
        if event_gamma < 1.0 {
            step_du *= event_gamma;
        }

        // Solve step with automatic step halving on non-convergence.
        let mut halvings = 0_usize;
        let mut try_du = step_du;
        let step_result = loop {
            let u_bar = u_control_curr + try_du;
            match solve_displacement_step(
                &dof_map,
                &hinged_beams,
                &elastic_elements,
                &f_ref_free,
                control_free_idx,
                u_bar,
                &u_free,
                lambda,
                &hinge_states,
                config.max_newton_iters,
                config.force_tol_n,
            ) {
                Ok(res) => break Ok(res),
                Err(err) => {
                    halvings += 1;
                    if halvings > config.max_step_halvings {
                        break Err(err);
                    }
                    try_du *= 0.5;
                }
            }
        }?;

        u_free = step_result.u_free;
        lambda = step_result.lambda;
        hinge_states = step_result.hinge_states;
        u_control_curr = u_free[control_free_idx];

        let base_shear_n =
            compute_base_shear(&dof_map, &step_result.f_int_full, config.control_dof);
        let (active_hinge_count, max_hinge_rotation_rad) = summarize_hinges(&hinge_states);

        if yield_point.is_none() && active_hinge_count > 0 {
            yield_point = Some((u_control_curr, base_shear_n));
        }

        capacity_curve.push(PushoverStep {
            step_index: capacity_curve.len(),
            control_displacement_m: u_control_curr,
            base_shear_n,
            active_hinge_count,
            max_hinge_rotation_rad,
            converged: true,
        });

        // Restore nominal step size smoothly after an event split or halving.
        if halvings > 0 {
            current_du = try_du * 1.5;
            if current_du.abs() > base_du.abs() {
                current_du = base_du;
            }
        } else {
            current_du = base_du;
        }
    }

    let last_step = capacity_curve
        .last()
        .copied()
        .ok_or_else(|| FemrError::InvalidParameter("empty pushover capacity curve".to_string()))?;
    let (yield_displacement_m, yield_base_shear_n) =
        yield_point.unwrap_or((last_step.control_displacement_m, last_step.base_shear_n));
    let peak_base_shear_n = capacity_curve
        .iter()
        .map(|s| s.base_shear_n.abs())
        .fold(0.0_f64, f64::max);

    let performance_point = match modal_and_spectrum {
        Some((modal, spectrum)) => Some(compute_n2_performance_point(
            config,
            &capacity_curve,
            modal,
            spectrum,
        )?),
        None => None,
    };

    Ok(PushoverSolution {
        capacity_curve,
        yield_displacement_m,
        yield_base_shear_n,
        peak_base_shear_n,
        performance_point,
    })
}

#[derive(Debug, Clone)]
struct StepSolveOutput {
    u_free: Vec<f64>,
    lambda: f64,
    hinge_states: Vec<HingedBeamState>,
    f_int_full: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn solve_displacement_step(
    dof_map: &GlobalDofMap,
    hinged_beams: &[HingedBeamElement],
    elastic_elements: &[ElasticElement],
    f_ref_free: &[f64],
    control_free_idx: usize,
    u_bar: f64,
    u_prev: &[f64],
    lambda_prev: f64,
    states_prev: &[HingedBeamState],
    max_newton_iters: usize,
    force_tol_n: f64,
) -> Result<StepSolveOutput, FemrError> {
    let mut u_curr = u_prev.to_vec();
    let mut lambda = lambda_prev;
    let ctrl_tol = 1e-11 * u_bar.abs().max(1.0);

    for _iter in 0..max_newton_iters {
        let (k_tan, f_int_full, trial_states) = assemble_tangent_and_internal(
            dof_map,
            hinged_beams,
            elastic_elements,
            &u_curr,
            states_prev,
        )?;

        let mut g = vec![0.0_f64; dof_map.n_free()];
        let mut res_sq = 0.0_f64;
        for (f_idx, &g_dof) in dof_map.free_dofs().iter().enumerate() {
            let r = lambda * f_ref_free[f_idx] - f_int_full[g_dof];
            g[f_idx] = r;
            res_sq += r * r;
        }
        let res_norm = res_sq.sqrt();
        let ctrl_err = (u_bar - u_curr[control_free_idx]).abs();

        if res_norm.is_finite() && res_norm <= force_tol_n && ctrl_err <= ctrl_tol {
            return Ok(StepSolveOutput {
                u_free: u_curr,
                lambda,
                hinge_states: trial_states,
                f_int_full,
            });
        }

        let ldlt = factorize_symmetric_ldlt(&k_tan, &LdltConfig::default())?;
        let du_r = ldlt.solve(&g)?;
        let du_q = ldlt.solve(f_ref_free)?;
        let denom = du_q[control_free_idx];
        if !denom.is_finite() || denom.abs() <= 1e-30 {
            return Err(FemrError::InvalidParameter(
                "singular tangent displacement sensitivity at control DOF".to_string(),
            ));
        }

        let d_lambda = ((u_bar - u_curr[control_free_idx]) - du_r[control_free_idx]) / denom;
        if !d_lambda.is_finite() {
            return Err(FemrError::InvalidParameter(
                "non-finite load factor increment during pushover Newton-Raphson".to_string(),
            ));
        }

        for i in 0..u_curr.len() {
            let step_i = du_r[i] + d_lambda * du_q[i];
            if !step_i.is_finite() {
                return Err(FemrError::InvalidParameter(
                    "non-finite displacement increment during pushover Newton-Raphson".to_string(),
                ));
            }
            u_curr[i] += step_i;
        }
        lambda += d_lambda;
    }

    // Final convergence check after the last update.
    let (_, f_int_full, trial_states) = assemble_tangent_and_internal(
        dof_map,
        hinged_beams,
        elastic_elements,
        &u_curr,
        states_prev,
    )?;
    let mut res_sq = 0.0_f64;
    for (f_idx, &g_dof) in dof_map.free_dofs().iter().enumerate() {
        let r = lambda * f_ref_free[f_idx] - f_int_full[g_dof];
        res_sq += r * r;
    }
    let res_norm = res_sq.sqrt();
    let ctrl_err = (u_bar - u_curr[control_free_idx]).abs();
    if res_norm.is_finite() && res_norm <= force_tol_n && ctrl_err <= ctrl_tol {
        return Ok(StepSolveOutput {
            u_free: u_curr,
            lambda,
            hinge_states: trial_states,
            f_int_full,
        });
    }

    Err(FemrError::InvalidParameter(format!(
        "pushover Newton-Raphson failed to converge in {max_newton_iters} iterations (residual {res_norm:.3e} N > tol {force_tol_n:.3e} N)"
    )))
}

fn compute_base_shear(dof_map: &GlobalDofMap, f_int_full: &[f64], control_dof: usize) -> f64 {
    if control_dof < 3 {
        let mut reaction_sum = 0.0_f64;
        for &g in dof_map.constrained_dofs() {
            if g % 6 == control_dof {
                reaction_sum -= f_int_full[g];
            }
        }
        reaction_sum
    } else {
        let mut r = [0.0_f64; 3];
        for &g in dof_map.constrained_dofs() {
            let local = g % 6;
            if local < 3 {
                r[local] -= f_int_full[g];
            }
        }
        (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt()
    }
}

fn validate_pushover_config(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    config: &PushoverConfig,
) -> Result<usize, FemrError> {
    if config.control_dof >= 6 {
        return Err(FemrError::InvalidParameter(format!(
            "control_dof must be in 0..6, got {}",
            config.control_dof
        )));
    }
    let ctrl_global = dof_map.global_dof(config.control_node, config.control_dof)?;
    let ctrl_free = dof_map.free_index(ctrl_global).ok_or_else(|| {
        FemrError::InvalidParameter(format!(
            "control DOF ({}, {}) must be an active unrestrained DOF",
            config.control_node, config.control_dof
        ))
    })?;

    if !(config.target_displacement_m.is_finite() && config.target_displacement_m.abs() > 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "target_displacement_m must be finite and non-zero, got {}",
            config.target_displacement_m
        )));
    }
    if config.initial_steps == 0 {
        return Err(FemrError::InvalidParameter(
            "initial_steps must be >= 1".to_string(),
        ));
    }
    if config.max_newton_iters == 0 {
        return Err(FemrError::InvalidParameter(
            "max_newton_iters must be >= 1".to_string(),
        ));
    }
    check_positive(config.force_tol_n, "force_tol_n")?;

    if config.lateral_pattern.is_empty() {
        return Err(FemrError::InvalidParameter(
            "lateral_pattern must contain at least one nodal load entry".to_string(),
        ));
    }

    let mut seen_hinges = BTreeSet::new();
    for hinge in &config.hinges {
        hinge.validate()?;
        if !seen_hinges.insert(hinge.element_id) {
            return Err(FemrError::InvalidParameter(format!(
                "duplicate PlasticHingeSpec for element {}",
                hinge.element_id
            )));
        }
        let elem = model
            .elements
            .get(&hinge.element_id)
            .ok_or(FemrError::ElementNotFound(hinge.element_id))?;
        if !matches!(elem.kind, ElementKind::Beam2 { .. }) {
            return Err(FemrError::InvalidParameter(format!(
                "plastic hinge element {} must be a Beam2 element",
                hinge.element_id
            )));
        }
    }

    Ok(ctrl_free)
}

fn build_reference_load_free(
    dof_map: &GlobalDofMap,
    pattern: &BTreeMap<NodeId, [f64; 6]>,
) -> Result<Vec<f64>, FemrError> {
    let mut f_free = vec![0.0_f64; dof_map.n_free()];
    for (&node_id, forces) in pattern {
        let dofs = dof_map.node_dofs(node_id)?;
        for (local, &val) in forces.iter().enumerate() {
            if !val.is_finite() {
                return Err(FemrError::InvalidParameter(format!(
                    "lateral_pattern force for node {node_id} DOF {local} must be finite, got {val}"
                )));
            }
            if let Some(f_idx) = dof_map.free_index(dofs[local]) {
                f_free[f_idx] += val;
            }
        }
    }
    let norm_sq: f64 = f_free.iter().map(|&v| v * v).sum();
    if !(norm_sq.is_finite() && norm_sq > 0.0) {
        return Err(FemrError::InvalidParameter(
            "lateral_pattern produces zero load on all active free DOFs".to_string(),
        ));
    }
    Ok(f_free)
}

fn check_positive(value: f64, field: &str) -> Result<(), FemrError> {
    if !(value.is_finite() && value > 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "{field} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}
