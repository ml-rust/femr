//! Displacement-controlled nonlinear inelastic plastic-hinge pushover analysis and
//! Eurocode 8 Annex B (N2) seismic performance-point evaluation.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use femr_core::{
    BeamSection, ElementId, ElementKind, FemrError, Material, MaterialKind, NodeId, SectionKind,
    StructuralModel,
};
use femr_elements::{
    beam_global_stiffness, beam_local_frame, hex8_stiffness, shell4_global_stiffness,
    tri_shell_global_stiffness,
};

use crate::assembly::GlobalDofMap;
use crate::ldlt::{LdltConfig, factorize_symmetric_ldlt};
use crate::modal::ModalSolution;
use crate::response_spectrum::DesignSpectrum;
use crate::sparse::{CsrBuilder, SparseCsrMatrix};

/// Minimum strictly enforced post-yield flexural hardening ratio `alpha` to guarantee
/// non-singular tangent stiffness matrices when all hinges yield.
pub const MIN_POST_YIELD_HARDENING_ALPHA: f64 = 1.0e-3;

const BEAM_XY_DOFS: [usize; 4] = [1, 5, 7, 11];
const BEAM_XZ_DOFS: [usize; 4] = [2, 4, 8, 10];
const YIELD_THRESHOLD_REL_TOL: f64 = 1.0e-6;
const EVENT_MIN_GAMMA: f64 = 1.0e-4;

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

#[derive(Debug, Clone, Copy)]
struct BendingPlaneParams {
    f00: f64,
    f01: f64,
    k_el: [[f64; 2]; 2],
    /// Hardening spring stiffness `k_h` in `N*m/rad` (`None` when `alpha == 1.0`, purely elastic).
    k_h: Option<f64>,
    yield_moment_n_m: f64,
    length_m: f64,
    theta_sign: f64,
}

impl BendingPlaneParams {
    fn new(
        ei: f64,
        length_m: f64,
        phi_shear: f64,
        yield_moment_n_m: f64,
        alpha: f64,
        theta_sign: f64,
    ) -> Self {
        let f00 = (4.0 + phi_shear) * length_m / (12.0 * ei);
        let f01 = -(2.0 - phi_shear) * length_m / (12.0 * ei);
        let coeff = ei / ((1.0 + phi_shear) * length_m);
        let k_el = [
            [(4.0 + phi_shear) * coeff, (2.0 - phi_shear) * coeff],
            [(2.0 - phi_shear) * coeff, (4.0 + phi_shear) * coeff],
        ];
        let k_h = if alpha >= 1.0 - 1e-12 {
            None
        } else {
            Some(alpha / ((1.0 - alpha) * f00))
        };
        Self {
            f00,
            f01,
            k_el,
            k_h,
            yield_moment_n_m,
            length_m,
            theta_sign,
        }
    }

    /// Computes basic chord rotations `[q0, q1] = B * u_sub`.
    fn basic_rotations(&self, u_sub: [f64; 4]) -> [f64; 2] {
        let inv_l = 1.0 / self.length_m;
        let chord = (u_sub[2] - u_sub[0]) * inv_l;
        [
            self.theta_sign * u_sub[1] - chord,
            self.theta_sign * u_sub[3] - chord,
        ]
    }

    /// Exact return-mapping for the 2-end series bilinear plastic-hinge plane.
    ///
    /// Returns `(moments, k_bb_tan, new_plane_state)`.
    fn evaluate(
        &self,
        q: [f64; 2],
        prev: &BendingPlaneState,
    ) -> ([f64; 2], [[f64; 2]; 2], BendingPlaneState) {
        let dq = [q[0] - prev.theta_p[0], q[1] - prev.theta_p[1]];
        let m_tr = [
            self.k_el[0][0] * dq[0] + self.k_el[0][1] * dq[1],
            self.k_el[1][0] * dq[0] + self.k_el[1][1] * dq[1],
        ];

        let Some(k_h) = self.k_h else {
            let yielded = [
                m_tr[0].abs() >= self.yield_moment_n_m * (1.0 - YIELD_THRESHOLD_REL_TOL),
                m_tr[1].abs() >= self.yield_moment_n_m * (1.0 - YIELD_THRESHOLD_REL_TOL),
            ];
            return (
                m_tr,
                self.k_el,
                BendingPlaneState {
                    theta_p: prev.theta_p,
                    yielded,
                },
            );
        };

        let my = self.yield_moment_n_m;
        let xi0 = m_tr[0] - k_h * prev.theta_p[0];
        let xi1 = m_tr[1] - k_h * prev.theta_p[1];
        let act0 = xi0.abs() > my;
        let act1 = xi1.abs() > my;

        let (d_th, active_ends) = if !act0 && !act1 {
            ([0.0, 0.0], [false, false])
        } else if act0 && !act1 {
            let s0 = xi0.signum();
            let d0 = (xi0 - s0 * my) / (self.k_el[0][0] + k_h);
            let m1_after = m_tr[1] - self.k_el[1][0] * d0;
            let xi1_after = m1_after - k_h * prev.theta_p[1];
            if xi1_after.abs() > my {
                self.solve_both_ends(xi0, xi1, k_h)
            } else {
                ([d0, 0.0], [true, false])
            }
        } else if !act0 && act1 {
            let s1 = xi1.signum();
            let d1 = (xi1 - s1 * my) / (self.k_el[1][1] + k_h);
            let m0_after = m_tr[0] - self.k_el[0][1] * d1;
            let xi0_after = m0_after - k_h * prev.theta_p[0];
            if xi0_after.abs() > my {
                self.solve_both_ends(xi0, xi1, k_h)
            } else {
                ([0.0, d1], [false, true])
            }
        } else {
            self.solve_both_ends(xi0, xi1, k_h)
        };

        let m = [
            m_tr[0] - (self.k_el[0][0] * d_th[0] + self.k_el[0][1] * d_th[1]),
            m_tr[1] - (self.k_el[1][0] * d_th[0] + self.k_el[1][1] * d_th[1]),
        ];
        let theta_p = [prev.theta_p[0] + d_th[0], prev.theta_p[1] + d_th[1]];

        // Mark an end as yielded if it is actively flowing, has accumulated plastic rotation,
        // or sits right at the yield threshold (e.g., exact event-to-event yield landing).
        let xi_final = [m[0] - k_h * theta_p[0], m[1] - k_h * theta_p[1]];
        let at_yield = [
            xi_final[0].abs() >= my * (1.0 - YIELD_THRESHOLD_REL_TOL),
            xi_final[1].abs() >= my * (1.0 - YIELD_THRESHOLD_REL_TOL),
        ];
        let yielded = [
            active_ends[0] || at_yield[0] || theta_p[0].abs() > 0.0,
            active_ends[1] || at_yield[1] || theta_p[1].abs() > 0.0,
        ];

        let k_tan = self.tangent_basic_stiffness(active_ends, k_h);
        (m, k_tan, BendingPlaneState { theta_p, yielded })
    }

    fn solve_both_ends(&self, xi0: f64, xi1: f64, k_h: f64) -> ([f64; 2], [bool; 2]) {
        let my = self.yield_moment_n_m;
        let s0 = xi0.signum();
        let s1 = xi1.signum();
        let r0 = xi0 - s0 * my;
        let r1 = xi1 - s1 * my;

        let a00 = self.k_el[0][0] + k_h;
        let a01 = self.k_el[0][1];
        let a11 = self.k_el[1][1] + k_h;
        let det = a00 * a11 - a01 * a01;
        let d0 = (a11 * r0 - a01 * r1) / det;
        let d1 = (-a01 * r0 + a00 * r1) / det;

        if s0 * d0 >= 0.0 && s1 * d1 >= 0.0 {
            ([d0, d1], [true, true])
        } else if s0 * d0 >= 0.0 {
            let d0_only = r0 / a00;
            ([d0_only, 0.0], [true, false])
        } else if s1 * d1 >= 0.0 {
            let d1_only = r1 / a11;
            ([0.0, d1_only], [false, true])
        } else {
            ([0.0, 0.0], [false, false])
        }
    }

    fn tangent_basic_stiffness(&self, active_ends: [bool; 2], k_h: f64) -> [[f64; 2]; 2] {
        let c0 = if active_ends[0] { 1.0 / k_h } else { 0.0 };
        let c1 = if active_ends[1] { 1.0 / k_h } else { 0.0 };
        let f00 = self.f00 + c0;
        let f11 = self.f00 + c1;
        let f01 = self.f01;
        let det = f00 * f11 - f01 * f01;
        let inv_det = 1.0 / det;
        [
            [f11 * inv_det, -f01 * inv_det],
            [-f01 * inv_det, f00 * inv_det],
        ]
    }

    /// Maps basic end moments `[M0, M1]` into the 4 local bending forces `B^T * M`.
    fn local_forces_from_moments(&self, m: [f64; 2]) -> [f64; 4] {
        let shear = (m[0] + m[1]) / self.length_m;
        [
            shear,
            self.theta_sign * m[0],
            -shear,
            self.theta_sign * m[1],
        ]
    }

    /// Maps `2x2` basic tangent stiffness `K_bb` into the `4x4` local bending stiffness `B^T K_bb B`.
    fn local_stiffness_from_basic(&self, k_bb: &[[f64; 2]; 2]) -> [[f64; 4]; 4] {
        let inv_l = 1.0 / self.length_m;
        let ts = self.theta_sign;
        let b = [[inv_l, ts, -inv_l, 0.0], [inv_l, 0.0, -inv_l, ts]];
        let mut kb = [[0.0_f64; 4]; 2];
        for r in 0..2 {
            for c in 0..4 {
                kb[r][c] = k_bb[r][0] * b[0][c] + k_bb[r][1] * b[1][c];
            }
        }
        let mut out = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                out[i][j] = b[0][i] * kb[0][j] + b[1][i] * kb[1][j];
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct BendingPlaneState {
    theta_p: [f64; 2],
    yielded: [bool; 2],
}

#[derive(Debug, Clone, Copy, Default)]
struct HingedBeamState {
    xy: BendingPlaneState,
    xz: BendingPlaneState,
}

#[derive(Debug, Clone)]
struct HingedBeamElement {
    dofs: [usize; 12],
    frame: [[f64; 3]; 3],
    k_axial: f64,
    k_torsion: f64,
    xy: BendingPlaneParams,
    xz: BendingPlaneParams,
}

impl HingedBeamElement {
    fn evaluate(
        &self,
        u_global: [f64; 12],
        prev: &HingedBeamState,
    ) -> ([f64; 12], [[f64; 12]; 12], HingedBeamState) {
        let u_local = rotate_vec_12_to_local(&self.frame, &u_global);

        let mut f_local = [0.0_f64; 12];
        let mut k_local = [[0.0_f64; 12]; 12];

        // Elastic axial component.
        let f_ax = self.k_axial * (u_local[0] - u_local[6]);
        f_local[0] = f_ax;
        f_local[6] = -f_ax;
        k_local[0][0] = self.k_axial;
        k_local[0][6] = -self.k_axial;
        k_local[6][0] = -self.k_axial;
        k_local[6][6] = self.k_axial;

        // Elastic torsion component.
        let f_tor = self.k_torsion * (u_local[3] - u_local[9]);
        f_local[3] = f_tor;
        f_local[9] = -f_tor;
        k_local[3][3] = self.k_torsion;
        k_local[3][9] = -self.k_torsion;
        k_local[9][3] = -self.k_torsion;
        k_local[9][9] = self.k_torsion;

        // Local x-y bending plane (Mz).
        let u_xy = [
            u_local[BEAM_XY_DOFS[0]],
            u_local[BEAM_XY_DOFS[1]],
            u_local[BEAM_XY_DOFS[2]],
            u_local[BEAM_XY_DOFS[3]],
        ];
        let q_xy = self.xy.basic_rotations(u_xy);
        let (m_xy, k_bb_xy, xy_state) = self.xy.evaluate(q_xy, &prev.xy);
        let f_xy = self.xy.local_forces_from_moments(m_xy);
        let k_xy = self.xy.local_stiffness_from_basic(&k_bb_xy);
        for (a, &idx_a) in BEAM_XY_DOFS.iter().enumerate() {
            f_local[idx_a] += f_xy[a];
            for (b, &idx_b) in BEAM_XY_DOFS.iter().enumerate() {
                k_local[idx_a][idx_b] += k_xy[a][b];
            }
        }

        // Local x-z bending plane (My).
        let u_xz = [
            u_local[BEAM_XZ_DOFS[0]],
            u_local[BEAM_XZ_DOFS[1]],
            u_local[BEAM_XZ_DOFS[2]],
            u_local[BEAM_XZ_DOFS[3]],
        ];
        let q_xz = self.xz.basic_rotations(u_xz);
        let (m_xz, k_bb_xz, xz_state) = self.xz.evaluate(q_xz, &prev.xz);
        let f_xz = self.xz.local_forces_from_moments(m_xz);
        let k_xz = self.xz.local_stiffness_from_basic(&k_bb_xz);
        for (a, &idx_a) in BEAM_XZ_DOFS.iter().enumerate() {
            f_local[idx_a] += f_xz[a];
            for (b, &idx_b) in BEAM_XZ_DOFS.iter().enumerate() {
                k_local[idx_a][idx_b] += k_xz[a][b];
            }
        }

        let f_global = rotate_vec_12_to_global(&self.frame, &f_local);
        let k_global = rotate_mat_12_to_global(&self.frame, &k_local);
        (
            f_global,
            k_global,
            HingedBeamState {
                xy: xy_state,
                xz: xz_state,
            },
        )
    }

    fn min_yield_event_gamma(
        &self,
        u_global: [f64; 12],
        du_global: [f64; 12],
        state: &HingedBeamState,
    ) -> f64 {
        let u_local = rotate_vec_12_to_local(&self.frame, &u_global);
        let du_local = rotate_vec_12_to_local(&self.frame, &du_global);

        let gamma_xy = plane_event_gamma(&self.xy, &state.xy, BEAM_XY_DOFS, &u_local, &du_local);
        let gamma_xz = plane_event_gamma(&self.xz, &state.xz, BEAM_XZ_DOFS, &u_local, &du_local);
        gamma_xy.min(gamma_xz)
    }
}

fn plane_event_gamma(
    params: &BendingPlaneParams,
    state: &BendingPlaneState,
    dofs: [usize; 4],
    u_local: &[f64; 12],
    du_local: &[f64; 12],
) -> f64 {
    let Some(k_h) = params.k_h else {
        return 1.0;
    };
    let u_sub = [
        u_local[dofs[0]],
        u_local[dofs[1]],
        u_local[dofs[2]],
        u_local[dofs[3]],
    ];
    let du_sub = [
        du_local[dofs[0]],
        du_local[dofs[1]],
        du_local[dofs[2]],
        du_local[dofs[3]],
    ];
    let q = params.basic_rotations(u_sub);
    let dq = params.basic_rotations(du_sub);
    let (m_curr, k_tan, curr_state) = params.evaluate(q, state);
    let dm = [
        k_tan[0][0] * dq[0] + k_tan[0][1] * dq[1],
        k_tan[1][0] * dq[0] + k_tan[1][1] * dq[1],
    ];

    let mut min_gamma = 1.0_f64;
    let my = params.yield_moment_n_m;
    for end in 0..2 {
        if curr_state.yielded[end] {
            continue;
        }
        let xi0 = m_curr[end] - k_h * curr_state.theta_p[end];
        let d_m = dm[end];
        if (xi0 + d_m).abs() > my && d_m.abs() > 1e-18 {
            let target_m = if d_m > 0.0 { my } else { -my };
            let gamma = (target_m - xi0) / d_m;
            if gamma > EVENT_MIN_GAMMA && gamma < 1.0 - EVENT_MIN_GAMMA {
                min_gamma = min_gamma.min(gamma);
            }
        }
    }
    min_gamma
}

#[derive(Debug, Clone)]
enum ElasticElement {
    Beam {
        dofs: [usize; 12],
        k_global: [[f64; 12]; 12],
    },
    Shell {
        dofs: [usize; 24],
        k_global: [[f64; 24]; 24],
    },
    Shell3 {
        dofs: [usize; 18],
        k_global: [[f64; 18]; 18],
    },
    Hex {
        dofs: [usize; 24],
        k_global: [[f64; 24]; 24],
    },
}

fn assemble_tangent_and_internal(
    dof_map: &GlobalDofMap,
    hinged_beams: &[HingedBeamElement],
    elastic_elements: &[ElasticElement],
    u_free: &[f64],
    states_prev: &[HingedBeamState],
) -> Result<(SparseCsrMatrix, Vec<f64>, Vec<HingedBeamState>), FemrError> {
    let n_dof = dof_map.n_dof();
    let n_free = dof_map.n_free();
    let free_map = dof_map.global_to_free_map();

    let mut u_full = vec![0.0_f64; n_dof];
    for (&g, &val) in dof_map.free_dofs().iter().zip(u_free.iter()) {
        u_full[g] = val;
    }

    let mut f_int_full = vec![0.0_f64; n_dof];
    let mut csr = CsrBuilder::new(n_free, n_free);
    let mut new_states = Vec::with_capacity(hinged_beams.len());

    for (elem, prev_state) in hinged_beams.iter().zip(states_prev.iter()) {
        let mut u_el = [0.0_f64; 12];
        for (i, &g) in elem.dofs.iter().enumerate() {
            u_el[i] = u_full[g];
        }
        let (f_el, k_el, next_state) = elem.evaluate(u_el, prev_state);
        new_states.push(next_state);
        for (i, &gi) in elem.dofs.iter().enumerate() {
            f_int_full[gi] += f_el[i];
            if let Some(fi) = free_map[gi] {
                for (j, &gj) in elem.dofs.iter().enumerate() {
                    if let Some(fj) = free_map[gj] {
                        csr.add_entry(fi, fj, k_el[i][j]);
                    }
                }
            }
        }
    }

    for elem in elastic_elements {
        match elem {
            ElasticElement::Beam { dofs, k_global } => {
                scatter_elastic(&mut csr, &mut f_int_full, free_map, &u_full, dofs, k_global);
            }
            ElasticElement::Shell { dofs, k_global } | ElasticElement::Hex { dofs, k_global } => {
                scatter_elastic(&mut csr, &mut f_int_full, free_map, &u_full, dofs, k_global);
            }
            ElasticElement::Shell3 { dofs, k_global } => {
                scatter_elastic(&mut csr, &mut f_int_full, free_map, &u_full, dofs, k_global);
            }
        }
    }

    Ok((csr.build(), f_int_full, new_states))
}

fn scatter_elastic<const N: usize>(
    csr: &mut CsrBuilder,
    f_int_full: &mut [f64],
    free_map: &[Option<usize>],
    u_full: &[f64],
    dofs: &[usize; N],
    k_global: &[[f64; N]; N],
) {
    for (i, &gi) in dofs.iter().enumerate() {
        let mut f_i = 0.0_f64;
        for (j, &gj) in dofs.iter().enumerate() {
            let k_ij = k_global[i][j];
            f_i += k_ij * u_full[gj];
        }
        f_int_full[gi] += f_i;
        if let Some(fi) = free_map[gi] {
            for (j, &gj) in dofs.iter().enumerate() {
                if let Some(fj) = free_map[gj] {
                    csr.add_entry(fi, fj, k_global[i][j]);
                }
            }
        }
    }
}

fn detect_next_yield_event(
    dof_map: &GlobalDofMap,
    hinged_beams: &[HingedBeamElement],
    u_free: &[f64],
    du_pred_free: &[f64],
    states: &[HingedBeamState],
    n_dof: usize,
) -> f64 {
    if hinged_beams.is_empty() {
        return 1.0;
    }
    let mut u_full = vec![0.0_f64; n_dof];
    let mut du_full = vec![0.0_f64; n_dof];
    for (idx, &g) in dof_map.free_dofs().iter().enumerate() {
        u_full[g] = u_free[idx];
        du_full[g] = du_pred_free[idx];
    }

    let mut min_gamma = 1.0_f64;
    for (elem, state) in hinged_beams.iter().zip(states.iter()) {
        let mut u_el = [0.0_f64; 12];
        let mut du_el = [0.0_f64; 12];
        for (i, &g) in elem.dofs.iter().enumerate() {
            u_el[i] = u_full[g];
            du_el[i] = du_full[g];
        }
        let g = elem.min_yield_event_gamma(u_el, du_el, state);
        min_gamma = min_gamma.min(g);
    }
    min_gamma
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

fn summarize_hinges(states: &[HingedBeamState]) -> (usize, f64) {
    let mut active_count = 0_usize;
    let mut max_rot = 0.0_f64;
    for state in states {
        for end in 0..2 {
            if state.xy.yielded[end] || state.xz.yielded[end] {
                active_count += 1;
            }
            let rot = (state.xy.theta_p[end] * state.xy.theta_p[end]
                + state.xz.theta_p[end] * state.xz.theta_p[end])
                .sqrt();
            if rot > max_rot {
                max_rot = rot;
            }
        }
    }
    (active_count, max_rot)
}

fn compute_n2_performance_point(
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

fn build_pushover_elements(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    hinges: &[PlasticHingeSpec],
) -> Result<(Vec<HingedBeamElement>, Vec<ElasticElement>), FemrError> {
    let hinge_map: BTreeMap<ElementId, PlasticHingeSpec> =
        hinges.iter().map(|&h| (h.element_id, h)).collect();

    let mut hinged_beams = Vec::with_capacity(hinges.len());
    let mut elastic_elements = Vec::new();

    for element in model.elements.values() {
        match element.kind {
            ElementKind::Beam2 {
                nodes: [n0, n1],
                section,
                material,
                ref_vector,
                timoshenko,
            } => {
                let p0 = node_coords(model, n0)?;
                let p1 = node_coords(model, n1)?;
                let mat = model
                    .materials
                    .get(&material)
                    .ok_or(FemrError::MaterialNotFound(material))?;
                let beam_sec = get_beam_section(model, section, element.id)?;
                let dofs = beam_dofs(dof_map, [n0, n1])?;

                if let Some(&spec) = hinge_map.get(&element.id) {
                    hinged_beams.push(build_hinged_beam(
                        dofs, p0, p1, ref_vector, beam_sec, mat, timoshenko, spec,
                    )?);
                } else {
                    let k_global =
                        beam_global_stiffness(p0, p1, ref_vector, beam_sec, mat, timoshenko)?;
                    elastic_elements.push(ElasticElement::Beam { dofs, k_global });
                }
            }
            ElementKind::Shell4 {
                nodes,
                section,
                material,
            } => {
                let coords = [
                    node_coords(model, nodes[0])?,
                    node_coords(model, nodes[1])?,
                    node_coords(model, nodes[2])?,
                    node_coords(model, nodes[3])?,
                ];
                let mat = model
                    .materials
                    .get(&material)
                    .ok_or(FemrError::MaterialNotFound(material))?;
                let sec = model
                    .sections
                    .get(&section)
                    .ok_or(FemrError::SectionNotFound(section))?;
                let SectionKind::Shell(ref shell_sec) = sec.kind else {
                    return Err(FemrError::InvalidParameter(format!(
                        "element {} references non-shell section {section}",
                        element.id
                    )));
                };
                let k_global = shell4_global_stiffness(coords, shell_sec, mat)?;
                let dofs = shell4_dofs(dof_map, nodes)?;
                elastic_elements.push(ElasticElement::Shell { dofs, k_global });
            }
            ElementKind::Shell3 {
                nodes,
                section,
                material,
                formulation,
            } => {
                let coords = [
                    node_coords(model, nodes[0])?,
                    node_coords(model, nodes[1])?,
                    node_coords(model, nodes[2])?,
                ];
                let mat = model
                    .materials
                    .get(&material)
                    .ok_or(FemrError::MaterialNotFound(material))?;
                let sec = model
                    .sections
                    .get(&section)
                    .ok_or(FemrError::SectionNotFound(section))?;
                let SectionKind::Shell(ref shell_sec) = sec.kind else {
                    return Err(FemrError::InvalidParameter(format!(
                        "element {} references non-shell section {section}",
                        element.id
                    )));
                };
                let k_global = tri_shell_global_stiffness(coords, shell_sec, mat, formulation)?;
                let mut dofs = [0_usize; 18];
                for (k, &nid) in nodes.iter().enumerate() {
                    dofs[6 * k..6 * k + 6].copy_from_slice(&dof_map.node_dofs(nid)?);
                }
                elastic_elements.push(ElasticElement::Shell3 { dofs, k_global });
            }
            ElementKind::Hex8 { nodes, material } => {
                let coords = [
                    node_coords(model, nodes[0])?,
                    node_coords(model, nodes[1])?,
                    node_coords(model, nodes[2])?,
                    node_coords(model, nodes[3])?,
                    node_coords(model, nodes[4])?,
                    node_coords(model, nodes[5])?,
                    node_coords(model, nodes[6])?,
                    node_coords(model, nodes[7])?,
                ];
                let mat = model
                    .materials
                    .get(&material)
                    .ok_or(FemrError::MaterialNotFound(material))?;
                let k_global = hex8_stiffness(coords, mat)?;
                let dofs = hex8_dofs(dof_map, nodes)?;
                elastic_elements.push(ElasticElement::Hex { dofs, k_global });
            }
        }
    }

    Ok((hinged_beams, elastic_elements))
}

#[allow(clippy::too_many_arguments)]
fn build_hinged_beam(
    dofs: [usize; 12],
    p0: [f64; 3],
    p1: [f64; 3],
    ref_vector: Option<[f64; 3]>,
    section: &BeamSection,
    material: &Material,
    timoshenko: bool,
    spec: PlasticHingeSpec,
) -> Result<HingedBeamElement, FemrError> {
    let (frame, length_m) = beam_local_frame(p0, p1, ref_vector)?;
    let (e_x, g_xy, g_xz, g_torsion) = match material.kind {
        MaterialKind::Isotropic {
            elastic_modulus_pa, ..
        } => {
            let g = material.shear_modulus_pa()?;
            (elastic_modulus_pa, g, g, g)
        }
        MaterialKind::Orthotropic {
            ex_pa,
            g_xy_pa,
            g_xz_pa,
            ..
        } => (ex_pa, g_xy_pa, g_xz_pa, 0.5 * (g_xy_pa + g_xz_pa)),
    };

    let l2 = length_m * length_m;
    let phi_y = if timoshenko {
        12.0 * e_x * section.iz_m4 / (g_xy * section.ky_shear * section.area_m2 * l2)
    } else {
        0.0
    };
    let phi_z = if timoshenko {
        12.0 * e_x * section.iy_m4 / (g_xz * section.kz_shear * section.area_m2 * l2)
    } else {
        0.0
    };

    let xy = BendingPlaneParams::new(
        e_x * section.iz_m4,
        length_m,
        phi_y,
        spec.yield_moment_n_m,
        spec.post_yield_hardening_alpha,
        1.0,
    );
    let xz = BendingPlaneParams::new(
        e_x * section.iy_m4,
        length_m,
        phi_z,
        spec.yield_moment_n_m,
        spec.post_yield_hardening_alpha,
        -1.0,
    );

    Ok(HingedBeamElement {
        dofs,
        frame,
        k_axial: e_x * section.area_m2 / length_m,
        k_torsion: g_torsion * section.j_torsion_m4 / length_m,
        xy,
        xz,
    })
}

fn node_coords(model: &StructuralModel, id: NodeId) -> Result<[f64; 3], FemrError> {
    model
        .nodes
        .get(&id)
        .map(|n| n.coords_m)
        .ok_or(FemrError::NodeNotFound(id))
}

fn get_beam_section(
    model: &StructuralModel,
    section_id: femr_core::SectionId,
    elem_id: ElementId,
) -> Result<&BeamSection, FemrError> {
    let sec = model
        .sections
        .get(&section_id)
        .ok_or(FemrError::SectionNotFound(section_id))?;
    match &sec.kind {
        SectionKind::Beam(b) => Ok(b),
        SectionKind::Shell(_) | SectionKind::Solid => Err(FemrError::InvalidParameter(format!(
            "beam element {elem_id} references non-beam section {section_id}"
        ))),
    }
}

fn beam_dofs(dof_map: &GlobalDofMap, nodes: [NodeId; 2]) -> Result<[usize; 12], FemrError> {
    let d0 = dof_map.node_dofs(nodes[0])?;
    let d1 = dof_map.node_dofs(nodes[1])?;
    Ok([
        d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], d1[0], d1[1], d1[2], d1[3], d1[4], d1[5],
    ])
}

fn shell4_dofs(dof_map: &GlobalDofMap, nodes: [NodeId; 4]) -> Result<[usize; 24], FemrError> {
    let mut out = [0_usize; 24];
    for (k, &nid) in nodes.iter().enumerate() {
        let d = dof_map.node_dofs(nid)?;
        out[6 * k..6 * k + 6].copy_from_slice(&d);
    }
    Ok(out)
}

fn hex8_dofs(dof_map: &GlobalDofMap, nodes: [NodeId; 8]) -> Result<[usize; 24], FemrError> {
    let mut out = [0_usize; 24];
    for (k, &nid) in nodes.iter().enumerate() {
        let d = dof_map.node_dofs(nid)?;
        out[3 * k] = d[0];
        out[3 * k + 1] = d[1];
        out[3 * k + 2] = d[2];
    }
    Ok(out)
}

fn rotate_vec_12_to_local(frame: &[[f64; 3]; 3], v_global: &[f64; 12]) -> [f64; 12] {
    let mut out = [0.0_f64; 12];
    for block in 0..4 {
        let base = 3 * block;
        for r in 0..3 {
            out[base + r] = frame[r][0] * v_global[base]
                + frame[r][1] * v_global[base + 1]
                + frame[r][2] * v_global[base + 2];
        }
    }
    out
}

fn rotate_vec_12_to_global(frame: &[[f64; 3]; 3], v_local: &[f64; 12]) -> [f64; 12] {
    let mut out = [0.0_f64; 12];
    for block in 0..4 {
        let base = 3 * block;
        for c in 0..3 {
            out[base + c] = frame[0][c] * v_local[base]
                + frame[1][c] * v_local[base + 1]
                + frame[2][c] * v_local[base + 2];
        }
    }
    out
}

fn rotate_mat_12_to_global(frame: &[[f64; 3]; 3], k_local: &[[f64; 12]; 12]) -> [[f64; 12]; 12] {
    let mut out = [[0.0_f64; 12]; 12];
    for bi in 0..4 {
        let ri = 3 * bi;
        for bj in 0..4 {
            let cj = 3 * bj;
            let mut tmp = [[0.0_f64; 3]; 3];
            for p in 0..3 {
                for q in 0..3 {
                    tmp[p][q] = k_local[ri + p][cj] * frame[0][q]
                        + k_local[ri + p][cj + 1] * frame[1][q]
                        + k_local[ri + p][cj + 2] * frame[2][q];
                }
            }
            for r in 0..3 {
                for c in 0..3 {
                    out[ri + r][cj + c] =
                        frame[0][r] * tmp[0][c] + frame[1][r] * tmp[1][c] + frame[2][r] * tmp[2][c];
                }
            }
        }
    }
    out
}

fn check_positive(value: f64, field: &str) -> Result<(), FemrError> {
    if !(value.is_finite() && value > 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "{field} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use femr_core::{
        BeamSection, DofMask, Element, ElementId, ElementKind, FemrError, Material, MaterialId,
        Node, NodeId, Section, SectionId, StructuralModel,
    };
    use numr::dtype::DType;

    use super::{PlasticHingeSpec, PushoverConfig, solve_pushover};
    use crate::assembly::MassFormulation;
    use crate::modal::{ModalConfig, solve_modal_cpu};
    use crate::response_spectrum::DesignSpectrum;

    #[test]
    fn bilinear_sdof_cantilever_matches_analytical_yield_and_post_yield_slope()
    -> Result<(), FemrError> {
        let length_m = 4.0_f64;
        let e_pa = 210.0e9_f64;
        let width_m = 0.20_f64;
        let depth_m = 0.20_f64;
        let m_y = 120_000.0_f64;
        let alpha = 0.05_f64;

        let mut model = StructuralModel::new();
        model.add_material(Material::new(
            MaterialId(1),
            "Steel",
            femr_core::MaterialKind::Isotropic {
                elastic_modulus_pa: e_pa,
                poisson_ratio: 0.3,
                density_kg_m3: 7850.0,
                thermal_coeff_per_k: 1.2e-5,
            },
        )?)?;
        let sec = BeamSection::rectangular(width_m, depth_m)?;
        model.add_section(Section::beam(SectionId(1), "Cantilever", sec)?)?;
        model.add_node(Node::with_restraint(
            NodeId(1),
            [0.0, 0.0, 0.0],
            DofMask::fixed(),
        ))?;
        model.add_node(Node::new(NodeId(2), [0.0, 0.0, length_m]))?;
        model.add_element(Element::new(
            ElementId(1),
            ElementKind::Beam2 {
                nodes: [NodeId(1), NodeId(2)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;

        let k_e = 3.0 * e_pa * sec.iy_m4 / (length_m * length_m * length_m);
        let p_y_ref = m_y / length_m;
        let delta_y_ref = p_y_ref / k_e;
        let target_disp = 3.0 * delta_y_ref;
        let k_post_ref = alpha * k_e;
        let p_target_ref = p_y_ref + k_post_ref * (target_disp - delta_y_ref);

        let mut lateral_pattern = BTreeMap::new();
        lateral_pattern.insert(NodeId(2), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

        let config = PushoverConfig {
            control_node: NodeId(2),
            control_dof: 0,
            target_displacement_m: target_disp,
            initial_steps: 20,
            max_newton_iters: 25,
            force_tol_n: 1e-6,
            max_step_halvings: 8,
            lateral_pattern: lateral_pattern.clone(),
            hinges: vec![PlasticHingeSpec {
                element_id: ElementId(1),
                yield_moment_n_m: m_y,
                post_yield_hardening_alpha: alpha,
                ultimate_rotation_rad: 0.05,
            }],
        };

        let sol = solve_pushover(&model, &config, None)?;
        assert!(sol.capacity_curve.iter().all(|s| s.converged));
        assert!(sol.performance_point.is_none());

        let rel_py = (sol.yield_base_shear_n - p_y_ref).abs() / p_y_ref;
        let rel_dy = (sol.yield_displacement_m - delta_y_ref).abs() / delta_y_ref;
        let rel_peak = (sol.peak_base_shear_n - p_target_ref).abs() / p_target_ref;

        let last = sol
            .capacity_curve
            .last()
            .copied()
            .ok_or_else(|| FemrError::InvalidParameter("missing final step".to_string()))?;
        let k_post_num = (last.base_shear_n - sol.yield_base_shear_n)
            / (last.control_displacement_m - sol.yield_displacement_m);
        let rel_k_post = (k_post_num - k_post_ref).abs() / k_post_ref;

        assert!(rel_py < 0.005, "yield load rel_err = {rel_py}");
        assert!(rel_dy < 0.005, "yield disp rel_err = {rel_dy}");
        assert!(
            rel_k_post < 0.005,
            "post-yield slope rel_err = {rel_k_post}"
        );
        assert!(rel_peak < 0.005, "peak load rel_err = {rel_peak}");
        assert_eq!(last.active_hinge_count, 1);
        assert!(last.max_hinge_rotation_rad > 0.0);

        // Strictly reject post_yield_hardening_alpha < 1e-3.
        let bad_config = PushoverConfig {
            hinges: vec![PlasticHingeSpec {
                element_id: ElementId(1),
                yield_moment_n_m: m_y,
                post_yield_hardening_alpha: 5.0e-4,
                ultimate_rotation_rad: 0.05,
            }],
            lateral_pattern,
            ..config
        };
        assert!(matches!(
            solve_pushover(&model, &bad_config, None),
            Err(FemrError::InvalidParameter(_))
        ));

        Ok(())
    }

    #[test]
    fn two_story_portal_frame_sequential_hinges_and_n2_performance_point() -> Result<(), FemrError>
    {
        let bay_m = 6.0_f64;
        let story_h_m = 3.5_f64;

        let mut model = StructuralModel::new();
        model.add_material(Material::steel_s355(MaterialId(1)))?;
        model.add_section(Section::beam(
            SectionId(1),
            "Column",
            BeamSection::rectangular(0.30, 0.30)?,
        )?)?;
        model.add_section(Section::beam(
            SectionId(2),
            "Beam",
            BeamSection::rectangular(0.20, 0.28)?,
        )?)?;

        let planar_xz = DofMask {
            ux: false,
            uy: true,
            uz: false,
            rx: true,
            ry: false,
            rz: true,
        };

        // Base nodes (fixed).
        model.add_node(Node::with_restraint(
            NodeId(1),
            [0.0, 0.0, 0.0],
            DofMask::fixed(),
        ))?;
        model.add_node(Node::with_restraint(
            NodeId(2),
            [bay_m, 0.0, 0.0],
            DofMask::fixed(),
        ))?;

        // Story 1 and Story 2 nodes with lumped floor masses.
        let upper_nodes = [
            (NodeId(3), [0.0, 0.0, story_h_m], 25_000.0),
            (NodeId(4), [bay_m, 0.0, story_h_m], 25_000.0),
            (NodeId(5), [0.0, 0.0, 2.0 * story_h_m], 20_000.0),
            (NodeId(6), [bay_m, 0.0, 2.0 * story_h_m], 20_000.0),
        ];
        for (id, coords, mass_kg) in upper_nodes {
            let mut node = Node::with_restraint(id, coords, planar_xz);
            node.lumped_mass_kg = [mass_kg, 0.0, mass_kg, 0.0, 0.0, 0.0];
            model.add_node(node)?;
        }

        // Columns (elements 1..=4) and beams (elements 5..=6).
        let members = [
            (ElementId(1), [NodeId(1), NodeId(3)], SectionId(1)),
            (ElementId(2), [NodeId(2), NodeId(4)], SectionId(1)),
            (ElementId(3), [NodeId(3), NodeId(5)], SectionId(1)),
            (ElementId(4), [NodeId(4), NodeId(6)], SectionId(1)),
            (ElementId(5), [NodeId(3), NodeId(4)], SectionId(2)),
            (ElementId(6), [NodeId(5), NodeId(6)], SectionId(2)),
        ];
        for (id, nodes, section) in members {
            model.add_element(Element::new(
                id,
                ElementKind::Beam2 {
                    nodes,
                    section,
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
                num_modes: 4,
                mass_formulation: MassFormulation::Lumped,
            },
        )?;
        let spectrum = DesignSpectrum::ec8_type1_soil_b(3.0, 1.0, 1.0);

        let mut lateral_pattern = BTreeMap::new();
        lateral_pattern.insert(NodeId(3), [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]);
        lateral_pattern.insert(NodeId(4), [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]);
        lateral_pattern.insert(NodeId(5), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        lateral_pattern.insert(NodeId(6), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

        let hinges = vec![
            PlasticHingeSpec {
                element_id: ElementId(1),
                yield_moment_n_m: 260_000.0,
                post_yield_hardening_alpha: 0.03,
                ultimate_rotation_rad: 0.04,
            },
            PlasticHingeSpec {
                element_id: ElementId(2),
                yield_moment_n_m: 260_000.0,
                post_yield_hardening_alpha: 0.03,
                ultimate_rotation_rad: 0.04,
            },
            PlasticHingeSpec {
                element_id: ElementId(3),
                yield_moment_n_m: 260_000.0,
                post_yield_hardening_alpha: 0.03,
                ultimate_rotation_rad: 0.04,
            },
            PlasticHingeSpec {
                element_id: ElementId(4),
                yield_moment_n_m: 260_000.0,
                post_yield_hardening_alpha: 0.03,
                ultimate_rotation_rad: 0.04,
            },
            PlasticHingeSpec {
                element_id: ElementId(5),
                yield_moment_n_m: 110_000.0,
                post_yield_hardening_alpha: 0.03,
                ultimate_rotation_rad: 0.05,
            },
            PlasticHingeSpec {
                element_id: ElementId(6),
                yield_moment_n_m: 110_000.0,
                post_yield_hardening_alpha: 0.03,
                ultimate_rotation_rad: 0.05,
            },
        ];

        let config = PushoverConfig {
            control_node: NodeId(5),
            control_dof: 0,
            target_displacement_m: 0.25,
            initial_steps: 25,
            max_newton_iters: 30,
            force_tol_n: 1e-4,
            max_step_halvings: 8,
            lateral_pattern,
            hinges,
        };

        let sol = solve_pushover(&model, &config, Some((&modal, &spectrum)))?;
        assert!(sol.capacity_curve.iter().all(|s| s.converged));

        // Verify monotonic displacement and base shear along the capacity curve.
        let mut distinct_positive_hinge_counts = BTreeSet::new();
        for pair in sol.capacity_curve.windows(2) {
            assert!(pair[1].control_displacement_m > pair[0].control_displacement_m);
            assert!(pair[1].base_shear_n >= pair[0].base_shear_n - 1e-3);
            assert!(pair[1].active_hinge_count >= pair[0].active_hinge_count);
            if pair[1].active_hinge_count > 0 {
                distinct_positive_hinge_counts.insert(pair[1].active_hinge_count);
            }
        }
        assert!(
            distinct_positive_hinge_counts.len() >= 2,
            "expected sequential plastic hinge formation, saw counts {distinct_positive_hinge_counts:?}"
        );

        let last = sol
            .capacity_curve
            .last()
            .copied()
            .ok_or_else(|| FemrError::InvalidParameter("missing final step".to_string()))?;
        assert!(last.active_hinge_count >= 4);
        assert!(last.max_hinge_rotation_rad > 0.0);
        assert!(sol.yield_displacement_m > 0.0 && sol.yield_displacement_m < 0.25);
        assert!(sol.peak_base_shear_n > sol.yield_base_shear_n);

        let pp = sol.performance_point.ok_or_else(|| {
            FemrError::InvalidParameter("expected N2 performance point".to_string())
        })?;
        assert!(pp.target_displacement_m.is_finite() && pp.target_displacement_m > 0.0);
        assert!(pp.base_shear_n.is_finite() && pp.base_shear_n > 0.0);
        assert!(pp.ductility_demand.is_finite() && pp.ductility_demand > 0.0);
        assert!(pp.equivalent_period_s.is_finite() && pp.equivalent_period_s > 0.0);

        Ok(())
    }
}
