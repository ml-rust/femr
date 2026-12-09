use femr_core::{BeamSection, FemrError, Material, MaterialKind};
use femr_elements::beam_local_frame;

use super::PlasticHingeSpec;
use super::elements::{rotate_mat_12_to_global, rotate_vec_12_to_global, rotate_vec_12_to_local};
use crate::assembly::GlobalDofMap;

const BEAM_XY_DOFS: [usize; 4] = [1, 5, 7, 11];
const BEAM_XZ_DOFS: [usize; 4] = [2, 4, 8, 10];
const YIELD_THRESHOLD_REL_TOL: f64 = 1.0e-6;
const EVENT_MIN_GAMMA: f64 = 1.0e-4;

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
pub(super) struct HingedBeamState {
    xy: BendingPlaneState,
    xz: BendingPlaneState,
}

#[derive(Debug, Clone)]
pub(super) struct HingedBeamElement {
    pub(super) dofs: [usize; 12],
    frame: [[f64; 3]; 3],
    k_axial: f64,
    k_torsion: f64,
    xy: BendingPlaneParams,
    xz: BendingPlaneParams,
}

impl HingedBeamElement {
    pub(super) fn evaluate(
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

pub(super) fn detect_next_yield_event(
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

pub(super) fn summarize_hinges(states: &[HingedBeamState]) -> (usize, f64) {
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

#[allow(clippy::too_many_arguments)]
pub(super) fn build_hinged_beam(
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
