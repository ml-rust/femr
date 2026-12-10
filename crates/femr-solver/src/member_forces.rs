//! Beam member post-processing: internal forces at stations along a `Beam2` element, peak span
//! bending moments, and member chord drift ratios from a [`StaticSolution`].
//!
//! Internal forces follow the beam engineering convention in element local axes. Shear and
//! bending moment are the resultants of everything on the segment `[0, x]`, so `dM_y/dx = V_z`
//! and `dM_z/dx = V_y`. Positive `M_y` puts the local `-z` face in tension and positive `M_z`
//! puts the local `-y` face in tension (sagging when the load acts along `-z` or `-y`). Axial
//! tension is positive.

use femr_core::{ElementId, ElementKind, FemrError, LoadCase, NodeId, StructuralModel};
use femr_elements::beam_local_frame;

use crate::assembly::{beam_self_weight_local, get_beam_section, get_material, node_coords};
use crate::static_solver::StaticSolution;

/// Relative tolerance on a station coordinate outside `[0, L]` before it is rejected.
const STATION_REL_TOL: f64 = 1.0e-9;
/// Minimum vertical chord projection (`m`) for drift to use `|dz|` as the height.
const DRIFT_MIN_VERTICAL_M: f64 = 1.0e-3;
/// Minimum `|q|` (`N/m`) for the interior critical point `x = -V / q` to be evaluated.
const CRITICAL_POINT_MIN_LOAD: f64 = 1.0e-12;

/// Internal forces at local station `x_m` along a `Beam2` element (`N`, `N*m`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamStationForces {
    /// Local station coordinate from the element start node in meters (`0 <= x <= L`).
    pub x_m: f64,
    /// Axial force `N` in N (tension positive).
    pub axial_n: f64,
    /// Shear force `V_y` in N: net local `+y` force on the segment `[0, x]`.
    pub shear_y_n: f64,
    /// Shear force `V_z` in N: net local `+z` force on the segment `[0, x]`.
    pub shear_z_n: f64,
    /// Torsional moment `T` about local `+x` on the cut face with outward normal `+x`, in N*m.
    pub torsion_nm: f64,
    /// Bending moment `M_y` in N*m (positive puts the local `-z` face in tension).
    pub moment_y_nm: f64,
    /// Bending moment `M_z` in N*m (positive puts the local `-y` face in tension).
    pub moment_z_nm: f64,
}

/// Peak absolute bending moments along a `Beam2` element, one per bending plane (`N*m`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamSpanMoments {
    /// `max_x |M_y(x)|` in N*m (bending in the local `x-z` plane).
    pub moment_y_max_abs_nm: f64,
    /// `max_x |M_z(x)|` in N*m (bending in the local `x-y` plane).
    pub moment_z_max_abs_nm: f64,
}

/// Signed bending moment and peak shear envelopes along a `Beam2` element (`N*m`, `N`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamSpanEnvelope {
    /// Maximum algebraic bending moment `max_x M_y(x)` in N*m (sagging positive).
    pub moment_y_max_nm: f64,
    /// Minimum algebraic bending moment `min_x M_y(x)` in N*m (hogging negative).
    pub moment_y_min_nm: f64,
    /// Maximum algebraic bending moment `max_x M_z(x)` in N*m.
    pub moment_z_max_nm: f64,
    /// Minimum algebraic bending moment `min_x M_z(x)` in N*m.
    pub moment_z_min_nm: f64,
    /// Peak absolute shear force `max_x |V_y(x)|` in N.
    pub shear_y_max_abs_n: f64,
    /// Peak absolute shear force `max_x |V_z(x)|` in N.
    pub shear_z_max_abs_n: f64,
}

/// Returns the total uniform local line load `[qx, qy, qz]` (`N/m`) on Beam2 `element`: the sum
/// of its `load_case.beam_loads` plus its self-weight under `load_case.gravity_m_s2`.
///
/// This is the same load that [`StaticSolution::beam_end_forces`] subtracts as fixed-end forces.
pub fn beam_local_distributed_load(
    model: &StructuralModel,
    load_case: &LoadCase,
    element: ElementId,
) -> Result<[f64; 3], FemrError> {
    Ok(beam_geometry_and_load(model, load_case, element)?.1)
}

/// Computes internal forces at station `x_m` from local end forces and a uniform local load.
///
/// `end_forces` is `[Fx1, Fy1, Fz1, Mx1, My1, Mz1, Fx2, ..., Mz2]` as stored in
/// [`StaticSolution::beam_end_forces`] (`N`, `N*m`), `q_local` is `[qx, qy, qz]` in `N/m`, and
/// `length_m` is the element length in meters. Stations within `1e-9 * L` outside `[0, L]` are
/// clamped; others return [`FemrError::InvalidParameter`].
pub fn beam_station_forces(
    end_forces: &[f64; 12],
    q_local: [f64; 3],
    length_m: f64,
    x_m: f64,
) -> Result<BeamStationForces, FemrError> {
    if !(length_m.is_finite() && length_m > 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "beam length must be finite and > 0, got {length_m}"
        )));
    }
    check_all_finite(end_forces, "beam end forces")?;
    check_all_finite(&q_local, "beam local line load")?;
    let tol = STATION_REL_TOL * length_m;
    if !(-tol..=length_m + tol).contains(&x_m) {
        return Err(FemrError::InvalidParameter(format!(
            "station x_m must lie in [0, {length_m}], got {x_m}"
        )));
    }
    let x = x_m.clamp(0.0, length_m);
    let [qx, qy, qz] = q_local;
    let half_x2 = 0.5 * x * x;

    Ok(BeamStationForces {
        x_m: x,
        axial_n: -(end_forces[0] + qx * x),
        shear_y_n: end_forces[1] + qy * x,
        shear_z_n: end_forces[2] + qz * x,
        torsion_nm: -end_forces[3],
        moment_y_nm: end_forces[4] + end_forces[2] * x + qz * half_x2,
        moment_z_nm: -end_forces[5] + end_forces[1] * x + qy * half_x2,
    })
}

/// Returns `(min_m, max_m)` (`N*m`) over `0 <= x <= length_m` for
/// `M(x) = m1 + v1 * x + q * x^2 / 2`.
///
/// Evaluates both ends (`m1`, `m2`, `M(L)`) and the closed-form interior critical point
/// `x = -v1 / q` when `|q| > 1e-12` and `0 < x < length_m`.
pub fn span_moment_extremes(m1: f64, m2: f64, v1: f64, q: f64, length_m: f64) -> (f64, f64) {
    let eval = |x: f64| m1 + v1 * x + 0.5 * q * x * x;
    let ml = eval(length_m);
    let mut min_m = m1.min(m2).min(ml);
    let mut max_m = m1.max(m2).max(ml);
    if q.abs() > CRITICAL_POINT_MIN_LOAD {
        let x_crit = -v1 / q;
        if x_crit > 0.0 && x_crit < length_m {
            let m_crit = eval(x_crit);
            min_m = min_m.min(m_crit);
            max_m = max_m.max(m_crit);
        }
    }
    (min_m, max_m)
}

/// Returns `max |M(x)|` (`N*m`) over `0 <= x <= length_m` for `M(x) = m_start + v * x + q x^2 / 2`.
///
/// Evaluates both ends (`|m_start|`, `|m_end|`, `|M(L)|`) and the closed-form critical point
/// `x = -v / q` when `|q| > 1e-12` and it lies strictly inside the span. `m_end_nm` is the
/// end-2 nodal moment; at equilibrium `|m_end_nm| = |M(L)|`.
pub fn max_abs_span_moment(
    m_start_nm: f64,
    m_end_nm: f64,
    shear_start_n: f64,
    q_n_per_m: f64,
    length_m: f64,
) -> Result<f64, FemrError> {
    check_all_finite(
        &[m_start_nm, m_end_nm, shear_start_n, q_n_per_m],
        "span moment inputs",
    )?;
    if !(length_m.is_finite() && length_m > 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "beam length must be finite and > 0, got {length_m}"
        )));
    }
    let (min_m, max_m) =
        span_moment_extremes(m_start_nm, m_end_nm, shear_start_n, q_n_per_m, length_m);
    Ok(min_m.abs().max(max_m.abs()))
}

impl StaticSolution {
    /// Returns internal forces at local station `x_m` (`m`) along Beam2 `element`, including its
    /// distributed `beam_loads` and self-weight from `load_case`.
    ///
    /// `model` and `load_case` must be the ones this solution was solved from.
    pub fn beam_station_forces(
        &self,
        model: &StructuralModel,
        load_case: &LoadCase,
        element: ElementId,
        x_m: f64,
    ) -> Result<BeamStationForces, FemrError> {
        let (length_m, q_local) = beam_geometry_and_load(model, load_case, element)?;
        let end_forces = self.beam_end_force(element)?;
        beam_station_forces(&end_forces, q_local, length_m, x_m)
    }

    /// Returns the peak absolute bending moments of Beam2 `element` in both local planes, using
    /// the closed-form critical point of each quadratic moment diagram ([`max_abs_span_moment`]).
    ///
    /// `model` and `load_case` must be the ones this solution was solved from.
    pub fn beam_span_moments(
        &self,
        model: &StructuralModel,
        load_case: &LoadCase,
        element: ElementId,
    ) -> Result<BeamSpanMoments, FemrError> {
        let env = self.beam_span_envelope(model, load_case, element)?;
        Ok(BeamSpanMoments {
            moment_y_max_abs_nm: env.moment_y_max_nm.abs().max(env.moment_y_min_nm.abs()),
            moment_z_max_abs_nm: env.moment_z_max_nm.abs().max(env.moment_z_min_nm.abs()),
        })
    }

    /// Returns the signed bending moment and peak shear envelopes of Beam2 `element` in both
    /// local planes, using the closed-form critical point of each quadratic moment diagram
    /// ([`span_moment_extremes`]).
    ///
    /// `model` and `load_case` must be the ones this solution was solved from.
    pub fn beam_span_envelope(
        &self,
        model: &StructuralModel,
        load_case: &LoadCase,
        element: ElementId,
    ) -> Result<BeamSpanEnvelope, FemrError> {
        let (length_m, q) = beam_geometry_and_load(model, load_case, element)?;
        let f = self.beam_end_force(element)?;
        check_all_finite(&f, "beam end forces")?;
        check_all_finite(&q, "beam local line load")?;
        let (moment_y_min_nm, moment_y_max_nm) =
            span_moment_extremes(f[4], -f[10], f[2], q[2], length_m);
        let (moment_z_min_nm, moment_z_max_nm) =
            span_moment_extremes(-f[5], f[11], f[1], q[1], length_m);
        let shear_y_max_abs_n = f[1].abs().max((f[1] + q[1] * length_m).abs());
        let shear_z_max_abs_n = f[2].abs().max((f[2] + q[2] * length_m).abs());
        Ok(BeamSpanEnvelope {
            moment_y_max_nm,
            moment_y_min_nm,
            moment_z_max_nm,
            moment_z_min_nm,
            shear_y_max_abs_n,
            shear_z_max_abs_n,
        })
    }

    /// Returns the member chord drift ratio between `start` and `end` (dimensionless).
    ///
    /// The ratio is `hypot(dux, duy) / height`, where `dux` and `duy` are the relative global
    /// horizontal displacements of the two nodes and `height = |dz|` of their coordinates, or
    /// the chord length when `|dz| <= 1 mm`. Global `Z` is taken as vertical. This is the drift
    /// of one member's chord, not a storey drift: it ignores the rest of the storey.
    pub fn member_chord_drift_ratio(
        &self,
        model: &StructuralModel,
        start: NodeId,
        end: NodeId,
    ) -> Result<f64, FemrError> {
        let p0 = node_coords(model, start)?;
        let p1 = node_coords(model, end)?;
        let u0 = self.displacement(start)?;
        let u1 = self.displacement(end)?;
        let chord = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let chord_len = (chord[0] * chord[0] + chord[1] * chord[1] + chord[2] * chord[2]).sqrt();
        let dz = chord[2].abs();
        let height = if dz > DRIFT_MIN_VERTICAL_M {
            dz
        } else {
            chord_len
        };
        if !(height.is_finite() && height > 0.0) {
            return Err(FemrError::DegenerateGeometry(format!(
                "nodes {start} and {end} coincide; chord drift is undefined"
            )));
        }
        let horizontal = (u1[0] - u0[0]).hypot(u1[1] - u0[1]);
        Ok(horizontal / height)
    }
}

/// Returns `(length_m, [qx, qy, qz])` for Beam2 `element` under `load_case`.
fn beam_geometry_and_load(
    model: &StructuralModel,
    load_case: &LoadCase,
    element: ElementId,
) -> Result<(f64, [f64; 3]), FemrError> {
    let elem = model
        .elements
        .get(&element)
        .ok_or(FemrError::ElementNotFound(element))?;
    let ElementKind::Beam2 {
        nodes: [n0, n1],
        section,
        material,
        ref_vector,
        ..
    } = elem.kind
    else {
        return Err(FemrError::InvalidParameter(format!(
            "element {element} is not a Beam2 element"
        )));
    };
    let p0 = node_coords(model, n0)?;
    let p1 = node_coords(model, n1)?;
    let (frame, length_m) = beam_local_frame(p0, p1, ref_vector)?;

    let mut q_local = [0.0_f64; 3];
    for beam_load in load_case
        .beam_loads
        .iter()
        .filter(|load| load.element == element)
    {
        for (q, load) in q_local.iter_mut().zip(beam_load.local_force_n_per_m) {
            *q += load;
        }
    }
    if let Some(g_global) = load_case.gravity_m_s2 {
        let mat = get_material(model, material)?;
        let beam_sec = get_beam_section(model, section, element)?;
        let w_local = beam_self_weight_local(&frame, mat, beam_sec, g_global);
        for (q, w) in q_local.iter_mut().zip(w_local) {
            *q += w;
        }
    }
    Ok((length_m, q_local))
}

fn check_all_finite(values: &[f64], field: &str) -> Result<(), FemrError> {
    if let Some(bad) = values.iter().find(|v| !v.is_finite()) {
        return Err(FemrError::InvalidParameter(format!(
            "{field} must be finite, got {bad}"
        )));
    }
    Ok(())
}
