//! Parametric 3D reinforcement cage generation and Bar Bending Schedule (BBS) export.

use std::f64::consts::PI;
use std::fmt::{self, Write as _};

use serde::{Deserialize, Serialize};

use crate::concrete::{RcBeamDesignResult, RcBeamInput};
use crate::error::{
    DesignError, check_input_finite, check_input_non_negative, check_input_positive,
};

/// Nominal density of reinforcing steel in `kg/m^3`.
pub const STEEL_DENSITY_KG_M3: f64 = 7850.0;

/// Standard bar bending shape classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BarShapeCode {
    /// Straight longitudinal bar.
    Straight,
    /// Single 90-degree bent bar (L-bar anchorage).
    LBar,
    /// Double 90-degree bent bar (U-bar hair-pin).
    UBar,
    /// Closed rectangular transverse shear stirrup loop.
    ClosedStirrup,
}

impl fmt::Display for BarShapeCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Straight => "Straight",
            Self::LBar => "LBar",
            Self::UBar => "UBar",
            Self::ClosedStirrup => "ClosedStirrup",
        };
        f.write_str(label)
    }
}

/// Single reinforcement item in a Bar Bending Schedule with its 3D centerline polyline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RebarEntry {
    /// Bar mark identifier within the member (for example, `"B1-1"`, `"T1-1"`, `"S1-1"`).
    pub bar_mark: String,
    /// Structural member identifier owning this reinforcement item.
    pub member_id: String,
    /// Bending shape classification.
    pub shape: BarShapeCode,
    /// Nominal bar diameter in millimeters.
    pub dia_mm: f64,
    /// Number of identical bars represented by this entry.
    pub count: u32,
    /// Cut length of one bar in meters.
    pub cut_length_m: f64,
    /// Total steel mass (`count * cut_length_m * unit_mass`) in kilograms.
    pub total_mass_kg: f64,
    /// Ordered 3D centerline vertices `[x, y, z]` in global meters.
    pub centerline_3d_m: Vec<[f64; 3]>,
}

/// Complete Bar Bending Schedule (BBS) aggregating reinforcement entries and total steel mass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BarBendingSchedule {
    /// Ordered list of reinforcement bar entries.
    pub entries: Vec<RebarEntry>,
    /// Total mass of all reinforcement entries in kilograms.
    pub total_mass_kg: f64,
}

impl BarBendingSchedule {
    /// Constructs a [`BarBendingSchedule`] and computes `total_mass_kg` as the exact sum of
    /// entry masses.
    #[must_use]
    pub fn new(entries: Vec<RebarEntry>) -> Self {
        let total_mass_kg = entries.iter().map(|entry| entry.total_mass_kg).sum();
        Self {
            entries,
            total_mass_kg,
        }
    }

    /// Exports the schedule as RFC 4180 CSV with header
    /// `bar_mark,member_id,shape,dia_mm,count,cut_length_m,total_mass_kg`.
    #[must_use]
    pub fn to_csv(&self) -> String {
        let mut out =
            String::from("bar_mark,member_id,shape,dia_mm,count,cut_length_m,total_mass_kg\n");
        for entry in &self.entries {
            let mark = csv_escape(&entry.bar_mark);
            let member = csv_escape(&entry.member_id);
            let _ = writeln!(
                out,
                "{mark},{member},{},{:.2},{},{:.6},{:.6}",
                entry.shape, entry.dia_mm, entry.count, entry.cut_length_m, entry.total_mass_kg
            );
        }
        out
    }

    /// Serializes the schedule (including 3D centerline coordinates) to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, DesignError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Deserializes a [`BarBendingSchedule`] from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, DesignError> {
        Ok(serde_json::from_str(json)?)
    }
}

/// Computes steel reinforcement mass in kilograms using `pi * d^2 / 4 * 7850 kg/m^3`.
#[must_use]
pub fn rebar_mass_kg(dia_mm: f64, cut_length_m: f64, count: u32) -> f64 {
    let dia_m = dia_mm * 1.0e-3;
    let area_m2 = PI * dia_m * dia_m * 0.25;
    f64::from(count) * cut_length_m * area_m2 * STEEL_DENSITY_KG_M3
}

/// Generates a parametric 3D rebar cage and Bar Bending Schedule for a rectangular RC beam span.
///
/// Builds 3D centerline polylines in global Cartesian coordinates for:
/// - `design.bar_count` bottom tension longitudinal bars (`BarShapeCode::Straight`)
/// - top hanger or compression longitudinal bars (`BarShapeCode::Straight`, matching
///   `design.bar_count` when `design.compression_steel_needed` is `true`, otherwise `2`)
/// - evenly spaced closed stirrups (`BarShapeCode::ClosedStirrup`) along the clear span at spacing
///   `<= design.shear_link_spacing_m`.
pub fn generate_beam_rebar_cage(
    member_id: &str,
    start_m: [f64; 3],
    end_m: [f64; 3],
    beam: &RcBeamInput,
    design: &RcBeamDesignResult,
) -> Result<BarBendingSchedule, DesignError> {
    if member_id.trim().is_empty() {
        return Err(DesignError::InvalidInput(
            "member_id must not be empty".to_string(),
        ));
    }
    for coord in start_m {
        check_input_finite(coord, "start_m")?;
    }
    for coord in end_m {
        check_input_finite(coord, "end_m")?;
    }

    check_input_positive(beam.width_m, "beam.width_m")?;
    check_input_positive(beam.depth_m, "beam.depth_m")?;
    check_input_non_negative(beam.cover_m, "beam.cover_m")?;
    check_input_positive(beam.link_dia_mm, "beam.link_dia_mm")?;
    check_input_positive(design.bar_dia_mm, "design.bar_dia_mm")?;
    check_input_positive(design.shear_link_spacing_m, "design.shear_link_spacing_m")?;

    if design.bar_count < 2 {
        return Err(DesignError::InvalidInput(format!(
            "design.bar_count must be >= 2 for a beam cage, got {}",
            design.bar_count
        )));
    }

    let delta = [
        end_m[0] - start_m[0],
        end_m[1] - start_m[1],
        end_m[2] - start_m[2],
    ];
    let span_len = norm3(delta);
    let d_link_m = beam.link_dia_mm * 1.0e-3;
    let d_bar_m = design.bar_dia_mm * 1.0e-3;

    let min_span = 2.0 * beam.cover_m + d_link_m;
    if !span_len.is_finite() || span_len <= min_span {
        return Err(DesignError::InvalidInput(format!(
            "beam span length ({span_len}) must exceed 2 * cover_m + link_dia ({min_span})"
        )));
    }

    let min_core = 2.0 * (beam.cover_m + d_link_m) + d_bar_m;
    if beam.width_m <= min_core {
        return Err(DesignError::InvalidInput(format!(
            "beam width_m ({}) must exceed cover + link + bar clearances ({min_core})",
            beam.width_m
        )));
    }
    if beam.depth_m <= min_core {
        return Err(DesignError::InvalidInput(format!(
            "beam depth_m ({}) must exceed cover + link + bar clearances ({min_core})",
            beam.depth_m
        )));
    }

    let x_axis = scale3(delta, 1.0 / span_len);
    let ref_up = if x_axis[2].abs() < 0.999 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let y_axis = normalize3(cross3(ref_up, x_axis))?;
    let z_axis = cross3(x_axis, y_axis);

    let to_world = |x: f64, y: f64, z: f64| -> [f64; 3] {
        [
            start_m[0] + x * x_axis[0] + y * y_axis[0] + z * z_axis[0],
            start_m[1] + x * x_axis[1] + y * y_axis[1] + z * z_axis[1],
            start_m[2] + x * x_axis[2] + y * y_axis[2] + z * z_axis[2],
        ]
    };

    let x0 = beam.cover_m;
    let x1 = span_len - beam.cover_m;
    let y_min = -0.5 * beam.width_m + beam.cover_m + d_link_m + 0.5 * d_bar_m;
    let y_max = 0.5 * beam.width_m - beam.cover_m - d_link_m - 0.5 * d_bar_m;
    let z_bot = -0.5 * beam.depth_m + beam.cover_m + d_link_m + 0.5 * d_bar_m;
    let z_top = 0.5 * beam.depth_m - beam.cover_m - d_link_m - 0.5 * d_bar_m;

    let x_s0 = beam.cover_m + 0.5 * d_link_m;
    let x_s1 = span_len - beam.cover_m - 0.5 * d_link_m;
    let clear_span = x_s1 - x_s0;
    let raw_bays = (clear_span / design.shear_link_spacing_m).ceil();
    if !raw_bays.is_finite() || raw_bays > f64::from(u32::MAX - 1) {
        return Err(DesignError::InvalidInput(
            "stirrup count overflows u32".to_string(),
        ));
    }
    let n_bays = (raw_bays as u32).max(1);
    let actual_spacing = clear_span / f64::from(n_bays);

    let n_top = if design.compression_steel_needed {
        design.bar_count
    } else {
        2
    };
    let mut entries = Vec::with_capacity((design.bar_count + n_top + n_bays + 1) as usize);

    for i in 0..design.bar_count {
        let frac = f64::from(i) / f64::from(design.bar_count - 1);
        let y_i = y_min + frac * (y_max - y_min);
        let centerline = vec![to_world(x0, y_i, z_bot), to_world(x1, y_i, z_bot)];
        let cut_length_m = polyline_length_m(&centerline);
        let total_mass_kg = rebar_mass_kg(design.bar_dia_mm, cut_length_m, 1);
        entries.push(RebarEntry {
            bar_mark: format!("B1-{}", i + 1),
            member_id: member_id.to_string(),
            shape: BarShapeCode::Straight,
            dia_mm: design.bar_dia_mm,
            count: 1,
            cut_length_m,
            total_mass_kg,
            centerline_3d_m: centerline,
        });
    }

    for j in 0..n_top {
        let frac = f64::from(j) / f64::from(n_top - 1);
        let y_j = y_min + frac * (y_max - y_min);
        let centerline = vec![to_world(x0, y_j, z_top), to_world(x1, y_j, z_top)];
        let cut_length_m = polyline_length_m(&centerline);
        let total_mass_kg = rebar_mass_kg(design.bar_dia_mm, cut_length_m, 1);
        entries.push(RebarEntry {
            bar_mark: format!("T1-{}", j + 1),
            member_id: member_id.to_string(),
            shape: BarShapeCode::Straight,
            dia_mm: design.bar_dia_mm,
            count: 1,
            cut_length_m,
            total_mass_kg,
            centerline_3d_m: centerline,
        });
    }

    let y_s = 0.5 * beam.width_m - beam.cover_m - 0.5 * d_link_m;
    let z_s = 0.5 * beam.depth_m - beam.cover_m - 0.5 * d_link_m;

    for k in 0..=n_bays {
        let x_k = x_s0 + f64::from(k) * actual_spacing;
        let p0 = to_world(x_k, -y_s, -z_s);
        let p1 = to_world(x_k, y_s, -z_s);
        let p2 = to_world(x_k, y_s, z_s);
        let p3 = to_world(x_k, -y_s, z_s);
        let centerline = vec![p0, p1, p2, p3, p0];
        let cut_length_m = polyline_length_m(&centerline);
        let total_mass_kg = rebar_mass_kg(beam.link_dia_mm, cut_length_m, 1);
        entries.push(RebarEntry {
            bar_mark: format!("S1-{}", k + 1),
            member_id: member_id.to_string(),
            shape: BarShapeCode::ClosedStirrup,
            dia_mm: beam.link_dia_mm,
            count: 1,
            cut_length_m,
            total_mass_kg,
            centerline_3d_m: centerline,
        });
    }

    Ok(BarBendingSchedule::new(entries))
}

fn polyline_length_m(points: &[[f64; 3]]) -> f64 {
    points
        .windows(2)
        .map(|seg| {
            norm3([
                seg[1][0] - seg[0][0],
                seg[1][1] - seg[0][1],
                seg[1][2] - seg[0][2],
            ])
        })
        .sum()
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f64; 3]) -> Result<[f64; 3], DesignError> {
    let n = norm3(v);
    if !n.is_finite() || n <= 1.0e-12 {
        return Err(DesignError::InvalidInput(
            "degenerate 3D member orientation vector".to_string(),
        ));
    }
    Ok(scale3(v, 1.0 / n))
}

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BarBendingSchedule, BarShapeCode, generate_beam_rebar_cage, polyline_length_m,
        rebar_mass_kg,
    };
    use crate::concrete::{RcBeamInput, design_rc_beam};
    use crate::error::DesignError;
    use crate::pack::DesignCodePack;

    #[test]
    fn generates_3d_rebar_cage_bbs_csv_json_and_conserves_mass() -> Result<(), DesignError> {
        let pack = DesignCodePack::builtin("eurocode-generic")?;
        let beam = RcBeamInput {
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
        let design = design_rc_beam(&beam, &pack)?;

        let bbs =
            generate_beam_rebar_cage("B-101", [0.0, 0.0, 3.0], [6.0, 0.0, 3.0], &beam, &design)?;

        let bottom_bars: Vec<_> = bbs
            .entries
            .iter()
            .filter(|e| e.bar_mark.starts_with("B1-"))
            .collect();
        let top_bars: Vec<_> = bbs
            .entries
            .iter()
            .filter(|e| e.bar_mark.starts_with("T1-"))
            .collect();
        let stirrups: Vec<_> = bbs
            .entries
            .iter()
            .filter(|e| e.shape == BarShapeCode::ClosedStirrup)
            .collect();

        assert_eq!(bottom_bars.len(), design.bar_count as usize);
        assert_eq!(top_bars.len(), 2);
        assert!(stirrups.len() > 20);

        // Check geometric bounds and exact polyline/mass consistency for every entry.
        let mut summed_mass = 0.0_f64;
        for entry in &bbs.entries {
            assert_eq!(entry.member_id, "B-101");
            let poly_len = polyline_length_m(&entry.centerline_3d_m);
            assert!((entry.cut_length_m - poly_len).abs() < 1.0e-12);

            let expected_mass = rebar_mass_kg(entry.dia_mm, entry.cut_length_m, entry.count);
            assert!((entry.total_mass_kg - expected_mass).abs() < 1.0e-12);
            summed_mass += entry.total_mass_kg;

            for pt in &entry.centerline_3d_m {
                assert!(pt[0] >= 0.0 && pt[0] <= 6.0);
                assert!(pt[1] >= -0.15 && pt[1] <= 0.15);
                assert!(pt[2] >= 2.75 && pt[2] <= 3.25);
            }
        }
        assert!((bbs.total_mass_kg - summed_mass).abs() < 1.0e-12);

        // Analytical mass check: longitudinal bars (5.94 m) + closed stirrups (1.328 m perimeter).
        let long_len = 6.0 - 2.0 * 0.030;
        let stirrup_perim = 2.0 * ((0.30 - 2.0 * 0.030 - 0.008) + (0.50 - 2.0 * 0.030 - 0.008));
        let expected_total = rebar_mass_kg(20.0, long_len, design.bar_count + 2)
            + rebar_mass_kg(8.0, stirrup_perim, stirrups.len() as u32);
        assert!((bbs.total_mass_kg - expected_total).abs() < 1.0e-9);

        // Export to CSV and verify row count + mass column sum.
        let csv = bbs.to_csv();
        let mut lines = csv.lines();
        assert_eq!(
            lines.next(),
            Some("bar_mark,member_id,shape,dia_mm,count,cut_length_m,total_mass_kg")
        );
        let mut csv_mass_sum = 0.0_f64;
        let mut row_count = 0_usize;
        for line in lines {
            row_count += 1;
            let Some(mass_str) = line.rsplit(',').next() else {
                return Err(DesignError::InvalidInput("malformed CSV row".to_string()));
            };
            let parsed_mass: f64 = mass_str
                .parse()
                .map_err(|_| DesignError::InvalidInput("invalid CSV mass float".to_string()))?;
            csv_mass_sum += parsed_mass;
        }
        assert_eq!(row_count, bbs.entries.len());
        assert!((csv_mass_sum - bbs.total_mass_kg).abs() < 1.0e-3);

        // Export to JSON and round-trip.
        let json = bbs.to_json()?;
        let decoded = BarBendingSchedule::from_json_str(&json)?;
        assert_eq!(decoded.entries.len(), bbs.entries.len());
        assert!((decoded.total_mass_kg - bbs.total_mass_kg).abs() < 1.0e-12);
        Ok(())
    }

    #[test]
    fn diagonal_and_vertical_3d_orientations_preserve_bar_lengths() -> Result<(), DesignError> {
        let pack = DesignCodePack::builtin("iso-baseline")?;
        let beam = RcBeamInput {
            width_m: 0.30,
            depth_m: 0.45,
            cover_m: 0.030,
            fck_pa: 30.0e6,
            fyk_pa: 500.0e6,
            m_ed_nm: 120.0e3,
            v_ed_n: 80.0e3,
            link_dia_mm: 8.0,
            main_bar_dia_mm: 16.0,
        };
        let design = design_rc_beam(&beam, &pack)?;

        // Diagonal 3-4-0 span (exact 5.0 m length).
        let diag =
            generate_beam_rebar_cage("B-DIAG", [1.0, 2.0, 0.0], [4.0, 6.0, 0.0], &beam, &design)?;
        let Some(first_long) = diag.entries.first() else {
            return Err(DesignError::InvalidInput(
                "expected rebar entry".to_string(),
            ));
        };
        assert!((first_long.cut_length_m - (5.0 - 0.06)).abs() < 1.0e-12);

        // Vertical member (4.0 m height) exercises vertical fallback reference axis.
        let vert =
            generate_beam_rebar_cage("C-VERT", [0.0, 0.0, 0.0], [0.0, 0.0, 4.0], &beam, &design)?;
        let Some(first_vert) = vert.entries.first() else {
            return Err(DesignError::InvalidInput(
                "expected rebar entry".to_string(),
            ));
        };
        assert!((first_vert.cut_length_m - (4.0 - 0.06)).abs() < 1.0e-12);

        // Zero-length member must be rejected.
        assert!(matches!(
            generate_beam_rebar_cage("B-ZERO", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], &beam, &design),
            Err(DesignError::InvalidInput(_))
        ));

        // Verify all shape codes format and serialize cleanly.
        assert_eq!(BarShapeCode::Straight.to_string(), "Straight");
        assert_eq!(BarShapeCode::LBar.to_string(), "LBar");
        assert_eq!(BarShapeCode::UBar.to_string(), "UBar");
        assert_eq!(BarShapeCode::ClosedStirrup.to_string(), "ClosedStirrup");
        Ok(())
    }
}
