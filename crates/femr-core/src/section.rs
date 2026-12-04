//! Cross-section properties for 3D beam-column, shell, and solid elements in SI units.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::error::{FemrError, check_positive};
use crate::ids::SectionId;

/// Cross-sectional geometric properties for a 3D Euler-Bernoulli or Timoshenko beam element.
///
/// Local axis convention: local `x` runs along the element axis, local `y` is the strong-bending
/// neutral axis (`iy_m4`), and local `z` is the weak-bending neutral axis (`iz_m4`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BeamSection {
    /// Cross-sectional area `A` in `m^2`.
    pub area_m2: f64,
    /// Second moment of area about the strong local `y` axis in `m^4`.
    pub iy_m4: f64,
    /// Second moment of area about the weak local `z` axis in `m^4`.
    pub iz_m4: f64,
    /// Saint-Venant torsion constant `J` in `m^4`.
    pub j_torsion_m4: f64,
    /// Timoshenko shear correction factor along local `y` (`A_sy = ky_shear * A`).
    pub ky_shear: f64,
    /// Timoshenko shear correction factor along local `z` (`A_sz = kz_shear * A`).
    pub kz_shear: f64,
    /// Elastic section modulus about the local `y` axis in `m^3`.
    pub zy_m3: f64,
    /// Elastic section modulus about the local `z` axis in `m^3`.
    pub zz_m3: f64,
}

impl BeamSection {
    /// Creates an exact solid rectangular cross-section with width `width_m` (along local `y`)
    /// and depth `depth_m` (along local `z`).
    ///
    /// Computes exact `I_y = b * h^3 / 12`, `I_z = h * b^3 / 12`, Timoshenko shear factors
    /// `ky_shear = kz_shear = 5 / 6`, and the exact Saint-Venant series torsion constant `J`.
    pub fn rectangular(width_m: f64, depth_m: f64) -> Result<Self, FemrError> {
        check_positive(width_m, "width_m")?;
        check_positive(depth_m, "depth_m")?;

        let area_m2 = width_m * depth_m;
        let iy_m4 = width_m * depth_m.powi(3) / 12.0;
        let iz_m4 = depth_m * width_m.powi(3) / 12.0;
        let zy_m3 = width_m * depth_m.powi(2) / 6.0;
        let zz_m3 = depth_m * width_m.powi(2) / 6.0;

        let (long, short) = if width_m >= depth_m {
            (width_m, depth_m)
        } else {
            (depth_m, width_m)
        };
        let ratio = short / long;
        let pi5 = PI.powi(5);
        let mut series = 0.0_f64;
        for n in 0..64_u32 {
            let odd = f64::from(2 * n + 1);
            let arg = odd * PI * long / (2.0 * short);
            series += arg.tanh() / odd.powi(5);
        }
        let j_torsion_m4 = long * short.powi(3) * (1.0 / 3.0 - (64.0 / pi5) * ratio * series);

        let section = Self {
            area_m2,
            iy_m4,
            iz_m4,
            j_torsion_m4,
            ky_shear: 5.0 / 6.0,
            kz_shear: 5.0 / 6.0,
            zy_m3,
            zz_m3,
        };
        section.validate()?;
        Ok(section)
    }

    /// Creates an exact solid circular cross-section of diameter `diameter_m`.
    ///
    /// Computes `A = pi * d^2 / 4`, `I_y = I_z = pi * d^4 / 64`, `J = pi * d^4 / 32`,
    /// `Z_y = Z_z = pi * d^3 / 32`, and Timoshenko parabolic shear correction factor `9 / 10`.
    pub fn circular(diameter_m: f64) -> Result<Self, FemrError> {
        check_positive(diameter_m, "diameter_m")?;

        let d2 = diameter_m * diameter_m;
        let d3 = d2 * diameter_m;
        let d4 = d2 * d2;

        let section = Self {
            area_m2: PI * d2 / 4.0,
            iy_m4: PI * d4 / 64.0,
            iz_m4: PI * d4 / 64.0,
            j_torsion_m4: PI * d4 / 32.0,
            ky_shear: 0.9,
            kz_shear: 0.9,
            zy_m3: PI * d3 / 32.0,
            zz_m3: PI * d3 / 32.0,
        };
        section.validate()?;
        Ok(section)
    }

    /// Creates a doubly-symmetric I-section from overall `depth_m`, `flange_width_m`,
    /// `flange_thick_m`, and `web_thick_m`.
    ///
    /// Computes exact composite second moments `iy_m4` and `iz_m4`, thin-walled centerline
    /// Saint-Venant torsion constant `J = (2 * b_f * t_f^3 + (H - t_f) * t_w^3) / 3`,
    /// `ky_shear = (5 / 6) * (2 * b_f * t_f) / A`, and `kz_shear = (h_w * t_w) / A`.
    pub fn i_section(
        depth_m: f64,
        flange_width_m: f64,
        flange_thick_m: f64,
        web_thick_m: f64,
    ) -> Result<Self, FemrError> {
        check_positive(depth_m, "depth_m")?;
        check_positive(flange_width_m, "flange_width_m")?;
        check_positive(flange_thick_m, "flange_thick_m")?;
        check_positive(web_thick_m, "web_thick_m")?;

        let web_height = depth_m - 2.0 * flange_thick_m;
        if web_height <= 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "depth_m ({depth_m}) must exceed 2 * flange_thick_m ({})",
                2.0 * flange_thick_m
            )));
        }
        if flange_width_m <= web_thick_m {
            return Err(FemrError::InvalidParameter(format!(
                "flange_width_m ({flange_width_m}) must exceed web_thick_m ({web_thick_m})"
            )));
        }

        let flange_area = flange_width_m * flange_thick_m;
        let web_area = web_height * web_thick_m;
        let area_m2 = 2.0 * flange_area + web_area;

        let flange_dist = 0.5 * (depth_m - flange_thick_m);
        let flange_iy =
            (flange_width_m * flange_thick_m.powi(3)) / 12.0 + flange_area * flange_dist.powi(2);
        let iy_m4 = (web_thick_m * web_height.powi(3)) / 12.0 + 2.0 * flange_iy;
        let iz_m4 = (2.0 * flange_thick_m * flange_width_m.powi(3)
            + web_height * web_thick_m.powi(3))
            / 12.0;

        let j_torsion_m4 = (2.0 * flange_width_m * flange_thick_m.powi(3)
            + (depth_m - flange_thick_m) * web_thick_m.powi(3))
            / 3.0;

        let ky_shear = (5.0 / 6.0) * (2.0 * flange_area) / area_m2;
        let kz_shear = web_area / area_m2;
        let zy_m3 = 2.0 * iy_m4 / depth_m;
        let zz_m3 = 2.0 * iz_m4 / flange_width_m;

        let section = Self {
            area_m2,
            iy_m4,
            iz_m4,
            j_torsion_m4,
            ky_shear,
            kz_shear,
            zy_m3,
            zz_m3,
        };
        section.validate()?;
        Ok(section)
    }

    /// Validates that all geometric properties are finite and strictly positive.
    pub fn validate(&self) -> Result<(), FemrError> {
        check_positive(self.area_m2, "area_m2")?;
        check_positive(self.iy_m4, "iy_m4")?;
        check_positive(self.iz_m4, "iz_m4")?;
        check_positive(self.j_torsion_m4, "j_torsion_m4")?;
        check_positive(self.ky_shear, "ky_shear")?;
        check_positive(self.kz_shear, "kz_shear")?;
        check_positive(self.zy_m3, "zy_m3")?;
        check_positive(self.zz_m3, "zz_m3")?;
        Ok(())
    }
}

/// Thickness definition for a 4-node Mindlin-Reissner shell element.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShellSection {
    /// Uniform shell thickness in meters (`> 0`).
    pub thickness_m: f64,
}

impl ShellSection {
    /// Creates and validates a [`ShellSection`].
    pub fn new(thickness_m: f64) -> Result<Self, FemrError> {
        let section = Self { thickness_m };
        section.validate()?;
        Ok(section)
    }

    /// Validates that `thickness_m` is finite and strictly positive.
    pub fn validate(&self) -> Result<(), FemrError> {
        check_positive(self.thickness_m, "thickness_m")
    }
}

/// Element-type-specific section properties.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SectionKind {
    /// Cross-section for 3D beam-column elements.
    Beam(BeamSection),
    /// Thickness definition for shell elements.
    Shell(ShellSection),
    /// Continuum 3D solid element (no cross-sectional reduction).
    Solid,
}

/// Named structural section entry stored in a [`crate::model::StructuralModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Section {
    /// Unique identifier for this section.
    pub id: SectionId,
    /// Human-readable section label.
    pub name: String,
    /// Section classification and SI dimensions.
    pub kind: SectionKind,
}

impl Section {
    /// Creates and validates a new [`Section`].
    pub fn new(
        id: SectionId,
        name: impl Into<String>,
        kind: SectionKind,
    ) -> Result<Self, FemrError> {
        let section = Self {
            id,
            name: name.into(),
            kind,
        };
        section.validate()?;
        Ok(section)
    }

    /// Creates and validates a beam section entry.
    pub fn beam(
        id: SectionId,
        name: impl Into<String>,
        beam: BeamSection,
    ) -> Result<Self, FemrError> {
        Self::new(id, name, SectionKind::Beam(beam))
    }

    /// Creates and validates a shell section entry from thickness in meters.
    pub fn shell(
        id: SectionId,
        name: impl Into<String>,
        thickness_m: f64,
    ) -> Result<Self, FemrError> {
        let shell = ShellSection::new(thickness_m)?;
        Self::new(id, name, SectionKind::Shell(shell))
    }

    /// Creates a solid section entry.
    #[must_use]
    pub fn solid(id: SectionId, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            kind: SectionKind::Solid,
        }
    }

    /// Validates the underlying section geometry.
    pub fn validate(&self) -> Result<(), FemrError> {
        match &self.kind {
            SectionKind::Beam(beam) => beam.validate(),
            SectionKind::Shell(shell) => shell.validate(),
            SectionKind::Solid => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::{BeamSection, Section, SectionKind, ShellSection};
    use crate::error::FemrError;
    use crate::ids::SectionId;

    #[test]
    fn rectangular_section_exact_properties() -> Result<(), FemrError> {
        let b = 0.30;
        let h = 0.60;
        let rect = BeamSection::rectangular(b, h)?;

        assert!((rect.area_m2 - b * h).abs() < 1e-12);
        assert!((rect.iy_m4 - b * h.powi(3) / 12.0).abs() < 1e-12);
        assert!((rect.iz_m4 - h * b.powi(3) / 12.0).abs() < 1e-12);
        assert!((rect.zy_m3 - b * h.powi(2) / 6.0).abs() < 1e-12);
        assert!((rect.zz_m3 - h * b.powi(2) / 6.0).abs() < 1e-12);
        assert!((rect.ky_shear - 5.0 / 6.0).abs() < 1e-12);
        assert!((rect.kz_shear - 5.0 / 6.0).abs() < 1e-12);

        // Square benchmark: exact Saint-Venant coefficient ~ 0.140577 a^4.
        let sq = BeamSection::rectangular(0.5, 0.5)?;
        let coeff = sq.j_torsion_m4 / 0.5_f64.powi(4);
        assert!((coeff - 0.140_577).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn circular_section_exact_properties() -> Result<(), FemrError> {
        let d = 0.40;
        let circ = BeamSection::circular(d)?;

        assert!((circ.area_m2 - PI * d * d / 4.0).abs() < 1e-12);
        assert!((circ.iy_m4 - PI * d.powi(4) / 64.0).abs() < 1e-12);
        assert!((circ.iz_m4 - PI * d.powi(4) / 64.0).abs() < 1e-12);
        assert!((circ.j_torsion_m4 - PI * d.powi(4) / 32.0).abs() < 1e-12);
        assert!((circ.zy_m3 - PI * d.powi(3) / 32.0).abs() < 1e-12);
        assert!((circ.zz_m3 - PI * d.powi(3) / 32.0).abs() < 1e-12);
        assert!((circ.ky_shear - 0.9).abs() < 1e-12);
        assert!((circ.kz_shear - 0.9).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn i_section_exact_second_moments_and_torsion() -> Result<(), FemrError> {
        let depth = 0.300;
        let flange_w = 0.150;
        let flange_t = 0.0107;
        let web_t = 0.0071;

        let sec = BeamSection::i_section(depth, flange_w, flange_t, web_t)?;
        let hw = depth - 2.0 * flange_t;
        let expected_area = 2.0 * flange_w * flange_t + hw * web_t;
        // Exact equivalent outer-minus-void formula.
        let expected_iy = (flange_w * depth.powi(3) - (flange_w - web_t) * hw.powi(3)) / 12.0;
        let expected_iz = (2.0 * flange_t * flange_w.powi(3) + hw * web_t.powi(3)) / 12.0;
        let expected_j =
            (2.0 * flange_w * flange_t.powi(3) + (depth - flange_t) * web_t.powi(3)) / 3.0;

        assert!((sec.area_m2 - expected_area).abs() < 1e-12);
        assert!((sec.iy_m4 - expected_iy).abs() < 1e-12);
        assert!((sec.iz_m4 - expected_iz).abs() < 1e-12);
        assert!((sec.j_torsion_m4 - expected_j).abs() < 1e-12);
        assert!((sec.zy_m3 - 2.0 * expected_iy / depth).abs() < 1e-12);
        assert!((sec.zz_m3 - 2.0 * expected_iz / flange_w).abs() < 1e-12);
        assert!(sec.ky_shear > 0.0 && sec.ky_shear < 1.0);
        assert!(sec.kz_shear > 0.0 && sec.kz_shear < 1.0);

        assert!(matches!(
            BeamSection::i_section(0.02, 0.1, 0.01, 0.005),
            Err(FemrError::InvalidParameter(_))
        ));
        assert!(matches!(
            BeamSection::i_section(0.2, 0.01, 0.01, 0.01),
            Err(FemrError::InvalidParameter(_))
        ));
        Ok(())
    }

    #[test]
    fn shell_and_section_validation() -> Result<(), FemrError> {
        assert!(matches!(
            ShellSection::new(0.0),
            Err(FemrError::InvalidParameter(_))
        ));
        assert!(matches!(
            ShellSection::new(-0.15),
            Err(FemrError::InvalidParameter(_))
        ));

        let shell = Section::shell(SectionId(1), "Slab 200mm", 0.20)?;
        assert!(matches!(shell.kind, SectionKind::Shell(_)));
        shell.validate()?;

        let solid = Section::solid(SectionId(2), "Block");
        solid.validate()?;
        Ok(())
    }
}
