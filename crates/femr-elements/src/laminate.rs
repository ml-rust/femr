//! First-Order Shear Deformation Theory (FSDT) multi-ply composite laminate stiffness
//! (`A`, `B`, `D`, and transverse shear `H`) in canonical SI units.
//!
//! Computes exact transformed reduced ply stiffnesses `Q_bar(theta_k)` and transverse shear
//! stiffnesses `Q_s_bar(theta_k)` for arbitrary ply fiber orientation angles `theta_k` (degrees,
//! counter-clockwise from laminate local `x` to ply material axis `1` about `+z`), integrated
//! analytically through the laminate thickness `z in [-H/2, +H/2]`.

use femr_core::{FemrError, Material, MaterialKind};

use crate::math::{check_finite, check_positive};

const DEFAULT_SHEAR_CORRECTION: f64 = 5.0 / 6.0;

/// Single lamina (ply) in a multi-ply composite laminate stack.
#[derive(Debug, Clone, PartialEq)]
pub struct LaminatePly {
    /// Isotropic or orthotropic ply constitutive material in ply principal axes `(1, 2, 3)`.
    pub material: Material,
    /// Ply thickness `t_k` in meters (`> 0`).
    pub thickness_m: f64,
    /// Fiber orientation angle `theta_k` in degrees from laminate local `x` to ply axis `1`.
    pub angle_deg: f64,
}

impl LaminatePly {
    /// Creates and validates a single [`LaminatePly`].
    pub fn new(material: Material, thickness_m: f64, angle_deg: f64) -> Result<Self, FemrError> {
        material.validate()?;
        check_positive(thickness_m, "ply thickness_m")?;
        check_finite(angle_deg, "ply angle_deg")?;
        Ok(Self {
            material,
            thickness_m,
            angle_deg,
        })
    }

    /// Validates material admissibility, positive thickness, and finite orientation angle.
    pub fn validate(&self) -> Result<(), FemrError> {
        self.material.validate()?;
        check_positive(self.thickness_m, "ply thickness_m")?;
        check_finite(self.angle_deg, "ply angle_deg")?;
        Ok(())
    }
}

/// Ordered bottom-to-top stack of plies defining a composite laminate shell section.
#[derive(Debug, Clone, PartialEq)]
pub struct LaminateSection {
    /// Plies ordered from bottom (`z = -H/2`) to top (`z = +H/2`).
    pub plies: Vec<LaminatePly>,
    /// First-order transverse shear correction factor `k_s` (default `5 / 6`).
    pub shear_correction_factor: f64,
}

impl LaminateSection {
    /// Creates and validates a [`LaminateSection`] with default shear correction factor `5 / 6`.
    pub fn new(plies: Vec<LaminatePly>) -> Result<Self, FemrError> {
        let section = Self {
            plies,
            shear_correction_factor: DEFAULT_SHEAR_CORRECTION,
        };
        section.validate()?;
        Ok(section)
    }

    /// Sets a custom transverse shear correction factor `k_s > 0` and validates the section.
    pub fn with_shear_correction(
        mut self,
        shear_correction_factor: f64,
    ) -> Result<Self, FemrError> {
        self.shear_correction_factor = shear_correction_factor;
        self.validate()?;
        Ok(self)
    }

    /// Returns the total laminate thickness `H = sum_k t_k` in meters.
    #[must_use]
    pub fn total_thickness_m(&self) -> f64 {
        self.plies.iter().map(|p| p.thickness_m).sum()
    }

    /// Validates that the laminate has at least one ply, valid plies, and positive shear factor.
    pub fn validate(&self) -> Result<(), FemrError> {
        if self.plies.is_empty() {
            return Err(FemrError::InvalidParameter(
                "laminate section must contain at least one ply".to_string(),
            ));
        }
        check_positive(self.shear_correction_factor, "shear_correction_factor")?;
        for ply in &self.plies {
            ply.validate()?;
        }
        Ok(())
    }
}

/// Integrated FSDT composite laminate constitutive stiffness matrices (`A`, `B`, `D`, `H`).
///
/// Relates generalized mid-surface strains `[eps_xx, eps_yy, gamma_xy]`, curvatures
/// `[kappa_xx, kappa_yy, kappa_xy]`, and transverse shear strains `[gamma_xz, gamma_yz]` to
/// stress resultants `[N_xx, N_yy, N_xy]`, moments `[M_xx, M_yy, M_xy]`, and shears `[Q_x, Q_y]`:
/// - `N = A * eps + B * kappa` (`N/m`)
/// - `M = B * eps + D * kappa` (`N*m/m = N`)
/// - `Q = H * gamma` (`N/m`)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaminateAbd {
    /// Extensional (membrane) stiffness matrix `A` (`N/m`).
    pub a: [[f64; 3]; 3],
    /// Bending-extension coupling stiffness matrix `B` (`N`).
    pub b: [[f64; 3]; 3],
    /// Flexural (bending) stiffness matrix `D` (`N*m`).
    pub d: [[f64; 3]; 3],
    /// Transverse shear stiffness matrix `H` (`N/m`) in `[gamma_xz, gamma_yz]` order.
    pub h: [[f64; 2]; 2],
    /// Total laminate thickness `H_total` in meters.
    pub total_thickness_m: f64,
}

/// Computes the exact FSDT `A`, `B`, `D`, and transverse shear `H` stiffness matrices for a
/// multi-ply [`LaminateSection`] by analytical integration through the thickness `[-H/2, +H/2]`.
pub fn compute_abd_matrix(section: &LaminateSection) -> Result<LaminateAbd, FemrError> {
    section.validate()?;

    let total_thickness_m = section.total_thickness_m();
    let k_s = section.shear_correction_factor;

    let mut a = [[0.0_f64; 3]; 3];
    let mut b = [[0.0_f64; 3]; 3];
    let mut d = [[0.0_f64; 3]; 3];
    let mut h = [[0.0_f64; 2]; 2];

    let mut z_bot = -0.5 * total_thickness_m;
    for ply in &section.plies {
        let z_top = z_bot + ply.thickness_m;
        let dz1 = z_top - z_bot;
        let dz2 = 0.5 * (z_top * z_top - z_bot * z_bot);
        let dz3 = (z_top.powi(3) - z_bot.powi(3)) / 3.0;

        let (q_bar, qs_bar) = transformed_ply_stiffness(&ply.material, ply.angle_deg)?;

        for r in 0..3 {
            for c in 0..3 {
                a[r][c] += q_bar[r][c] * dz1;
                b[r][c] += q_bar[r][c] * dz2;
                d[r][c] += q_bar[r][c] * dz3;
            }
        }
        for r in 0..2 {
            for c in 0..2 {
                h[r][c] += k_s * qs_bar[r][c] * dz1;
            }
        }

        z_bot = z_top;
    }

    Ok(LaminateAbd {
        a,
        b,
        d,
        h,
        total_thickness_m,
    })
}

type PlyStiffnessPair = ([[f64; 3]; 3], [[f64; 2]; 2]);

/// Computes the transformed in-plane reduced stiffness `Q_bar(theta)` (`3x3`) and transverse
/// shear stiffness `Q_s_bar(theta)` (`2x2`, in `[gamma_xz, gamma_yz]` order) for a single ply.
fn transformed_ply_stiffness(
    material: &Material,
    angle_deg: f64,
) -> Result<PlyStiffnessPair, FemrError> {
    let (q11, q22, q12, q66, c55, c44) = match material.kind {
        MaterialKind::Isotropic {
            elastic_modulus_pa: e,
            poisson_ratio: nu,
            ..
        } => {
            let denom = 1.0 - nu * nu;
            let q11 = e / denom;
            let q12 = nu * q11;
            let g = material.shear_modulus_pa()?;
            (q11, q11, q12, g, g, g)
        }
        MaterialKind::Orthotropic {
            ex_pa: e1,
            ey_pa: e2,
            nu_xy: nu12,
            g_xy_pa: g12,
            g_yz_pa: g23,
            g_xz_pa: g13,
            ..
        } => {
            let nu21 = nu12 * (e2 / e1);
            let denom = 1.0 - nu12 * nu21;
            let q11 = e1 / denom;
            let q22 = e2 / denom;
            let q12 = nu12 * e2 / denom;
            (q11, q22, q12, g12, g13, g23)
        }
    };

    let theta = angle_deg.to_radians();
    let m = theta.cos();
    let n = theta.sin();
    let m2 = m * m;
    let n2 = n * n;
    let m4 = m2 * m2;
    let n4 = n2 * n2;
    let m2n2 = m2 * n2;
    let m3n = m2 * m * n;
    let mn3 = m * n * n2;

    let qb11 = q11 * m4 + 2.0 * (q12 + 2.0 * q66) * m2n2 + q22 * n4;
    let qb12 = (q11 + q22 - 4.0 * q66) * m2n2 + q12 * (m4 + n4);
    let qb22 = q11 * n4 + 2.0 * (q12 + 2.0 * q66) * m2n2 + q22 * m4;
    let qb16 = (q11 - q12 - 2.0 * q66) * m3n + (q12 - q22 + 2.0 * q66) * mn3;
    let qb26 = (q11 - q12 - 2.0 * q66) * mn3 + (q12 - q22 + 2.0 * q66) * m3n;
    let qb66 = (q11 + q22 - 2.0 * q12 - 2.0 * q66) * m2n2 + q66 * (m4 + n4);

    let q_bar = [[qb11, qb12, qb16], [qb12, qb22, qb26], [qb16, qb26, qb66]];

    let qs00 = c55 * m2 + c44 * n2;
    let qs11 = c55 * n2 + c44 * m2;
    let qs01 = (c55 - c44) * m * n;
    let qs_bar = [[qs00, qs01], [qs01, qs11]];

    Ok((q_bar, qs_bar))
}

#[cfg(test)]
mod tests {
    use femr_core::{FemrError, Material, MaterialId, MaterialKind};

    use super::{LaminatePly, LaminateSection, compute_abd_matrix};

    fn cfrp_ply_material() -> Result<Material, FemrError> {
        Material::new(
            MaterialId(10),
            "CFRP_UD",
            MaterialKind::Orthotropic {
                ex_pa: 140.0e9,
                ey_pa: 10.0e9,
                ez_pa: 10.0e9,
                nu_xy: 0.3,
                nu_yz: 0.4,
                nu_xz: 0.3,
                g_xy_pa: 5.0e9,
                g_yz_pa: 3.5e9,
                g_xz_pa: 5.0e9,
                density_kg_m3: 1600.0,
            },
        )
    }

    #[test]
    fn laminate_abd_symmetric_cross_ply_has_zero_coupling_b_and_exact_d() -> Result<(), FemrError> {
        let mat = cfrp_ply_material()?;
        let t_ply = 0.001_f64;
        let angles = [0.0_f64, 90.0, 90.0, 0.0];

        let mut plies = Vec::with_capacity(angles.len());
        for angle in angles {
            plies.push(LaminatePly::new(mat.clone(), t_ply, angle)?);
        }
        let section = LaminateSection::new(plies)?;
        let abd = compute_abd_matrix(&section)?;

        assert!((abd.total_thickness_m - 4.0 * t_ply).abs() < 1e-15);

        // Symmetric laminate must have identically zero bending-extension coupling B.
        let mut b_norm_sq = 0.0_f64;
        for row in &abd.b {
            for &val in row {
                b_norm_sq += val * val;
            }
        }
        let b_norm = b_norm_sq.sqrt();
        assert!(b_norm < 1e-12, "expected ||B|| < 1e-12, got {b_norm:e}");

        // Exact analytical Q11, Q22 for CFRP ply.
        let (e1, e2, nu12) = (140.0e9, 10.0e9, 0.3);
        let nu21 = nu12 * (e2 / e1);
        let denom = 1.0 - nu12 * nu21;
        let q11 = e1 / denom;
        let q22 = e2 / denom;

        // Exact D_11 = (14/3 * Q11 + 2/3 * Q22) * t_ply^3 for [0/90/90/0].
        let expected_d11 = ((14.0 / 3.0) * q11 + (2.0 / 3.0) * q22) * t_ply.powi(3);
        let expected_d22 = ((14.0 / 3.0) * q22 + (2.0 / 3.0) * q11) * t_ply.powi(3);
        let expected_a11 = 2.0 * t_ply * (q11 + q22);

        assert!(
            (abd.d[0][0] - expected_d11).abs() / expected_d11 < 1e-13,
            "D_11 mismatch: {} vs {expected_d11}",
            abd.d[0][0]
        );
        assert!(
            (abd.d[1][1] - expected_d22).abs() / expected_d22 < 1e-13,
            "D_22 mismatch: {} vs {expected_d22}",
            abd.d[1][1]
        );
        assert!(
            (abd.a[0][0] - expected_a11).abs() / expected_a11 < 1e-13,
            "A_11 mismatch: {} vs {expected_a11}",
            abd.a[0][0]
        );
        assert!(abd.a[0][2].abs() < 1e-6);
        assert!(abd.d[0][2].abs() < 1e-12);

        // Exact FSDT transverse shear H_00 = H_11 = (5/6) * 2 * t_ply * (G_13 + G_23).
        let expected_h = (5.0 / 6.0) * 2.0 * t_ply * (5.0e9 + 3.5e9);
        assert!((abd.h[0][0] - expected_h).abs() / expected_h < 1e-13);
        assert!((abd.h[1][1] - expected_h).abs() / expected_h < 1e-13);
        assert!(abd.h[0][1].abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn laminate_abd_antisymmetric_and_isotropic_consistency() -> Result<(), FemrError> {
        let mat = cfrp_ply_material()?;
        let t_ply = 0.002_f64;

        // Antisymmetric [0/90] cross-ply has nonzero B_11 = -B_22 = -(t^2 / 2) * (Q11 - Q22).
        let anti = LaminateSection::new(vec![
            LaminatePly::new(mat.clone(), t_ply, 0.0)?,
            LaminatePly::new(mat, t_ply, 90.0)?,
        ])?;
        let abd_anti = compute_abd_matrix(&anti)?;
        let (e1, e2, nu12) = (140.0e9, 10.0e9, 0.3);
        let denom = 1.0 - nu12 * nu12 * (e2 / e1);
        let q11 = e1 / denom;
        let q22 = e2 / denom;
        let expected_b11 = -0.5 * t_ply * t_ply * (q11 - q22);
        assert!((abd_anti.b[0][0] - expected_b11).abs() / expected_b11.abs() < 1e-13);
        assert!((abd_anti.b[1][1] + expected_b11).abs() / expected_b11.abs() < 1e-13);

        // Isotropic multi-ply stack at arbitrary angles must match single homogeneous plate.
        let steel = Material::steel_s355(MaterialId(1));
        let h_tot = 0.012_f64;
        let iso_stack = LaminateSection::new(vec![
            LaminatePly::new(steel.clone(), 0.003, 0.0)?,
            LaminatePly::new(steel.clone(), 0.004, 30.0)?,
            LaminatePly::new(steel.clone(), 0.005, -45.0)?,
        ])?;
        let abd_iso = compute_abd_matrix(&iso_stack)?;
        let e = 210.0e9;
        let nu = 0.3;
        let d_plate = e * h_tot.powi(3) / (12.0 * (1.0 - nu * nu));
        assert!((abd_iso.d[0][0] - d_plate).abs() / d_plate < 1e-13);
        assert!((abd_iso.d[1][1] - d_plate).abs() / d_plate < 1e-13);
        assert!(abd_iso.b[0][0].abs() < 1e-8);
        Ok(())
    }
}
