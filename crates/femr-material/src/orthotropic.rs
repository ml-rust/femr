//! Validated orthotropic and general anisotropic linear elasticity with material-axis
//! orientation.
//!
//! Voigt order is `[xx, yy, zz, xy, yz, xz]` with engineering shear strains, so material
//! axes `(1, 2, 3)` map to `(x, y, z)` and the shear terms are `G12`, `G23`, `G13` in that
//! order. Stiffnesses rotate with the 3D Bond transformation of [`bond_stress_matrix`].

use femr_core::MaterialKind;

use crate::elastic::validate_rotation;
use crate::error::{MaterialError, check_finite_slice, check_positive};
use crate::voigt::{
    Matrix6, Vector6, bond_stress_matrix, congruence, rotate_stress_to_material, rotation_about_y,
    rotation_about_z,
};

/// Relative tolerance of the stiffness symmetry check in [`AnisotropicMaterial::new`].
const SYMMETRY_TOL: f64 = 1e-12;

/// Proper rotation `Q` from material axes to global axes with its cached Bond matrix.
///
/// `v_global = Q * v_material`, so the columns of `Q` are the material axes `1, 2, 3` in
/// global coordinates. Construction validates `Q^T Q = I` and `det(Q) = +1` once.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialOrientation {
    q: [[f64; 3]; 3],
    bond: Matrix6,
}

impl MaterialOrientation {
    /// Creates an orientation from the rotation `q` (material to global).
    ///
    /// Fails unless `q` is finite, orthonormal (`|Q^T Q - I| <= 1e-6` per entry), and a proper
    /// rotation (`|det(Q) - 1| <= 1e-5`).
    pub fn new(q: [[f64; 3]; 3]) -> Result<Self, MaterialError> {
        validate_rotation(&q)?;
        Ok(Self::from_valid(q))
    }

    /// Material axes aligned with the global axes.
    #[must_use]
    pub fn identity() -> Self {
        Self::from_valid([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    }

    /// Material axes rotated right-handedly about global `Y` by `angle_rad` (rad).
    #[must_use]
    pub fn about_y(angle_rad: f64) -> Self {
        Self::from_valid(rotation_about_y(angle_rad))
    }

    /// Material axes rotated right-handedly about global `Z` by `angle_rad` (rad).
    #[must_use]
    pub fn about_z(angle_rad: f64) -> Self {
        Self::from_valid(rotation_about_z(angle_rad))
    }

    fn from_valid(q: [[f64; 3]; 3]) -> Self {
        Self {
            q,
            bond: bond_stress_matrix(&q),
        }
    }

    /// Rotation `Q` from material to global axes.
    #[must_use]
    pub const fn q(&self) -> [[f64; 3]; 3] {
        self.q
    }

    /// Bond stress matrix `M(Q)` (`sigma_global = M * sigma_material`).
    #[must_use]
    pub const fn bond_stress_matrix(&self) -> &Matrix6 {
        &self.bond
    }

    /// Inverse orientation `Q^T` (global to material).
    #[must_use]
    pub fn transpose(&self) -> Self {
        let q = self.q;
        Self::from_valid(core::array::from_fn(|i| core::array::from_fn(|j| q[j][i])))
    }

    /// Rotates a material-axis stiffness `D_material` (Pa) to global axes:
    /// `D_global = M(Q) * D_material * M(Q)^T`, symmetrised.
    #[must_use]
    pub fn rotate_stiffness(&self, d_material_pa: &Matrix6) -> Matrix6 {
        congruence(&self.bond, d_material_pa)
    }

    /// Rotates a global-axis Voigt stress (Pa) into material axes (`Q^T sigma Q`).
    #[must_use]
    pub fn stress_to_material(&self, stress_global_pa: &Vector6) -> Vector6 {
        rotate_stress_to_material(&self.q, stress_global_pa)
    }
}

/// Linear elastic orthotropic material in principal material axes `(1, 2, 3)`, SI units.
///
/// Construction validates the constants once (positive moduli, non-negative density, and a
/// positive-definite compliance) and caches the material-axis stiffness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrthotropicMaterial {
    e_pa: [f64; 3],
    g_pa: [f64; 3],
    nu: [f64; 3],
    density_kg_m3: f64,
    stiffness_pa: Matrix6,
}

impl OrthotropicMaterial {
    /// Creates an orthotropic material from Young's moduli `[E1, E2, E3]` (Pa), shear moduli
    /// `[G12, G23, G13]` (Pa), major Poisson's ratios `[nu12, nu23, nu13]`
    /// (`nu_ij = -eps_j / eps_i` under uniaxial stress along `i`), and density (`kg/m^3`).
    ///
    /// Fails unless every modulus is finite and `> 0`, the ratios are finite, the density is
    /// finite and `>= 0`, and the compliance is positive definite: with the minor ratios
    /// `nu_ji = nu_ij E_j / E_i`, `1 - nu_ij nu_ji > 0` for each pair and
    /// `1 - nu12 nu21 - nu23 nu32 - nu13 nu31 - 2 nu21 nu32 nu13 > 0`.
    pub fn new(
        e_pa: [f64; 3],
        g_pa: [f64; 3],
        nu: [f64; 3],
        density_kg_m3: f64,
    ) -> Result<Self, MaterialError> {
        let kind = orthotropic_kind(e_pa, g_pa, nu, density_kg_m3);
        let stiffness_pa = kind.elasticity_matrix()?;
        Ok(Self {
            e_pa,
            g_pa,
            nu,
            density_kg_m3,
            stiffness_pa,
        })
    }

    /// Young's moduli `[E1, E2, E3]` in Pa.
    #[must_use]
    pub const fn e_pa(&self) -> [f64; 3] {
        self.e_pa
    }

    /// Shear moduli `[G12, G23, G13]` in Pa.
    #[must_use]
    pub const fn g_pa(&self) -> [f64; 3] {
        self.g_pa
    }

    /// Major Poisson's ratios `[nu12, nu23, nu13]`.
    #[must_use]
    pub const fn nu(&self) -> [f64; 3] {
        self.nu
    }

    /// Mass density in `kg/m^3`.
    #[must_use]
    pub const fn density_kg_m3(&self) -> f64 {
        self.density_kg_m3
    }

    /// Equivalent [`MaterialKind::Orthotropic`] definition.
    #[must_use]
    pub const fn kind(&self) -> MaterialKind {
        orthotropic_kind(self.e_pa, self.g_pa, self.nu, self.density_kg_m3)
    }

    /// Stiffness `D_material` (Pa) in material axes, cached at construction.
    #[must_use]
    pub const fn stiffness_pa(&self) -> &Matrix6 {
        &self.stiffness_pa
    }

    /// Global-axis stiffness `D_global = M(Q) D_material M(Q)^T` (Pa) for `orientation`.
    #[must_use]
    pub fn rotated_stiffness_pa(&self, orientation: &MaterialOrientation) -> Matrix6 {
        orientation.rotate_stiffness(&self.stiffness_pa)
    }
}

const fn orthotropic_kind(
    e_pa: [f64; 3],
    g_pa: [f64; 3],
    nu: [f64; 3],
    density_kg_m3: f64,
) -> MaterialKind {
    MaterialKind::Orthotropic {
        ex_pa: e_pa[0],
        ey_pa: e_pa[1],
        ez_pa: e_pa[2],
        nu_xy: nu[0],
        nu_yz: nu[1],
        nu_xz: nu[2],
        g_xy_pa: g_pa[0],
        g_yz_pa: g_pa[1],
        g_xz_pa: g_pa[2],
        density_kg_m3,
    }
}

/// General anisotropic linear elastic material with its stiffness given in global axes.
///
/// Construction validates the stiffness once: finite, symmetric to `1e-12` relative to its
/// largest entry, and positive definite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnisotropicMaterial {
    stiffness_pa: Matrix6,
    density_kg_m3: f64,
}

impl AnisotropicMaterial {
    /// Creates a material from the global-axis stiffness `stiffness_pa` (Pa, Voigt order
    /// `[xx, yy, zz, xy, yz, xz]`, engineering shear strains) and density (`kg/m^3`).
    ///
    /// Fails if any entry is non-finite, the matrix is not symmetric, it is not positive
    /// definite, or the density is negative or non-finite.
    pub fn new(stiffness_pa: Matrix6, density_kg_m3: f64) -> Result<Self, MaterialError> {
        check_finite_slice(stiffness_pa.as_flattened(), "stiffness_pa")?;
        if !(density_kg_m3.is_finite() && density_kg_m3 >= 0.0) {
            return Err(MaterialError::InvalidParameter(format!(
                "density_kg_m3 must be finite and >= 0, got {density_kg_m3}"
            )));
        }
        let scale = stiffness_pa
            .as_flattened()
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        check_positive(scale, "largest stiffness entry")?;
        for i in 0..6 {
            for j in (i + 1)..6 {
                if (stiffness_pa[i][j] - stiffness_pa[j][i]).abs() > SYMMETRY_TOL * scale {
                    return Err(MaterialError::InvalidParameter(format!(
                        "stiffness_pa is not symmetric at ({i},{j})"
                    )));
                }
            }
        }
        check_positive_definite(&stiffness_pa)?;
        Ok(Self {
            stiffness_pa,
            density_kg_m3,
        })
    }

    /// Orthotropic `material` rotated to global axes by `orientation`.
    #[must_use]
    pub fn from_orthotropic(
        material: &OrthotropicMaterial,
        orientation: &MaterialOrientation,
    ) -> Self {
        Self {
            stiffness_pa: material.rotated_stiffness_pa(orientation),
            density_kg_m3: material.density_kg_m3,
        }
    }

    /// Global-axis stiffness `D` in Pa.
    #[must_use]
    pub const fn stiffness_pa(&self) -> &Matrix6 {
        &self.stiffness_pa
    }

    /// Mass density in `kg/m^3`.
    #[must_use]
    pub const fn density_kg_m3(&self) -> f64 {
        self.density_kg_m3
    }
}

/// Rejects a symmetric matrix whose Cholesky factorisation meets a non-positive pivot.
fn check_positive_definite(d: &Matrix6) -> Result<(), MaterialError> {
    let mut l = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let dot: f64 = l[i]
                .iter()
                .zip(l[j].iter())
                .take(j)
                .map(|(a, b)| a * b)
                .sum();
            let s = d[i][j] - dot;
            if i == j {
                if !(s.is_finite() && s > 0.0) {
                    return Err(MaterialError::InvalidParameter(format!(
                        "stiffness_pa is not positive definite (pivot {i} = {s})"
                    )));
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{AnisotropicMaterial, MaterialOrientation, OrthotropicMaterial};
    use crate::error::MaterialError;

    #[test]
    fn isotropic_constants_match_lame_stiffness() -> Result<(), MaterialError> {
        let (e, nu) = (210.0e9, 0.3);
        let g = e / (2.0 * (1.0 + nu));
        let mat = OrthotropicMaterial::new([e; 3], [g; 3], [nu; 3], 7850.0)?;
        let d = mat.stiffness_pa();
        let c = e / ((1.0 + nu) * (1.0 - 2.0 * nu));
        assert!((d[0][0] - c * (1.0 - nu)).abs() / d[0][0] < 1e-14);
        assert!((d[0][1] - c * nu).abs() / d[0][0] < 1e-14);
        assert!((d[3][3] - g).abs() / g < 1e-15);
        let rotated = mat.rotated_stiffness_pa(&MaterialOrientation::about_z(0.4));
        for (r, row) in rotated.iter().enumerate() {
            for (k, v) in row.iter().enumerate() {
                assert!((v - d[r][k]).abs() / d[0][0] < 1e-13);
            }
        }
        assert!(AnisotropicMaterial::new(*d, 7850.0).is_ok());
        let mut skew = *d;
        skew[0][1] *= 1.01;
        assert!(AnisotropicMaterial::new(skew, 7850.0).is_err());
        let mut indefinite = *d;
        indefinite[2][2] = -1.0;
        assert!(AnisotropicMaterial::new(indefinite, 7850.0).is_err());
        Ok(())
    }
}
