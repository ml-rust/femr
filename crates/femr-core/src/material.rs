//! Linear elastic isotropic and orthotropic material definitions in canonical SI units.

use serde::{Deserialize, Serialize};

use crate::error::{FemrError, check_finite, check_non_negative, check_positive};
use crate::ids::MaterialId;

/// Constitutive behavior of a linear elastic structural material.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum MaterialKind {
    /// Linear elastic isotropic material.
    Isotropic {
        /// Young's modulus `E` in Pa (`> 0`).
        elastic_modulus_pa: f64,
        /// Poisson's ratio `nu` (dimensionless, `-1 < nu < 0.5`).
        poisson_ratio: f64,
        /// Mass density in `kg/m^3` (`>= 0`).
        density_kg_m3: f64,
        /// Linear coefficient of thermal expansion in `1/K`.
        thermal_coeff_per_k: f64,
    },
    /// Linear elastic 3D orthotropic material in principal material axes `(x, y, z)`.
    Orthotropic {
        /// Young's modulus along local `x` in Pa (`> 0`).
        ex_pa: f64,
        /// Young's modulus along local `y` in Pa (`> 0`).
        ey_pa: f64,
        /// Young's modulus along local `z` in Pa (`> 0`).
        ez_pa: f64,
        /// Major Poisson's ratio `nu_xy = -eps_y / eps_x` under uniaxial `sigma_x`.
        nu_xy: f64,
        /// Major Poisson's ratio `nu_yz = -eps_z / eps_y` under uniaxial `sigma_y`.
        nu_yz: f64,
        /// Major Poisson's ratio `nu_xz = -eps_z / eps_x` under uniaxial `sigma_x`.
        nu_xz: f64,
        /// Shear modulus in the `x-y` plane in Pa (`> 0`).
        g_xy_pa: f64,
        /// Shear modulus in the `y-z` plane in Pa (`> 0`).
        g_yz_pa: f64,
        /// Shear modulus in the `x-z` plane in Pa (`> 0`).
        g_xz_pa: f64,
        /// Mass density in `kg/m^3` (`>= 0`).
        density_kg_m3: f64,
    },
}

impl MaterialKind {
    /// Validates physical admissibility of the material parameters.
    ///
    /// For isotropic materials, enforces `E > 0`, `-1 < nu < 0.5`, `density >= 0`,
    /// and a finite thermal expansion coefficient. For orthotropic materials,
    /// enforces strictly positive engineering and shear moduli, `density >= 0`,
    /// and positive definiteness of the 3D compliance matrix via Sylvester's criterion.
    pub fn validate(&self) -> Result<(), FemrError> {
        match *self {
            Self::Isotropic {
                elastic_modulus_pa,
                poisson_ratio,
                density_kg_m3,
                thermal_coeff_per_k,
            } => {
                check_positive(elastic_modulus_pa, "elastic_modulus_pa")?;
                if !(poisson_ratio.is_finite() && poisson_ratio > -1.0 && poisson_ratio < 0.5) {
                    return Err(FemrError::InvalidParameter(format!(
                        "poisson_ratio must satisfy -1 < nu < 0.5, got {poisson_ratio}"
                    )));
                }
                check_non_negative(density_kg_m3, "density_kg_m3")?;
                check_finite(thermal_coeff_per_k, "thermal_coeff_per_k")?;
                Ok(())
            }
            Self::Orthotropic {
                ex_pa,
                ey_pa,
                ez_pa,
                nu_xy,
                nu_yz,
                nu_xz,
                g_xy_pa,
                g_yz_pa,
                g_xz_pa,
                density_kg_m3,
            } => {
                check_positive(ex_pa, "ex_pa")?;
                check_positive(ey_pa, "ey_pa")?;
                check_positive(ez_pa, "ez_pa")?;
                check_positive(g_xy_pa, "g_xy_pa")?;
                check_positive(g_yz_pa, "g_yz_pa")?;
                check_positive(g_xz_pa, "g_xz_pa")?;
                check_finite(nu_xy, "nu_xy")?;
                check_finite(nu_yz, "nu_yz")?;
                check_finite(nu_xz, "nu_xz")?;
                check_non_negative(density_kg_m3, "density_kg_m3")?;

                // Symmetry of compliance requires nu_ij / E_i = nu_ji / E_j.
                let nu_yx = nu_xy * (ey_pa / ex_pa);
                let nu_zy = nu_yz * (ez_pa / ey_pa);
                let nu_zx = nu_xz * (ez_pa / ex_pa);

                if 1.0 - nu_xy * nu_yx <= 0.0 {
                    return Err(FemrError::InvalidParameter(
                        "orthotropic compliance fails 1 - nu_xy * nu_yx > 0".to_string(),
                    ));
                }
                if 1.0 - nu_yz * nu_zy <= 0.0 {
                    return Err(FemrError::InvalidParameter(
                        "orthotropic compliance fails 1 - nu_yz * nu_zy > 0".to_string(),
                    ));
                }
                if 1.0 - nu_xz * nu_zx <= 0.0 {
                    return Err(FemrError::InvalidParameter(
                        "orthotropic compliance fails 1 - nu_xz * nu_zx > 0".to_string(),
                    ));
                }

                let delta = 1.0
                    - nu_xy * nu_yx
                    - nu_yz * nu_zy
                    - nu_xz * nu_zx
                    - 2.0 * nu_xy * nu_yz * nu_zx;
                if !(delta.is_finite() && delta > 0.0) {
                    return Err(FemrError::InvalidParameter(format!(
                        "orthotropic compliance matrix is not positive definite (delta = {delta})"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Computes the isotropic shear modulus `G = E / (2 * (1 + nu))` in Pa.
    pub fn shear_modulus_pa(&self) -> Result<f64, FemrError> {
        self.validate()?;
        match *self {
            Self::Isotropic {
                elastic_modulus_pa,
                poisson_ratio,
                ..
            } => Ok(elastic_modulus_pa / (2.0 * (1.0 + poisson_ratio))),
            Self::Orthotropic { .. } => Err(FemrError::InvalidParameter(
                "scalar isotropic shear_modulus_pa is undefined for orthotropic material"
                    .to_string(),
            )),
        }
    }

    /// Computes Lamé's first parameter `lambda = E * nu / ((1 + nu) * (1 - 2 * nu))` in Pa.
    pub fn lame_lambda_pa(&self) -> Result<f64, FemrError> {
        self.validate()?;
        match *self {
            Self::Isotropic {
                elastic_modulus_pa,
                poisson_ratio,
                ..
            } => Ok(elastic_modulus_pa * poisson_ratio
                / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))),
            Self::Orthotropic { .. } => Err(FemrError::InvalidParameter(
                "scalar isotropic lame_lambda_pa is undefined for orthotropic material".to_string(),
            )),
        }
    }

    /// Computes the isotropic bulk modulus `K = E / (3 * (1 - 2 * nu))` in Pa.
    pub fn bulk_modulus_pa(&self) -> Result<f64, FemrError> {
        self.validate()?;
        match *self {
            Self::Isotropic {
                elastic_modulus_pa,
                poisson_ratio,
                ..
            } => Ok(elastic_modulus_pa / (3.0 * (1.0 - 2.0 * poisson_ratio))),
            Self::Orthotropic { .. } => Err(FemrError::InvalidParameter(
                "scalar isotropic bulk_modulus_pa is undefined for orthotropic material"
                    .to_string(),
            )),
        }
    }

    /// Computes the 3D linear elasticity matrix `D` (6x6, Pa) in principal material axes.
    ///
    /// Voigt order is `[xx, yy, zz, xy, yz, xz]` with engineering shear strains
    /// (`gamma_ij = 2 * eps_ij`), so `sigma = D * eps`.
    pub fn elasticity_matrix(&self) -> Result<[[f64; 6]; 6], FemrError> {
        self.validate()?;
        let d = match *self {
            Self::Isotropic {
                elastic_modulus_pa: e,
                poisson_ratio: nu,
                ..
            } => isotropic_elasticity_matrix(e, nu),
            Self::Orthotropic {
                ex_pa,
                ey_pa,
                ez_pa,
                nu_xy,
                nu_yz,
                nu_xz,
                g_xy_pa,
                g_yz_pa,
                g_xz_pa,
                ..
            } => {
                let nu_yx = nu_xy * (ey_pa / ex_pa);
                let nu_zy = nu_yz * (ez_pa / ey_pa);
                let nu_zx = nu_xz * (ez_pa / ex_pa);
                let delta = 1.0
                    - nu_xy * nu_yx
                    - nu_yz * nu_zy
                    - nu_xz * nu_zx
                    - 2.0 * nu_xy * nu_yz * nu_zx;

                let mut d = [[0.0_f64; 6]; 6];
                let c01 = ex_pa * (nu_yx + nu_yz * nu_zx) / delta;
                let c02 = ex_pa * (nu_zx + nu_yx * nu_zy) / delta;
                let c12 = ey_pa * (nu_zy + nu_xy * nu_zx) / delta;
                d[0][0] = ex_pa * (1.0 - nu_yz * nu_zy) / delta;
                d[1][1] = ey_pa * (1.0 - nu_xz * nu_zx) / delta;
                d[2][2] = ez_pa * (1.0 - nu_xy * nu_yx) / delta;
                d[0][1] = c01;
                d[1][0] = c01;
                d[0][2] = c02;
                d[2][0] = c02;
                d[1][2] = c12;
                d[2][1] = c12;
                d[3][3] = g_xy_pa;
                d[4][4] = g_yz_pa;
                d[5][5] = g_xz_pa;
                d
            }
        };
        Ok(d)
    }

    /// Returns the mass density in `kg/m^3`.
    #[must_use]
    pub fn density_kg_m3(&self) -> f64 {
        match *self {
            Self::Isotropic { density_kg_m3, .. } | Self::Orthotropic { density_kg_m3, .. } => {
                density_kg_m3
            }
        }
    }
}

/// Builds the isotropic `6x6` elasticity matrix `D` (Pa) from Young's modulus `e` (Pa) and
/// Poisson's ratio `nu`, without validation.
///
/// Voigt order is `[xx, yy, zz, xy, yz, xz]` with engineering shear strains. Callers must
/// validate `e > 0` and `-1 < nu < 0.5` first.
pub(crate) fn isotropic_elasticity_matrix(e: f64, nu: f64) -> [[f64; 6]; 6] {
    let mut d = [[0.0_f64; 6]; 6];
    let c = e / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let g = e / (2.0 * (1.0 + nu));
    for (r, row) in d.iter_mut().enumerate().take(3) {
        for (c_idx, val) in row.iter_mut().enumerate().take(3) {
            *val = if r == c_idx { c * (1.0 - nu) } else { c * nu };
        }
    }
    d[3][3] = g;
    d[4][4] = g;
    d[5][5] = g;
    d
}

/// Named structural material entry stored in a [`crate::model::StructuralModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Material {
    /// Unique identifier for this material.
    pub id: MaterialId,
    /// Human-readable material label.
    pub name: String,
    /// Constitutive model and SI physical parameters.
    pub kind: MaterialKind,
}

impl Material {
    /// Creates and validates a new [`Material`].
    pub fn new(
        id: MaterialId,
        name: impl Into<String>,
        kind: MaterialKind,
    ) -> Result<Self, FemrError> {
        kind.validate()?;
        Ok(Self {
            id,
            name: name.into(),
            kind,
        })
    }

    /// Structural steel S355 preset (`E = 210 GPa`, `nu = 0.3`, `rho = 7850 kg/m^3`).
    #[must_use]
    pub fn steel_s355(id: MaterialId) -> Self {
        Self {
            id,
            name: "Steel S355".to_string(),
            kind: MaterialKind::Isotropic {
                elastic_modulus_pa: 210.0e9,
                poisson_ratio: 0.3,
                density_kg_m3: 7850.0,
                thermal_coeff_per_k: 1.2e-5,
            },
        }
    }

    /// Normal-weight concrete C30 preset (`E = 33 GPa`, `nu = 0.2`, `rho = 2500 kg/m^3`).
    #[must_use]
    pub fn concrete_c30(id: MaterialId) -> Self {
        Self {
            id,
            name: "Concrete C30".to_string(),
            kind: MaterialKind::Isotropic {
                elastic_modulus_pa: 33.0e9,
                poisson_ratio: 0.2,
                density_kg_m3: 2500.0,
                thermal_coeff_per_k: 1.0e-5,
            },
        }
    }

    /// Validates this material's physical parameters.
    pub fn validate(&self) -> Result<(), FemrError> {
        self.kind.validate()
    }

    /// Computes the isotropic shear modulus `G` in Pa.
    pub fn shear_modulus_pa(&self) -> Result<f64, FemrError> {
        self.kind.shear_modulus_pa()
    }

    /// Computes Lamé's first parameter `lambda` in Pa.
    pub fn lame_lambda_pa(&self) -> Result<f64, FemrError> {
        self.kind.lame_lambda_pa()
    }

    /// Computes the isotropic bulk modulus `K` in Pa.
    pub fn bulk_modulus_pa(&self) -> Result<f64, FemrError> {
        self.kind.bulk_modulus_pa()
    }

    /// Returns the mass density in `kg/m^3`.
    #[must_use]
    pub fn density_kg_m3(&self) -> f64 {
        self.kind.density_kg_m3()
    }
}

#[cfg(test)]
mod tests {
    use super::{Material, MaterialKind};
    use crate::error::FemrError;
    use crate::ids::MaterialId;

    #[test]
    fn isotropic_constants_match_exact_elasticity_identities() -> Result<(), FemrError> {
        let steel = Material::steel_s355(MaterialId(1));
        steel.validate()?;

        let g = steel.shear_modulus_pa()?;
        let lambda = steel.lame_lambda_pa()?;
        let k = steel.bulk_modulus_pa()?;

        let expected_g = 210.0e9 / (2.0 * 1.3);
        let expected_lambda = 210.0e9 * 0.3 / (1.3 * 0.4);
        let expected_k = 210.0e9 / (3.0 * 0.4);

        assert!((g - expected_g).abs() < 1e-3);
        assert!((lambda - expected_lambda).abs() < 1e-3);
        assert!((k - expected_k).abs() < 1e-3);
        // Identity: K = lambda + 2/3 G
        assert!((k - (lambda + (2.0 / 3.0) * g)).abs() < 1e-3);

        let concrete = Material::concrete_c30(MaterialId(2));
        concrete.validate()?;
        let cg = concrete.shear_modulus_pa()?;
        assert!((cg - 33.0e9 / 2.4).abs() < 1e-3);
        Ok(())
    }

    #[test]
    fn rejects_invalid_isotropic_materials() {
        let bad_cases = [
            MaterialKind::Isotropic {
                elastic_modulus_pa: 0.0,
                poisson_ratio: 0.3,
                density_kg_m3: 7850.0,
                thermal_coeff_per_k: 1.2e-5,
            },
            MaterialKind::Isotropic {
                elastic_modulus_pa: -200.0e9,
                poisson_ratio: 0.3,
                density_kg_m3: 7850.0,
                thermal_coeff_per_k: 1.2e-5,
            },
            MaterialKind::Isotropic {
                elastic_modulus_pa: f64::NAN,
                poisson_ratio: 0.3,
                density_kg_m3: 7850.0,
                thermal_coeff_per_k: 1.2e-5,
            },
            MaterialKind::Isotropic {
                elastic_modulus_pa: 210.0e9,
                poisson_ratio: 0.5,
                density_kg_m3: 7850.0,
                thermal_coeff_per_k: 1.2e-5,
            },
            MaterialKind::Isotropic {
                elastic_modulus_pa: 210.0e9,
                poisson_ratio: 0.6,
                density_kg_m3: 7850.0,
                thermal_coeff_per_k: 1.2e-5,
            },
            MaterialKind::Isotropic {
                elastic_modulus_pa: 210.0e9,
                poisson_ratio: -1.0,
                density_kg_m3: 7850.0,
                thermal_coeff_per_k: 1.2e-5,
            },
            MaterialKind::Isotropic {
                elastic_modulus_pa: 210.0e9,
                poisson_ratio: 0.3,
                density_kg_m3: -1.0,
                thermal_coeff_per_k: 1.2e-5,
            },
            MaterialKind::Isotropic {
                elastic_modulus_pa: 210.0e9,
                poisson_ratio: 0.3,
                density_kg_m3: 7850.0,
                thermal_coeff_per_k: f64::INFINITY,
            },
        ];

        for kind in bad_cases {
            assert!(matches!(
                kind.validate(),
                Err(FemrError::InvalidParameter(_))
            ));
        }
    }

    #[test]
    fn elasticity_matrix_inverts_engineering_compliance() -> Result<(), FemrError> {
        let (ex, ey, ez) = (140.0e9, 10.0e9, 9.0e9);
        let (nu_xy, nu_yz, nu_xz) = (0.3, 0.4, 0.28);
        let (gxy, gyz, gxz) = (5.0e9, 3.5e9, 4.8e9);
        let kind = MaterialKind::Orthotropic {
            ex_pa: ex,
            ey_pa: ey,
            ez_pa: ez,
            nu_xy,
            nu_yz,
            nu_xz,
            g_xy_pa: gxy,
            g_yz_pa: gyz,
            g_xz_pa: gxz,
            density_kg_m3: 1600.0,
        };
        let d = kind.elasticity_matrix()?;
        let s = [
            [1.0 / ex, -nu_xy / ex, -nu_xz / ex, 0.0, 0.0, 0.0],
            [-nu_xy / ex, 1.0 / ey, -nu_yz / ey, 0.0, 0.0, 0.0],
            [-nu_xz / ex, -nu_yz / ey, 1.0 / ez, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / gxy, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0 / gyz, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / gxz],
        ];
        for r in 0..6 {
            for c in 0..6 {
                let ds: f64 = (0..6).map(|k| d[r][k] * s[k][c]).sum();
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!((ds - expected).abs() < 1e-12, "D*S[{r}][{c}] = {ds}");
                assert!((d[r][c] - d[c][r]).abs() <= 1e-12 * d[r][r].abs().max(1.0));
            }
        }

        let steel = Material::steel_s355(MaterialId(1));
        let d_iso = steel.kind.elasticity_matrix()?;
        let g = steel.shear_modulus_pa()?;
        let lambda = steel.lame_lambda_pa()?;
        assert!((d_iso[0][0] - (lambda + 2.0 * g)).abs() < 1e-3);
        assert!((d_iso[0][1] - lambda).abs() < 1e-3);
        assert!((d_iso[3][3] - g).abs() < 1e-3);
        Ok(())
    }

    #[test]
    fn orthotropic_positive_definite_compliance_validation() -> Result<(), FemrError> {
        let cfrp = Material::new(
            MaterialId(10),
            "CFRP",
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
        )?;
        cfrp.validate()?;
        assert!((cfrp.density_kg_m3() - 1600.0).abs() < 1e-12);
        assert!(matches!(
            cfrp.shear_modulus_pa(),
            Err(FemrError::InvalidParameter(_))
        ));

        // Violates 1 - nu_xy * nu_yx > 0 when nu_xy = 4.0 and Ey/Ex = 0.1 (nu_yx = 0.4 -> 1.6 > 1).
        let invalid_minor = MaterialKind::Orthotropic {
            ex_pa: 100.0e9,
            ey_pa: 10.0e9,
            ez_pa: 10.0e9,
            nu_xy: 4.0,
            nu_yz: 0.2,
            nu_xz: 0.2,
            g_xy_pa: 5.0e9,
            g_yz_pa: 4.0e9,
            g_xz_pa: 5.0e9,
            density_kg_m3: 1500.0,
        };
        assert!(matches!(
            invalid_minor.validate(),
            Err(FemrError::InvalidParameter(_))
        ));

        // Pairwise 2x2 minors pass (1 - 0.8^2 = 0.36 > 0), but 3x3 determinant fails:
        // 1 - 3*(0.64) - 2*(0.512) < 0.
        let invalid_triple = MaterialKind::Orthotropic {
            ex_pa: 10.0e9,
            ey_pa: 10.0e9,
            ez_pa: 10.0e9,
            nu_xy: 0.8,
            nu_yz: 0.8,
            nu_xz: 0.8,
            g_xy_pa: 3.0e9,
            g_yz_pa: 3.0e9,
            g_xz_pa: 3.0e9,
            density_kg_m3: 1000.0,
        };
        assert!(matches!(
            invalid_triple.validate(),
            Err(FemrError::InvalidParameter(_))
        ));
        Ok(())
    }
}
