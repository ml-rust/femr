//! Linear isotropic thermoelastic material: a validated solid material with a linear
//! coefficient of thermal expansion.

use femr_core::SolidMaterial;

use crate::error::{MaterialError, check_finite};
use crate::voigt::{Matrix6, Vector6};

/// Linear isotropic thermoelastic solid material in SI units.
///
/// Wraps a [`SolidMaterial`] (elastic modulus, Poisson's ratio, density, thermal conductivity)
/// with the linear coefficient of thermal expansion `alpha`. The free thermal strain of a
/// temperature change `dT` is `eps_th = alpha * dT * [1, 1, 1, 0, 0, 0]` and the mechanical
/// stress is `sigma = D (eps - eps_th)`.
///
/// Construction validates the parameters once and caches `D` and `D * alpha * m`, so solvers
/// neither re-validate nor rebuild them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermoelasticMaterial {
    solid: SolidMaterial,
    thermal_expansion_per_k: f64,
    elastic_stiffness_pa: Matrix6,
    thermal_stress_per_k_pa: Vector6,
}

impl ThermoelasticMaterial {
    /// Creates a thermoelastic material from `solid` and the linear coefficient of thermal
    /// expansion `alpha` in `1/K`.
    ///
    /// Fails unless `solid` passes [`SolidMaterial::validate`] and `alpha` is finite (negative
    /// expansion is allowed).
    pub fn new(solid: SolidMaterial, thermal_expansion_per_k: f64) -> Result<Self, MaterialError> {
        let elastic_stiffness_pa = solid.elasticity_matrix()?;
        check_finite(thermal_expansion_per_k, "thermal_expansion_per_k")?;
        let mut thermal_stress_per_k_pa = [0.0_f64; 6];
        for (slot, row) in thermal_stress_per_k_pa
            .iter_mut()
            .zip(elastic_stiffness_pa.iter())
        {
            // D * m with m = [1, 1, 1, 0, 0, 0]: sum of the first three columns.
            *slot = (row[0] + row[1] + row[2]) * thermal_expansion_per_k;
        }
        Ok(Self {
            solid,
            thermal_expansion_per_k,
            elastic_stiffness_pa,
            thermal_stress_per_k_pa,
        })
    }

    /// Underlying elastic, inertial, and conductive properties.
    #[must_use]
    pub const fn solid(&self) -> &SolidMaterial {
        &self.solid
    }

    /// Linear coefficient of thermal expansion `alpha` in `1/K`.
    #[must_use]
    pub const fn thermal_expansion_per_k(&self) -> f64 {
        self.thermal_expansion_per_k
    }

    /// Isotropic linear elasticity matrix `D` in Pa (Voigt order
    /// `[xx, yy, zz, xy, yz, xz]`, engineering shear strains).
    #[must_use]
    pub const fn elastic_stiffness_pa(&self) -> &Matrix6 {
        &self.elastic_stiffness_pa
    }

    /// Thermal stress coefficient `D * alpha * m` in `Pa/K` (`E alpha / (1 - 2 nu)` on the
    /// normal components). A fully restrained temperature change `dT` produces mechanical
    /// stress `-thermal_stress_per_k_pa * dT`.
    #[must_use]
    pub const fn thermal_stress_per_k_pa(&self) -> &Vector6 {
        &self.thermal_stress_per_k_pa
    }

    /// Free thermal strain `alpha * dT * [1, 1, 1, 0, 0, 0]` of a temperature change
    /// `delta_t_k` in K.
    #[must_use]
    pub fn thermal_strain(&self, delta_t_k: f64) -> Vector6 {
        let e = self.thermal_expansion_per_k * delta_t_k;
        [e, e, e, 0.0, 0.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use femr_core::SolidMaterial;

    use super::ThermoelasticMaterial;
    use crate::error::MaterialError;

    #[test]
    fn caches_restrained_thermal_stress_and_rejects_invalid_inputs() -> Result<(), MaterialError> {
        let steel = SolidMaterial::steel();
        let alpha = 1.2e-5;
        let mat = ThermoelasticMaterial::new(steel, alpha)?;
        let expected = steel.elastic_modulus_pa * alpha / (1.0 - 2.0 * steel.poisson_ratio);
        let [sx, sy, sz, sxy, syz, sxz] = *mat.thermal_stress_per_k_pa();
        for normal in [sx, sy, sz] {
            let rel = (normal - expected).abs() / expected;
            assert!(rel < 1e-12, "normal component rel_err={rel:.3e}");
        }
        assert_eq!([sxy, syz, sxz], [0.0; 3]);
        let e = alpha * 10.0;
        assert_eq!(mat.thermal_strain(10.0), [e, e, e, 0.0, 0.0, 0.0]);
        assert_eq!(mat.solid(), &steel);

        assert!(ThermoelasticMaterial::new(steel, f64::NAN).is_err());
        let bad = SolidMaterial {
            poisson_ratio: 0.5,
            ..steel
        };
        assert!(ThermoelasticMaterial::new(bad, alpha).is_err());
        Ok(())
    }
}
