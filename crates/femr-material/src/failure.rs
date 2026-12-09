//! 3D Tsai-Wu interactive failure criterion for orthotropic materials.

use crate::elastic::validate_rotation;
use crate::error::{MaterialError, check_finite_slice, check_positive};
use crate::voigt::{Vector6, rotate_stress_to_material};

/// Orthotropic strengths for the 3D Tsai-Wu criterion. All values in Pa, compressive
/// strengths as positive magnitudes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsaiWuStrengths {
    /// Tensile strength along material axis 1 (`X_t > 0`).
    pub xt_pa: f64,
    /// Compressive strength magnitude along material axis 1 (`X_c > 0`).
    pub xc_pa: f64,
    /// Tensile strength along material axis 2 (`Y_t > 0`).
    pub yt_pa: f64,
    /// Compressive strength magnitude along material axis 2 (`Y_c > 0`).
    pub yc_pa: f64,
    /// Tensile strength along material axis 3 (`Z_t > 0`).
    pub zt_pa: f64,
    /// Compressive strength magnitude along material axis 3 (`Z_c > 0`).
    pub zc_pa: f64,
    /// Shear strength in the 1-2 plane (`S_12 > 0`).
    pub s_xy_pa: f64,
    /// Shear strength in the 2-3 plane (`S_23 > 0`).
    pub s_yz_pa: f64,
    /// Shear strength in the 1-3 plane (`S_13 > 0`).
    pub s_xz_pa: f64,
}

impl TsaiWuStrengths {
    /// Checks that every strength is finite and strictly positive.
    pub fn validate(&self) -> Result<(), MaterialError> {
        for (name, val) in [
            ("xt_pa", self.xt_pa),
            ("xc_pa", self.xc_pa),
            ("yt_pa", self.yt_pa),
            ("yc_pa", self.yc_pa),
            ("zt_pa", self.zt_pa),
            ("zc_pa", self.zc_pa),
            ("s_xy_pa", self.s_xy_pa),
            ("s_yz_pa", self.s_yz_pa),
            ("s_xz_pa", self.s_xz_pa),
        ] {
            check_positive(val, name)?;
        }
        Ok(())
    }

    /// Tsai-Wu failure index for a material-frame stress `[s11, s22, s33, s12, s23, s13]` (Pa).
    /// Failure is predicted when the index reaches `1`.
    ///
    /// Normal interaction terms use `F_ij = -0.5 * sqrt(F_ii * F_jj)`.
    pub fn index(&self, stress_material_pa: &Vector6) -> Result<f64, MaterialError> {
        self.validate()?;
        check_finite_slice(stress_material_pa, "stress_material_pa")?;
        let [s1, s2, s3, t12, t23, t13] = *stress_material_pa;

        let f1 = self.xt_pa.recip() - self.xc_pa.recip();
        let f2 = self.yt_pa.recip() - self.yc_pa.recip();
        let f3 = self.zt_pa.recip() - self.zc_pa.recip();
        let f11 = (self.xt_pa * self.xc_pa).recip();
        let f22 = (self.yt_pa * self.yc_pa).recip();
        let f33 = (self.zt_pa * self.zc_pa).recip();
        let f12 = -0.5 * (f11 * f22).sqrt();
        let f23 = -0.5 * (f22 * f33).sqrt();
        let f13 = -0.5 * (f11 * f33).sqrt();

        Ok(f1 * s1
            + f2 * s2
            + f3 * s3
            + f11 * s1 * s1
            + f22 * s2 * s2
            + f33 * s3 * s3
            + (t12 * t12) / (self.s_xy_pa * self.s_xy_pa)
            + (t23 * t23) / (self.s_yz_pa * self.s_yz_pa)
            + (t13 * t13) / (self.s_xz_pa * self.s_xz_pa)
            + 2.0 * f12 * s1 * s2
            + 2.0 * f23 * s2 * s3
            + 2.0 * f13 * s1 * s3)
    }

    /// Rotates a global-frame stress (Pa) into the material frame of orientation `Q`
    /// (`sigma_m = Q^T sigma_g Q`) and evaluates [`Self::index`].
    pub fn index_global(
        &self,
        stress_global_pa: &Vector6,
        orientation_q: &[[f64; 3]; 3],
    ) -> Result<f64, MaterialError> {
        validate_rotation(orientation_q)?;
        check_finite_slice(stress_global_pa, "stress_global_pa")?;
        self.index(&rotate_stress_to_material(orientation_q, stress_global_pa))
    }
}
