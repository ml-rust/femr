//! Linear elastic isotropic and rotated orthotropic material-point model.

use femr_core::MaterialKind;

use crate::error::{MaterialError, check_finite_slice};
use crate::model::{ConstitutiveModel, MaterialPointUpdate};
use crate::tensor3::det3;
use crate::voigt::{Matrix6, Vector6, bond_stress_matrix, congruence, mat_vec};

const ORTHOGONALITY_TOL: f64 = 1e-6;
const DETERMINANT_TOL: f64 = 1e-5;
const IDENTITY_3: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Linear elastic material (isotropic or orthotropic) with material-axis orientation `Q`.
///
/// Elastic constants come from [`femr_core::MaterialKind`] in principal material axes. The
/// orientation maps material-frame vectors to the global frame (`v_global = Q * v_material`,
/// so the columns of `Q` are the material axes in global coordinates).
///
/// Construction validates the constants and the rotation once and caches the global-frame
/// stiffness, so [`ConstitutiveModel::update`] neither re-validates nor rebuilds it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearElastic {
    kind: MaterialKind,
    orientation_q: [[f64; 3]; 3],
    stiffness_pa: Matrix6,
}

/// History of a linear elastic material point: total strain and stress.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ElasticState {
    /// Total strain (Voigt, engineering shear strains).
    pub strain: Vector6,
    /// Cauchy stress in Pa (Voigt).
    pub stress_pa: Vector6,
}

impl LinearElastic {
    /// Creates a material with principal axes aligned to the global axes.
    ///
    /// Fails if the elastic constants are inadmissible.
    pub fn new(kind: MaterialKind) -> Result<Self, MaterialError> {
        Self::with_orientation(kind, IDENTITY_3)
    }

    /// Creates a material whose principal axes are rotated by `orientation_q`.
    ///
    /// Fails if the elastic constants are inadmissible or `orientation_q` is not a proper
    /// rotation (`Q^T Q = I`, `det(Q) = +1`).
    pub fn with_orientation(
        kind: MaterialKind,
        orientation_q: [[f64; 3]; 3],
    ) -> Result<Self, MaterialError> {
        let d_mat = kind.elasticity_matrix()?;
        validate_rotation(&orientation_q)?;
        let m = bond_stress_matrix(&orientation_q);
        Ok(Self {
            kind,
            orientation_q,
            stiffness_pa: congruence(&m, &d_mat),
        })
    }

    /// Elastic constants in principal material axes (Pa).
    #[must_use]
    pub const fn kind(&self) -> MaterialKind {
        self.kind
    }

    /// Proper orthogonal rotation `Q` from material to global axes.
    #[must_use]
    pub const fn orientation_q(&self) -> [[f64; 3]; 3] {
        self.orientation_q
    }

    /// Stiffness `D_material` (Pa) in principal material axes.
    pub fn material_stiffness(&self) -> Result<Matrix6, MaterialError> {
        Ok(self.kind.elasticity_matrix()?)
    }

    /// Engineering compliance `S_material = D_material^-1` (1/Pa) in principal material axes.
    pub fn material_compliance(&self) -> Result<Matrix6, MaterialError> {
        self.kind.validate()?;
        let mut s = [[0.0_f64; 6]; 6];
        match self.kind {
            MaterialKind::Isotropic {
                elastic_modulus_pa: e,
                poisson_ratio: nu,
                ..
            } => {
                for (r, row) in s.iter_mut().enumerate().take(3) {
                    for (c, val) in row.iter_mut().enumerate().take(3) {
                        *val = if r == c { 1.0 / e } else { -nu / e };
                    }
                }
                let inv_g = 2.0 * (1.0 + nu) / e;
                s[3][3] = inv_g;
                s[4][4] = inv_g;
                s[5][5] = inv_g;
            }
            MaterialKind::Orthotropic {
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
                s[0][0] = 1.0 / ex_pa;
                s[1][1] = 1.0 / ey_pa;
                s[2][2] = 1.0 / ez_pa;
                s[0][1] = -nu_xy / ex_pa;
                s[1][0] = -nu_xy / ex_pa;
                s[0][2] = -nu_xz / ex_pa;
                s[2][0] = -nu_xz / ex_pa;
                s[1][2] = -nu_yz / ey_pa;
                s[2][1] = -nu_yz / ey_pa;
                s[3][3] = 1.0 / g_xy_pa;
                s[4][4] = 1.0 / g_yz_pa;
                s[5][5] = 1.0 / g_xz_pa;
            }
        }
        Ok(s)
    }

    /// Global-frame stiffness `D_global = M(Q) * D_material * M(Q)^T` (Pa) via the 3D Bond
    /// transformation, computed once at construction.
    #[must_use]
    pub const fn stiffness(&self) -> Matrix6 {
        self.stiffness_pa
    }
}

impl ConstitutiveModel for LinearElastic {
    type State = ElasticState;

    fn initial_state(&self) -> Self::State {
        ElasticState::default()
    }

    fn update(
        &self,
        state: &Self::State,
        strain_increment: &Vector6,
    ) -> Result<MaterialPointUpdate<Self::State>, MaterialError> {
        check_finite_slice(strain_increment, "strain_increment")?;
        let d = self.stiffness_pa;
        let mut strain = state.strain;
        for (e, de) in strain.iter_mut().zip(strain_increment.iter()) {
            *e += de;
        }
        let stress_pa = mat_vec(&d, &strain);
        Ok(MaterialPointUpdate {
            stress_pa,
            tangent_pa: d,
            state: ElasticState { strain, stress_pa },
        })
    }
}

pub(crate) fn validate_rotation(q: &[[f64; 3]; 3]) -> Result<(), MaterialError> {
    if q.iter().flatten().any(|v| !v.is_finite()) {
        return Err(MaterialError::InvalidParameter(
            "orientation_q contains a non-finite entry".to_string(),
        ));
    }
    for i in 0..3 {
        for j in 0..3 {
            let dot = q[0][i] * q[0][j] + q[1][i] * q[1][j] + q[2][i] * q[2][j];
            let expected = if i == j { 1.0 } else { 0.0 };
            if (dot - expected).abs() > ORTHOGONALITY_TOL {
                return Err(MaterialError::InvalidParameter(format!(
                    "orientation_q is not orthogonal at ({i},{j}): got {dot}, expected {expected}"
                )));
            }
        }
    }
    let det = det3(q);
    if (det - 1.0).abs() > DETERMINANT_TOL {
        return Err(MaterialError::InvalidParameter(format!(
            "orientation_q must be a proper rotation with det(Q) = +1, got {det}"
        )));
    }
    Ok(())
}
