//! Material-point constitutive interfaces driven by element-agnostic Newton solvers.

use crate::error::MaterialError;
use crate::hyperelastic::HyperelasticResponse;
use crate::voigt::{Matrix6, Vector6};

/// Result of one small-strain material-point update.
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialPointUpdate<S> {
    /// Updated Cauchy stress in Pa (Voigt `[xx, yy, zz, xy, yz, xz]`).
    pub stress_pa: Vector6,
    /// Consistent (algorithmic) tangent `d(sigma)/d(eps)` in Pa, Voigt 6x6 with engineering
    /// shear strains.
    pub tangent_pa: Matrix6,
    /// Trial state at the end of the increment. Commit it only after global convergence.
    pub state: S,
}

/// Strain-driven, history-dependent small-strain constitutive model at a single material point.
///
/// A Newton solver keeps one committed [`ConstitutiveModel::State`] per integration point.
/// Within a load step it calls [`ConstitutiveModel::update`] with the committed state and the
/// total strain increment accumulated since that state, assembles the returned stress and
/// consistent tangent, and replaces the committed state with the returned trial state once
/// the step converges. Updates never mutate the committed state, so rejected iterations and
/// step cutbacks need no rollback.
pub trait ConstitutiveModel {
    /// History variables carried between converged increments.
    type State: Clone + core::fmt::Debug + PartialEq;

    /// Returns the virgin (stress-free, undeformed) material-point state.
    fn initial_state(&self) -> Self::State;

    /// Integrates the constitutive law from the committed `state` over `strain_increment`
    /// (Voigt, engineering shear strains).
    fn update(
        &self,
        state: &Self::State,
        strain_increment: &Vector6,
    ) -> Result<MaterialPointUpdate<Self::State>, MaterialError>;
}

/// Path-independent finite-strain constitutive model driven by the deformation gradient `F`.
///
/// Total-Lagrangian solvers assemble with the 2nd Piola-Kirchhoff stress and material tangent;
/// updated-Lagrangian solvers use the Cauchy stress and spatial tangent.
pub trait FiniteStrainModel {
    /// Evaluates strain energy, stresses, and consistent tangents at deformation gradient `f`
    /// (row-major, `f[i][j] = dx_i / dX_j`).
    fn evaluate(&self, f: &[[f64; 3]; 3]) -> Result<HyperelasticResponse, MaterialError>;
}
