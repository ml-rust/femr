//! Element-independent material-point constitutive models in canonical SI units.
//!
//! Small-strain models implement [`ConstitutiveModel`]: given the committed material-point
//! state and a strain increment, they return the updated stress, the consistent tangent
//! `d(sigma)/d(eps)`, and the trial state. A Newton solver commits the trial state once the
//! global iteration converges. Finite-strain hyperelastic models implement
//! [`FiniteStrainModel`] and are driven by the deformation gradient `F`.
//!
//! Voigt order is `[xx, yy, zz, xy, yz, xz]` with engineering shear strains
//! (`gamma_ij = 2 * eps_ij`) and tensor shear stresses throughout.

#![forbid(unsafe_code)]

mod tensor3;

pub mod elastic;
pub mod error;
pub mod failure;
pub mod fatigue;
pub mod hyperelastic;
pub mod model;
pub mod orthotropic;
pub mod plasticity;
pub mod thermoelastic;
pub mod voigt;

pub use elastic::{ElasticState, LinearElastic};
pub use error::MaterialError;
pub use failure::TsaiWuStrengths;
pub use fatigue::{FatigueSpec, goodman_safety_factor};
pub use hyperelastic::{HyperelasticModel, HyperelasticResponse};
pub use model::{ConstitutiveModel, FiniteStrainModel, MaterialPointUpdate};
pub use orthotropic::{AnisotropicMaterial, MaterialOrientation, OrthotropicMaterial};
pub use plasticity::{J2Plasticity, J2State};
pub use thermoelastic::ThermoelasticMaterial;
pub use voigt::{
    Matrix6, VOIGT_PAIRS, Vector6, bond_stress_matrix, rotate_stress_to_material, rotation_about_y,
    rotation_about_z, von_mises_stress,
};
