//! Error types for material-point constitutive updates.

use femr_core::FemrError;
use thiserror::Error;

/// Errors returned while validating material parameters or updating a material point.
#[derive(Debug, Error)]
pub enum MaterialError {
    /// A material parameter, strain, stress, or loading input is invalid or non-finite.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    /// The deformation gradient is inverted or singular (`det(F) <= 0`).
    #[error("inadmissible deformation: {0}")]
    InadmissibleDeformation(String),
    /// A local numerical kernel (spectral decomposition, inversion) failed.
    #[error("numerical failure: {0}")]
    Numerical(String),
    /// An underlying `femr-core` material definition is invalid.
    #[error(transparent)]
    Core(#[from] FemrError),
}

pub(crate) fn check_finite(value: f64, field: &str) -> Result<(), MaterialError> {
    if !value.is_finite() {
        return Err(MaterialError::InvalidParameter(format!(
            "{field} must be finite, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_positive(value: f64, field: &str) -> Result<(), MaterialError> {
    if !(value.is_finite() && value > 0.0) {
        return Err(MaterialError::InvalidParameter(format!(
            "{field} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_finite_slice(values: &[f64], field: &str) -> Result<(), MaterialError> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(MaterialError::InvalidParameter(format!(
            "{field} contains a non-finite component"
        )));
    }
    Ok(())
}
