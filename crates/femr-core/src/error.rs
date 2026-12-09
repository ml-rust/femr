//! Error types for the canonical SI structural finite element model.

use thiserror::Error;

use crate::ids::{ElementId, LoadCaseId, MaterialId, NodeId, SectionId};

/// Errors returned while constructing, validating, or serializing a structural model.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FemrError {
    /// A physical, material, section, load, or model parameter is invalid or non-finite.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    /// Referenced node identifier does not exist in the model.
    #[error("node not found: {0}")]
    NodeNotFound(NodeId),
    /// Referenced material identifier does not exist in the model.
    #[error("material not found: {0}")]
    MaterialNotFound(MaterialId),
    /// Referenced section identifier does not exist in the model.
    #[error("section not found: {0}")]
    SectionNotFound(SectionId),
    /// Referenced element identifier does not exist in the model.
    #[error("element not found: {0}")]
    ElementNotFound(ElementId),
    /// Referenced load case identifier does not exist in the model.
    #[error("load case not found: {0}")]
    LoadCaseNotFound(LoadCaseId),
    /// Entity or load combination identifier already exists in the model.
    #[error("duplicate identifier: {0}")]
    DuplicateId(String),
    /// Element geometry is degenerate (zero length, collinear reference, or zero area/volume).
    #[error("degenerate geometry: {0}")]
    DegenerateGeometry(String),
    /// JSON serialization or deserialization failed.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// A solve failed at run time on a valid model: an iterative solver did not converge, a
    /// numerical backend reported an error, or an eigen or Newton solve produced no usable result.
    #[error("solver failure: {0}")]
    SolverFailure(String),
    /// Analysis or solver execution was cancelled via a cancellation flag.
    #[error("operation cancelled")]
    Cancelled,
}

pub(crate) fn check_finite(value: f64, field: &str) -> Result<(), FemrError> {
    if !value.is_finite() {
        return Err(FemrError::InvalidParameter(format!(
            "{field} must be finite, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_positive(value: f64, field: &str) -> Result<(), FemrError> {
    if !(value.is_finite() && value > 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "{field} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_non_negative(value: f64, field: &str) -> Result<(), FemrError> {
    if !(value.is_finite() && value >= 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "{field} must be finite and >= 0, got {value}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::FemrError;
    use crate::ids::{ElementId, LoadCaseId, MaterialId, NodeId, SectionId};

    #[test]
    fn error_variants_format_and_convert_json() {
        let errs = [
            FemrError::InvalidParameter("bad E".to_string()),
            FemrError::NodeNotFound(NodeId(1)),
            FemrError::MaterialNotFound(MaterialId(2)),
            FemrError::SectionNotFound(SectionId(3)),
            FemrError::ElementNotFound(ElementId(4)),
            FemrError::LoadCaseNotFound(LoadCaseId(5)),
            FemrError::DuplicateId("node 1".to_string()),
            FemrError::DegenerateGeometry("zero length".to_string()),
            FemrError::SolverFailure("CG did not converge".to_string()),
            FemrError::Cancelled,
        ];
        for err in &errs {
            assert!(!err.to_string().is_empty());
        }

        let json_res: Result<u32, serde_json::Error> = serde_json::from_str("not-json");
        assert!(matches!(
            json_res.map_err(FemrError::from),
            Err(FemrError::Json(_))
        ));
    }
}
