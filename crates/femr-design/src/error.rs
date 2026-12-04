//! Error types and parameter validation helpers for `femr-design`.

use thiserror::Error;

/// Errors returned while loading design packs, checking structural members, or generating rebar.
#[derive(Debug, Error)]
pub enum DesignError {
    /// A design code pack contains invalid, out-of-range, or non-finite parameters.
    #[error("invalid design code pack: {0}")]
    InvalidPack(String),
    /// Member geometry, material strength, loading, or rebar specification is invalid.
    #[error("invalid design input: {0}")]
    InvalidInput(String),
    /// Requested built-in design code pack identifier was not found.
    #[error("unknown built-in design code pack: {0}")]
    UnknownPack(String),
    /// JSON serialization or deserialization failed.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

fn check_finite_with(
    value: f64,
    field: &str,
    make_err: fn(String) -> DesignError,
) -> Result<(), DesignError> {
    if !value.is_finite() {
        return Err(make_err(format!("{field} must be finite, got {value}")));
    }
    Ok(())
}

fn check_positive_with(
    value: f64,
    field: &str,
    make_err: fn(String) -> DesignError,
) -> Result<(), DesignError> {
    if !(value.is_finite() && value > 0.0) {
        return Err(make_err(format!(
            "{field} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

fn check_non_negative_with(
    value: f64,
    field: &str,
    make_err: fn(String) -> DesignError,
) -> Result<(), DesignError> {
    if !(value.is_finite() && value >= 0.0) {
        return Err(make_err(format!(
            "{field} must be finite and >= 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_input_finite(value: f64, field: &str) -> Result<(), DesignError> {
    check_finite_with(value, field, DesignError::InvalidInput)
}

pub(crate) fn check_input_positive(value: f64, field: &str) -> Result<(), DesignError> {
    check_positive_with(value, field, DesignError::InvalidInput)
}

pub(crate) fn check_input_non_negative(value: f64, field: &str) -> Result<(), DesignError> {
    check_non_negative_with(value, field, DesignError::InvalidInput)
}

pub(crate) fn check_pack_positive(value: f64, field: &str) -> Result<(), DesignError> {
    check_positive_with(value, field, DesignError::InvalidPack)
}

pub(crate) fn check_pack_non_negative(value: f64, field: &str) -> Result<(), DesignError> {
    check_non_negative_with(value, field, DesignError::InvalidPack)
}

pub(crate) fn check_pack_at_least(value: f64, min: f64, field: &str) -> Result<(), DesignError> {
    if !(value.is_finite() && value >= min) {
        return Err(DesignError::InvalidPack(format!(
            "{field} must be finite and >= {min}, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_pack_unit_interval(
    value: f64,
    allow_zero: bool,
    field: &str,
) -> Result<(), DesignError> {
    let lower_ok = if allow_zero {
        value >= 0.0
    } else {
        value > 0.0
    };
    if !(value.is_finite() && lower_ok && value <= 1.0) {
        let bound = if allow_zero { "[0, 1]" } else { "(0, 1]" };
        return Err(DesignError::InvalidPack(format!(
            "{field} must be finite and in {bound}, got {value}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::DesignError;

    #[test]
    fn error_variants_format_and_convert_json() {
        let errs = [
            DesignError::InvalidPack("bad gamma_c".to_string()),
            DesignError::InvalidInput("negative width".to_string()),
            DesignError::UnknownPack("missing-pack".to_string()),
        ];
        for err in &errs {
            assert!(!err.to_string().is_empty());
        }

        let bad_json: Result<u32, serde_json::Error> = serde_json::from_str("{invalid");
        assert!(matches!(
            bad_json.map_err(DesignError::from),
            Err(DesignError::Json(_))
        ));
    }
}
