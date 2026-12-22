//! Shared error types for the pure `decision-engine` crate.

use thiserror::Error;

/// Validation or numerical error produced by pure `decision-engine` calculations.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum EngineError {
    /// A numeric parameter fell outside its valid domain or was non-finite.
    #[error("{name} must be finite and in [{min}, {max}], got {value}")]
    OutOfRange {
        name: &'static str,
        value: f64,
        min: f64,
        max: f64,
    },

    /// An integer parameter fell outside its valid range.
    #[error("{name} must be in [{min}, {max}], got {value}")]
    IntOutOfRange {
        name: &'static str,
        value: i64,
        min: i64,
        max: i64,
    },

    /// A cross-field constraint or structural invariant was violated.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A mortality anchor table failed structural validation.
    #[error("invalid mortality anchors: {0}")]
    InvalidAnchors(String),
}

impl EngineError {
    /// Construct a finite-bounds validation error.
    #[must_use]
    pub const fn out_of_range(name: &'static str, value: f64, min: f64, max: f64) -> Self {
        Self::OutOfRange {
            name,
            value,
            min,
            max,
        }
    }

    /// Construct an integer-bounds validation error.
    #[must_use]
    pub const fn int_out_of_range(name: &'static str, value: i64, min: i64, max: i64) -> Self {
        Self::IntOutOfRange {
            name,
            value,
            min,
            max,
        }
    }
}
