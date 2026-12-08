//! Runtime execution options for finite element solvers, including cooperative cancellation.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use femr_core::FemrError;

/// Runtime execution options shared across `femr-solver` linear, P-Delta, modal, and direct solvers.
#[derive(Debug, Clone, Default)]
pub struct SolveOptions {
    /// Optional cooperative cancellation flag polled at solver checkpoints and iteration boundaries.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl SolveOptions {
    /// Creates default solver options with no cancellation flag.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates solver options configured with a cooperative cancellation flag.
    #[must_use]
    pub fn with_cancel(cancel: Arc<AtomicBool>) -> Self {
        Self {
            cancel: Some(cancel),
        }
    }

    /// Returns `true` if the cancellation flag is set.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    /// Returns `Err(FemrError::Cancelled)` if the cancellation flag is set.
    pub fn check_cancelled(&self) -> Result<(), FemrError> {
        check_cancelled(self.cancel.as_deref())
    }
}

/// Returns `Err(FemrError::Cancelled)` if `cancel` is `Some(flag)` and `flag` is `true`.
pub fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), FemrError> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(FemrError::Cancelled);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use femr_core::FemrError;

    use super::{SolveOptions, check_cancelled};

    #[test]
    fn solve_options_tracks_cancellation_flag() -> Result<(), FemrError> {
        let default_opts = SolveOptions::new();
        assert!(!default_opts.is_cancelled());
        default_opts.check_cancelled()?;
        check_cancelled(None)?;

        let flag = Arc::new(AtomicBool::new(false));
        let opts = SolveOptions::with_cancel(Arc::clone(&flag));
        assert!(!opts.is_cancelled());
        opts.check_cancelled()?;

        flag.store(true, Ordering::Relaxed);
        assert!(opts.is_cancelled());
        assert!(matches!(opts.check_cancelled(), Err(FemrError::Cancelled)));
        assert!(matches!(
            check_cancelled(Some(&flag)),
            Err(FemrError::Cancelled)
        ));
        Ok(())
    }
}
