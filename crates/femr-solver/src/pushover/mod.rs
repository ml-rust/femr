//! Displacement-controlled nonlinear inelastic plastic-hinge pushover analysis and
//! Eurocode 8 Annex B (N2) seismic performance-point evaluation.

mod elements;
mod hinge;
mod n2;
mod solve;
#[cfg(test)]
mod tests;

pub use solve::{
    MIN_POST_YIELD_HARDENING_ALPHA, PerformancePoint, PlasticHingeSpec, PushoverConfig,
    PushoverSolution, PushoverStep, solve_pushover,
};
