//! Generic incremental load-stepping Newton-Raphson driver for nonlinear static solid problems
//! (material nonlinearity, active-set contact) on `numr`.

pub mod newton;
pub mod problem;

pub use newton::{
    LineSearch, LoadStepSummary, NewtonConfig, NewtonSolution, solve_nonlinear_static,
};
pub use problem::NonlinearProblem;
