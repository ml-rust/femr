//! Pure-Rust 3D structural finite element analysis kernel built on `numr`.

pub use femr_core as core;
pub use femr_core::FemrError;
pub use femr_design as design;
pub use femr_elements as elements;
pub use femr_solver as solver;
pub use femr_solver::solve_symmetric_ldlt;
