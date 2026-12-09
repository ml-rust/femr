//! Pure-Rust 3D structural finite element analysis kernel built on `numr`.

pub use femr_core as core;
pub use femr_core::FemrError;
pub use femr_design as design;
pub use femr_elements as elements;
pub use femr_material as material;
pub use femr_solver as solver;
pub use femr_solver::{
    DesignSpectrum, ModalCombinationRule, PerformancePoint, PlasticHingeSpec, PushoverConfig,
    PushoverSolution, PushoverStep, ResponseSpectrumConfig, ResponseSpectrumSolution,
    cqc_correlation, solve_pushover, solve_response_spectrum, solve_symmetric_ldlt,
};
