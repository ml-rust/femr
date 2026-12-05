//! Global stiffness and mass assembly, linear static solver, P-Delta geometric nonlinear solver,
//! and generalized eigenproblem modal analysis (`K phi = omega^2 M phi`) on `numr::Runtime`.

#![forbid(unsafe_code)]

mod tensor_bridge;

pub mod assembly;
pub mod modal;
pub mod pdelta;
pub mod static_solver;

pub use assembly::{
    AssembledSystem, GlobalDofMap, MassFormulation, SystemPartition, assemble_geometric_stiffness,
    assemble_load_vector, assemble_mass, assemble_stiffness, assemble_system,
};
pub use modal::{
    ModalConfig, ModalSolution, ModeShape, solve_modal, solve_modal_analysis, solve_modal_cpu,
};
pub use numr::dtype::DType;
pub use numr::runtime::Runtime;
pub use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
#[cfg(feature = "cuda")]
pub use numr::runtime::cuda::{CudaClient, CudaDevice, CudaRuntime};
#[cfg(feature = "wgpu")]
pub use numr::runtime::wgpu::{WgpuClient, WgpuDevice, WgpuRuntime};
pub use pdelta::{
    PDeltaConfig, PDeltaSolution, solve_pdelta, solve_pdelta_cpu, solve_pdelta_with_prescribed,
};
pub use static_solver::{
    SolverConfig, StaticSolution, solve_static, solve_static_cpu, solve_static_with_prescribed,
};
