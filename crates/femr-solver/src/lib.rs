//! Global stiffness and mass assembly, linear static solver, P-Delta geometric nonlinear solver,
//! generalized eigenproblem modal analysis (`K phi = omega^2 M phi`), and `Tet4`/`Tet10` solid
//! isotropic and orthotropic static, modal, buckling, thermal (with convection), thermoelastic,
//! J2 elastoplastic, and contact solvers on `numr::Runtime`.

#![forbid(unsafe_code)]

mod tensor_bridge;

pub mod assembly;
pub mod equilibrium;
pub mod ldlt;
pub mod member_forces;
pub mod modal;
pub mod options;
pub mod pdelta;
pub mod pushover;
pub mod response_spectrum;
pub mod solid;
pub mod sparse;
pub mod static_solver;

pub use assembly::{
    AssembledSystem, GlobalDofMap, MassFormulation, SystemPartition, assemble_geometric_stiffness,
    assemble_geometric_stiffness_csr, assemble_load_vector, assemble_mass, assemble_mass_csr,
    assemble_mass_csr_numr, assemble_stiffness, assemble_stiffness_csr,
    assemble_stiffness_csr_numr, assemble_system,
};
pub use equilibrium::{ReactionEquilibriumReport, reaction_equilibrium_report};
pub use ldlt::{
    LdltConfig, LdltFactorization, factorize_symmetric_ldlt, factorize_symmetric_ldlt_with_options,
    solve_symmetric_ldlt, solve_symmetric_ldlt_with_config, solve_symmetric_ldlt_with_options,
};
pub use member_forces::{
    BeamSpanEnvelope, BeamSpanMoments, BeamStationForces, beam_local_distributed_load,
    beam_station_forces, max_abs_span_moment, span_moment_extremes,
};
pub use modal::{
    ModalConfig, ModalSolution, ModeShape, solve_modal, solve_modal_analysis, solve_modal_cpu,
    solve_modal_cpu_with_options, solve_modal_sparse, solve_modal_sparse_cpu,
    solve_modal_sparse_cpu_with_options, solve_modal_sparse_with_options, solve_modal_with_options,
};
pub use numr::dtype::DType;
pub use numr::runtime::Runtime;
pub use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
#[cfg(feature = "cuda")]
pub use numr::runtime::cuda::{CudaClient, CudaDevice, CudaRuntime};
#[cfg(feature = "wgpu")]
pub use numr::runtime::wgpu::{WgpuClient, WgpuDevice, WgpuRuntime};
pub use options::{SolveOptions, check_cancelled};
pub use pdelta::{
    PDeltaConfig, PDeltaSolution, solve_pdelta, solve_pdelta_cpu, solve_pdelta_cpu_with_options,
    solve_pdelta_with_options, solve_pdelta_with_prescribed,
};
pub use pushover::{
    MIN_POST_YIELD_HARDENING_ALPHA, PerformancePoint, PlasticHingeSpec, PushoverConfig,
    PushoverSolution, PushoverStep, solve_pushover,
};
pub use response_spectrum::{
    DesignSpectrum, ModalCombinationRule, ResponseSpectrumConfig, ResponseSpectrumSolution,
    cqc_correlation, solve_response_spectrum,
};
pub use solid::{
    BearingProfile, BoltPreloadConfig, BoltPreloadSolution, BoltResult, BoltSpec,
    ContactIterationRecord, ContactPair, ContactPairResult, ContactState, LineSearch,
    LoadStepSummary, NewtonConfig, NewtonSolution, NonlinearProblem, OrthotropicChecks,
    PairContactConfig, PairContactSolution, PlaneContactConfig, PlaneContactProblem,
    PlaneContactSolution, RbeCoupling, RemoteForceRbe, RigidContactPlane, SparsePreconditioner,
    StaticLinearSolver, StaticSolidProblem, StaticSolidSolution, TetBucklingSolution,
    TetElasticity, TetElastoplasticProblem, TetElastoplasticSolution, TetMaterials, TetMeshQuality,
    TetModalSolution, TetOrientations, TetOrthotropicSolution, TetPlasticStepSummary,
    TetStaticConfig, TetStaticSolution, TetStressField, TetStructuralProblem, TetThermalProblem,
    TetThermalSolution, TetThermoelasticSolution, assemble_tet_all_load_vector,
    assemble_tet_conductance_csr, assemble_tet_geometric_stiffness_csr,
    assemble_tet_heat_flux_vector, assemble_tet_load_vector, assemble_tet_mass_csr,
    assemble_tet_stiffness_csr, assemble_tet_winkler_stiffness_csr, build_bearing_nodal_loads,
    build_bearing_nodal_loads_consistent, build_centrifugal_nodal_loads, build_gravity_nodal_loads,
    build_remote_force_rbe, build_rotational_body_loads, build_torque_nodal_loads,
    build_torque_nodal_loads_consistent, check_tet_constraints, check_tet_supports,
    recover_tet_stresses, solve_nonlinear_static, solve_static_solid, solve_tet_bolt_preload,
    solve_tet_buckling, solve_tet_elastoplastic, solve_tet_modal, solve_tet_orthotropic_static,
    solve_tet_pair_contact, solve_tet_plane_contact, solve_tet_static, solve_tet_thermal,
    solve_tet_thermoelastic, tet_mesh_quality, tet_reaction_equilibrium,
};
pub use solid::{FcmBoundaryCondition, FcmCellClass, FcmConfig, FcmSolution, solve_fcm_static};
pub use sparse::{SPARSE_DOF_THRESHOLD, SparseCsrMatrix};
pub use static_solver::{
    SolverConfig, StaticSolution, reaction_balance_residual, solve_static, solve_static_cpu,
    solve_static_cpu_with_options, solve_static_sparse, solve_static_sparse_cpu,
    solve_static_sparse_cpu_with_options, solve_static_sparse_with_options,
    solve_static_sparse_with_prescribed, solve_static_with_options, solve_static_with_prescribed,
};
