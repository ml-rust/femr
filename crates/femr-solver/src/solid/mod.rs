//! Tetrahedral (`Tet4`/`Tet10`) continuum solid analysis: CSR assembly, isotropic, orthotropic,
//! and anisotropic linear static, natural-frequency modal, linearized buckling, steady-state
//! thermal with convection, linear thermoelastic static, nonlinear static Newton-Raphson, J2
//! elastoplastic static, and contact solvers on `numr`.

mod csr;
pub(crate) mod vec3;

pub mod assembly;
pub mod contact;
pub mod eigen;
pub mod elasticity;
pub mod fcm;
pub mod linear;
pub mod loads;
pub mod nonlinear;
pub mod orthotropic;
pub mod plastic;
pub mod problem;
pub mod static_solve;
pub mod stress;
pub mod thermal;
pub mod thermoelastic;

pub use assembly::{
    assemble_tet_all_load_vector, assemble_tet_conductance_csr,
    assemble_tet_geometric_stiffness_csr, assemble_tet_heat_flux_vector, assemble_tet_load_vector,
    assemble_tet_mass_csr, assemble_tet_stiffness_csr, assemble_tet_winkler_stiffness_csr,
};
pub use contact::{
    BoltPreloadConfig, BoltPreloadSolution, BoltResult, BoltSpec, ContactIterationRecord,
    ContactPair, ContactPairResult, ContactState, PairContactConfig, PairContactSolution,
    PlaneContactConfig, PlaneContactProblem, PlaneContactSolution, RigidContactPlane,
    solve_tet_bolt_preload, solve_tet_pair_contact, solve_tet_plane_contact,
};
pub use eigen::{TetBucklingSolution, TetModalSolution, solve_tet_buckling, solve_tet_modal};
pub use elasticity::{TetElasticity, TetOrientations};
pub use fcm::{FcmBoundaryCondition, FcmCellClass, FcmConfig, FcmSolution, solve_fcm_static};
pub use linear::SparsePreconditioner;
pub use loads::{
    BearingProfile, RbeCoupling, RemoteForceRbe, build_bearing_nodal_loads,
    build_bearing_nodal_loads_consistent, build_centrifugal_nodal_loads, build_gravity_nodal_loads,
    build_remote_force_rbe, build_rotational_body_loads, build_torque_nodal_loads,
    build_torque_nodal_loads_consistent,
};
pub use nonlinear::{
    LineSearch, LoadStepSummary, NewtonConfig, NewtonSolution, NonlinearProblem,
    solve_nonlinear_static,
};
pub use orthotropic::{OrthotropicChecks, TetOrthotropicSolution, solve_tet_orthotropic_static};
pub use plastic::{
    TetElastoplasticProblem, TetElastoplasticSolution, TetPlasticStepSummary,
    solve_tet_elastoplastic,
};
pub use problem::{
    StaticSolidProblem, TetMaterials, TetMeshQuality, TetStructuralProblem, TetThermalProblem,
    check_tet_constraints, check_tet_supports, tet_mesh_quality,
};
pub use static_solve::{
    StaticLinearSolver, StaticSolidSolution, TetStaticConfig, TetStaticSolution,
    solve_static_solid, solve_tet_static, tet_reaction_equilibrium,
};
pub use stress::{TetStressField, recover_tet_stresses};
pub use thermal::{TetThermalSolution, solve_tet_thermal};
pub use thermoelastic::{TetThermoelasticSolution, solve_tet_thermoelastic};
