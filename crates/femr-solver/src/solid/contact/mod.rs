//! Contact of elastic tetrahedral bodies: frictionless penalty contact against rigid planes
//! (Newton-Raphson active set) and node-to-surface pair contact with Coulomb friction
//! (augmented-Lagrangian outer loop), and two-step bolt preload iterated in the same loop.

mod bolt;
mod pair;
mod plane;
mod types;

pub use bolt::solve_tet_bolt_preload;
pub use pair::solve_tet_pair_contact;
pub use plane::{PlaneContactProblem, solve_tet_plane_contact};
pub use types::{
    BoltPreloadConfig, BoltPreloadSolution, BoltResult, BoltSpec, ContactIterationRecord,
    ContactPair, ContactPairResult, ContactState, PairContactConfig, PairContactSolution,
    PlaneContactConfig, PlaneContactSolution, RigidContactPlane,
};
