//! Contact of elastic tetrahedral bodies: frictionless penalty contact against rigid planes
//! (Newton-Raphson active set) and node-to-surface pair contact with Coulomb friction
//! (augmented-Lagrangian outer loop).

mod pair;
mod plane;
mod types;

pub use pair::solve_tet_pair_contact;
pub use plane::{PlaneContactProblem, solve_tet_plane_contact};
pub use types::{
    ContactIterationRecord, ContactPair, ContactPairResult, ContactState, PairContactConfig,
    PairContactSolution, PlaneContactConfig, PlaneContactSolution, RigidContactPlane,
};
