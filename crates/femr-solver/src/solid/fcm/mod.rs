//! Finite cell method (FCM): linear static elasticity on a domain given by an inside/outside
//! oracle, solved on a uniform Cartesian grid of trilinear `Hex8` cells with void stiffness
//! scaling and octree integration of cut cells.

mod grid;
mod quadrature;
mod solve;

pub use grid::{FcmBoundaryCondition, FcmCellClass, FcmConfig};
pub use solve::{FcmSolution, solve_fcm_static};
