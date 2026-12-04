//! 3D structural finite element formulations: 2-node Euler-Bernoulli and Timoshenko
//! beam-columns (12x12 elastic and geometric stiffness), 4-node Mindlin-Reissner MITC4 shells
//! (24x24 bending, membrane, and drilling), and 8-node hexahedral 3D solids (24x24).

mod math;

pub mod beam;
pub mod shell;
pub mod solid;

pub use beam::{
    beam_consistent_mass_local, beam_end_forces_local, beam_equivalent_nodal_load_global,
    beam_equivalent_nodal_load_local, beam_geometric_stiffness_local,
    beam_global_geometric_stiffness, beam_global_mass, beam_global_stiffness, beam_local_frame,
    beam_local_stiffness, beam_lumped_mass_local,
};
pub use shell::{shell4_global_mass, shell4_global_stiffness, shell4_local_frame};
pub use solid::{hex8_consistent_mass, hex8_elasticity_matrix, hex8_stiffness, hex8_volume};
