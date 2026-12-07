//! 3D structural finite element formulations: 2-node Euler-Bernoulli and Timoshenko
//! beam-columns (12x12 elastic, geometric stiffness, and consistent/lumped mass), 4-node
//! Mindlin-Reissner MITC4 shells (24x24 bending, membrane, and drilling), and 8-node
//! hexahedral 3D solids (24x24).

#![forbid(unsafe_code)]

mod math;

pub mod beam;
pub mod geometric;
pub mod laminate;
pub mod mass;
pub mod mitc3;
pub mod mitc4;
pub mod shell;
pub mod solid;

pub use beam::{
    beam_end_forces_local, beam_equivalent_nodal_load_global, beam_equivalent_nodal_load_local,
    beam_global_stiffness, beam_local_frame, beam_local_stiffness,
};
pub use geometric::{beam_geometric_stiffness_local, beam_global_geometric_stiffness};
pub use laminate::{LaminateAbd, LaminatePly, LaminateSection, compute_abd_matrix};
pub use mass::{
    beam_consistent_mass_local, beam_global_lumped_mass, beam_global_mass, beam_lumped_mass_local,
};
pub use mitc3::{
    mitc3_global_mass, mitc3_global_stiffness, mitc3_laminate_global_stiffness, mitc3_local_frame,
    mitc3_uniform_pressure_load_global,
};
pub use mitc4::{
    mitc4_global_stiffness, mitc4_uniform_pressure_load_global, shell4_global_mass,
    shell4_global_stiffness, shell4_local_frame,
};
pub use solid::{
    hex8_consistent_mass, hex8_elasticity_matrix, hex8_stiffness, hex8_stiffness_bbar, hex8_volume,
};
