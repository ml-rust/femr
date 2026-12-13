//! 3D structural finite element formulations: 2-node Euler-Bernoulli and Timoshenko
//! beam-columns (12x12 elastic, geometric stiffness, and consistent/lumped mass), 4-node
//! Mindlin-Reissner MITC4 shells (24x24 bending, membrane, and drilling), 3-node DKT and MITC3
//! triangular shells (18x18), 8-node hexahedral 3D solids (24x24), and 4-node linear and
//! 10-node quadratic tetrahedral solids.

#![forbid(unsafe_code)]

mod math;
#[cfg(test)]
mod test_support;

pub mod beam;
pub mod dkt;
pub mod geometric;
pub mod laminate;
pub mod mass;
pub mod mitc3;
pub mod mitc4;
pub mod shell;
pub mod solid;
pub mod tet;
pub mod tri_shell;

pub use beam::{
    beam_end_forces_local, beam_equivalent_nodal_load_global, beam_equivalent_nodal_load_local,
    beam_global_stiffness, beam_local_frame, beam_local_stiffness,
};
pub use dkt::{
    dkt_local_frame, dkt_shell_global_mass, dkt_shell_global_stiffness,
    dkt_shell_uniform_pressure_load_global,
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
    hex8_box_stiffness_subdomain, hex8_box_stress_at, hex8_consistent_mass, hex8_elasticity_matrix,
    hex8_shape_ref, hex8_stiffness, hex8_stiffness_bbar, hex8_volume,
};
pub use tet::{
    TriSurfaceQuadPoint, tet_accumulate_bt_d_b_upper, tet_duffy36, tet_gauss4,
    tet_min_scaled_jacobian, tet_signed_volume6, tet_strain_displacement_matrix, tet4_conductance,
    tet4_scalar_geometric_stiffness, tet4_scalar_mass, tet4_shape_gradients, tet4_stiffness,
    tet4_stress, tet10_conductance, tet10_extrapolate_nodal_stresses, tet10_gauss_stresses,
    tet10_jacobian, tet10_min_gauss_det_j, tet10_scalar_geometric_stiffness, tet10_scalar_mass,
    tet10_shape, tet10_stiffness, tet10_volume, tri3_load_weights, tri3_surface_mass,
    tri3_surface_quadrature, tri6_load_weights, tri6_surface_mass, tri6_surface_quadrature,
    von_mises_stress,
};
pub use tri_shell::{tri_shell_global_mass, tri_shell_global_stiffness};
