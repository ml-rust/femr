//! Formulation dispatch for 3-node flat triangular shells (`ElementKind::Shell3`).

use femr_core::{FemrError, Material, ShellSection, TriShellFormulation};

use crate::dkt::dkt_shell_global_stiffness;
use crate::mitc3::{mitc3_global_mass, mitc3_global_stiffness};

/// Computes the `18x18` global elastic stiffness of a triangular shell with the bending theory
/// selected by `formulation` (DKT thin plate or MITC3 Mindlin-Reissner).
pub fn tri_shell_global_stiffness(
    coords: [[f64; 3]; 3],
    section: &ShellSection,
    material: &Material,
    formulation: TriShellFormulation,
) -> Result<[[f64; 18]; 18], FemrError> {
    match formulation {
        TriShellFormulation::Dkt => dkt_shell_global_stiffness(coords, section, material),
        TriShellFormulation::Mitc3 => mitc3_global_stiffness(coords, section, material),
    }
}

/// Computes the `18x18` global consistent mass of a triangular shell. The mass is shared by both
/// [`TriShellFormulation`] variants (see [`crate::mitc3_global_mass`]).
pub fn tri_shell_global_mass(
    coords: [[f64; 3]; 3],
    section: &ShellSection,
    density_kg_m3: f64,
) -> Result<[[f64; 18]; 18], FemrError> {
    mitc3_global_mass(coords, section, density_kg_m3)
}
