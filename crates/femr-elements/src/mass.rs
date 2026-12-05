//! Consistent and lumped 3D beam-column mass matrices in SI units.
//!
//! The consistent `12x12` formulation integrates linear axial/torsional shape functions
//! (polar moment of inertia `Ix = Iy + Iz`) and cubic Hermitian bending shape functions
//! across both local bending planes. The diagonal lumped formulation conserves total element
//! mass and assigns strictly positive rotational inertia when `density_kg_m3 > 0`.

use femr_core::{BeamSection, FemrError};

use crate::beam::beam_local_frame;
use crate::math::{
    BEAM_XY_DOFS, BEAM_XZ_DOFS, add_beam_bending_submatrix, check_non_negative,
    rotate_block_diagonal, symmetrize,
};

/// Computes the exact `12x12` consistent mass matrix in element local coordinates.
///
/// Uses linear shape functions for axial and torsional DOFs (polar inertia `Iy + Iz`) and
/// cubic Hermitian shape functions for transverse bending in both local planes.
/// Returns a zero matrix if inputs are invalid or non-finite.
#[must_use]
pub fn beam_consistent_mass_local(
    length_m: f64,
    section: &BeamSection,
    density_kg_m3: f64,
) -> [[f64; 12]; 12] {
    if !(length_m.is_finite()
        && length_m > 0.0
        && density_kg_m3.is_finite()
        && density_kg_m3 >= 0.0
        && section.validate().is_ok())
    {
        return [[0.0; 12]; 12];
    }

    let total_mass = density_kg_m3 * section.area_m2 * length_m;
    let mut m = [[0.0_f64; 12]; 12];

    let ma = total_mass / 6.0;
    m[0][0] = 2.0 * ma;
    m[0][6] = ma;
    m[6][0] = ma;
    m[6][6] = 2.0 * ma;

    let ip = section.iy_m4 + section.iz_m4;
    let mt = density_kg_m3 * ip * length_m / 6.0;
    m[3][3] = 2.0 * mt;
    m[3][9] = mt;
    m[9][3] = mt;
    m[9][9] = 2.0 * mt;

    let c = total_mass / 420.0;
    let l2 = length_m * length_m;
    let sub = [
        [
            156.0 * c,
            22.0 * length_m * c,
            54.0 * c,
            -13.0 * length_m * c,
        ],
        [
            22.0 * length_m * c,
            4.0 * l2 * c,
            13.0 * length_m * c,
            -3.0 * l2 * c,
        ],
        [
            54.0 * c,
            13.0 * length_m * c,
            156.0 * c,
            -22.0 * length_m * c,
        ],
        [
            -13.0 * length_m * c,
            -3.0 * l2 * c,
            -22.0 * length_m * c,
            4.0 * l2 * c,
        ],
    ];

    add_beam_bending_submatrix(&mut m, BEAM_XY_DOFS, &sub, 1.0);
    add_beam_bending_submatrix(&mut m, BEAM_XZ_DOFS, &sub, -1.0);
    symmetrize(&mut m);
    m
}

/// Computes a diagonal `12x12` lumped mass matrix in element local coordinates.
///
/// Assigns `0.5 * rho * A * L` to each translational DOF, `0.5 * rho * (Iy + Iz) * L` to
/// torsion, and Hinton-Rock-Zienkiewicz rotational inertia `rho * A * L^3 / 78` to bending
/// rotations so the matrix remains strictly positive definite when `density_kg_m3 > 0`.
#[must_use]
pub fn beam_lumped_mass_local(
    length_m: f64,
    section: &BeamSection,
    density_kg_m3: f64,
) -> [[f64; 12]; 12] {
    if !(length_m.is_finite()
        && length_m > 0.0
        && density_kg_m3.is_finite()
        && density_kg_m3 >= 0.0
        && section.validate().is_ok())
    {
        return [[0.0; 12]; 12];
    }

    let half_mass = 0.5 * density_kg_m3 * section.area_m2 * length_m;
    let half_torsion = 0.5 * density_kg_m3 * (section.iy_m4 + section.iz_m4) * length_m;
    let rot_inertia = density_kg_m3 * section.area_m2 * length_m.powi(3) / 78.0;

    let mut m = [[0.0_f64; 12]; 12];
    for idx in [0, 1, 2, 6, 7, 8] {
        m[idx][idx] = half_mass;
    }
    for idx in [3, 9] {
        m[idx][idx] = half_torsion;
    }
    for idx in [4, 5, 10, 11] {
        m[idx][idx] = rot_inertia;
    }
    m
}

/// Computes the `12x12` consistent mass matrix in global coordinates via `T^T M_local T`.
pub fn beam_global_mass(
    p1: [f64; 3],
    p2: [f64; 3],
    ref_vec: Option<[f64; 3]>,
    section: &BeamSection,
    density_kg_m3: f64,
) -> Result<[[f64; 12]; 12], FemrError> {
    section.validate()?;
    check_non_negative(density_kg_m3, "density_kg_m3")?;
    let (frame, length_m) = beam_local_frame(p1, p2, ref_vec)?;
    let m_local = beam_consistent_mass_local(length_m, section, density_kg_m3);
    Ok(rotate_block_diagonal(&frame, &m_local))
}

/// Computes the `12x12` lumped mass matrix in global coordinates via `T^T M_lumped_local T`.
pub fn beam_global_lumped_mass(
    p1: [f64; 3],
    p2: [f64; 3],
    ref_vec: Option<[f64; 3]>,
    section: &BeamSection,
    density_kg_m3: f64,
) -> Result<[[f64; 12]; 12], FemrError> {
    section.validate()?;
    check_non_negative(density_kg_m3, "density_kg_m3")?;
    let (frame, length_m) = beam_local_frame(p1, p2, ref_vec)?;
    let m_local = beam_lumped_mass_local(length_m, section, density_kg_m3);
    Ok(rotate_block_diagonal(&frame, &m_local))
}

#[cfg(test)]
mod tests {
    use femr_core::{BeamSection, FemrError};

    use super::{
        beam_consistent_mass_local, beam_global_lumped_mass, beam_global_mass,
        beam_lumped_mass_local,
    };
    use crate::beam::beam_local_frame;

    fn quad_form_12(m: &[[f64; 12]; 12], u: &[f64; 12]) -> f64 {
        let mut sum = 0.0_f64;
        for (row, &ui) in m.iter().zip(u.iter()) {
            let mut row_dot = 0.0_f64;
            for (&m_ij, &uj) in row.iter().zip(u.iter()) {
                row_dot += m_ij * uj;
            }
            sum += ui * row_dot;
        }
        sum
    }

    #[test]
    fn mass_conservation_consistent_and_lumped() -> Result<(), FemrError> {
        let p1 = [-1.0, 2.0, 0.5];
        let p2 = [3.0, 5.0, 2.5];
        let sec = BeamSection::i_section(0.4, 0.2, 0.016, 0.010)?;
        let rho = 7850.0;
        let (_, len) = beam_local_frame(p1, p2, None)?;
        let exact_mass = rho * sec.area_m2 * len;

        let m_global = beam_global_mass(p1, p2, None, &sec, rho)?;
        let m_global_lumped = beam_global_lumped_mass(p1, p2, None, &sec, rho)?;
        let m_lumped = beam_lumped_mass_local(len, &sec, rho);
        let m_cons_local = beam_consistent_mass_local(len, &sec, rho);

        for i in 0..12 {
            for j in 0..12 {
                assert!((m_global[i][j] - m_global[j][i]).abs() < 1e-12 * exact_mass);
                assert!((m_global_lumped[i][j] - m_global_lumped[j][i]).abs() < 1e-12 * exact_mass);
            }
        }

        for axis in 0..3 {
            let mut u = [0.0; 12];
            u[axis] = 1.0;
            u[6 + axis] = 1.0;
            assert!((quad_form_12(&m_global, &u) - exact_mass).abs() < 1e-10 * exact_mass);
            assert!((quad_form_12(&m_global_lumped, &u) - exact_mass).abs() < 1e-10 * exact_mass);
            assert!((quad_form_12(&m_lumped, &u) - exact_mass).abs() < 1e-10 * exact_mass);
            assert!((quad_form_12(&m_cons_local, &u) - exact_mass).abs() < 1e-10 * exact_mass);
        }
        Ok(())
    }
}
