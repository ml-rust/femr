//! 3D 2-node Euler-Bernoulli and Timoshenko beam-column element formulations in SI units.
//!
//! Each node carries six DOFs in canonical order `[ux, uy, uz, rx, ry, rz]`.
//! Local `x` points from `p1` to `p2`, local `y` is the bending axis associated with
//! [`BeamSection::iy_m4`], and local `z` lies in the plane spanned by local `x` and the
//! reference vector.

use femr_core::{BeamSection, FemrError, Material, MaterialKind};

use crate::math::{
    check_coords_finite, check_finite, check_non_negative, check_positive, cross3, norm3,
    normalize3, rotate_block_diagonal, rotate_vec_blocks, sub3, symmetrize, GEOM_LEN_TOL,
    GEOM_SIN_TOL,
};

const XY_DOFS: [usize; 4] = [1, 5, 7, 11];
const XZ_DOFS: [usize; 4] = [2, 4, 8, 10];

/// Builds the orthonormal local coordinate frame `[x_local, y_local, z_local]` and element
/// length `L` (in meters) for a 2-node beam element from `p1` to `p2`.
///
/// When `ref_vec` is `None`, global `+Z` (`[0.0, 0.0, 1.0]`) is used unless the beam is
/// parallel to global `Z`, in which case global `+X` (`[1.0, 0.0, 0.0]`) is selected.
/// The returned `3x3` matrix stores `[x_local, y_local, z_local]` as its rows such that
/// `v_local = frame * v_global`.
pub fn beam_local_frame(
    p1: [f64; 3],
    p2: [f64; 3],
    ref_vec: Option<[f64; 3]>,
) -> Result<([[f64; 3]; 3], f64), FemrError> {
    check_coords_finite(&[p1, p2], "beam node coordinates")?;

    let axis = sub3(p2, p1);
    let length_m = norm3(axis);
    if !(length_m.is_finite() && length_m > GEOM_LEN_TOL) {
        return Err(FemrError::DegenerateGeometry(format!(
            "beam element has zero length ({length_m})"
        )));
    }

    let x_local = [axis[0] / length_m, axis[1] / length_m, axis[2] / length_m];

    let rv = match ref_vec {
        Some(v) => {
            for c in v {
                check_finite(c, "ref_vec")?;
            }
            let rv_len = norm3(v);
            if !(rv_len.is_finite() && rv_len > GEOM_LEN_TOL) {
                return Err(FemrError::DegenerateGeometry(
                    "beam reference vector has zero length".to_string(),
                ));
            }
            let sin_angle = norm3(cross3(v, x_local)) / rv_len;
            if sin_angle <= GEOM_SIN_TOL {
                return Err(FemrError::DegenerateGeometry(
                    "beam reference vector is collinear with the element axis".to_string(),
                ));
            }
            v
        }
        None => {
            let z_up = [0.0, 0.0, 1.0];
            if norm3(cross3(z_up, x_local)) > 1e-6 {
                z_up
            } else {
                [1.0, 0.0, 0.0]
            }
        }
    };

    let y_local = normalize3(cross3(rv, x_local), "beam local y-axis")?;
    let z_local = normalize3(cross3(x_local, y_local), "beam local z-axis")?;

    Ok(([x_local, y_local, z_local], length_m))
}

/// Computes the exact `12x12` elastic stiffness matrix in element local coordinates.
///
/// Includes axial (`E A / L`), Saint-Venant torsion (`G J / L`), and coupled bending-shear
/// terms using `Phi_y = 12 E Iz / (G As_y L^2)` in the local `x-y` plane and
/// `Phi_z = 12 E Iy / (G As_z L^2)` in the local `x-z` plane when `timoshenko` is `true`,
/// reducing identically to Euler-Bernoulli when `timoshenko` is `false`.
pub fn beam_local_stiffness(
    length_m: f64,
    section: &BeamSection,
    material: &Material,
    timoshenko: bool,
) -> Result<[[f64; 12]; 12], FemrError> {
    check_positive(length_m, "length_m")?;
    section.validate()?;
    material.validate()?;

    let (e_x, g_xy, g_xz, g_torsion) = match material.kind {
        MaterialKind::Isotropic {
            elastic_modulus_pa, ..
        } => {
            let g = material.shear_modulus_pa()?;
            (elastic_modulus_pa, g, g, g)
        }
        MaterialKind::Orthotropic {
            ex_pa,
            g_xy_pa,
            g_xz_pa,
            ..
        } => (ex_pa, g_xy_pa, g_xz_pa, 0.5 * (g_xy_pa + g_xz_pa)),
    };

    let mut k = [[0.0_f64; 12]; 12];

    let k_axial = e_x * section.area_m2 / length_m;
    k[0][0] = k_axial;
    k[0][6] = -k_axial;
    k[6][0] = -k_axial;
    k[6][6] = k_axial;

    let k_torsion = g_torsion * section.j_torsion_m4 / length_m;
    k[3][3] = k_torsion;
    k[3][9] = -k_torsion;
    k[9][3] = -k_torsion;
    k[9][9] = k_torsion;

    let l2 = length_m * length_m;
    let l3 = l2 * length_m;

    let phi_y = if timoshenko {
        12.0 * e_x * section.iz_m4 / (g_xy * section.ky_shear * section.area_m2 * l2)
    } else {
        0.0
    };
    let phi_z = if timoshenko {
        12.0 * e_x * section.iy_m4 / (g_xz * section.kz_shear * section.area_m2 * l2)
    } else {
        0.0
    };

    let xy_sub =
        timoshenko_bending_4x4(e_x * section.iz_m4 / ((1.0 + phi_y) * l3), length_m, phi_y);
    add_bending_submatrix(&mut k, XY_DOFS, &xy_sub, 1.0);

    let xz_sub =
        timoshenko_bending_4x4(e_x * section.iy_m4 / ((1.0 + phi_z) * l3), length_m, phi_z);
    add_bending_submatrix(&mut k, XZ_DOFS, &xz_sub, -1.0);

    symmetrize(&mut k);
    Ok(k)
}

/// Computes the exact `12x12` consistent geometric stiffness matrix `K_g` in local coordinates
/// for linearized P-Delta and Euler buckling analysis.
///
/// Sign convention: `axial_force_n > 0` indicates tension (stress stiffening), and
/// `axial_force_n < 0` indicates compression (destabilizing P-Delta softening).
/// Returns a zero matrix if `length_m <= 0` or any input is non-finite.
#[must_use]
pub fn beam_geometric_stiffness_local(length_m: f64, axial_force_n: f64) -> [[f64; 12]; 12] {
    if !(length_m.is_finite() && length_m > 0.0 && axial_force_n.is_finite()) {
        return [[0.0; 12]; 12];
    }

    let c = axial_force_n / length_m;
    let l2 = length_m * length_m;
    let sub = [
        [1.2 * c, 0.1 * length_m * c, -1.2 * c, 0.1 * length_m * c],
        [
            0.1 * length_m * c,
            (2.0 / 15.0) * l2 * c,
            -0.1 * length_m * c,
            -(1.0 / 30.0) * l2 * c,
        ],
        [-1.2 * c, -0.1 * length_m * c, 1.2 * c, -0.1 * length_m * c],
        [
            0.1 * length_m * c,
            -(1.0 / 30.0) * l2 * c,
            -0.1 * length_m * c,
            (2.0 / 15.0) * l2 * c,
        ],
    ];

    let mut kg = [[0.0_f64; 12]; 12];
    add_bending_submatrix(&mut kg, XY_DOFS, &sub, 1.0);
    add_bending_submatrix(&mut kg, XZ_DOFS, &sub, -1.0);
    symmetrize(&mut kg);
    kg
}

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

    add_bending_submatrix(&mut m, XY_DOFS, &sub, 1.0);
    add_bending_submatrix(&mut m, XZ_DOFS, &sub, -1.0);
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

/// Computes the `12x12` elastic beam-column stiffness matrix in global coordinates via
/// `T^T K_local T`.
pub fn beam_global_stiffness(
    p1: [f64; 3],
    p2: [f64; 3],
    ref_vec: Option<[f64; 3]>,
    section: &BeamSection,
    material: &Material,
    timoshenko: bool,
) -> Result<[[f64; 12]; 12], FemrError> {
    let (frame, length_m) = beam_local_frame(p1, p2, ref_vec)?;
    let k_local = beam_local_stiffness(length_m, section, material, timoshenko)?;
    Ok(rotate_block_diagonal(&frame, &k_local))
}

/// Computes the `12x12` geometric stiffness matrix in global coordinates via `T^T K_g_local T`.
pub fn beam_global_geometric_stiffness(
    p1: [f64; 3],
    p2: [f64; 3],
    ref_vec: Option<[f64; 3]>,
    axial_force_n: f64,
) -> Result<[[f64; 12]; 12], FemrError> {
    check_finite(axial_force_n, "axial_force_n")?;
    let (frame, length_m) = beam_local_frame(p1, p2, ref_vec)?;
    let kg_local = beam_geometric_stiffness_local(length_m, axial_force_n);
    Ok(rotate_block_diagonal(&frame, &kg_local))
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

/// Computes the consistent equivalent nodal load vector in element local coordinates for a
/// uniform distributed force `local_force_n_per_m = [qx, qy, qz]` (`N/m`).
///
/// Sign convention: returns the work-equivalent nodal force vector `int_0^L N(x)^T q dx`
/// to assemble into the right-hand side of `K u = F`.
pub fn beam_equivalent_nodal_load_local(
    length_m: f64,
    local_force_n_per_m: [f64; 3],
) -> Result<[f64; 12], FemrError> {
    check_positive(length_m, "length_m")?;
    for q in local_force_n_per_m {
        check_finite(q, "local_force_n_per_m")?;
    }

    let [qx, qy, qz] = local_force_n_per_m;
    let half_l = 0.5 * length_m;
    let l2_over_12 = length_m * length_m / 12.0;

    Ok([
        qx * half_l,
        qy * half_l,
        qz * half_l,
        0.0,
        -qz * l2_over_12,
        qy * l2_over_12,
        qx * half_l,
        qy * half_l,
        qz * half_l,
        0.0,
        qz * l2_over_12,
        -qy * l2_over_12,
    ])
}

/// Computes the consistent equivalent nodal load vector in global coordinates for a uniform
/// local distributed load `local_force_n_per_m = [qx, qy, qz]` (`N/m`).
pub fn beam_equivalent_nodal_load_global(
    p1: [f64; 3],
    p2: [f64; 3],
    ref_vec: Option<[f64; 3]>,
    local_force_n_per_m: [f64; 3],
) -> Result<[f64; 12], FemrError> {
    let (frame, length_m) = beam_local_frame(p1, p2, ref_vec)?;
    let f_local = beam_equivalent_nodal_load_local(length_m, local_force_n_per_m)?;
    Ok(rotate_vec_blocks(&frame, &f_local, true))
}

/// Recovers element local end forces `[Fx1, Fy1, Fz1, Mx1, My1, Mz1, Fx2, Fy2, Fz2, Mx2, My2, Mz2]`
/// from global nodal displacements `u_global` as `K_local * (T * u_global)`.
///
/// When distributed member loads are present, subtract [`beam_equivalent_nodal_load_local`]
/// from the returned vector to obtain net fixed-end equilibrium forces.
pub fn beam_end_forces_local(
    p1: [f64; 3],
    p2: [f64; 3],
    ref_vec: Option<[f64; 3]>,
    section: &BeamSection,
    material: &Material,
    timoshenko: bool,
    u_global: [f64; 12],
) -> Result<[f64; 12], FemrError> {
    for u in u_global {
        check_finite(u, "u_global")?;
    }
    let (frame, length_m) = beam_local_frame(p1, p2, ref_vec)?;
    let k_local = beam_local_stiffness(length_m, section, material, timoshenko)?;
    let u_local = rotate_vec_blocks(&frame, &u_global, false);

    let mut forces = [0.0_f64; 12];
    for (row, out) in k_local.iter().zip(forces.iter_mut()) {
        let mut sum = 0.0_f64;
        for (&k_ij, &u_j) in row.iter().zip(u_local.iter()) {
            sum += k_ij * u_j;
        }
        *out = sum;
    }
    Ok(forces)
}

fn timoshenko_bending_4x4(coeff: f64, length_m: f64, phi: f64) -> [[f64; 4]; 4] {
    let l2 = length_m * length_m;
    [
        [
            12.0 * coeff,
            6.0 * length_m * coeff,
            -12.0 * coeff,
            6.0 * length_m * coeff,
        ],
        [
            6.0 * length_m * coeff,
            (4.0 + phi) * l2 * coeff,
            -6.0 * length_m * coeff,
            (2.0 - phi) * l2 * coeff,
        ],
        [
            -12.0 * coeff,
            -6.0 * length_m * coeff,
            12.0 * coeff,
            -6.0 * length_m * coeff,
        ],
        [
            6.0 * length_m * coeff,
            (2.0 - phi) * l2 * coeff,
            -6.0 * length_m * coeff,
            (4.0 + phi) * l2 * coeff,
        ],
    ]
}

fn add_bending_submatrix(
    target: &mut [[f64; 12]; 12],
    dofs: [usize; 4],
    sub: &[[f64; 4]; 4],
    theta_sign: f64,
) {
    let signs = [1.0, theta_sign, 1.0, theta_sign];
    for (a, &row_idx) in dofs.iter().enumerate() {
        for (b, &col_idx) in dofs.iter().enumerate() {
            target[row_idx][col_idx] += signs[a] * signs[b] * sub[a][b];
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use femr_core::{BeamSection, FemrError, Material, MaterialId, MaterialKind};

    use super::{
        beam_consistent_mass_local, beam_end_forces_local, beam_equivalent_nodal_load_global,
        beam_equivalent_nodal_load_local, beam_geometric_stiffness_local,
        beam_global_geometric_stiffness, beam_global_mass, beam_global_stiffness, beam_local_frame,
        beam_local_stiffness, beam_lumped_mass_local,
    };
    use crate::math::{cross3, dot3};

    fn max_abs_12(m: &[[f64; 12]; 12]) -> f64 {
        let mut max_v = 0.0_f64;
        for row in m {
            for &v in row {
                let a = v.abs();
                if a > max_v {
                    max_v = a;
                }
            }
        }
        max_v
    }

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

    fn solve_dense(a: &mut [Vec<f64>], b: &mut [f64]) -> Result<Vec<f64>, FemrError> {
        let n = b.len();
        for col in 0..n {
            let mut piv = col;
            let mut max_val = a[col][col].abs();
            for (r, row) in a.iter().enumerate().skip(col + 1) {
                if row[col].abs() > max_val {
                    max_val = row[col].abs();
                    piv = r;
                }
            }
            if max_val <= 1e-18 {
                return Err(FemrError::DegenerateGeometry(
                    "singular test matrix".to_string(),
                ));
            }
            a.swap(col, piv);
            b.swap(col, piv);
            let diag = a[col][col];
            for r in (col + 1)..n {
                let factor = a[r][col] / diag;
                for c in col..n {
                    a[r][c] -= factor * a[col][c];
                }
                b[r] -= factor * b[col];
            }
        }
        let mut x = vec![0.0_f64; n];
        for r in (0..n).rev() {
            let mut rhs = b[r];
            for c in (r + 1)..n {
                rhs -= a[r][c] * x[c];
            }
            x[r] = rhs / a[r][r];
        }
        Ok(x)
    }

    #[test]
    fn frame_orthonormality_and_degeneracy_checks() -> Result<(), FemrError> {
        let (frame, len) = beam_local_frame([0.0, 0.0, 0.0], [3.0, 4.0, 0.0], None)?;
        assert!((len - 5.0).abs() < 1e-12);
        for row in &frame {
            assert!((dot3(*row, *row) - 1.0).abs() < 1e-12);
        }
        assert!(dot3(frame[0], frame[1]).abs() < 1e-12);
        assert!(dot3(frame[1], frame[2]).abs() < 1e-12);
        assert!((dot3(cross3(frame[0], frame[1]), frame[2]) - 1.0).abs() < 1e-12);

        let (v_frame, v_len) = beam_local_frame([1.0, 2.0, 0.0], [1.0, 2.0, 6.0], None)?;
        assert!((v_len - 6.0).abs() < 1e-12);
        assert!((dot3(cross3(v_frame[0], v_frame[1]), v_frame[2]) - 1.0).abs() < 1e-12);

        assert!(matches!(
            beam_local_frame([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], None),
            Err(FemrError::DegenerateGeometry(_))
        ));
        assert!(matches!(
            beam_local_frame([0.0, 0.0, 0.0], [2.0, 0.0, 0.0], Some([5.0, 0.0, 0.0])),
            Err(FemrError::DegenerateGeometry(_))
        ));
        Ok(())
    }

    #[test]
    fn stiffness_symmetry_and_six_rigid_body_modes() -> Result<(), FemrError> {
        let p1 = [1.0, -2.0, 0.5];
        let p2 = [4.5, 2.0, 5.0];
        let ref_vec = Some([0.2, -0.3, 1.0]);
        let sec = BeamSection::rectangular(0.25, 0.45)?;
        let mat = Material::steel_s355(MaterialId(1));

        for timoshenko in [false, true] {
            let k = beam_global_stiffness(p1, p2, ref_vec, &sec, &mat, timoshenko)?;
            let max_k = max_abs_12(&k);
            assert!(max_k > 0.0);

            for (i, row) in k.iter().enumerate() {
                for (j, &k_ij) in row.iter().enumerate() {
                    assert!((k_ij - k[j][i]).abs() < 1e-9 * max_k);
                }
            }

            for axis in 0..3 {
                let mut u_trans = [0.0; 12];
                u_trans[axis] = 1.0;
                u_trans[6 + axis] = 1.0;
                let u_norm = dot3(
                    [u_trans[0], u_trans[1], u_trans[2]],
                    [u_trans[0], u_trans[1], u_trans[2]],
                ) * 2.0;
                let energy = quad_form_12(&k, &u_trans);
                assert!(energy.abs() < 1e-12 * max_k * u_norm);

                let mut omega = [0.0; 3];
                omega[axis] = 1.0;
                let d1 = cross3(omega, p1);
                let d2 = cross3(omega, p2);
                let u_rot = [
                    d1[0], d1[1], d1[2], omega[0], omega[1], omega[2], d2[0], d2[1], d2[2],
                    omega[0], omega[1], omega[2],
                ];
                let mut norm_sq = 0.0;
                for val in u_rot {
                    norm_sq += val * val;
                }
                let rot_energy = quad_form_12(&k, &u_rot);
                assert!(rot_energy.abs() < 1e-12 * max_k * norm_sq);
            }
        }

        // Unit-modulus absolute check < 1e-9.
        let unit_mat = Material::new(
            MaterialId(2),
            "Unit",
            MaterialKind::Isotropic {
                elastic_modulus_pa: 1.0,
                poisson_ratio: 0.25,
                density_kg_m3: 1.0,
                thermal_coeff_per_k: 0.0,
            },
        )?;
        let k_unit = beam_global_stiffness(p1, p2, ref_vec, &sec, &unit_mat, true)?;
        for axis in 0..3 {
            let mut omega = [0.0; 3];
            omega[axis] = 1.0;
            let d1 = cross3(omega, p1);
            let d2 = cross3(omega, p2);
            let u_rot = [
                d1[0], d1[1], d1[2], omega[0], omega[1], omega[2], d2[0], d2[1], d2[2], omega[0],
                omega[1], omega[2],
            ];
            assert!(quad_form_12(&k_unit, &u_rot).abs() < 1e-9);
        }
        Ok(())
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
        let m_lumped = beam_lumped_mass_local(len, &sec, rho);
        let m_cons_local = beam_consistent_mass_local(len, &sec, rho);

        for axis in 0..3 {
            let mut u = [0.0; 12];
            u[axis] = 1.0;
            u[6 + axis] = 1.0;
            assert!((quad_form_12(&m_global, &u) - exact_mass).abs() < 1e-10 * exact_mass);
            assert!((quad_form_12(&m_lumped, &u) - exact_mass).abs() < 1e-10 * exact_mass);
            assert!((quad_form_12(&m_cons_local, &u) - exact_mass).abs() < 1e-10 * exact_mass);
        }
        Ok(())
    }

    #[test]
    fn timoshenko_vs_euler_bernoulli_thick_and_slender_beams() -> Result<(), FemrError> {
        let b = 0.20;
        let h = 0.50;
        let sec = BeamSection::rectangular(b, h)?;
        let mat = Material::steel_s355(MaterialId(1));
        let e = 210.0e9;
        let g = mat.shear_modulus_pa()?;

        // Thick beam: L / h = 4.
        let l_thick = 4.0 * h;
        let k_eb_thick = beam_local_stiffness(l_thick, &sec, &mat, false)?;
        let k_tim_thick = beam_local_stiffness(l_thick, &sec, &mat, true)?;

        let phi_z = 12.0 * e * sec.iy_m4 / (g * sec.kz_shear * sec.area_m2 * l_thick * l_thick);
        let phi_y = 12.0 * e * sec.iz_m4 / (g * sec.ky_shear * sec.area_m2 * l_thick * l_thick);
        assert!((k_eb_thick[8][8] / k_tim_thick[8][8] - (1.0 + phi_z)).abs() < 1e-12);
        assert!((k_eb_thick[7][7] / k_tim_thick[7][7] - (1.0 + phi_y)).abs() < 1e-12);

        // Fixed-guided deflection under transverse tip force P = 10 kN (w_1=ry1=ry2=0):
        // w_tip = P / K[8][8] => ratio w_tim / w_eb == 1 + Phi_z exactly.
        let p_load = 10_000.0;
        let w_guided_eb = p_load / k_eb_thick[8][8];
        let w_guided_tim = p_load / k_tim_thick[8][8];
        assert!((w_guided_tim / w_guided_eb - (1.0 + phi_z)).abs() < 1e-12);

        // Cantilever tip deflection: w_tim = P L^3 / (3 E Iy) + P L / (G As_z).
        let mut a = vec![
            vec![k_tim_thick[8][8], k_tim_thick[8][10]],
            vec![k_tim_thick[10][8], k_tim_thick[10][10]],
        ];
        let mut rhs = vec![-p_load, 0.0];
        let sol = solve_dense(&mut a, &mut rhs)?;
        let expected_w_tim = -(p_load * l_thick.powi(3) / (3.0 * e * sec.iy_m4)
            + p_load * l_thick / (g * sec.kz_shear * sec.area_m2));
        assert!((sol[0] - expected_w_tim).abs() < 1e-12 * expected_w_tim.abs());

        // Slender beam: L / h = 100 converges to Euler-Bernoulli.
        let l_slender = 100.0 * h;
        let k_eb_slender = beam_local_stiffness(l_slender, &sec, &mat, false)?;
        let k_tim_slender = beam_local_stiffness(l_slender, &sec, &mat, true)?;
        let ratio = k_eb_slender[8][8] / k_tim_slender[8][8];
        assert!((ratio - 1.0).abs() < 5e-4);
        Ok(())
    }

    #[test]
    fn distributed_load_and_end_force_recovery_3d() -> Result<(), FemrError> {
        let p1 = [1.0, 1.0, 0.0];
        let p2 = [4.0, 5.0, 0.0];
        let sec = BeamSection::rectangular(0.25, 0.40)?;
        let mat = Material::steel_s355(MaterialId(1));
        let q_local = [1_200.0, -800.0, -2_400.0];

        let k_glob = beam_global_stiffness(p1, p2, None, &sec, &mat, true)?;
        let f_glob = beam_equivalent_nodal_load_global(p1, p2, None, q_local)?;
        let (_, len) = beam_local_frame(p1, p2, None)?;
        let f_eq_local = beam_equivalent_nodal_load_local(len, q_local)?;

        // Clamp node 1 (DOFs 0..6), solve for node 2 (DOFs 6..12).
        let mut a = vec![vec![0.0; 6]; 6];
        let mut b = vec![0.0; 6];
        for (i, b_i) in b.iter_mut().enumerate() {
            *b_i = f_glob[6 + i];
            a[i].copy_from_slice(&k_glob[6 + i][6..12]);
        }
        let u2 = solve_dense(&mut a, &mut b)?;
        let mut u_global = [0.0; 12];
        u_global[6..12].copy_from_slice(&u2);

        let end_forces = beam_end_forces_local(p1, p2, None, &sec, &mat, true, u_global)?;
        let mut reactions_local = [0.0; 12];
        for (i, out) in reactions_local.iter_mut().enumerate() {
            *out = end_forces[i] - f_eq_local[i];
        }

        // Exact cantilever base reactions and zero free-tip forces.
        assert!((reactions_local[0] + q_local[0] * len).abs() < 1e-8);
        assert!((reactions_local[1] + q_local[1] * len).abs() < 1e-8);
        assert!((reactions_local[2] + q_local[2] * len).abs() < 1e-8);
        assert!((reactions_local[4] - 0.5 * q_local[2] * len * len).abs() < 1e-8);
        assert!((reactions_local[5] + 0.5 * q_local[1] * len * len).abs() < 1e-8);
        for &tip_val in &reactions_local[6..12] {
            assert!(tip_val.abs() < 1e-8);
        }
        Ok(())
    }

    #[test]
    fn euler_buckling_load_via_geometric_stiffness() -> Result<(), FemrError> {
        let total_len = 6.0;
        let n_el = 8_usize;
        let el_len = total_len / (n_el as f64);
        let sec = BeamSection::rectangular(0.15, 0.30)?;
        let mat = Material::steel_s355(MaterialId(1));
        let e = 210.0e9;

        let ke_el = beam_local_stiffness(el_len, &sec, &mat, false)?;
        let kg_unit = beam_geometric_stiffness_local(el_len, 1.0);
        // Check global wrapper matches local along X axis.
        let kg_glob =
            beam_global_geometric_stiffness([0.0, 0.0, 0.0], [el_len, 0.0, 0.0], None, -1000.0)?;
        assert!((kg_glob[8][8] + 1000.0 * kg_unit[8][8]).abs() < 1e-10);

        // Assemble x-z bending DOFs [w, theta_y] across n_el + 1 nodes (pinned-pinned).
        let n_nodes = n_el + 1;
        let total_dofs = 2 * n_nodes;
        let mut ke = vec![vec![0.0; total_dofs]; total_dofs];
        let mut kg = vec![vec![0.0; total_dofs]; total_dofs];
        let local_idx = [2_usize, 4, 8, 10];
        for el in 0..n_el {
            let map = [2 * el, 2 * el + 1, 2 * el + 2, 2 * el + 3];
            for (a, &la) in local_idx.iter().enumerate() {
                for (b, &lb) in local_idx.iter().enumerate() {
                    ke[map[a]][map[b]] += ke_el[la][lb];
                    kg[map[a]][map[b]] += kg_unit[la][lb];
                }
            }
        }

        // Free DOFs for pinned-pinned: omit w_0 (0) and w_n (2*n_el).
        let free: Vec<usize> = (0..total_dofs)
            .filter(|&d| d != 0 && d != 2 * n_el)
            .collect();
        let nf = free.len();
        let mut ke_r = vec![vec![0.0; nf]; nf];
        let mut kg_r = vec![vec![0.0; nf]; nf];
        for (i, &fi) in free.iter().enumerate() {
            for (j, &fj) in free.iter().enumerate() {
                ke_r[i][j] = ke[fi][fj];
                kg_r[i][j] = kg[fi][fj];
            }
        }

        // Inverse iteration on K_e * x = lambda * K_g_unit * x for smallest eigenvalue P_cr.
        let mut v = vec![1.0_f64; nf];
        let mut p_est = 0.0_f64;
        for _ in 0..20 {
            let mut rhs = vec![0.0_f64; nf];
            for (i, row) in kg_r.iter().enumerate() {
                for (&g_ij, &vj) in row.iter().zip(v.iter()) {
                    rhs[i] += g_ij * vj;
                }
            }
            let mut a_copy = ke_r.clone();
            let mut w = solve_dense(&mut a_copy, &mut rhs)?;
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (i, &wi) in w.iter().enumerate() {
                let mut kw_i = 0.0_f64;
                let mut gw_i = 0.0_f64;
                for ((&k_ij, &g_ij), &wj) in ke_r[i].iter().zip(kg_r[i].iter()).zip(w.iter()) {
                    kw_i += k_ij * wj;
                    gw_i += g_ij * wj;
                }
                num += wi * kw_i;
                den += wi * gw_i;
            }
            p_est = num / den;
            let max_w = w.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
            for val in &mut w {
                *val /= max_w;
            }
            v = w;
        }

        let p_exact = PI * PI * e * sec.iy_m4 / (total_len * total_len);
        assert!((p_est - p_exact).abs() / p_exact < 1e-4);
        Ok(())
    }
}
