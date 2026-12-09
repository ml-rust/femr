//! Voigt-notation conventions, 3D Bond stress rotation, and invariants.
//!
//! Voigt order is `[xx, yy, zz, xy, yz, xz]`. Strain vectors carry engineering shear
//! strains (`gamma_ij = 2 * eps_ij`); stress vectors carry tensor shear stresses. A 6x6
//! stiffness `D` then satisfies `sigma = D * eps` and equals the fourth-order tensor
//! `C_ijkl` component-wise.

/// Six-component Voigt vector `[xx, yy, zz, xy, yz, xz]`.
pub type Vector6 = [f64; 6];

/// 6x6 Voigt matrix (stiffness or compliance).
pub type Matrix6 = [[f64; 6]; 6];

/// Tensor index pairs `(i, j)` of the Voigt components `[xx, yy, zz, xy, yz, xz]`.
pub const VOIGT_PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)];

/// Builds a right-handed rotation about the global `Y` axis by `angle_rad`.
///
/// Columns are the rotated material axes expressed in the global frame
/// (`v_global = Q * v_material`).
#[must_use]
pub fn rotation_about_y(angle_rad: f64) -> [[f64; 3]; 3] {
    let (s, c) = angle_rad.sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

/// Builds a right-handed rotation about the global `Z` axis by `angle_rad`.
///
/// Columns are the rotated material axes expressed in the global frame
/// (`v_global = Q * v_material`).
#[must_use]
pub fn rotation_about_z(angle_rad: f64) -> [[f64; 3]; 3] {
    let (s, c) = angle_rad.sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

/// 3D Bond stress transformation `M(Q)` mapping a material-frame stress vector to the global
/// frame (`sigma_global = M * sigma_material`) for `v_global = Q * v_material`.
///
/// With engineering shear strains, `eps_material = M^T * eps_global`, so a material-frame
/// stiffness rotates as `D_global = M * D_material * M^T`.
#[must_use]
pub fn bond_stress_matrix(q: &[[f64; 3]; 3]) -> Matrix6 {
    let mut m = [[0.0_f64; 6]; 6];
    for (p, &(i, j)) in VOIGT_PAIRS.iter().enumerate() {
        for (r, &(k, l)) in VOIGT_PAIRS.iter().enumerate() {
            m[p][r] = if k == l {
                q[i][k] * q[j][k]
            } else {
                q[i][k] * q[j][l] + q[i][l] * q[j][k]
            };
        }
    }
    m
}

/// Rotates a global-frame stress vector into the material frame (`sigma_m = Q^T sigma_g Q`).
#[must_use]
pub fn rotate_stress_to_material(q: &[[f64; 3]; 3], stress_global: &Vector6) -> Vector6 {
    let sg = [
        [stress_global[0], stress_global[3], stress_global[5]],
        [stress_global[3], stress_global[1], stress_global[4]],
        [stress_global[5], stress_global[4], stress_global[2]],
    ];
    let qt_s: [[f64; 3]; 3] = core::array::from_fn(|i| {
        core::array::from_fn(|j| q[0][i] * sg[0][j] + q[1][i] * sg[1][j] + q[2][i] * sg[2][j])
    });
    let sm: [[f64; 3]; 3] = core::array::from_fn(|i| {
        core::array::from_fn(|j| qt_s[i][0] * q[0][j] + qt_s[i][1] * q[1][j] + qt_s[i][2] * q[2][j])
    });
    [sm[0][0], sm[1][1], sm[2][2], sm[0][1], sm[1][2], sm[0][2]]
}

/// Von Mises equivalent stress `q = sqrt(3/2 s:s)` of a Voigt stress vector.
#[must_use]
pub fn von_mises_stress(stress: &Vector6) -> f64 {
    let (_, s) = split_deviatoric(stress);
    (1.5 * deviatoric_norm_sq(&s)).sqrt()
}

/// Returns `D * v`.
#[must_use]
pub(crate) fn mat_vec(d: &Matrix6, v: &Vector6) -> Vector6 {
    let mut out = [0.0_f64; 6];
    for (o, row) in out.iter_mut().zip(d.iter()) {
        *o = row.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
    }
    out
}

/// Returns `A * B * A^T`.
#[must_use]
pub(crate) fn congruence(a: &Matrix6, b: &Matrix6) -> Matrix6 {
    let tmp: Matrix6 =
        core::array::from_fn(|i| core::array::from_fn(|k| (0..6).map(|j| a[i][j] * b[j][k]).sum()));
    let mut out: Matrix6 = core::array::from_fn(|i| {
        core::array::from_fn(|j| (0..6).map(|k| tmp[i][k] * a[j][k]).sum())
    });
    for i in 0..6 {
        for j in (i + 1)..6 {
            let avg = 0.5 * (out[i][j] + out[j][i]);
            out[i][j] = avg;
            out[j][i] = avg;
        }
    }
    out
}

/// Splits a Voigt stress into mean stress `p` and deviatoric stress `s`.
#[must_use]
pub(crate) fn split_deviatoric(stress: &Vector6) -> (f64, Vector6) {
    let p = (stress[0] + stress[1] + stress[2]) / 3.0;
    (
        p,
        [
            stress[0] - p,
            stress[1] - p,
            stress[2] - p,
            stress[3],
            stress[4],
            stress[5],
        ],
    )
}

/// Tensor norm squared `s:s` of a symmetric tensor stored as a Voigt stress vector.
#[must_use]
pub(crate) fn deviatoric_norm_sq(s: &Vector6) -> f64 {
    s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])
}
