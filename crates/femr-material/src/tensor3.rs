//! Internal 3x3 tensor kernels: determinant, inversion, symmetric spectral decomposition,
//! and Piola push-forward of stress and tangent.

use crate::error::MaterialError;
use crate::voigt::{Matrix6, VOIGT_PAIRS, Vector6};

pub(crate) type Mat3 = [[f64; 3]; 3];

const JACOBI_SWEEPS: usize = 50;
const JACOBI_TOL: f64 = 1e-15;

#[inline]
pub(crate) fn kron(i: usize, j: usize) -> f64 {
    if i == j { 1.0 } else { 0.0 }
}

pub(crate) fn det3(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Returns `A^T * B`.
pub(crate) fn transpose_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    core::array::from_fn(|i| {
        core::array::from_fn(|j| a[0][i] * b[0][j] + a[1][i] * b[1][j] + a[2][i] * b[2][j])
    })
}

pub(crate) fn invert_symmetric(c: &Mat3, det_hint: f64) -> Result<Mat3, MaterialError> {
    let det = det3(c);
    if !det.is_finite() || det <= 1e-30 * det_hint.abs().max(1.0) {
        return Err(MaterialError::Numerical(format!(
            "singular right Cauchy-Green tensor C (det = {det})"
        )));
    }
    let inv_det = det.recip();
    Ok([
        [
            (c[1][1] * c[2][2] - c[1][2] * c[2][1]) * inv_det,
            (c[0][2] * c[2][1] - c[0][1] * c[2][2]) * inv_det,
            (c[0][1] * c[1][2] - c[0][2] * c[1][1]) * inv_det,
        ],
        [
            (c[0][2] * c[2][1] - c[0][1] * c[2][2]) * inv_det,
            (c[0][0] * c[2][2] - c[0][2] * c[2][0]) * inv_det,
            (c[0][2] * c[1][0] - c[0][0] * c[1][2]) * inv_det,
        ],
        [
            (c[0][1] * c[1][2] - c[0][2] * c[1][1]) * inv_det,
            (c[0][2] * c[1][0] - c[0][0] * c[1][2]) * inv_det,
            (c[0][0] * c[1][1] - c[0][1] * c[1][0]) * inv_det,
        ],
    ])
}

pub(crate) fn frobenius_sq(m: &Mat3) -> f64 {
    m.iter().flatten().map(|v| v * v).sum()
}

pub(crate) fn sym_to_voigt(m: &Mat3) -> Vector6 {
    [
        m[0][0],
        m[1][1],
        m[2][2],
        0.5 * (m[0][1] + m[1][0]),
        0.5 * (m[1][2] + m[2][1]),
        0.5 * (m[0][2] + m[2][0]),
    ]
}

/// Cauchy stress `sigma = (1/J) F S F^T`.
pub(crate) fn push_forward_stress(f: &Mat3, s: &Mat3, j: f64) -> Mat3 {
    let inv_j = j.recip();
    let fs: Mat3 = core::array::from_fn(|i| {
        core::array::from_fn(|k| f[i][0] * s[0][k] + f[i][1] * s[1][k] + f[i][2] * s[2][k])
    });
    core::array::from_fn(|i| {
        core::array::from_fn(|k| {
            inv_j * (fs[i][0] * f[k][0] + fs[i][1] * f[k][1] + fs[i][2] * f[k][2])
        })
    })
}

/// Spatial tangent `c = (1/J) (F ox F) : C : (F ox F)^T` in Voigt form.
pub(crate) fn push_forward_tangent(f: &Mat3, c_mat: &Matrix6, j: f64) -> Matrix6 {
    let mut pf = [[0.0_f64; 6]; 6];
    for (p, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
        for (q, &(m, n)) in VOIGT_PAIRS.iter().enumerate() {
            pf[p][q] = if m == n {
                f[i][m] * f[k][m]
            } else {
                f[i][m] * f[k][n] + f[i][n] * f[k][m]
            };
        }
    }
    let tmp: Matrix6 = core::array::from_fn(|p| {
        core::array::from_fn(|s| (0..6).map(|q| pf[p][q] * c_mat[q][s]).sum())
    });
    let inv_j = j.recip();
    core::array::from_fn(|p| {
        core::array::from_fn(|r| inv_j * (0..6).map(|s| tmp[p][s] * pf[r][s]).sum::<f64>())
    })
}

/// Cyclic Jacobi spectral decomposition of a symmetric 3x3 matrix.
///
/// Returns `(eigenvalues, eigenvectors)` with `eigenvectors[a]` the unit eigenvector of
/// `eigenvalues[a]`.
pub(crate) fn jacobi_eigen_sym(mat: &Mat3) -> Result<([f64; 3], Mat3), MaterialError> {
    let mut a = *mat;
    a[0][1] = 0.5 * (a[0][1] + a[1][0]);
    a[1][0] = a[0][1];
    a[0][2] = 0.5 * (a[0][2] + a[2][0]);
    a[2][0] = a[0][2];
    a[1][2] = 0.5 * (a[1][2] + a[2][1]);
    a[2][1] = a[1][2];

    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..JACOBI_SWEEPS {
        let off = a[0][1].abs().max(a[0][2].abs()).max(a[1][2].abs());
        let diag_scale = a[0][0].abs().max(a[1][1].abs()).max(a[2][2].abs()).max(1.0);
        if off <= JACOBI_TOL * diag_scale {
            break;
        }
        for &(p, q) in &[(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() <= JACOBI_TOL * diag_scale {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = (1.0 + t * t).sqrt().recip();
            let s = t * c;

            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];

            for v_row in &mut v {
                let vip = v_row[p];
                let viq = v_row[q];
                v_row[p] = c * vip - s * viq;
                v_row[q] = s * vip + c * viq;
            }
        }
    }

    let eigvals = [a[0][0], a[1][1], a[2][2]];
    let eigvecs = [
        [v[0][0], v[1][0], v[2][0]],
        [v[0][1], v[1][1], v[2][1]],
        [v[0][2], v[1][2], v[2][2]],
    ];
    if eigvals.iter().any(|x| !x.is_finite()) {
        return Err(MaterialError::Numerical(
            "Jacobi spectral decomposition produced a non-finite eigenvalue".to_string(),
        ));
    }
    Ok((eigvals, eigvecs))
}
