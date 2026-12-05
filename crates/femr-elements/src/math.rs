//! Internal 3D geometry, validation, quadrature, and orthogonal block-transformation helpers.

use femr_core::FemrError;

pub(crate) const GEOM_LEN_TOL: f64 = 1e-12;
pub(crate) const GEOM_SIN_TOL: f64 = 1e-9;
pub(crate) const BEAM_XY_DOFS: [usize; 4] = [1, 5, 7, 11];
pub(crate) const BEAM_XZ_DOFS: [usize; 4] = [2, 4, 8, 10];

pub(crate) fn add_beam_bending_submatrix(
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

#[inline]
pub(crate) fn gauss_points_2() -> [f64; 2] {
    let gp = 3.0_f64.sqrt().recip();
    [-gp, gp]
}

pub(crate) fn check_finite(value: f64, field: &str) -> Result<(), FemrError> {
    if !value.is_finite() {
        return Err(FemrError::InvalidParameter(format!(
            "{field} must be finite, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_positive(value: f64, field: &str) -> Result<(), FemrError> {
    if !(value.is_finite() && value > 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "{field} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_non_negative(value: f64, field: &str) -> Result<(), FemrError> {
    if !(value.is_finite() && value >= 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "{field} must be finite and >= 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_coords_finite<const N: usize>(
    coords: &[[f64; 3]; N],
    field: &str,
) -> Result<(), FemrError> {
    for pt in coords {
        for &c in pt {
            check_finite(c, field)?;
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

pub(crate) fn normalize3(v: [f64; 3], label: &str) -> Result<[f64; 3], FemrError> {
    let n = norm3(v);
    if !(n.is_finite() && n > GEOM_LEN_TOL) {
        return Err(FemrError::DegenerateGeometry(format!(
            "{label} has degenerate zero length ({n})"
        )));
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

pub(crate) fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

pub(crate) fn inv3(m: &[[f64; 3]; 3], det: f64) -> [[f64; 3]; 3] {
    let inv_det = 1.0 / det;
    [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
        ],
    ]
}

/// Applies `T^T * local * T` where `T = diag(frame, ..., frame)` and rows of `frame`
/// are the local orthonormal basis vectors in global coordinates.
pub(crate) fn rotate_block_diagonal<const N: usize>(
    frame: &[[f64; 3]; 3],
    local: &[[f64; N]; N],
) -> [[f64; N]; N] {
    let mut global = [[0.0_f64; N]; N];
    let blocks = N / 3;
    for bi in 0..blocks {
        let row0 = 3 * bi;
        for bj in bi..blocks {
            let col0 = 3 * bj;
            let mut kr = [[0.0_f64; 3]; 3];
            for (r, kr_row) in kr.iter_mut().enumerate() {
                for (q, cell) in kr_row.iter_mut().enumerate() {
                    let mut sum = 0.0_f64;
                    for (s, f_row) in frame.iter().enumerate() {
                        sum += local[row0 + r][col0 + s] * f_row[q];
                    }
                    *cell = sum;
                }
            }
            for p in 0..3 {
                for q in 0..3 {
                    let mut sum = 0.0_f64;
                    for (r, f_row) in frame.iter().enumerate() {
                        sum += f_row[p] * kr[r][q];
                    }
                    global[row0 + p][col0 + q] = sum;
                    global[col0 + q][row0 + p] = sum;
                }
            }
        }
    }
    symmetrize(&mut global);
    global
}

/// Applies `T * vec` (`transpose = false`) or `T^T * vec` (`transpose = true`)
/// blockwise for 3D vector blocks.
pub(crate) fn rotate_vec_blocks<const N: usize>(
    frame: &[[f64; 3]; 3],
    vec: &[f64; N],
    transpose: bool,
) -> [f64; N] {
    let mut out = [0.0_f64; N];
    let blocks = N / 3;
    for b in 0..blocks {
        let off = 3 * b;
        for i in 0..3 {
            let mut sum = 0.0_f64;
            for j in 0..3 {
                let r_ij = if transpose { frame[j][i] } else { frame[i][j] };
                sum += r_ij * vec[off + j];
            }
            out[off + i] = sum;
        }
    }
    out
}

pub(crate) fn symmetrize_from_upper<const N: usize>(m: &mut [[f64; N]; N]) {
    for i in 0..N {
        for j in (i + 1)..N {
            m[j][i] = m[i][j];
        }
    }
}

pub(crate) fn symmetrize<const N: usize>(m: &mut [[f64; N]; N]) {
    for i in 0..N {
        for j in (i + 1)..N {
            let avg = 0.5 * (m[i][j] + m[j][i]);
            m[i][j] = avg;
            m[j][i] = avg;
        }
    }
}
