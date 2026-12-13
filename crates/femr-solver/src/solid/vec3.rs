//! Small fixed-size 3-vector and 3x3 matrix helpers for solid post-processing, local frames,
//! and load builders.

use femr_core::FemrError;

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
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
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Validates finiteness and normalizes `v` (`norm > 1e-15`).
pub(crate) fn normalize3(v: [f64; 3], label: &str) -> Result<[f64; 3], FemrError> {
    if !v.iter().all(|c| c.is_finite()) {
        return Err(FemrError::InvalidParameter(format!(
            "{label} must contain finite components"
        )));
    }
    let n = norm3(v);
    if !n.is_finite() || n <= 1e-15 {
        return Err(FemrError::InvalidParameter(format!(
            "{label} norm must be > 1e-15, got {n}"
        )));
    }
    Ok(scale3(v, n.recip()))
}

/// Completes a unit vector `e0` into a right-handed orthonormal triad `[e0, e1, e2]`.
pub(crate) fn triad_from_e0(e0: [f64; 3]) -> [[f64; 3]; 3] {
    let seed = if e0[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1 = cross3(e0, seed);
    let e1 = scale3(t1, norm3(t1).recip());
    let e2 = cross3(e0, e1);
    [e0, e1, e2]
}

/// Computes eigenvalues (descending) and orthonormal eigenvectors (columns of `V`, `V[row][col]`)
/// of a `3x3` symmetric matrix using cyclic Jacobi rotations.
pub(crate) fn sym3_eigen_desc(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let pairs = [(0usize, 1usize), (0, 2), (1, 2)];
    for _ in 0..32 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        let scale = (a[0][0].abs() + a[1][1].abs() + a[2][2].abs()).max(1.0);
        if off <= 1e-15 * scale {
            break;
        }
        for &(p, q) in &pairs {
            let apq = a[p][q];
            if apq.abs() <= 1e-16 * scale {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                (tau + (1.0 + tau * tau).sqrt()).recip()
            } else {
                -((-tau + (1.0 + tau * tau).sqrt()).recip())
            };
            let c = (1.0 + t * t).sqrt().recip();
            let s = t * c;

            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            for r in 0..3 {
                if r != p && r != q {
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }
            }
            for row in &mut v {
                let vrp = row[p];
                let vrq = row[q];
                row[p] = c * vrp - s * vrq;
                row[q] = s * vrp + c * vrq;
            }
        }
    }

    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let evals = [
        a[order[0]][order[0]],
        a[order[1]][order[1]],
        a[order[2]][order[2]],
    ];
    let mut vecs = [[0.0_f64; 3]; 3];
    for row in 0..3 {
        for (new_col, &old_col) in order.iter().enumerate() {
            vecs[row][new_col] = v[row][old_col];
        }
    }
    // Enforce right-handedness det(vecs) > 0.
    let c0 = [vecs[0][0], vecs[1][0], vecs[2][0]];
    let c1 = [vecs[0][1], vecs[1][1], vecs[2][1]];
    let c2 = [vecs[0][2], vecs[1][2], vecs[2][2]];
    if dot3(cross3(c0, c1), c2) < 0.0 {
        for row in &mut vecs {
            row[2] = -row[2];
        }
    }
    (evals, vecs)
}

/// Solves a symmetric positive-definite `3x3` linear system `A x = b` via Cholesky.
pub(crate) fn solve_sym3_spd(a: [[f64; 3]; 3], b: [f64; 3]) -> Result<[f64; 3], FemrError> {
    let diag_max = a[0][0].max(a[1][1]).max(a[2][2]);
    if !diag_max.is_finite() || diag_max <= 0.0 {
        return Err(FemrError::DegenerateGeometry(
            "3x3 symmetric matrix is non-positive".to_string(),
        ));
    }
    let mut l = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        let mut s = a[i][i];
        for &lik in l[i].iter().take(i) {
            s -= lik * lik;
        }
        if !s.is_finite() || s <= 1e-12 * diag_max {
            return Err(FemrError::DegenerateGeometry(
                "3x3 symmetric matrix is rank-deficient (collinear points)".to_string(),
            ));
        }
        l[i][i] = s.sqrt();
        for j in (i + 1)..3 {
            let mut off = a[j][i];
            for k in 0..i {
                off -= l[j][k] * l[i][k];
            }
            l[j][i] = off / l[i][i];
        }
    }
    let mut y = [0.0_f64; 3];
    for i in 0..3 {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut x = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut s = y[i];
        for k in (i + 1)..3 {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    Ok(x)
}

/// Splits a flat displacement vector into per-node `[ux, uy, uz]` triples and returns them with
/// the largest triple magnitude.
pub(crate) fn nodal_displacements(u: &[f64]) -> (Vec<[f64; 3]>, f64) {
    let triples = u.as_chunks::<3>().0;
    let max_magnitude = triples.iter().map(|c| norm3(*c)).fold(0.0_f64, f64::max);
    (triples.to_vec(), max_magnitude)
}
