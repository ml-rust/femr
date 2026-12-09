//! Dense linear-algebra helpers shared by element unit tests.

use femr_core::FemrError;

pub(crate) fn max_abs_18(m: &[[f64; 18]; 18]) -> f64 {
    let mut max_v = 0.0_f64;
    for row in m {
        for &v in row {
            if v.abs() > max_v {
                max_v = v.abs();
            }
        }
    }
    max_v
}

pub(crate) fn quad_form_18(m: &[[f64; 18]; 18], u: &[f64; 18]) -> f64 {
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

pub(crate) fn jacobi_eigenvalues_18(mat: &[[f64; 18]; 18]) -> [f64; 18] {
    let mut a = *mat;
    let max_v = max_abs_18(&a);
    let tol = 1e-14 * max_v.max(1.0);

    for _ in 0..8_000 {
        let mut p = 0_usize;
        let mut q = 1_usize;
        let mut max_off = 0.0_f64;
        for (i, row) in a.iter().enumerate() {
            for (j, &val) in row.iter().enumerate().skip(i + 1) {
                if val.abs() > max_off {
                    max_off = val.abs();
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= tol {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = (1.0 + t * t).sqrt().recip();
        let s = t * c;

        for i in 0..18 {
            if i != p && i != q {
                let aip = a[i][p];
                let aiq = a[i][q];
                a[i][p] = c * aip - s * aiq;
                a[p][i] = a[i][p];
                a[i][q] = s * aip + c * aiq;
                a[q][i] = a[i][q];
            }
        }
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
    }

    let mut eigs = [0.0_f64; 18];
    for (i, out) in eigs.iter_mut().enumerate() {
        *out = a[i][i];
    }
    eigs.sort_by(f64::total_cmp);
    eigs
}

fn solve_dense_6(a: &mut [[f64; 6]; 6], b: &mut [f64; 6]) -> Result<[f64; 6], FemrError> {
    for col in 0..6 {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > max_v {
                max_v = row[col].abs();
                piv = r;
            }
        }
        if max_v <= 1e-18 {
            return Err(FemrError::DegenerateGeometry(
                "singular 6x6 patch matrix".to_string(),
            ));
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let diag = a[col][col];
        for r in (col + 1)..6 {
            let factor = a[r][col] / diag;
            for c in col..6 {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = [0.0_f64; 6];
    for r in (0..6).rev() {
        let mut rhs = b[r];
        for c in (r + 1)..6 {
            rhs -= a[r][c] * x[c];
        }
        x[r] = rhs / a[r][r];
    }
    Ok(x)
}

/// Irregular 4-triangle patch over the unit square with an off-center interior node `4`.
pub(crate) const PATCH_NODES: [[f64; 3]; 5] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.57, 0.43, 0.0],
];

/// Counter-clockwise triangles of [`PATCH_NODES`].
pub(crate) const PATCH_TRIS: [[usize; 3]; 4] = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];

/// Assembles the `30x30` patch stiffness (5 nodes x 6 DOFs) from a triangle stiffness function.
pub(crate) fn assemble_patch(
    element: impl Fn([[f64; 3]; 3]) -> Result<[[f64; 18]; 18], FemrError>,
) -> Result<[[f64; 30]; 30], FemrError> {
    let mut k_global = [[0.0_f64; 30]; 30];
    for tri in PATCH_TRIS {
        let coords = [
            PATCH_NODES[tri[0]],
            PATCH_NODES[tri[1]],
            PATCH_NODES[tri[2]],
        ];
        let ke = element(coords)?;
        for a in 0..3 {
            for b in 0..3 {
                let ga = 6 * tri[a];
                let gb = 6 * tri[b];
                for r in 0..6 {
                    for c in 0..6 {
                        k_global[ga + r][gb + c] += ke[6 * a + r][6 * b + c];
                    }
                }
            }
        }
    }
    Ok(k_global)
}

/// Prescribes `u_exact` on boundary nodes `0..4`, solves for interior node `4` (DOFs `24..30`),
/// and returns the total strain energy with the interior DOFs.
pub(crate) fn solve_patch(
    k_global: &[[f64; 30]; 30],
    u_exact: &[f64; 30],
) -> Result<(f64, [f64; 6]), FemrError> {
    let mut k_ii = [[0.0_f64; 6]; 6];
    let mut rhs = [0.0_f64; 6];
    for r in 0..6 {
        for c in 0..6 {
            k_ii[r][c] = k_global[24 + r][24 + c];
        }
        let mut f_bc = 0.0_f64;
        for b_dof in 0..24 {
            f_bc -= k_global[24 + r][b_dof] * u_exact[b_dof];
        }
        rhs[r] = f_bc;
    }
    let u_int = solve_dense_6(&mut k_ii, &mut rhs)?;

    let mut u_full = *u_exact;
    u_full[24..30].copy_from_slice(&u_int);
    let mut energy = 0.0_f64;
    for i in 0..30 {
        let mut row_dot = 0.0_f64;
        for j in 0..30 {
            row_dot += k_global[i][j] * u_full[j];
        }
        energy += 0.5 * u_full[i] * row_dot;
    }
    Ok((energy, u_int))
}
