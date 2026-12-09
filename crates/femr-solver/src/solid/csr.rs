//! Row-bucketed triplet CSR accumulation and host CSR kernels for 3-DOF-per-node solid systems.

use femr_core::FemrError;

use crate::sparse::SparseCsrMatrix;

/// Deterministic row-bucketed triplet accumulator producing a sorted [`SparseCsrMatrix`].
///
/// Duplicate entries are summed in insertion order. Entries that cancel exactly to zero are
/// dropped except on the diagonal.
pub(crate) struct TripletCsrBuilder {
    n_rows: usize,
    n_cols: usize,
    rows: Vec<Vec<(usize, f64)>>,
}

impl TripletCsrBuilder {
    pub(crate) fn new(n_rows: usize, n_cols: usize) -> Self {
        Self {
            n_rows,
            n_cols,
            rows: vec![Vec::new(); n_rows],
        }
    }

    /// Queues `val` at `(row, col)`; `row < n_rows` and `col < n_cols` are the caller's
    /// responsibility (zero values are skipped).
    #[inline]
    pub(crate) fn add(&mut self, row: usize, col: usize, val: f64) {
        if val != 0.0 {
            self.rows[row].push((col, val));
        }
    }

    pub(crate) fn build(self) -> SparseCsrMatrix {
        let mut row_ptrs = Vec::with_capacity(self.n_rows + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();
        row_ptrs.push(0);

        for (r, mut entries) in self.rows.into_iter().enumerate() {
            entries.sort_by_key(|&(c, _)| c);
            let mut iter = entries.into_iter();
            if let Some((mut cur_col, mut cur_val)) = iter.next() {
                for (c, v) in iter {
                    if c == cur_col {
                        cur_val += v;
                    } else {
                        if cur_val != 0.0 || cur_col == r {
                            col_indices.push(cur_col);
                            values.push(cur_val);
                        }
                        cur_col = c;
                        cur_val = v;
                    }
                }
                if cur_val != 0.0 || cur_col == r {
                    col_indices.push(cur_col);
                    values.push(cur_val);
                }
            }
            row_ptrs.push(col_indices.len());
        }

        SparseCsrMatrix {
            nrows: self.n_rows,
            ncols: self.n_cols,
            row_ptrs,
            col_indices,
            values,
        }
    }
}

/// Accumulates the symmetric rank-1 term `alpha * g g^T` of a sparse vector `g` given as
/// `(dof, coefficient)` pairs into `builder`.
///
/// Zero `alpha` and zero coefficients add nothing. Every `dof` must be `< builder` dimension.
/// Merge the built penalty matrix into a base matrix with [`SparseCsrMatrix::add`].
pub(crate) fn add_rank1(builder: &mut TripletCsrBuilder, coeffs: &[(usize, f64)], alpha: f64) {
    if alpha == 0.0 {
        return;
    }
    for &(r, cr) in coeffs {
        if cr == 0.0 {
            continue;
        }
        let scaled_row = alpha * cr;
        for &(c, cc) in coeffs {
            if cc != 0.0 {
                builder.add(r, c, scaled_row * cc);
            }
        }
    }
}

/// Adds `scale * c` to `f[dof]` for every `(dof, c)` pair. Every `dof` must be `< f.len()`.
pub(crate) fn add_scaled(f: &mut [f64], coeffs: &[(usize, f64)], scale: f64) {
    for &(dof, coeff) in coeffs {
        f[dof] += coeff * scale;
    }
}

/// Computes `y = A x` into a caller-provided buffer.
pub(crate) fn matvec_into(a: &SparseCsrMatrix, x: &[f64], y: &mut [f64]) -> Result<(), FemrError> {
    if x.len() != a.ncols || y.len() != a.nrows {
        return Err(FemrError::InvalidParameter(format!(
            "CSR matvec dimension mismatch: A={}x{}, x={}, y={}",
            a.nrows,
            a.ncols,
            x.len(),
            y.len()
        )));
    }
    for (i, y_slot) in y.iter_mut().enumerate() {
        let start = a.row_ptrs[i];
        let end = a.row_ptrs[i + 1];
        let mut sum = 0.0_f64;
        for idx in start..end {
            sum += a.values[idx] * x[a.col_indices[idx]];
        }
        *y_slot = sum;
    }
    Ok(())
}

/// Expands a CSR matrix into a row-major dense buffer.
pub(crate) fn to_dense(a: &SparseCsrMatrix) -> Vec<f64> {
    let mut dense = vec![0.0_f64; a.nrows * a.ncols];
    for i in 0..a.nrows {
        let row_off = i * a.ncols;
        for idx in a.row_ptrs[i]..a.row_ptrs[i + 1] {
            dense[row_off + a.col_indices[idx]] = a.values[idx];
        }
    }
    dense
}

/// Builds the global-to-free DOF map, rejecting out-of-range or repeated free DOFs.
pub(crate) fn global_to_free_map(
    n_dof: usize,
    free: &[usize],
) -> Result<Vec<Option<usize>>, FemrError> {
    let mut map = vec![None; n_dof];
    for (f_idx, &g) in free.iter().enumerate() {
        let Some(slot) = map.get_mut(g) else {
            return Err(FemrError::InvalidParameter(format!(
                "free DOF {g} is out of range for ndof {n_dof}"
            )));
        };
        if slot.is_some() {
            return Err(FemrError::InvalidParameter(format!(
                "free DOF {g} is listed more than once"
            )));
        }
        *slot = Some(f_idx);
    }
    Ok(map)
}

/// Extracts the principal submatrix `A[free, free]` in `O(nnz)`.
pub(crate) fn principal_submatrix(
    a: &SparseCsrMatrix,
    free: &[usize],
    global_to_free: &[Option<usize>],
) -> SparseCsrMatrix {
    let nf = free.len();
    let mut row_ptrs = Vec::with_capacity(nf + 1);
    let mut col_indices = Vec::with_capacity(a.values.len());
    let mut values = Vec::with_capacity(a.values.len());
    row_ptrs.push(0);
    for &g_row in free {
        for idx in a.row_ptrs[g_row]..a.row_ptrs[g_row + 1] {
            if let Some(f_col) = global_to_free[a.col_indices[idx]] {
                col_indices.push(f_col);
                values.push(a.values[idx]);
            }
        }
        row_ptrs.push(col_indices.len());
    }
    SparseCsrMatrix {
        nrows: nf,
        ncols: nf,
        row_ptrs,
        col_indices,
        values,
    }
}

/// Subtracts `A_fc u_c` from `rhs` using a full-length vector that is zero on free DOFs.
pub(crate) fn subtract_constrained_rhs(
    a: &SparseCsrMatrix,
    free: &[usize],
    full_u_c: &[f64],
    rhs: &mut [f64],
) {
    for (&g_row, rhs_slot) in free.iter().zip(rhs.iter_mut()) {
        let mut shift = 0.0_f64;
        for idx in a.row_ptrs[g_row]..a.row_ptrs[g_row + 1] {
            let uc = full_u_c[a.col_indices[idx]];
            if uc != 0.0 {
                shift += a.values[idx] * uc;
            }
        }
        *rhs_slot -= shift;
    }
}

/// Returns a copy with all stored values multiplied by `factor`.
pub(crate) fn scaled(a: &SparseCsrMatrix, factor: f64) -> SparseCsrMatrix {
    SparseCsrMatrix {
        nrows: a.nrows,
        ncols: a.ncols,
        row_ptrs: a.row_ptrs.clone(),
        col_indices: a.col_indices.clone(),
        values: a.values.iter().map(|&v| v * factor).collect(),
    }
}

/// Symmetrically equilibrates a positive-diagonal matrix to unit diagonal, returning
/// `(D A D, diag(D))`.
pub(crate) fn equilibrate_symmetric(
    a: &SparseCsrMatrix,
) -> Result<(SparseCsrMatrix, Vec<f64>), FemrError> {
    if a.nrows != a.ncols {
        return Err(FemrError::InvalidParameter(format!(
            "equilibration requires a square CSR matrix, got {}x{}",
            a.nrows, a.ncols
        )));
    }
    let diag = a.diagonal()?;
    let mut inv_sqrt_d = Vec::with_capacity(diag.len());
    for (i, &d) in diag.iter().enumerate() {
        if !d.is_finite() || d <= 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "system matrix has non-positive diagonal {d} at DOF {i}"
            )));
        }
        inv_sqrt_d.push(d.sqrt().recip());
    }
    let scaled_a = a.symmetric_scale(&inv_sqrt_d)?;
    Ok((scaled_a, inv_sqrt_d))
}

#[cfg(test)]
mod tests {
    use femr_core::FemrError;

    use super::{TripletCsrBuilder, add_rank1, equilibrate_symmetric, matvec_into, to_dense};

    #[test]
    fn triplet_builder_sums_duplicates_and_keeps_zero_diagonal() -> Result<(), FemrError> {
        let mut b = TripletCsrBuilder::new(2, 2);
        b.add(0, 0, 2.0);
        b.add(0, 1, 1.0);
        b.add(0, 1, -1.0);
        b.add(1, 1, 4.0);
        b.add(0, 0, 2.0);
        let a = b.build();
        assert_eq!(a.col_indices, vec![0, 1]);
        assert_eq!(to_dense(&a), vec![4.0, 0.0, 0.0, 4.0]);
        let mut y = [0.0; 2];
        matvec_into(&a, &[1.0, 2.0], &mut y)?;
        assert_eq!(y, [4.0, 8.0]);
        let (eq, d) = equilibrate_symmetric(&a)?;
        assert_eq!(eq.values, vec![1.0, 1.0]);
        assert_eq!(d, vec![0.5, 0.5]);
        Ok(())
    }

    #[test]
    fn rank1_update_merges_into_base_matrix() -> Result<(), FemrError> {
        let mut base = TripletCsrBuilder::new(3, 3);
        base.add(0, 0, 1.0);
        base.add(1, 1, 1.0);
        base.add(2, 2, 1.0);
        let base = base.build();
        let mut penalty = TripletCsrBuilder::new(3, 3);
        add_rank1(&mut penalty, &[(0, 1.0), (2, -2.0), (1, 0.0)], 3.0);
        add_rank1(&mut penalty, &[(1, 1.0)], 0.0);
        let merged = base.add(&penalty.build())?;
        assert_eq!(
            to_dense(&merged),
            vec![4.0, 0.0, -6.0, 0.0, 1.0, 0.0, -6.0, 0.0, 13.0]
        );
        Ok(())
    }
}
