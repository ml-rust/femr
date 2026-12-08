//! Deterministic pure-Rust sparse symmetric indefinite `P A P^T = L D L^T` direct solver
//! with Bunch-Kaufman `1x1`/`2x2` partial pivoting and diagonal threshold regularization.
//!
//! Supports symmetric positive definite (SPD), symmetric indefinite saddle-point (KKT),
//! and ill-conditioned or near-singular linear systems without panicking or dividing by zero.

use std::collections::BTreeMap;

use femr_core::FemrError;

use crate::options::SolveOptions;
use crate::sparse::SparseCsrMatrix;

/// Bunch-Kaufman optimal pivot threshold `(1 + sqrt(17)) / 8`.
const BUNCH_KAUFMAN_ALPHA: f64 = 0.640_388_203_202_207_6;

/// Symmetry check tolerance relative to the maximum entry magnitude.
const SYMMETRY_REL_TOL: f64 = 1e-6;

/// Configuration for the sparse symmetric indefinite `L D L^T` solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LdltConfig {
    /// Relative pivot regularization threshold applied when a `1x1` or `2x2` pivot is
    /// smaller than `pivot_regularization * max_abs_entry` (default `1e-14`).
    pub pivot_regularization: f64,
    /// Relative entry drop tolerance for near-zero Schur complement fill (default `0.0`, exact).
    pub drop_tolerance: f64,
    /// Maximum iterative refinement steps using the factored `L D L^T` (default `1`).
    pub refinement_steps: usize,
}

impl Default for LdltConfig {
    fn default() -> Self {
        Self {
            pivot_regularization: 1e-14,
            drop_tolerance: 0.0,
            refinement_steps: 1,
        }
    }
}

/// Diagonal block stored in `D` of the Bunch-Kaufman `P A P^T = L D L^T` factorization.
#[derive(Debug, Clone, Copy, PartialEq)]
enum PivotBlock {
    /// `1x1` scalar pivot `d` at elimination step `step` (original index `perm[step]`).
    One { step: usize, inv_d: f64 },
    /// `2x2` symmetric block `[[a, b], [b, c]]` at steps `(step, step + 1)` stored as its inverse.
    Two {
        step: usize,
        inv_00: f64,
        inv_01: f64,
        inv_11: f64,
    },
}

/// Reusable sparse symmetric indefinite `P A P^T = L D L^T` factorization.
#[derive(Debug, Clone)]
pub struct LdltFactorization {
    n: usize,
    perm: Vec<usize>,
    l_cols: Vec<Vec<(usize, f64)>>,
    blocks: Vec<PivotBlock>,
    regularized_pivots: usize,
}

impl LdltFactorization {
    /// Returns the dimension `n` of the factored `n x n` matrix.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.n
    }

    /// Returns the number of near-zero pivots that required diagonal regularization.
    #[must_use]
    pub const fn regularized_pivots(&self) -> usize {
        self.regularized_pivots
    }

    /// Solves `A x = rhs` using the precomputed `L D L^T` factors.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, FemrError> {
        if rhs.len() != self.n {
            return Err(FemrError::InvalidParameter(format!(
                "LDLT rhs length {} does not match matrix dimension ({})",
                rhs.len(),
                self.n
            )));
        }
        for (idx, &val) in rhs.iter().enumerate() {
            if !val.is_finite() {
                return Err(FemrError::InvalidParameter(format!(
                    "LDLT rhs[{idx}] must be finite, got {val}"
                )));
            }
        }
        if self.n == 0 {
            return Ok(Vec::new());
        }

        let mut w = rhs.to_vec();

        // Forward solve: L z = P b (in original index space).
        for (step, l_col) in self.l_cols.iter().enumerate() {
            let p = self.perm[step];
            let zp = w[p];
            if zp != 0.0 {
                for &(orig_i, l_ip) in l_col {
                    w[orig_i] -= l_ip * zp;
                }
            }
        }

        // Block diagonal solve: D u = z.
        for &block in &self.blocks {
            match block {
                PivotBlock::One { step, inv_d } => {
                    let p = self.perm[step];
                    w[p] *= inv_d;
                }
                PivotBlock::Two {
                    step,
                    inv_00,
                    inv_01,
                    inv_11,
                } => {
                    let p = self.perm[step];
                    let q = self.perm[step + 1];
                    let zp = w[p];
                    let zq = w[q];
                    w[p] = inv_00 * zp + inv_01 * zq;
                    w[q] = inv_01 * zp + inv_11 * zq;
                }
            }
        }

        // Backward solve: L^T (P x) = u (in original index space).
        for step in (0..self.n).rev() {
            let p = self.perm[step];
            let mut sum = w[p];
            for &(orig_i, l_ip) in &self.l_cols[step] {
                sum -= l_ip * w[orig_i];
            }
            w[p] = sum;
        }

        Ok(w)
    }
}

/// Factors a sparse symmetric matrix `matrix` into `P A P^T = L D L^T` using deterministic
/// Bunch-Kaufman `1x1`/`2x2` partial pivoting and diagonal threshold regularization.
pub fn factorize_symmetric_ldlt(
    matrix: &SparseCsrMatrix,
    config: &LdltConfig,
) -> Result<LdltFactorization, FemrError> {
    factorize_symmetric_ldlt_with_options(matrix, config, &SolveOptions::default())
}

/// Factors a sparse symmetric matrix `matrix` into `P A P^T = L D L^T` using deterministic
/// Bunch-Kaufman `1x1`/`2x2` partial pivoting, diagonal threshold regularization, and
/// cooperative cancellation via [`SolveOptions`].
pub fn factorize_symmetric_ldlt_with_options(
    matrix: &SparseCsrMatrix,
    config: &LdltConfig,
    options: &SolveOptions,
) -> Result<LdltFactorization, FemrError> {
    options.check_cancelled()?;
    if matrix.nrows != matrix.ncols {
        return Err(FemrError::InvalidParameter(format!(
            "LDLT requires a square matrix, got {}x{}",
            matrix.nrows, matrix.ncols
        )));
    }
    if !(config.pivot_regularization.is_finite() && config.pivot_regularization > 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "LDLT pivot_regularization must be finite and > 0, got {}",
            config.pivot_regularization
        )));
    }
    if !(config.drop_tolerance.is_finite() && config.drop_tolerance >= 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "LDLT drop_tolerance must be finite and >= 0, got {}",
            config.drop_tolerance
        )));
    }

    let n = matrix.nrows;
    if n == 0 {
        return Ok(LdltFactorization {
            n: 0,
            perm: Vec::new(),
            l_cols: Vec::new(),
            blocks: Vec::new(),
            regularized_pivots: 0,
        });
    }

    let (active, max_abs) = build_symmetric_active(matrix)?;
    let scale = max_abs.max(1.0);
    let reg_tol = config.pivot_regularization * scale;
    let drop_tol = config.drop_tolerance * scale;

    let mut perm: Vec<usize> = (0..n).collect();
    let mut inv_perm: Vec<usize> = (0..n).collect();
    let mut state = LdltState {
        active,
        l_cols: vec![Vec::new(); n],
        blocks: Vec::with_capacity(n),
        regularized_pivots: 0,
    };

    let mut step = 0_usize;
    while step < n {
        options.check_cancelled()?;
        let p = perm[step];
        let a_pp = state.active[p].get(&p).copied().unwrap_or(0.0);

        // Find largest off-diagonal entry in column p.
        let (r_orig, lambda) = max_off_diag(&state.active[p], p);

        // Degenerate / zero column: apply diagonal threshold regularization.
        if a_pp.abs() <= reg_tol && lambda <= reg_tol {
            let d_reg = if a_pp < 0.0 { -reg_tol } else { reg_tol };
            state.regularized_pivots += 1;
            let col_p = std::mem::take(&mut state.active[p]);
            for &idx in col_p.keys() {
                if idx != p {
                    state.active[idx].remove(&p);
                }
            }
            state.blocks.push(PivotBlock::One {
                step,
                inv_d: 1.0 / d_reg,
            });
            step += 1;
            continue;
        }

        let use_1x1_p = a_pp.abs() >= BUNCH_KAUFMAN_ALPHA * lambda;
        if use_1x1_p {
            eliminate_1x1(p, step, reg_tol, drop_tol, &mut state);
            step += 1;
            continue;
        }

        // Inspect column r_orig for Bunch-Kaufman 1x1 vs 2x2 decision.
        let a_rr = state.active[r_orig].get(&r_orig).copied().unwrap_or(0.0);
        let (_, sigma) = max_off_diag(&state.active[r_orig], r_orig);

        if a_pp.abs() * sigma >= BUNCH_KAUFMAN_ALPHA * lambda * lambda {
            eliminate_1x1(p, step, reg_tol, drop_tol, &mut state);
            step += 1;
        } else if a_rr.abs() >= BUNCH_KAUFMAN_ALPHA * sigma {
            let r_pos = inv_perm[r_orig];
            swap_perm(&mut perm, &mut inv_perm, step, r_pos);
            eliminate_1x1(r_orig, step, reg_tol, drop_tol, &mut state);
            step += 1;
        } else {
            // 2x2 symmetric pivot on (p, r_orig).
            let r_pos = inv_perm[r_orig];
            swap_perm(&mut perm, &mut inv_perm, step + 1, r_pos);
            eliminate_2x2(p, r_orig, step, reg_tol, drop_tol, &mut state);
            step += 2;
        }
    }

    Ok(LdltFactorization {
        n,
        perm,
        l_cols: state.l_cols,
        blocks: state.blocks,
        regularized_pivots: state.regularized_pivots,
    })
}

/// Solves a sparse symmetric linear system `matrix * x = rhs` via deterministic Bunch-Kaufman
/// `L D L^T` direct factorization with optional iterative refinement.
///
/// Supports both symmetric positive definite (SPD) and symmetric indefinite saddle-point (KKT)
/// systems, applying diagonal threshold regularization if a singular pivot is encountered.
pub fn solve_symmetric_ldlt(matrix: &SparseCsrMatrix, rhs: &[f64]) -> Result<Vec<f64>, FemrError> {
    solve_symmetric_ldlt_with_config(matrix, rhs, &LdltConfig::default())
}

/// Solves a sparse symmetric linear system `matrix * x = rhs` using custom [`LdltConfig`].
pub fn solve_symmetric_ldlt_with_config(
    matrix: &SparseCsrMatrix,
    rhs: &[f64],
    config: &LdltConfig,
) -> Result<Vec<f64>, FemrError> {
    solve_symmetric_ldlt_with_options(matrix, rhs, config, &SolveOptions::default())
}

/// Solves a sparse symmetric linear system `matrix * x = rhs` using custom [`LdltConfig`]
/// and runtime [`SolveOptions`] (including cooperative cancellation).
pub fn solve_symmetric_ldlt_with_options(
    matrix: &SparseCsrMatrix,
    rhs: &[f64],
    config: &LdltConfig,
    options: &SolveOptions,
) -> Result<Vec<f64>, FemrError> {
    options.check_cancelled()?;
    let factor = factorize_symmetric_ldlt_with_options(matrix, config, options)?;
    options.check_cancelled()?;
    let mut x = factor.solve(rhs)?;

    if factor.regularized_pivots() == 0 && config.refinement_steps > 0 && !x.is_empty() {
        let rhs_norm = l2_norm(rhs);
        let mut best_res = f64::INFINITY;
        for _ in 0..config.refinement_steps {
            options.check_cancelled()?;
            let mut residual = matrix.spmv(&x)?;
            for (r, &b) in residual.iter_mut().zip(rhs.iter()) {
                *r = b - *r;
            }
            let res_norm = l2_norm(&residual);
            if res_norm <= 1e-14 * rhs_norm.max(1.0) || res_norm >= best_res {
                break;
            }
            best_res = res_norm;
            let dx = factor.solve(&residual)?;
            for (xi, &dxi) in x.iter_mut().zip(dx.iter()) {
                *xi += dxi;
            }
        }
    }

    Ok(x)
}

fn build_symmetric_active(
    matrix: &SparseCsrMatrix,
) -> Result<(Vec<BTreeMap<usize, f64>>, f64), FemrError> {
    let n = matrix.nrows;
    let mut active: Vec<BTreeMap<usize, f64>> = (0..n).map(|_| BTreeMap::new()).collect();
    let mut max_abs = 0.0_f64;

    for row in 0..n {
        let start = matrix.row_ptrs[row];
        let end = matrix.row_ptrs[row + 1];
        for idx in start..end {
            let col = matrix.col_indices[idx];
            let val = matrix.values[idx];
            if !val.is_finite() {
                return Err(FemrError::InvalidParameter(format!(
                    "LDLT matrix entry ({row}, {col}) must be finite, got {val}"
                )));
            }
            if col >= n {
                return Err(FemrError::InvalidParameter(format!(
                    "LDLT matrix column index {col} out of bounds (n = {n})"
                )));
            }
            if val.abs() > max_abs {
                max_abs = val.abs();
            }
            if val != 0.0 {
                *active[row].entry(col).or_insert(0.0) += val;
            }
        }
    }

    let sym_tol = SYMMETRY_REL_TOL * max_abs.max(1.0);
    let mut sym_active: Vec<BTreeMap<usize, f64>> = (0..n).map(|_| BTreeMap::new()).collect();
    for (row, row_map) in active.iter().enumerate() {
        for (&col, &a_rc) in row_map {
            let a_cr = active[col].get(&row).copied().unwrap_or(0.0);
            if (a_rc - a_cr).abs() > sym_tol {
                return Err(FemrError::InvalidParameter(format!(
                    "LDLT requires a symmetric matrix: A[{row},{col}]={a_rc} != A[{col},{row}]={a_cr}"
                )));
            }
            if row <= col {
                let avg = 0.5 * (a_rc + a_cr);
                if avg != 0.0 {
                    sym_active[row].insert(col, avg);
                    if row != col {
                        sym_active[col].insert(row, avg);
                    }
                }
            }
        }
    }

    Ok((sym_active, max_abs))
}

struct LdltState {
    active: Vec<BTreeMap<usize, f64>>,
    l_cols: Vec<Vec<(usize, f64)>>,
    blocks: Vec<PivotBlock>,
    regularized_pivots: usize,
}

#[inline]
fn max_off_diag(col: &BTreeMap<usize, f64>, diag_idx: usize) -> (usize, f64) {
    let mut r_orig = diag_idx;
    let mut max_val = 0.0_f64;
    for (&idx, &val) in col {
        if idx != diag_idx {
            let abs_v = val.abs();
            if abs_v > max_val {
                max_val = abs_v;
                r_orig = idx;
            }
        }
    }
    (r_orig, max_val)
}

#[inline]
fn swap_perm(perm: &mut [usize], inv_perm: &mut [usize], a: usize, b: usize) {
    if a == b {
        return;
    }
    perm.swap(a, b);
    inv_perm[perm[a]] = a;
    inv_perm[perm[b]] = b;
}

fn eliminate_1x1(p: usize, step: usize, reg_tol: f64, drop_tol: f64, state: &mut LdltState) {
    let col_p = std::mem::take(&mut state.active[p]);
    let raw_d = col_p.get(&p).copied().unwrap_or(0.0);
    let d_pp = if raw_d.abs() <= reg_tol {
        state.regularized_pivots += 1;
        if raw_d < 0.0 { -reg_tol } else { reg_tol }
    } else {
        raw_d
    };
    let inv_d = 1.0 / d_pp;

    let mut updates: Vec<(usize, f64, f64)> = Vec::with_capacity(col_p.len());
    for (idx, a_ip) in col_p {
        if idx == p {
            continue;
        }
        state.active[idx].remove(&p);
        let l_ip = a_ip * inv_d;
        if l_ip != 0.0 {
            state.l_cols[step].push((idx, l_ip));
            updates.push((idx, l_ip, a_ip));
        }
    }

    for (a_pos, &(i, l_ip, _)) in updates.iter().enumerate() {
        for &(j, _, a_jp) in &updates[a_pos..] {
            let delta = l_ip * a_jp;
            if delta == 0.0 {
                continue;
            }
            update_symmetric_entry(&mut state.active, i, j, -delta, drop_tol);
        }
    }

    state.blocks.push(PivotBlock::One { step, inv_d });
}

fn eliminate_2x2(
    p: usize,
    q: usize,
    step: usize,
    reg_tol: f64,
    drop_tol: f64,
    state: &mut LdltState,
) {
    let col_p = std::mem::take(&mut state.active[p]);
    let col_q = std::mem::take(&mut state.active[q]);

    let a_pp = col_p.get(&p).copied().unwrap_or(0.0);
    let a_pq = col_p.get(&q).copied().unwrap_or(0.0);
    let a_qq = col_q.get(&q).copied().unwrap_or(0.0);

    let raw_det = a_pp * a_qq - a_pq * a_pq;
    let min_det = reg_tol * reg_tol;
    let (inv_00, inv_01, inv_11) = if raw_det.abs() <= min_det {
        state.regularized_pivots += 1;
        let reg_p = if a_pp < 0.0 {
            a_pp - reg_tol
        } else {
            a_pp + reg_tol
        };
        let reg_q = if a_qq < 0.0 {
            a_qq - reg_tol
        } else {
            a_qq + reg_tol
        };
        let det = reg_p * reg_q - a_pq * a_pq;
        if det.abs() <= min_det {
            (1.0 / reg_p, 0.0, 1.0 / reg_q)
        } else {
            (reg_q / det, -a_pq / det, reg_p / det)
        }
    } else {
        (a_qq / raw_det, -a_pq / raw_det, a_pp / raw_det)
    };

    // Merge off-diagonal indices from col_p and col_q in sorted deterministic order.
    let mut merged: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    for (idx, val) in col_p {
        if idx != p && idx != q {
            merged.entry(idx).or_insert((0.0, 0.0)).0 = val;
        }
    }
    for (idx, val) in col_q {
        if idx != p && idx != q {
            merged.entry(idx).or_insert((0.0, 0.0)).1 = val;
        }
    }

    let mut updates: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity(merged.len());
    for (idx, (a_ip, a_iq)) in merged {
        state.active[idx].remove(&p);
        state.active[idx].remove(&q);
        let l_ip = a_ip * inv_00 + a_iq * inv_01;
        let l_iq = a_ip * inv_01 + a_iq * inv_11;
        if l_ip != 0.0 {
            state.l_cols[step].push((idx, l_ip));
        }
        if l_iq != 0.0 {
            state.l_cols[step + 1].push((idx, l_iq));
        }
        if l_ip != 0.0 || l_iq != 0.0 {
            updates.push((idx, l_ip, l_iq, a_ip, a_iq));
        }
    }

    for (a_pos, &(i, l_ip, l_iq, _, _)) in updates.iter().enumerate() {
        for &(j, _, _, a_jp, a_jq) in &updates[a_pos..] {
            let delta = l_ip * a_jp + l_iq * a_jq;
            if delta == 0.0 {
                continue;
            }
            update_symmetric_entry(&mut state.active, i, j, -delta, drop_tol);
        }
    }

    state.blocks.push(PivotBlock::Two {
        step,
        inv_00,
        inv_01,
        inv_11,
    });
}

#[inline]
fn update_symmetric_entry(
    active: &mut [BTreeMap<usize, f64>],
    i: usize,
    j: usize,
    delta: f64,
    drop_tol: f64,
) {
    let entry = active[i].entry(j).or_insert(0.0);
    *entry += delta;
    let new_val = *entry;
    if i != j {
        if new_val.abs() <= drop_tol {
            active[i].remove(&j);
            active[j].remove(&i);
        } else {
            active[j].insert(i, new_val);
        }
    }
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use femr_core::FemrError;

    use super::{LdltConfig, factorize_symmetric_ldlt, solve_symmetric_ldlt};
    use crate::sparse::CsrBuilder;

    fn residual_norm(
        mat: &crate::sparse::SparseCsrMatrix,
        x: &[f64],
        rhs: &[f64],
    ) -> Result<f64, FemrError> {
        let ax = mat.spmv(x)?;
        let sq: f64 = ax
            .iter()
            .zip(rhs.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        Ok(sq.sqrt())
    }

    #[test]
    fn ldlt_solves_indefinite_saddle_point_system_to_1e11() -> Result<(), FemrError> {
        // Build a 12-DOF KKT saddle-point system:
        //   [ H   C^T ] [ u ] = [ f ]
        //   [ C    0  ] [ l ]   [ g ]
        // with 8 primal variables (SPD tridiagonal H) and 4 Lagrange multipliers (exact zero
        // diagonal block), plus an interleaved ordering check where zero-diagonal rows come first.
        let n_u = 8_usize;
        let n_l = 4_usize;
        let n = n_u + n_l;

        let mut builder = CsrBuilder::new(n, n);
        for i in 0..n_u {
            builder.add_entry(i, i, 4.0 + 0.25 * (i as f64));
            if i + 1 < n_u {
                builder.add_entry(i, i + 1, -1.0);
                builder.add_entry(i + 1, i, -1.0);
            }
        }
        // Full-row-rank constraint matrix C (4 x 8).
        let constraints: [(usize, &[(usize, f64)]); 4] = [
            (0, &[(0, 1.0), (1, 1.0), (2, -0.5)]),
            (1, &[(2, 1.0), (3, -1.0), (4, 0.5)]),
            (2, &[(4, 1.0), (5, 1.0), (6, -1.0)]),
            (3, &[(0, 0.5), (6, 1.0), (7, 1.0)]),
        ];
        for (row_l, entries) in constraints {
            let r = n_u + row_l;
            for &(c, val) in entries {
                builder.add_entry(r, c, val);
                builder.add_entry(c, r, val);
            }
        }

        let kkt = builder.build();
        let x_exact: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7 + 0.3).sin()).collect();
        let rhs = kkt.spmv(&x_exact)?;

        let x_sol = solve_symmetric_ldlt(&kkt, &rhs)?;
        let res = residual_norm(&kkt, &x_sol, &rhs)?;
        let rhs_norm: f64 = rhs.iter().map(|&v| v * v).sum::<f64>().sqrt();
        assert!(res < 1e-11 * rhs_norm.max(1.0), "KKT residual {res:e}");
        for (a, b) in x_sol.iter().zip(x_exact.iter()) {
            assert!((a - b).abs() < 1e-11, "solution mismatch: {a} vs {b}");
        }

        // Also test reversed ordering where the 0-diagonal Lagrange multiplier block comes FIRST
        // (forces 2x2 Bunch-Kaufman pivots from step 0).
        let mut rev_builder = CsrBuilder::new(n, n);
        for row in 0..n {
            let start = kkt.row_ptrs[row];
            let end = kkt.row_ptrs[row + 1];
            let dst_r = n - 1 - row;
            for idx in start..end {
                let dst_c = n - 1 - kkt.col_indices[idx];
                rev_builder.add_entry(dst_r, dst_c, kkt.values[idx]);
            }
        }
        let kkt_rev = rev_builder.build();
        let rhs_rev: Vec<f64> = rhs.iter().rev().copied().collect();
        let x_rev = solve_symmetric_ldlt(&kkt_rev, &rhs_rev)?;
        let res_rev = residual_norm(&kkt_rev, &x_rev, &rhs_rev)?;
        assert!(
            res_rev < 1e-11 * rhs_norm.max(1.0),
            "reversed KKT residual {res_rev:e}"
        );
        Ok(())
    }

    #[test]
    fn ldlt_handles_spd_and_singular_regularization_without_panic() -> Result<(), FemrError> {
        // SPD system.
        let mut spd = CsrBuilder::new(5, 5);
        for i in 0..5 {
            spd.add_entry(i, i, 10.0);
            if i + 1 < 5 {
                spd.add_entry(i, i + 1, -2.0);
                spd.add_entry(i + 1, i, -2.0);
            }
        }
        let spd_mat = spd.build();
        let rhs = vec![1.0, -2.0, 3.0, -4.0, 5.0];
        let x = solve_symmetric_ldlt(&spd_mat, &rhs)?;
        assert!(residual_norm(&spd_mat, &x, &rhs)? < 1e-12);

        // Singular matrix with an all-zero row/column must regularize cleanly without NaN/panic.
        let mut sing = CsrBuilder::new(3, 3);
        sing.add_entry(0, 0, 2.0);
        sing.add_entry(2, 2, 5.0);
        let sing_mat = sing.build();
        let factor = factorize_symmetric_ldlt(&sing_mat, &LdltConfig::default())?;
        assert_eq!(factor.regularized_pivots(), 1);
        let x_sing = factor.solve(&[4.0, 0.0, 15.0])?;
        assert!(x_sing.iter().all(|v| v.is_finite()));
        assert!((x_sing[0] - 2.0).abs() < 1e-12);
        assert!((x_sing[2] - 3.0).abs() < 1e-12);
        Ok(())
    }
}
