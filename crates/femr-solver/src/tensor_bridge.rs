//! Internal bridge between host `f64` assembly buffers and generic `numr` tensors.

use std::sync::atomic::AtomicBool;

use femr_core::FemrError;
use numr::algorithm::iterative::{CgOptions, IterativeSolvers, PreconditionerType};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::options::check_cancelled;
use crate::sparse::SparseCsrMatrix;

pub(crate) fn map_numr_err(err: numr::error::Error) -> FemrError {
    FemrError::SolverFailure(format!("numr error: {err}"))
}

pub(crate) fn check_float_dtype<R: Runtime<DType = DType>>(dtype: DType) -> Result<(), FemrError> {
    if !matches!(dtype, DType::F64 | DType::F32) || !R::computes_float_dtype(dtype) {
        return Err(FemrError::InvalidParameter(format!(
            "unsupported solver dtype {dtype:?} for runtime {}",
            R::name()
        )));
    }
    Ok(())
}

pub(crate) fn tensor_from_f64<R: Runtime<DType = DType>>(
    data: &[f64],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>, FemrError> {
    check_float_dtype::<R>(dtype)?;
    match dtype {
        DType::F64 => Tensor::<R>::from_slice(data, shape, device).map_err(map_numr_err),
        DType::F32 => {
            let f32_data: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            Tensor::<R>::from_slice(&f32_data, shape, device).map_err(map_numr_err)
        }
        other => Err(FemrError::InvalidParameter(format!(
            "unsupported solver dtype {other:?}"
        ))),
    }
}

pub(crate) fn tensor_to_f64<R: Runtime<DType = DType>>(
    tensor: &Tensor<R>,
) -> Result<Vec<f64>, FemrError> {
    let contig = tensor.contiguous().map_err(map_numr_err)?;
    match contig.dtype() {
        DType::F64 => contig.try_to_vec::<f64>().map_err(map_numr_err),
        DType::F32 => {
            let vals = contig.try_to_vec::<f32>().map_err(map_numr_err)?;
            Ok(vals.into_iter().map(f64::from).collect())
        }
        other => Err(FemrError::InvalidParameter(format!(
            "unexpected tensor dtype {other:?} returned by numr"
        ))),
    }
}

pub(crate) fn check_all_finite(values: &[f64], label: &str) -> Result<(), FemrError> {
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(FemrError::InvalidParameter(format!(
                "{label} contains non-finite value {v} at index {idx}"
            )));
        }
    }
    Ok(())
}

/// Maximum `f64` defect-correction steps after a reduced-precision dense solve.
const DENSE_REFINEMENT_STEPS: usize = 10;

/// Relative equilibrated residual `||b - A y|| / ||b||` that ends dense refinement.
const DENSE_REFINEMENT_RTOL: f64 = 1e-6;

/// Solves the Jacobi-equilibrated dense system `A_hat y = b_hat` (row-major `n x n`) in `dtype`.
///
/// For `F64` this is one direct solve. For `F32` the direct solve is followed by up to
/// [`DENSE_REFINEMENT_STEPS`] `f64` defect corrections, reusing a Cholesky factor of `A_hat`
/// when it exists and the dense solver otherwise, until the residual drops below
/// [`DENSE_REFINEMENT_RTOL`] `* b_norm`. `residual(y, r)` writes `b_hat - A_hat y` into `r` in
/// `f64` and returns its Euclidean norm.
pub(crate) fn solve_dense_equilibrated<R, F>(
    client: &R::Client,
    a_hat: &[f64],
    b_hat: &[f64],
    b_norm: f64,
    dtype: DType,
    cancel: Option<&AtomicBool>,
    mut residual: F,
) -> Result<Vec<f64>, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
    F: FnMut(&[f64], &mut [f64]) -> Result<f64, FemrError>,
{
    let n = b_hat.len();
    if a_hat.len() != n * n {
        return Err(FemrError::InvalidParameter(format!(
            "dense system dimension mismatch: A has {} entries, b has {n}",
            a_hat.len()
        )));
    }
    let device = client.device();
    let a_t = tensor_from_f64::<R>(a_hat, &[n, n], dtype, device)?;
    let b_t = tensor_from_f64::<R>(b_hat, &[n, 1], dtype, device)?;
    let a_contig = a_t.contiguous().map_err(map_numr_err)?;
    let x_t = client
        .solve(&a_contig, &b_t.contiguous().map_err(map_numr_err)?)
        .map_err(map_numr_err)?;
    let mut y = tensor_to_f64(&x_t)?;
    if dtype == DType::F64 {
        return Ok(y);
    }

    let chol_opt = match client.cholesky_decompose(&a_contig) {
        Ok(chol) => {
            let l = chol.l.contiguous().map_err(map_numr_err)?;
            let u = l
                .t()
                .map_err(map_numr_err)?
                .contiguous()
                .map_err(map_numr_err)?;
            Some((l, u))
        }
        Err(_) => None,
    };
    let mut r_hat = vec![0.0_f64; n];
    for _ in 0..DENSE_REFINEMENT_STEPS {
        check_cancelled(cancel)?;
        let r_norm = residual(&y, &mut r_hat)?;
        if !r_norm.is_finite() || r_norm <= DENSE_REFINEMENT_RTOL * b_norm {
            break;
        }
        let r_t = tensor_from_f64::<R>(&r_hat, &[n, 1], dtype, device)?;
        let r_c = r_t.contiguous().map_err(map_numr_err)?;
        let dy = if let Some((ref l, ref u)) = chol_opt {
            let z = client
                .solve_triangular_lower(l, &r_c, false)
                .map_err(map_numr_err)?;
            let dy_t = client
                .solve_triangular_upper(u, &z.contiguous().map_err(map_numr_err)?)
                .map_err(map_numr_err)?;
            tensor_to_f64(&dy_t)?
        } else {
            let dy_t = client.solve(&a_contig, &r_c).map_err(map_numr_err)?;
            tensor_to_f64(&dy_t)?
        };
        if dy.iter().any(|v| !v.is_finite()) {
            break;
        }
        for (yi, dyi) in y.iter_mut().zip(dy.iter()) {
            *yi += *dyi;
        }
    }
    Ok(y)
}

/// Solves the dense partitioned system `K_ff u_f = F_f - K_fc u_c` (row-major blocks).
///
/// `K_ff` is symmetrically scaled by `D = diag(|K_ii|)^-1/2` (unit scale where `K_ii` is zero
/// or non-finite), the scaled system is solved by [`solve_dense_equilibrated`] with `f64`
/// refinement for `F32`, and `u_f = D y`. The scaling keeps the inertia of `K_ff`, so tangent
/// stiffnesses that lose positive definiteness still reach the dense LU solve.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_partitioned_numr<R>(
    client: &R::Client,
    k_ff: &[f64],
    k_fc: &[f64],
    f_f: &[f64],
    u_c: &[f64],
    n_free: usize,
    n_constrained: usize,
    dtype: DType,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f64>, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    check_float_dtype::<R>(dtype)?;
    if n_free == 0 {
        return Ok(Vec::new());
    }
    if k_ff.len() != n_free * n_free || f_f.len() != n_free {
        return Err(FemrError::InvalidParameter(format!(
            "dense partitioned system mismatch: K_ff has {} entries, F_f has {}, n_free = {n_free}",
            k_ff.len(),
            f_f.len()
        )));
    }

    let mut rhs = f_f.to_vec();
    let has_prescribed = n_constrained > 0 && u_c.iter().any(|&v| v != 0.0);
    if has_prescribed {
        if k_fc.len() != n_free * n_constrained || u_c.len() != n_constrained {
            return Err(FemrError::InvalidParameter(format!(
                "prescribed displacement mismatch: K_fc has {} entries, u_c has {}, n_constrained = {n_constrained}",
                k_fc.len(),
                u_c.len()
            )));
        }
        for (rhs_i, row) in rhs.iter_mut().zip(k_fc.chunks_exact(n_constrained)) {
            let kfc_uc: f64 = row.iter().zip(u_c).map(|(&k, &u)| k * u).sum();
            *rhs_i -= kfc_uc;
        }
    }

    let inv_sqrt_d: Vec<f64> = (0..n_free)
        .map(|i| {
            let d = k_ff[i * n_free + i].abs();
            if d.is_finite() && d > 0.0 {
                d.sqrt().recip()
            } else {
                1.0
            }
        })
        .collect();
    let mut a_hat = Vec::with_capacity(n_free * n_free);
    for (row, &si) in k_ff.chunks_exact(n_free).zip(&inv_sqrt_d) {
        for (&k, &sj) in row.iter().zip(&inv_sqrt_d) {
            a_hat.push(si * k * sj);
        }
    }
    let b_hat: Vec<f64> = rhs.iter().zip(&inv_sqrt_d).map(|(&r, &s)| r * s).collect();
    let b_norm = b_hat.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !b_norm.is_finite() {
        return Err(FemrError::InvalidParameter(
            "equilibrated load vector contains non-finite entries".to_string(),
        ));
    }
    if b_norm == 0.0 {
        return Ok(vec![0.0_f64; n_free]);
    }

    let y = solve_dense_equilibrated::<R, _>(
        client,
        &a_hat,
        &b_hat,
        b_norm,
        dtype,
        cancel,
        |y, r_hat| Ok(dense_residual_into(&a_hat, &b_hat, y, r_hat)),
    )?;
    let u_f: Vec<f64> = y.iter().zip(&inv_sqrt_d).map(|(&yi, &s)| yi * s).collect();
    check_all_finite(&u_f, "displacement solution")?;
    Ok(u_f)
}

/// Writes `b - A y` for row-major square `A` into `r` and returns its Euclidean norm.
fn dense_residual_into(a: &[f64], b: &[f64], y: &[f64], r: &mut [f64]) -> f64 {
    let n = b.len();
    let mut r_sq = 0.0_f64;
    for ((r_i, row), &b_i) in r.iter_mut().zip(a.chunks_exact(n)).zip(b) {
        let ay: f64 = row.iter().zip(y).map(|(&a_ij, &y_j)| a_ij * y_j).sum();
        let diff = b_i - ay;
        *r_i = diff;
        r_sq += diff * diff;
    }
    r_sq.sqrt()
}

pub(crate) fn solve_partitioned_sparse_numr<R>(
    client: &R::Client,
    k_ff: &SparseCsrMatrix,
    k_fc: &SparseCsrMatrix,
    f_f: &[f64],
    u_c: &[f64],
    dtype: DType,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f64>, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: IterativeSolvers<R>,
{
    check_cancelled(cancel)?;
    check_float_dtype::<R>(dtype)?;
    let n_free = k_ff.nrows;
    if n_free == 0 {
        return Ok(Vec::new());
    }

    let mut rhs_f = f_f.to_vec();
    let has_prescribed = !u_c.is_empty() && u_c.iter().any(|&v| v != 0.0);
    if has_prescribed {
        let kfc_uc = k_fc.spmv(u_c)?;
        for (rhs_i, &k_i) in rhs_f.iter_mut().zip(kfc_uc.iter()) {
            *rhs_i -= k_i;
        }
    }

    let rhs_norm_sq: f64 = rhs_f.iter().map(|&v| v * v).sum();
    if rhs_norm_sq == 0.0 {
        return Ok(vec![0.0_f64; n_free]);
    }

    let diag = k_ff.diagonal()?;
    let mut inv_sqrt_diag = Vec::with_capacity(n_free);
    for (i, &d) in diag.iter().enumerate() {
        if !(d.is_finite() && d > 0.0) {
            return Err(FemrError::InvalidParameter(format!(
                "stiffness diagonal at free DOF {i} must be positive and finite for sparse CG, got {d}"
            )));
        }
        inv_sqrt_diag.push(d.sqrt().recip());
    }

    let k_scaled = k_ff.symmetric_scale(&inv_sqrt_diag)?;
    let rhs_scaled: Vec<f64> = rhs_f
        .iter()
        .zip(inv_sqrt_diag.iter())
        .map(|(&r, &s)| r * s)
        .collect();

    let device = client.device();
    let k_csr = k_scaled.to_numr_csr::<R>(dtype, device)?;
    let rhs_t = tensor_from_f64::<R>(&rhs_scaled, &[n_free], dtype, device)?;

    let (rtol, atol) = if dtype == DType::F32 {
        (1e-5, 1e-7)
    } else {
        (1e-12, 1e-15)
    };
    let max_iter = (n_free * 8).max(2000);

    check_cancelled(cancel)?;
    let ic0_opts = CgOptions {
        max_iter,
        rtol,
        atol,
        preconditioner: PreconditionerType::Ic0,
    };
    let cg_res = match client.cg(&k_csr, &rhs_t, None, ic0_opts) {
        Ok(res) if res.converged => res,
        _ => {
            check_cancelled(cancel)?;
            let jacobi_opts = CgOptions {
                max_iter,
                rtol,
                atol,
                preconditioner: PreconditionerType::Jacobi,
            };
            client
                .cg(&k_csr, &rhs_t, None, jacobi_opts)
                .map_err(map_numr_err)?
        }
    };
    check_cancelled(cancel)?;

    if !cg_res.converged {
        return Err(FemrError::SolverFailure(format!(
            "sparse CG solver failed to converge in {} iterations (residual_norm = {:.3e})",
            cg_res.iterations, cg_res.residual_norm
        )));
    }

    let y = tensor_to_f64(&cg_res.solution)?;
    let u_f: Vec<f64> = y
        .iter()
        .zip(inv_sqrt_diag.iter())
        .map(|(&yi, &s)| yi * s)
        .collect();
    check_all_finite(&u_f, "displacement solution")?;
    Ok(u_f)
}
