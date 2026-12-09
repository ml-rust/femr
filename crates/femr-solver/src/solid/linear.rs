//! Symmetric positive definite sparse linear solves for solid systems on `numr`: Jacobi
//! equilibration, dense direct factorization for small systems, preconditioned conjugate
//! gradient, and `f64` defect-correction refinement for `F32` solves.

use std::sync::atomic::AtomicBool;

use femr_core::FemrError;
use numr::algorithm::iterative::{CgOptions, IterativeSolvers, PreconditionerType};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::sparse::CsrData;

use crate::options::check_cancelled;
use crate::solid::csr::{equilibrate_symmetric, matvec_into, to_dense};
use crate::sparse::{SPARSE_DOF_THRESHOLD, SparseCsrMatrix};
use crate::tensor_bridge::{
    check_all_finite, check_float_dtype, map_numr_err, tensor_from_f64, tensor_to_f64,
};

/// Preconditioner for sparse conjugate-gradient solid static solves.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SparsePreconditioner {
    /// Diagonal Jacobi inverse scaling (`M^-1 = diag(A)^-1`).
    #[default]
    Jacobi,
    /// Polynomial Chebyshev preconditioner using Gershgorin spectral bounds.
    Chebyshev,
    /// Algebraic multigrid (AMG) preconditioner.
    Amg,
}

impl SparsePreconditioner {
    pub(crate) const fn to_numr(self) -> PreconditionerType {
        match self {
            Self::Jacobi => PreconditionerType::Jacobi,
            Self::Chebyshev => PreconditionerType::Chebyshev,
            Self::Amg => PreconditionerType::Amg,
        }
    }
}

type EquilibratedSpd = (SparseCsrMatrix, Vec<f64>, Vec<f64>, f64);

fn prepare_equilibrated_spd(
    a_csr: &SparseCsrMatrix,
    rhs: &[f64],
) -> Result<Option<EquilibratedSpd>, FemrError> {
    let n = a_csr.nrows;
    if n == 0 {
        return Ok(None);
    }
    if a_csr.ncols != n || rhs.len() != n {
        return Err(FemrError::InvalidParameter(format!(
            "sparse linear system dimension mismatch: A={}x{}, b={}",
            a_csr.nrows,
            a_csr.ncols,
            rhs.len()
        )));
    }
    let (a_hat, inv_sqrt_d) = equilibrate_symmetric(a_csr)?;
    let b_hat: Vec<f64> = rhs
        .iter()
        .zip(inv_sqrt_d.iter())
        .map(|(&bi, &di)| bi * di)
        .collect();
    let b_norm = b_hat.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !b_norm.is_finite() {
        return Err(FemrError::InvalidParameter(
            "equilibrated right-hand side contains non-finite entries".to_string(),
        ));
    }
    if b_norm == 0.0 {
        return Ok(None);
    }
    Ok(Some((a_hat, inv_sqrt_d, b_hat, b_norm)))
}

fn residual_into(
    a_hat: &SparseCsrMatrix,
    b_hat: &[f64],
    y: &[f64],
    ay: &mut [f64],
    r_hat: &mut [f64],
) -> Result<f64, FemrError> {
    matvec_into(a_hat, y, ay)?;
    let mut r_sq = 0.0_f64;
    for ((r_slot, &bi), &ayi) in r_hat.iter_mut().zip(b_hat.iter()).zip(ay.iter()) {
        let diff = bi - ayi;
        *r_slot = diff;
        r_sq += diff * diff;
    }
    Ok(r_sq.sqrt())
}

/// Solves SPD `A x = b` with Jacobi equilibration, dense direct factorization for
/// `n <= SPARSE_DOF_THRESHOLD`, and `IC(0)`/Jacobi PCG with dense fallback otherwise.
pub(crate) fn solve_spd_auto<R>(
    client: &R::Client,
    a_csr: &SparseCsrMatrix,
    rhs: &[f64],
    dtype: DType,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f64>, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_cancelled(cancel)?;
    check_float_dtype::<R>(dtype)?;
    let n = a_csr.nrows;
    let Some((a_hat, inv_sqrt_d, b_hat, b_norm)) = prepare_equilibrated_spd(a_csr, rhs)? else {
        return Ok(vec![0.0_f64; n]);
    };

    let device = client.device();
    let mut y = if n <= SPARSE_DOF_THRESHOLD {
        let a_dense = to_dense(&a_hat);
        let a_t = tensor_from_f64::<R>(&a_dense, &[n, n], dtype, device)?;
        let b_t = tensor_from_f64::<R>(&b_hat, &[n, 1], dtype, device)?;
        let a_contig = a_t.contiguous().map_err(map_numr_err)?;
        let x_t = client
            .solve(&a_contig, &b_t.contiguous().map_err(map_numr_err)?)
            .map_err(map_numr_err)?;
        let mut y_init = tensor_to_f64(&x_t)?;

        if dtype != DType::F64 {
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
            let mut ay = vec![0.0_f64; n];
            let mut r_hat = vec![0.0_f64; n];
            for _ in 0..10 {
                check_cancelled(cancel)?;
                let r_norm = residual_into(&a_hat, &b_hat, &y_init, &mut ay, &mut r_hat)?;
                if !r_norm.is_finite() || r_norm <= 1e-6 * b_norm {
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
                for (yi, dyi) in y_init.iter_mut().zip(dy.iter()) {
                    *yi += *dyi;
                }
            }
        }
        y_init
    } else {
        let a_hat_csr = a_hat.to_numr_csr::<R>(dtype, device)?;
        let mut y_pcg = solve_pcg_fallback::<R>(client, &a_hat, &a_hat_csr, &b_hat, dtype, cancel)?;
        if dtype != DType::F64 {
            let mut ay = vec![0.0_f64; n];
            let mut r_hat = vec![0.0_f64; n];
            let mut r_scaled = vec![0.0_f64; n];
            let mut prev_r_norm = f64::INFINITY;
            for _ in 0..16 {
                check_cancelled(cancel)?;
                let r_norm = residual_into(&a_hat, &b_hat, &y_pcg, &mut ay, &mut r_hat)?;
                if !r_norm.is_finite() || r_norm <= 1e-6 * b_norm {
                    break;
                }
                if r_norm >= prev_r_norm * 0.99 {
                    break;
                }
                prev_r_norm = r_norm;
                let inv_r = r_norm.recip();
                for (dst, &src) in r_scaled.iter_mut().zip(r_hat.iter()) {
                    *dst = src * inv_r;
                }
                let dy_scaled =
                    solve_pcg_fallback::<R>(client, &a_hat, &a_hat_csr, &r_scaled, dtype, cancel)?;
                if dy_scaled.iter().any(|v| !v.is_finite()) {
                    break;
                }
                for (yi, &dyi) in y_pcg.iter_mut().zip(dy_scaled.iter()) {
                    *yi += r_norm * dyi;
                }
            }
        }
        y_pcg
    };

    check_all_finite(&y, "equilibrated solution")?;
    for (yi, &di) in y.iter_mut().zip(inv_sqrt_d.iter()) {
        *yi *= di;
    }
    check_all_finite(&y, "unscaled solution")?;
    Ok(y)
}

fn solve_pcg_fallback<R>(
    client: &R::Client,
    a_hat: &SparseCsrMatrix,
    a_hat_csr: &CsrData<R>,
    b_hat: &[f64],
    dtype: DType,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f64>, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_cancelled(cancel)?;
    let n = a_hat.nrows;
    let b_sq: f64 = b_hat.iter().map(|v| v * v).sum();
    if b_sq == 0.0 {
        return Ok(vec![0.0_f64; n]);
    }
    if !b_sq.is_finite() {
        return Err(FemrError::InvalidParameter(
            "CSR PCG received non-finite right-hand side norm".to_string(),
        ));
    }

    let device = client.device();
    let b_t = tensor_from_f64::<R>(b_hat, &[n], dtype, device)?;
    let (rtol, atol, max_iter) = match dtype {
        DType::F64 => (1e-11, 1e-15, (n * 3).clamp(1500, 12_000)),
        _ => (1e-3, 1e-7, n.clamp(400, 1500)),
    };

    let target_tol_sq = if dtype == DType::F64 { 1e-12 } else { 0.25 };
    let mut best_x: Option<Vec<f64>> = None;
    let mut best_res_sq = f64::INFINITY;
    let mut ap_host = vec![0.0_f64; n];

    for preconditioner in [PreconditionerType::Ic0, PreconditionerType::Jacobi] {
        check_cancelled(cancel)?;
        let opts = CgOptions {
            max_iter,
            rtol,
            atol,
            preconditioner,
        };
        let Ok(res) = client.cg(a_hat_csr, &b_t, None, opts) else {
            continue;
        };
        let x_host = tensor_to_f64(&res.solution)?;
        if x_host.iter().any(|v| !v.is_finite()) {
            continue;
        }
        matvec_into(a_hat, &x_host, &mut ap_host)?;
        let true_sq: f64 = b_hat
            .iter()
            .zip(ap_host.iter())
            .map(|(&bi, &axi)| (bi - axi) * (bi - axi))
            .sum();
        if res.converged && true_sq.is_finite() && true_sq <= b_sq * target_tol_sq {
            return Ok(x_host);
        }
        if true_sq.is_finite() && true_sq < best_res_sq {
            best_res_sq = true_sq;
            best_x = Some(x_host);
        }
    }

    if best_res_sq.is_finite()
        && best_res_sq <= b_sq * target_tol_sq
        && let Some(x_host) = best_x
    {
        return Ok(x_host);
    }

    if n <= 2_400 {
        let a_dense = to_dense(a_hat);
        let a_t = tensor_from_f64::<R>(&a_dense, &[n, n], dtype, device)?;
        let b_col = tensor_from_f64::<R>(b_hat, &[n, 1], dtype, device)?;
        let x_t = client
            .solve(
                &a_t.contiguous().map_err(map_numr_err)?,
                &b_col.contiguous().map_err(map_numr_err)?,
            )
            .map_err(map_numr_err)?;
        tensor_to_f64(&x_t)
    } else {
        Err(FemrError::InvalidParameter(format!(
            "CSR PCG failed to converge within {max_iter} iterations (rel_res={:.3e})",
            (best_res_sq / b_sq.max(1e-30)).sqrt()
        )))
    }
}

/// Solves SPD `A x = b` with Jacobi equilibration and `numr` preconditioned conjugate gradient
/// using an explicit preconditioner, relative tolerance, and iteration cap.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_spd_preconditioned<R>(
    client: &R::Client,
    a_csr: &SparseCsrMatrix,
    rhs: &[f64],
    preconditioner: PreconditionerType,
    tolerance: f64,
    max_iterations: usize,
    dtype: DType,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f64>, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_cancelled(cancel)?;
    check_float_dtype::<R>(dtype)?;
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(FemrError::InvalidParameter(format!(
            "solver tolerance must be finite and > 0, got {tolerance}"
        )));
    }
    if max_iterations == 0 {
        return Err(FemrError::InvalidParameter(
            "solver max_iterations must be >= 1".to_string(),
        ));
    }

    let n = a_csr.nrows;
    let Some((a_hat, inv_sqrt_d, b_hat, b_norm)) = prepare_equilibrated_spd(a_csr, rhs)? else {
        return Ok(vec![0.0_f64; n]);
    };

    check_cancelled(cancel)?;
    let device = client.device();
    let a_hat_csr = a_hat.to_numr_csr::<R>(dtype, device)?;
    let b_t = tensor_from_f64::<R>(&b_hat, &[n], dtype, device)?;
    let cg_rtol = if dtype == DType::F64 {
        tolerance
    } else {
        tolerance.max(1e-4)
    };
    let opts = CgOptions {
        max_iter: max_iterations,
        rtol: cg_rtol,
        atol: cg_rtol * 1e-4,
        preconditioner,
    };
    check_cancelled(cancel)?;
    let res = client
        .cg(&a_hat_csr, &b_t, None, opts.clone())
        .map_err(map_numr_err)?;
    check_cancelled(cancel)?;
    let mut y = tensor_to_f64(&res.solution)?;
    check_all_finite(&y, "preconditioned CG solution")?;

    let mut ay = vec![0.0_f64; n];
    if dtype != DType::F64 {
        let mut r_hat = vec![0.0_f64; n];
        let mut r_scaled = vec![0.0_f64; n];
        let mut prev_r_norm = f64::INFINITY;
        for _ in 0..16 {
            check_cancelled(cancel)?;
            let r_norm = residual_into(&a_hat, &b_hat, &y, &mut ay, &mut r_hat)?;
            if !r_norm.is_finite() || r_norm <= tolerance.max(1e-6) * b_norm {
                break;
            }
            if r_norm >= prev_r_norm * 0.99 {
                break;
            }
            prev_r_norm = r_norm;
            let inv_r = r_norm.recip();
            for (dst, &src) in r_scaled.iter_mut().zip(r_hat.iter()) {
                *dst = src * inv_r;
            }
            let r_t = tensor_from_f64::<R>(&r_scaled, &[n], dtype, device)?;
            let Ok(dy_res) = client.cg(&a_hat_csr, &r_t, None, opts.clone()) else {
                break;
            };
            let dy_scaled = tensor_to_f64(&dy_res.solution)?;
            if dy_scaled.iter().any(|v| !v.is_finite()) {
                break;
            }
            for (yi, &dyi) in y.iter_mut().zip(dy_scaled.iter()) {
                *yi += r_norm * dyi;
            }
        }
    }

    matvec_into(&a_hat, &y, &mut ay)?;
    let rel_res = b_hat
        .iter()
        .zip(ay.iter())
        .map(|(&bi, &ayi)| (bi - ayi) * (bi - ayi))
        .sum::<f64>()
        .sqrt()
        / b_norm;
    let check_tol = if dtype == DType::F64 {
        tolerance * 10.0
    } else {
        tolerance.max(1e-4) * 10.0
    };
    if !res.converged && (!rel_res.is_finite() || rel_res > check_tol) {
        return Err(FemrError::InvalidParameter(format!(
            "preconditioned CG ({preconditioner:?}) failed to converge in {max_iterations} iterations (rel_res={rel_res:.3e}, tol={tolerance:.3e})"
        )));
    }

    for (yi, &di) in y.iter_mut().zip(inv_sqrt_d.iter()) {
        *yi *= di;
    }
    check_all_finite(&y, "unscaled preconditioned CG solution")?;
    Ok(y)
}
