//! Internal bridge between host `f64` assembly buffers and generic `numr` tensors.

use std::sync::atomic::AtomicBool;

use femr_core::FemrError;
use numr::algorithm::iterative::{CgOptions, IterativeSolvers, PreconditionerType};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{BinaryOps, MatmulOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::options::check_cancelled;
use crate::sparse::SparseCsrMatrix;

pub(crate) fn map_numr_err(err: numr::error::Error) -> FemrError {
    FemrError::InvalidParameter(format!("numr error: {err}"))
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
) -> Result<Vec<f64>, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    check_float_dtype::<R>(dtype)?;
    if n_free == 0 {
        return Ok(Vec::new());
    }

    let device = client.device();
    let k_ff_t = tensor_from_f64::<R>(k_ff, &[n_free, n_free], dtype, device)?;
    let f_f_t = tensor_from_f64::<R>(f_f, &[n_free, 1], dtype, device)?;

    let has_prescribed = n_constrained > 0 && u_c.iter().any(|&v| v != 0.0);
    let rhs_t = if has_prescribed {
        let k_fc_t = tensor_from_f64::<R>(k_fc, &[n_free, n_constrained], dtype, device)?;
        let u_c_t = tensor_from_f64::<R>(u_c, &[n_constrained, 1], dtype, device)?;
        let kfc_uc = client
            .matmul(
                &k_fc_t.contiguous().map_err(map_numr_err)?,
                &u_c_t.contiguous().map_err(map_numr_err)?,
            )
            .map_err(map_numr_err)?;
        client.sub(&f_f_t, &kfc_uc).map_err(map_numr_err)?
    } else {
        f_f_t
    };

    let x_t = client
        .solve(
            &k_ff_t.contiguous().map_err(map_numr_err)?,
            &rhs_t.contiguous().map_err(map_numr_err)?,
        )
        .map_err(map_numr_err)?;

    let u_f = tensor_to_f64(&x_t)?;
    check_all_finite(&u_f, "displacement solution")?;
    Ok(u_f)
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
        return Err(FemrError::InvalidParameter(format!(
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
