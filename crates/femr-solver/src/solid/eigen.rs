//! Natural-frequency modal analysis and linearized eigenvalue buckling on tetrahedral meshes:
//! dense Cholesky reduction for small systems and shift-invert sparse generalized Lanczos on
//! `numr` otherwise.

use std::f64::consts::PI;

use femr_core::FemrError;
use numr::algorithm::iterative::{
    CgOptions, IterativeSolvers, PreconditionerType, SparseEigOptions, WhichEigenvalues,
};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{BinaryOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::options::{SolveOptions, check_cancelled};
use crate::solid::assembly::{
    assemble_geometric_stiffness, assemble_loads, assemble_mass, assemble_stiffness,
};
use crate::solid::csr::{
    equilibrate_symmetric, global_to_free_map, matvec_into, principal_submatrix, scaled, to_dense,
};
use crate::solid::linear::solve_spd_auto;
use crate::solid::problem::{
    TetStructuralProblem, check_rigid_body_restraint, collect_support_maps, partition_dofs,
    validate_mesh,
};
use crate::solid::static_solve::solve_partitioned;
use crate::sparse::SPARSE_DOF_THRESHOLD;
use crate::tensor_bridge::{
    check_all_finite, check_float_dtype, map_numr_err, tensor_from_f64, tensor_to_f64,
};

/// Undamped natural vibration modes sorted by ascending frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct TetModalSolution {
    /// Natural frequencies `f_i = omega_i / (2 pi)` in Hz.
    pub frequencies_hz: Vec<f64>,
    /// Mass-normalized nodal mode shapes `[ux, uy, uz]` per mode.
    pub mode_shapes: Vec<Vec<[f64; 3]>>,
}

/// Linearized buckling load multipliers of the applied reference loads.
#[derive(Debug, Clone, PartialEq)]
pub struct TetBucklingSolution {
    /// Lowest positive critical load factors `lambda_i` sorted ascending.
    pub load_factors: Vec<f64>,
}

fn cholesky_reduce_symmetric<R>(
    client: &R::Client,
    metric_t: &Tensor<R>,
    rhs_t: &Tensor<R>,
) -> Result<(Tensor<R>, Tensor<R>), FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let chol = client
        .cholesky_decompose(&metric_t.contiguous().map_err(map_numr_err)?)
        .map_err(map_numr_err)?;
    let l = chol.l.contiguous().map_err(map_numr_err)?;
    let x = client
        .solve_triangular_lower(&l, &rhs_t.contiguous().map_err(map_numr_err)?, false)
        .map_err(map_numr_err)?;
    let x_t = x
        .t()
        .map_err(map_numr_err)?
        .contiguous()
        .map_err(map_numr_err)?;
    let z = client
        .solve_triangular_lower(&l, &x_t, false)
        .map_err(map_numr_err)?;
    let a = z
        .t()
        .map_err(map_numr_err)?
        .contiguous()
        .map_err(map_numr_err)?;
    let a_t = a
        .t()
        .map_err(map_numr_err)?
        .contiguous()
        .map_err(map_numr_err)?;
    let sum = client.add(&a, &a_t).map_err(map_numr_err)?;
    let a_sym = client.mul_scalar(&sum, 0.5).map_err(map_numr_err)?;
    Ok((l, a_sym))
}

/// Solves undamped natural frequencies and mass-normalized mode shapes `K phi = omega^2 M phi`
/// of a tetrahedral problem (loads are ignored).
///
/// Uses dense Cholesky reduction for `n_free <= SPARSE_DOF_THRESHOLD` and shift-invert sparse
/// generalized Lanczos otherwise.
pub fn solve_tet_modal<R>(
    client: &R::Client,
    problem: &TetStructuralProblem<'_>,
    num_modes: usize,
    dtype: DType,
    options: &SolveOptions,
) -> Result<TetModalSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = options.cancel.as_deref();
    check_cancelled(cancel)?;
    check_float_dtype::<R>(dtype)?;
    if num_modes == 0 {
        return Err(FemrError::InvalidParameter(
            "num_modes must be >= 1".to_string(),
        ));
    }
    let mesh = problem.mesh;
    validate_mesh(mesh)?;
    check_rigid_body_restraint(mesh, problem.supports)?;
    let mats = problem.materials.resolve(mesh.elements.len())?;
    if mats.all().iter().any(|m| m.density_kg_m3 <= 0.0) {
        return Err(FemrError::InvalidParameter(
            "modal analysis requires positive material density_kg_m3".to_string(),
        ));
    }

    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let k_global = assemble_stiffness(mesh, &mats, cancel)?;
    let m_global = assemble_mass(mesh, &mats, cancel)?;
    check_cancelled(cancel)?;

    let (fixed, prescribed) = collect_support_maps(n_nodes, problem.supports)?;
    let (free, _, _) = partition_dofs(&fixed, &prescribed);
    let nf = free.len();
    if nf == 0 {
        return Err(FemrError::InvalidParameter(
            "modal model has zero free degrees of freedom".to_string(),
        ));
    }

    let g2f = global_to_free_map(n_dof, &free)?;
    let k_ff_csr = principal_submatrix(&k_global, &free, &g2f);
    let m_ff_csr = principal_submatrix(&m_global, &free, &g2f);

    let k_scale = k_ff_csr
        .diagonal()?
        .into_iter()
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    let m_scale = m_ff_csr
        .diagonal()?
        .into_iter()
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    if k_scale <= 0.0 || m_scale <= 0.0 {
        return Err(FemrError::InvalidParameter(
            "zero diagonal scale in modal matrices".to_string(),
        ));
    }

    let device = client.device();
    let (eig_vals, phi_data, n_cols, eig_scale) = if nf <= SPARSE_DOF_THRESHOLD {
        let k_ff = to_dense(&k_ff_csr);
        let m_ff = to_dense(&m_ff_csr);
        let k_t = tensor_from_f64::<R>(&k_ff, &[nf, nf], dtype, device)?;
        let m_t = tensor_from_f64::<R>(&m_ff, &[nf, nf], dtype, device)?;
        let k_hat = client
            .div_scalar(&k_t.contiguous().map_err(map_numr_err)?, k_scale)
            .map_err(map_numr_err)?;
        let m_hat = client
            .div_scalar(&m_t.contiguous().map_err(map_numr_err)?, m_scale)
            .map_err(map_numr_err)?;

        let (l, a_sym) = cholesky_reduce_symmetric::<R>(client, &m_hat, &k_hat)?;
        let eig = client
            .eig_decompose_symmetric(&a_sym.contiguous().map_err(map_numr_err)?)
            .map_err(map_numr_err)?;
        let u_upper = l
            .t()
            .map_err(map_numr_err)?
            .contiguous()
            .map_err(map_numr_err)?;
        let phi_t = client
            .solve_triangular_upper(
                &u_upper,
                &eig.eigenvectors.contiguous().map_err(map_numr_err)?,
            )
            .map_err(map_numr_err)?;
        (
            tensor_to_f64(&eig.eigenvalues)?,
            tensor_to_f64(&phi_t)?,
            nf,
            k_scale / m_scale,
        )
    } else {
        // Symmetric (Jacobi) equilibration of K to unit diagonal, applied congruently to M,
        // keeps the shift-invert inner solves well conditioned on stiff/soft mixed meshes.
        let k_req = num_modes.min(nf);
        let (k_eq_csr, inv_sqrt_d) = equilibrate_symmetric(&k_ff_csr)?;
        let m_eq_csr = m_ff_csr.symmetric_scale(&inv_sqrt_d)?;
        let m_eq_scale = m_eq_csr
            .diagonal()?
            .into_iter()
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        if !m_eq_scale.is_finite() || m_eq_scale <= 0.0 {
            return Err(FemrError::InvalidParameter(
                "zero diagonal scale in equilibrated modal mass matrix".to_string(),
            ));
        }
        let k_hat_csr = k_eq_csr.to_numr_csr::<R>(dtype, device)?;
        let m_hat_csr = scaled(&m_eq_csr, m_eq_scale.recip()).to_numr_csr::<R>(dtype, device)?;
        let opts = SparseEigOptions {
            max_iter: 200,
            tol: if dtype == DType::F64 { 1e-6 } else { 1e-5 },
            which: WhichEigenvalues::SmallestReal,
            ncv: Some((2 * k_req + 8).min(nf)),
        };
        let eig = client
            .sparse_eig_generalized_symmetric(&k_hat_csr, &m_hat_csr, k_req, 0.0, opts)
            .map_err(map_numr_err)?;
        let vals = tensor_to_f64(&eig.eigenvalues)?;
        let mut vecs = tensor_to_f64(&eig.eigenvectors)?;
        let cols = vals.len();
        if cols > 0 {
            // Undo the congruence: phi = D * phi_hat.
            for (row, &di) in vecs.chunks_exact_mut(cols).zip(inv_sqrt_d.iter()) {
                for v in row {
                    *v *= di;
                }
            }
        }
        (vals, vecs, cols, m_eq_scale.recip())
    };
    check_all_finite(&eig_vals, "modal eigenvalues")?;
    check_all_finite(&phi_data, "modal eigenvectors")?;

    let mut pairs: Vec<(usize, f64)> = eig_vals
        .iter()
        .enumerate()
        .filter_map(|(col, &v)| {
            let lambda = v * eig_scale;
            (lambda.is_finite() && lambda > 0.0).then_some((col, lambda))
        })
        .collect();
    if pairs.is_empty() {
        return Err(FemrError::SolverFailure(
            "modal analysis found no positive eigenvalues".to_string(),
        ));
    }
    pairs.sort_by(|a, b| a.1.total_cmp(&b.1));

    let keep = pairs.len().min(num_modes);
    let mut frequencies_hz = Vec::with_capacity(keep);
    let mut mode_shapes = Vec::with_capacity(keep);
    let mut m_phi = vec![0.0_f64; nf];
    let mut phi_f = vec![0.0_f64; nf];
    for &(col, lambda) in pairs.iter().take(keep) {
        for (row, dst) in phi_f.iter_mut().enumerate() {
            *dst = phi_data[row * n_cols + col];
        }
        matvec_into(&m_ff_csr, &phi_f, &mut m_phi)?;
        let m_norm: f64 = phi_f.iter().zip(m_phi.iter()).map(|(&a, &b)| a * b).sum();
        if m_norm.is_finite() && m_norm > 0.0 {
            let inv_s = m_norm.sqrt().recip();
            for v in &mut phi_f {
                *v *= inv_s;
            }
        }
        let mut shape = vec![[0.0_f64; 3]; n_nodes];
        for (f_idx, &g_dof) in free.iter().enumerate() {
            shape[g_dof / 3][g_dof % 3] = phi_f[f_idx];
        }
        frequencies_hz.push(lambda.sqrt() / (2.0 * PI));
        mode_shapes.push(shape);
    }

    Ok(TetModalSolution {
        frequencies_hz,
        mode_shapes,
    })
}

/// Solves linearized buckling `(K + lambda K_g) phi = 0` of a tetrahedral problem under its
/// applied reference loads, returning the lowest positive compressive load factors.
///
/// The pre-buckling state is a linear static solve; small systems use dense Cholesky reduction
/// and larger systems use shift-invert sparse generalized Lanczos with a spectral shift from
/// conjugate-gradient power iteration.
pub fn solve_tet_buckling<R>(
    client: &R::Client,
    problem: &TetStructuralProblem<'_>,
    num_modes: usize,
    dtype: DType,
    options: &SolveOptions,
) -> Result<TetBucklingSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = options.cancel.as_deref();
    check_cancelled(cancel)?;
    check_float_dtype::<R>(dtype)?;
    if num_modes == 0 {
        return Err(FemrError::InvalidParameter(
            "num_modes must be >= 1".to_string(),
        ));
    }
    let mesh = problem.mesh;
    validate_mesh(mesh)?;
    check_rigid_body_restraint(mesh, problem.supports)?;
    let mats = problem.materials.resolve(mesh.elements.len())?;

    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let k_global = assemble_stiffness(mesh, &mats, cancel)?;
    check_cancelled(cancel)?;
    let f_global = assemble_loads(mesh, problem.nodal_loads, problem.tractions)?;

    let (fixed, prescribed) = collect_support_maps(n_nodes, problem.supports)?;
    let (free, cons, u_c) = partition_dofs(&fixed, &prescribed);
    let nf = free.len();
    if nf == 0 {
        return Err(FemrError::InvalidParameter(
            "buckling model has zero free degrees of freedom".to_string(),
        ));
    }

    let (full_u, _) = solve_partitioned(
        &k_global,
        &f_global,
        &free,
        &cons,
        &u_c,
        n_dof,
        cancel,
        |k_ff, rhs| solve_spd_auto::<R>(client, k_ff, rhs, dtype, cancel),
    )?;
    check_cancelled(cancel)?;
    let k_g_global = assemble_geometric_stiffness(mesh, &mats, &full_u, cancel)?;
    check_cancelled(cancel)?;

    let g2f = global_to_free_map(n_dof, &free)?;
    let k_ff_csr = principal_submatrix(&k_global, &free, &g2f);
    let kg_ff_csr = principal_submatrix(&k_g_global, &free, &g2f);

    let mut factors = if nf <= SPARSE_DOF_THRESHOLD {
        dense_buckling_factors::<R>(client, &k_ff_csr, &kg_ff_csr, dtype)?
    } else {
        sparse_buckling_factors::<R>(client, &k_ff_csr, &kg_ff_csr, num_modes, dtype, options)?
    };

    if factors.is_empty() {
        return Err(FemrError::SolverFailure(
            "no positive compressive buckling load factors found under applied loads".to_string(),
        ));
    }
    factors.sort_by(f64::total_cmp);
    factors.truncate(num_modes);
    Ok(TetBucklingSolution {
        load_factors: factors,
    })
}

fn dense_buckling_factors<R>(
    client: &R::Client,
    k_ff_csr: &crate::sparse::SparseCsrMatrix,
    kg_ff_csr: &crate::sparse::SparseCsrMatrix,
    dtype: DType,
) -> Result<Vec<f64>, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let nf = k_ff_csr.nrows;
    let device = client.device();
    let k_ff = to_dense(k_ff_csr);
    let neg_kg_ff: Vec<f64> = to_dense(kg_ff_csr).into_iter().map(|v| -v).collect();

    let mut inv_sqrt_d = Vec::with_capacity(nf);
    for i in 0..nf {
        let diag = k_ff[i * nf + i];
        if !diag.is_finite() || diag <= 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "non-positive stiffness diagonal {diag} in buckling analysis"
            )));
        }
        inv_sqrt_d.push(diag.sqrt().recip());
    }

    let mut k_hat_v = vec![0.0_f64; nf * nf];
    let mut b_hat_v = vec![0.0_f64; nf * nf];
    for (i, &di) in inv_sqrt_d.iter().enumerate() {
        let row = i * nf;
        for (j, &dj) in inv_sqrt_d.iter().enumerate() {
            let s = di * dj;
            k_hat_v[row + j] = k_ff[row + j] * s;
            b_hat_v[row + j] = neg_kg_ff[row + j] * s;
        }
    }

    let k_hat_t = tensor_from_f64::<R>(&k_hat_v, &[nf, nf], dtype, device)?;
    let b_hat_t = tensor_from_f64::<R>(&b_hat_v, &[nf, nf], dtype, device)?;
    let (_, a_sym) = cholesky_reduce_symmetric::<R>(client, &k_hat_t, &b_hat_t)?;

    let a_vals = tensor_to_f64(&a_sym)?;
    let a_scale = a_vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if !a_scale.is_finite() || a_scale <= 0.0 {
        return Err(FemrError::InvalidParameter(
            "geometric stiffness matrix is zero under applied reference loads".to_string(),
        ));
    }
    let a_scaled = client
        .div_scalar(&a_sym.contiguous().map_err(map_numr_err)?, a_scale)
        .map_err(map_numr_err)?;
    let eig = client
        .eig_decompose_symmetric(&a_scaled.contiguous().map_err(map_numr_err)?)
        .map_err(map_numr_err)?;
    let mu_scaled = tensor_to_f64(&eig.eigenvalues)?;
    check_all_finite(&mu_scaled, "buckling eigenvalues")?;

    Ok(mu_scaled
        .into_iter()
        .filter_map(|v| {
            let mu = v * a_scale;
            (mu.is_finite() && mu > 1e-12).then_some(mu.recip())
        })
        .collect())
}

fn sparse_buckling_factors<R>(
    client: &R::Client,
    k_ff_csr: &crate::sparse::SparseCsrMatrix,
    kg_ff_csr: &crate::sparse::SparseCsrMatrix,
    num_modes: usize,
    dtype: DType,
    options: &SolveOptions,
) -> Result<Vec<f64>, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = options.cancel.as_deref();
    let nf = k_ff_csr.nrows;
    let device = client.device();
    let (k_hat_host, inv_sqrt_d) = equilibrate_symmetric(k_ff_csr)?;
    let kg_hat_host = kg_ff_csr.symmetric_scale(&inv_sqrt_d)?;
    let kg_scale = kg_hat_host
        .values
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    if !kg_scale.is_finite() || kg_scale <= 0.0 {
        return Err(FemrError::InvalidParameter(
            "geometric stiffness matrix is zero under applied reference loads".to_string(),
        ));
    }
    let kg_scaled_host = scaled(&kg_hat_host, kg_scale.recip());
    let k_hat_csr = k_hat_host.to_numr_csr::<R>(dtype, device)?;
    let kg_scaled_csr = kg_scaled_host.to_numr_csr::<R>(dtype, device)?;

    // Estimate the dominant spectral radius of K_hat^-1 (-K_g_scaled) with 5 CG power steps so
    // that K_g_scaled - sigma K_hat is SPD and the shift lands on the lowest positive factors.
    let mut v: Vec<f64> = (0..nf)
        .map(|i| (((i.wrapping_mul(17) + 3) % 11) as f64) - 5.0)
        .collect();
    let v_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
    for x in &mut v {
        *x /= v_norm;
    }
    let mut w = vec![0.0_f64; nf];
    let mut mu_est = 1.0_f64;
    let est_cg_opts = CgOptions {
        max_iter: nf.clamp(200, 1500),
        rtol: 1e-4,
        atol: 1e-10,
        preconditioner: PreconditionerType::Ic0,
    };
    for _ in 0..5 {
        check_cancelled(cancel)?;
        matvec_into(&kg_scaled_host, &v, &mut w)?;
        for x in &mut w {
            *x = -*x;
        }
        let w_norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !w_norm.is_finite() || w_norm <= 1e-30 {
            break;
        }
        let w_t = tensor_from_f64::<R>(&w, &[nf], dtype, device)?;
        let cg_res = client
            .cg(&k_hat_csr, &w_t, None, est_cg_opts.clone())
            .or_else(|_| {
                client.cg(
                    &k_hat_csr,
                    &w_t,
                    None,
                    CgOptions {
                        preconditioner: PreconditionerType::Jacobi,
                        ..est_cg_opts.clone()
                    },
                )
            })
            .map_err(map_numr_err)?;
        let mut z = tensor_to_f64(&cg_res.solution)?;
        let z_norm = z.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !z_norm.is_finite() || z_norm <= 1e-30 {
            break;
        }
        mu_est = z_norm;
        let inv_z = z_norm.recip();
        for x in &mut z {
            *x *= inv_z;
        }
        v = z;
    }

    let sigma = -(1.5 * mu_est).max(1.0);
    let k_req = num_modes.min(nf);
    let opts = SparseEigOptions {
        max_iter: 200,
        tol: if dtype == DType::F64 { 1e-10 } else { 1e-5 },
        which: WhichEigenvalues::SmallestReal,
        ncv: Some((2 * k_req + 8).min(nf)),
    };
    let eig = client
        .sparse_eig_generalized_symmetric(&kg_scaled_csr, &k_hat_csr, k_req, sigma, opts)
        .map_err(map_numr_err)?;
    let nu_vals = tensor_to_f64(&eig.eigenvalues)?;
    check_all_finite(&nu_vals, "buckling eigenvalues")?;

    Ok(nu_vals
        .into_iter()
        .filter_map(|nu| {
            let mu = -nu * kg_scale;
            (mu.is_finite() && mu > 1e-12).then_some(mu.recip())
        })
        .collect())
}
