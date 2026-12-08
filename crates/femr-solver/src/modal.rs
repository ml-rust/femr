//! Generalized eigenproblem modal solver (`K_ff phi = omega^2 M_ff phi`) on `numr::Runtime`.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use femr_core::{FemrError, NodeId, StructuralModel};
use numr::algorithm::iterative::{IterativeSolvers, SparseEigOptions, WhichEigenvalues};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{BinaryOps, MatmulOps, ScalarOps, TensorOps};
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::assembly::{
    GlobalDofMap, MassFormulation, assemble_mass, assemble_mass_csr, assemble_stiffness,
    assemble_stiffness_csr,
};
use crate::options::SolveOptions;
use crate::sparse::{SPARSE_DOF_THRESHOLD, SparseCsrMatrix};
use crate::tensor_bridge::{
    check_all_finite, check_float_dtype, map_numr_err, tensor_from_f64, tensor_to_f64,
};

/// Configuration for generalized modal eigenvalue analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModalConfig {
    /// Floating-point precision on `numr::Runtime` (`DType::F64` or `DType::F32`).
    pub dtype: DType,
    /// Maximum number of lowest positive-frequency modes to return (`>= 1`).
    pub num_modes: usize,
    /// Mass matrix discretization formulation.
    pub mass_formulation: MassFormulation,
}

impl Default for ModalConfig {
    fn default() -> Self {
        Self {
            dtype: DType::F64,
            num_modes: 6,
            mass_formulation: MassFormulation::Consistent,
        }
    }
}

/// Single structural natural vibration mode shape, frequency metrics, and modal mass participation.
#[derive(Debug, Clone, PartialEq)]
pub struct ModeShape {
    /// Zero-based index of the mode in ascending frequency order.
    pub mode_index: usize,
    /// Natural frequency `f = omega / (2 pi)` in Hz.
    pub frequency_hz: f64,
    /// Natural vibration period `T = 1 / f` in seconds.
    pub period_s: f64,
    /// Circular natural frequency `omega = sqrt(lambda)` in rad/s.
    pub omega_rad_s: f64,
    /// Mass-normalized mode shape (`phi^T M phi = 1.0`) keyed by [`NodeId`].
    pub displacements: BTreeMap<NodeId, [f64; 6]>,
    /// Modal participation factors `Gamma_d = phi^T M r_d` for `[ux, uy, uz, rx, ry, rz]`.
    pub participation_factors: [f64; 6],
    /// Effective modal mass `M_eff,d = Gamma_d^2` for `[ux, uy, uz, rx, ry, rz]` (`kg` or `kg*m^2`).
    pub effective_mass: [f64; 6],
    /// Modal mass participation ratio `M_eff,d / M_total,d` in `[0, 1]` for `[ux, uy, uz, rx, ry, rz]`.
    pub mass_participation_ratio: [f64; 6],
}

/// Collection of structural vibration modes sorted ascending by natural frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct ModalSolution {
    /// Vibration modes ordered from lowest to highest [`ModeShape::frequency_hz`].
    pub modes: Vec<ModeShape>,
    /// Total active free-DOF generalized mass `r_d^T M_ff r_d` for `[ux, uy, uz, rx, ry, rz]`.
    pub total_free_mass: [f64; 6],
    /// Cumulative modal mass participation ratio summed across all returned modes for `[ux, uy, uz, rx, ry, rz]`.
    pub cumulative_mass_participation: [f64; 6],
}

/// Solves the generalized symmetric eigenproblem `K_ff phi = omega^2 M_ff phi` on `client`.
///
/// Models with `n_dof <= SPARSE_DOF_THRESHOLD` use Cholesky reduction `M = L L^T` and symmetric
/// Jacobi eigendecomposition. Models with `n_dof > SPARSE_DOF_THRESHOLD` automatically route
/// through sparse CSR assembly and shift-invert generalized Lanczos
/// (`IterativeSolvers::sparse_eig_generalized_symmetric`) with zero dense `O(n_dof^2)` allocation.
pub fn solve_modal<R>(
    client: &R::Client,
    model: &StructuralModel,
    config: &ModalConfig,
) -> Result<ModalSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_modal_with_options::<R>(client, model, config, &SolveOptions::default())
}

/// Solves the generalized symmetric eigenproblem `K_ff phi = omega^2 M_ff phi` on `client`
/// with runtime [`SolveOptions`] (including cooperative cancellation).
pub fn solve_modal_with_options<R>(
    client: &R::Client,
    model: &StructuralModel,
    config: &ModalConfig,
    options: &SolveOptions,
) -> Result<ModalSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let dof_map = validate_modal_inputs::<R>(model, config, options)?;
    let free = dof_map.free_dofs();
    let n_free = free.len();

    if dof_map.n_dof() > SPARSE_DOF_THRESHOLD {
        return solve_modal_sparse_inner::<R>(client, model, &dof_map, config, options);
    }

    let k_global = assemble_stiffness(model, &dof_map)?;
    options.check_cancelled()?;
    let m_global = assemble_mass(model, &dof_map, config.mass_formulation)?;
    options.check_cancelled()?;
    let k_ff = dof_map.extract_submatrix(&k_global, free, free)?;
    let m_ff = dof_map.extract_submatrix(&m_global, free, free)?;

    let (m_idx, s_idx) = partition_mass_dofs(&m_ff, n_free)?;
    let n_m = m_idx.len();
    let device = client.device();

    let (k_red_t, m_red_t, cond_t) = if s_idx.is_empty() {
        let k_t = tensor_from_f64::<R>(&k_ff, &[n_free, n_free], config.dtype, device)?;
        let m_t = tensor_from_f64::<R>(&m_ff, &[n_free, n_free], config.dtype, device)?;
        (k_t, m_t, None)
    } else {
        condense_massless_dofs::<R>(client, &k_ff, &m_ff, n_free, &m_idx, &s_idx, config.dtype)?
    };

    let chol = client
        .cholesky_decompose(&m_red_t.contiguous().map_err(map_numr_err)?)
        .map_err(map_numr_err)?;
    let l = chol.l.contiguous().map_err(map_numr_err)?;

    let x = client
        .solve_triangular_lower(&l, &k_red_t.contiguous().map_err(map_numr_err)?, false)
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
    let z_contig = z.contiguous().map_err(map_numr_err)?;
    let a_sym = client
        .mul_scalar(&client.add(&a, &z_contig).map_err(map_numr_err)?, 0.5)
        .map_err(map_numr_err)?;

    let a_vals = tensor_to_f64(&a_sym)?;
    check_all_finite(&a_vals, "reduced modal matrix")?;
    let scale = a_vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale <= 0.0 {
        return Err(FemrError::InvalidParameter(
            "reduced stiffness matrix has zero norm; check structural boundary conditions"
                .to_string(),
        ));
    }

    options.check_cancelled()?;
    let a_scaled = client
        .div_scalar(&a_sym.contiguous().map_err(map_numr_err)?, scale)
        .map_err(map_numr_err)?;
    let eig = client
        .eig_decompose_symmetric(&a_scaled.contiguous().map_err(map_numr_err)?)
        .map_err(map_numr_err)?;
    options.check_cancelled()?;

    let u_upper = l
        .t()
        .map_err(map_numr_err)?
        .contiguous()
        .map_err(map_numr_err)?;
    let phi_m_t = client
        .solve_triangular_upper(
            &u_upper,
            &eig.eigenvectors.contiguous().map_err(map_numr_err)?,
        )
        .map_err(map_numr_err)?;

    let eig_vals_scaled = tensor_to_f64(&eig.eigenvalues)?;
    check_all_finite(&eig_vals_scaled, "modal eigenvalues")?;
    let phi_m_data = tensor_to_f64(&phi_m_t)?;
    check_all_finite(&phi_m_data, "modal eigenvectors")?;

    let phi_s_data = match cond_t {
        Some(cond) => {
            let phi_s_t = client
                .matmul(&cond, &phi_m_t.contiguous().map_err(map_numr_err)?)
                .map_err(map_numr_err)?;
            let vec = tensor_to_f64(&phi_s_t)?;
            check_all_finite(&vec, "condensed eigenvectors")?;
            Some(vec)
        }
        None => None,
    };

    let positive_pairs = select_positive_modes(&eig_vals_scaled, |val| val * scale)?;
    let keep = positive_pairs.len().min(config.num_modes);

    let (m_r, total_free_mass) = build_rigid_body_mass_products(model, &dof_map, &m_ff, free)?;
    let mut cumulative_mass_participation = [0.0_f64; 6];

    let zeros_c = vec![0.0_f64; dof_map.n_constrained()];
    let mut modes = Vec::with_capacity(keep);

    for (mode_index, &(col_idx, lambda)) in positive_pairs.iter().take(keep).enumerate() {
        options.check_cancelled()?;
        let mut phi_free = vec![0.0_f64; n_free];
        for (row, &free_idx) in m_idx.iter().enumerate() {
            phi_free[free_idx] = phi_m_data[row * n_m + col_idx];
        }
        if let Some(ref s_data) = phi_s_data {
            for (row, &free_idx) in s_idx.iter().enumerate() {
                phi_free[free_idx] = s_data[row * n_m + col_idx];
            }
        }

        let gen_mass = quadratic_form(&m_ff, &phi_free, n_free);
        modes.push(build_mode_shape(
            mode_index,
            lambda,
            &mut phi_free,
            gen_mass,
            &m_r,
            &total_free_mass,
            &mut cumulative_mass_participation,
            &dof_map,
            &zeros_c,
        )?);
    }

    Ok(ModalSolution {
        modes,
        total_free_mass,
        cumulative_mass_participation,
    })
}

/// Alias for [`solve_modal`] running generalized modal eigenvalue analysis on `client`.
pub fn solve_modal_analysis<R>(
    client: &R::Client,
    model: &StructuralModel,
    config: &ModalConfig,
) -> Result<ModalSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_modal::<R>(client, model, config)
}

/// Convenience wrapper running [`solve_modal`] on the default [`CpuRuntime`] client.
pub fn solve_modal_cpu(
    model: &StructuralModel,
    config: &ModalConfig,
) -> Result<ModalSolution, FemrError> {
    solve_modal_cpu_with_options(model, config, &SolveOptions::default())
}

/// Convenience wrapper running [`solve_modal_with_options`] on the default [`CpuRuntime`] client.
pub fn solve_modal_cpu_with_options(
    model: &StructuralModel,
    config: &ModalConfig,
    options: &SolveOptions,
) -> Result<ModalSolution, FemrError> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    solve_modal_with_options::<CpuRuntime>(&client, model, config, options)
}

/// Solves the generalized symmetric eigenproblem `K_ff phi = omega^2 M_ff phi` unconditionally
/// using sparse CSR assembly and shift-invert generalized Lanczos with zero dense `O(n_dof^2)`
/// allocation.
pub fn solve_modal_sparse<R>(
    client: &R::Client,
    model: &StructuralModel,
    config: &ModalConfig,
) -> Result<ModalSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: IterativeSolvers<R>,
{
    solve_modal_sparse_with_options::<R>(client, model, config, &SolveOptions::default())
}

/// Solves the generalized symmetric eigenproblem `K_ff phi = omega^2 M_ff phi` unconditionally
/// using sparse CSR assembly, shift-invert generalized Lanczos, and runtime [`SolveOptions`].
pub fn solve_modal_sparse_with_options<R>(
    client: &R::Client,
    model: &StructuralModel,
    config: &ModalConfig,
    options: &SolveOptions,
) -> Result<ModalSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: IterativeSolvers<R>,
{
    let dof_map = validate_modal_inputs::<R>(model, config, options)?;
    solve_modal_sparse_inner::<R>(client, model, &dof_map, config, options)
}

/// Convenience wrapper running [`solve_modal_sparse`] on the default [`CpuRuntime`] client.
pub fn solve_modal_sparse_cpu(
    model: &StructuralModel,
    config: &ModalConfig,
) -> Result<ModalSolution, FemrError> {
    solve_modal_sparse_cpu_with_options(model, config, &SolveOptions::default())
}

/// Convenience wrapper running [`solve_modal_sparse_with_options`] on the default [`CpuRuntime`]
/// client.
pub fn solve_modal_sparse_cpu_with_options(
    model: &StructuralModel,
    config: &ModalConfig,
    options: &SolveOptions,
) -> Result<ModalSolution, FemrError> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    solve_modal_sparse_with_options::<CpuRuntime>(&client, model, config, options)
}

fn solve_modal_sparse_inner<R>(
    client: &R::Client,
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    config: &ModalConfig,
    options: &SolveOptions,
) -> Result<ModalSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: IterativeSolvers<R>,
{
    options.check_cancelled()?;
    let free = dof_map.free_dofs();
    let n_free = free.len();

    let k_global = assemble_stiffness_csr(model, dof_map)?;
    options.check_cancelled()?;
    let m_global = assemble_mass_csr(model, dof_map, config.mass_formulation)?;
    options.check_cancelled()?;
    let k_ff = k_global.extract_submatrix(free, dof_map.global_to_free_map(), n_free)?;
    let m_ff = m_global.extract_submatrix(free, dof_map.global_to_free_map(), n_free)?;

    let m_diag = m_ff.diagonal()?;
    let mut n_m = 0_usize;
    for (i, &diag) in m_diag.iter().enumerate() {
        if !diag.is_finite() {
            return Err(FemrError::InvalidParameter(format!(
                "non-finite mass diagonal at free DOF {i}"
            )));
        }
        if diag < 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "negative mass diagonal ({diag}) at free DOF {i}"
            )));
        }
        if diag > 0.0 {
            n_m += 1;
        }
    }
    if n_m == 0 {
        return Err(FemrError::InvalidParameter(
            "mass matrix has no positive diagonal entries; specify positive material density or nodal lumped masses"
                .to_string(),
        ));
    }

    let k_diag = k_ff.diagonal()?;
    let mut inv_sqrt_k = Vec::with_capacity(n_free);
    for (i, &d) in k_diag.iter().enumerate() {
        if !(d.is_finite() && d > 0.0) {
            return Err(FemrError::InvalidParameter(format!(
                "stiffness diagonal at free DOF {i} must be positive and finite for sparse modal analysis, got {d}"
            )));
        }
        inv_sqrt_k.push(d.sqrt().recip());
    }

    let k_scaled = k_ff.symmetric_scale(&inv_sqrt_k)?;
    let m_scaled_raw = m_ff.symmetric_scale(&inv_sqrt_k)?;
    let m_scaled_diag = m_scaled_raw.diagonal()?;
    let m_scale = m_scaled_diag.iter().copied().fold(0.0_f64, f64::max);
    if !(m_scale.is_finite() && m_scale > 0.0) {
        return Err(FemrError::InvalidParameter(
            "scaled mass matrix has non-positive maximum diagonal".to_string(),
        ));
    }
    let inv_sqrt_m_scale = vec![m_scale.sqrt().recip(); n_free];
    let m_scaled = m_scaled_raw.symmetric_scale(&inv_sqrt_m_scale)?;

    let device = client.device();
    let k_csr = k_scaled.to_numr_csr::<R>(config.dtype, device)?;
    let m_csr = m_scaled.to_numr_csr::<R>(config.dtype, device)?;

    let k_req = config.num_modes.min(n_m);
    let ncv = ((2 * k_req + 12).max(k_req + 2)).min(n_free);
    let tol = if config.dtype == DType::F32 {
        1e-4
    } else {
        1e-8
    };
    let eig_opts = SparseEigOptions {
        max_iter: 200,
        tol,
        which: WhichEigenvalues::SmallestReal,
        ncv: Some(ncv),
    };

    options.check_cancelled()?;
    let eig = client
        .sparse_eig_generalized_symmetric(&k_csr, &m_csr, k_req, 0.0, eig_opts)
        .map_err(map_numr_err)?;
    options.check_cancelled()?;

    let eig_vals_scaled = tensor_to_f64(&eig.eigenvalues)?;
    check_all_finite(&eig_vals_scaled, "sparse modal eigenvalues")?;
    let eig_vecs = tensor_to_f64(&eig.eigenvectors)?;
    check_all_finite(&eig_vecs, "sparse modal eigenvectors")?;
    let k_actual = eig_vals_scaled.len();

    let positive_pairs =
        select_positive_modes(&eig_vals_scaled, |lambda_scaled| lambda_scaled / m_scale)?;
    let keep = positive_pairs.len().min(config.num_modes);

    let (m_r, total_free_mass) =
        build_rigid_body_mass_products_sparse(model, dof_map, &m_ff, free)?;
    let mut cumulative_mass_participation = [0.0_f64; 6];
    let zeros_c = vec![0.0_f64; dof_map.n_constrained()];
    let mut modes = Vec::with_capacity(keep);

    for (mode_index, &(col_idx, lambda)) in positive_pairs.iter().take(keep).enumerate() {
        options.check_cancelled()?;
        let mut phi_free = Vec::with_capacity(n_free);
        for (row, &scale) in inv_sqrt_k.iter().enumerate() {
            phi_free.push(eig_vecs[row * k_actual + col_idx] * scale);
        }

        let gen_mass = m_ff.quadratic_form(&phi_free)?;
        modes.push(build_mode_shape(
            mode_index,
            lambda,
            &mut phi_free,
            gen_mass,
            &m_r,
            &total_free_mass,
            &mut cumulative_mass_participation,
            dof_map,
            &zeros_c,
        )?);
    }

    Ok(ModalSolution {
        modes,
        total_free_mass,
        cumulative_mass_participation,
    })
}

fn validate_modal_inputs<R: Runtime<DType = DType>>(
    model: &StructuralModel,
    config: &ModalConfig,
    options: &SolveOptions,
) -> Result<GlobalDofMap, FemrError> {
    options.check_cancelled()?;
    check_float_dtype::<R>(config.dtype)?;
    if config.num_modes == 0 {
        return Err(FemrError::InvalidParameter(
            "modal num_modes must be >= 1".to_string(),
        ));
    }
    model.validate()?;
    if model.elements.is_empty() {
        return Err(FemrError::InvalidParameter(
            "structural model contains no elements".to_string(),
        ));
    }

    let dof_map = GlobalDofMap::from_model(model)?;
    if dof_map.n_free() == 0 {
        return Err(FemrError::InvalidParameter(
            "structural model has zero free degrees of freedom".to_string(),
        ));
    }
    Ok(dof_map)
}

fn select_positive_modes(
    eig_vals_scaled: &[f64],
    scale_lambda: impl Fn(f64) -> f64,
) -> Result<Vec<(usize, f64)>, FemrError> {
    let mut positive_pairs: Vec<(usize, f64)> = eig_vals_scaled
        .iter()
        .enumerate()
        .filter_map(|(col, &val)| {
            let lambda = scale_lambda(val);
            if lambda > 0.0 && lambda.is_finite() {
                Some((col, lambda))
            } else {
                None
            }
        })
        .collect();

    if positive_pairs.is_empty() {
        return Err(FemrError::InvalidParameter(
            "modal analysis found no positive eigenvalues; verify structural supports".to_string(),
        ));
    }

    positive_pairs.sort_by(|a, b| a.1.total_cmp(&b.1));
    Ok(positive_pairs)
}

#[allow(clippy::too_many_arguments)]
fn build_mode_shape(
    mode_index: usize,
    lambda: f64,
    phi_free: &mut [f64],
    gen_mass: f64,
    m_r: &[Vec<f64>; 6],
    total_free_mass: &[f64; 6],
    cumulative_mass_participation: &mut [f64; 6],
    dof_map: &GlobalDofMap,
    zeros_c: &[f64],
) -> Result<ModeShape, FemrError> {
    if !(gen_mass.is_finite() && gen_mass > 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "mode {mode_index} has non-positive generalized mass ({gen_mass})"
        )));
    }
    let inv_sqrt_m = gen_mass.sqrt().recip();
    for val in phi_free.iter_mut() {
        *val *= inv_sqrt_m;
    }

    let mut participation_factors = [0.0_f64; 6];
    let mut effective_mass = [0.0_f64; 6];
    let mut mass_participation_ratio = [0.0_f64; 6];
    for d in 0..6 {
        let gamma = dot_slice(phi_free, &m_r[d]);
        let m_eff = gamma * gamma;
        let ratio = if total_free_mass[d] > 0.0 {
            m_eff / total_free_mass[d]
        } else {
            0.0
        };
        participation_factors[d] = gamma;
        effective_mass[d] = m_eff;
        mass_participation_ratio[d] = ratio;
        cumulative_mass_participation[d] += ratio;
    }

    let full_phi = dof_map.assemble_full_displacements(phi_free, zeros_c)?;
    let displacements = dof_map.vector_to_node_map(&full_phi);

    let omega_rad_s = lambda.sqrt();
    let frequency_hz = omega_rad_s / (2.0 * PI);
    let period_s = 1.0 / frequency_hz;

    Ok(ModeShape {
        mode_index,
        frequency_hz,
        period_s,
        omega_rad_s,
        displacements,
        participation_factors,
        effective_mass,
        mass_participation_ratio,
    })
}

fn partition_mass_dofs(m_ff: &[f64], n_free: usize) -> Result<(Vec<usize>, Vec<usize>), FemrError> {
    let mut m_idx = Vec::with_capacity(n_free);
    let mut s_idx = Vec::new();
    for i in 0..n_free {
        let diag = m_ff[i * n_free + i];
        if !diag.is_finite() {
            return Err(FemrError::InvalidParameter(format!(
                "non-finite mass diagonal at free DOF {i}"
            )));
        }
        if diag > 0.0 {
            m_idx.push(i);
        } else if diag == 0.0 {
            let row_slice = &m_ff[i * n_free..(i + 1) * n_free];
            if row_slice.iter().any(|&v| v.abs() > 0.0) {
                return Err(FemrError::InvalidParameter(format!(
                    "mass matrix has zero diagonal with non-zero off-diagonal coupling at DOF {i}"
                )));
            }
            s_idx.push(i);
        } else {
            return Err(FemrError::InvalidParameter(format!(
                "negative mass diagonal ({diag}) at free DOF {i}"
            )));
        }
    }

    if m_idx.is_empty() {
        return Err(FemrError::InvalidParameter(
            "mass matrix has no positive diagonal entries; specify positive material density or nodal lumped masses"
                .to_string(),
        ));
    }

    Ok((m_idx, s_idx))
}

type CondensedModalTensors<R> = (Tensor<R>, Tensor<R>, Option<Tensor<R>>);

fn condense_massless_dofs<R>(
    client: &R::Client,
    k_ff: &[f64],
    m_ff: &[f64],
    n_free: usize,
    m_idx: &[usize],
    s_idx: &[usize],
    dtype: DType,
) -> Result<CondensedModalTensors<R>, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let n_m = m_idx.len();
    let n_s = s_idx.len();
    let device = client.device();

    let k_mm = gather_block(k_ff, n_free, m_idx, m_idx);
    let k_ms = gather_block(k_ff, n_free, m_idx, s_idx);
    let k_sm = gather_block(k_ff, n_free, s_idx, m_idx);
    let k_ss = gather_block(k_ff, n_free, s_idx, s_idx);
    let m_mm = gather_block(m_ff, n_free, m_idx, m_idx);

    let k_mm_t = tensor_from_f64::<R>(&k_mm, &[n_m, n_m], dtype, device)?;
    let k_ms_t = tensor_from_f64::<R>(&k_ms, &[n_m, n_s], dtype, device)?;
    let k_sm_t = tensor_from_f64::<R>(&k_sm, &[n_s, n_m], dtype, device)?;
    let k_ss_t = tensor_from_f64::<R>(&k_ss, &[n_s, n_s], dtype, device)?;
    let m_mm_t = tensor_from_f64::<R>(&m_mm, &[n_m, n_m], dtype, device)?;

    let kss_inv_ksm = client
        .solve(
            &k_ss_t.contiguous().map_err(map_numr_err)?,
            &k_sm_t.contiguous().map_err(map_numr_err)?,
        )
        .map_err(map_numr_err)?;
    let cond_t = client
        .mul_scalar(&kss_inv_ksm, -1.0)
        .map_err(map_numr_err)?;
    let k_coupling = client
        .matmul(
            &k_ms_t.contiguous().map_err(map_numr_err)?,
            &cond_t.contiguous().map_err(map_numr_err)?,
        )
        .map_err(map_numr_err)?;
    let k_red = client.add(&k_mm_t, &k_coupling).map_err(map_numr_err)?;
    let k_red_t_view = k_red
        .t()
        .map_err(map_numr_err)?
        .contiguous()
        .map_err(map_numr_err)?;
    let k_red_sym = client
        .mul_scalar(
            &client.add(&k_red, &k_red_t_view).map_err(map_numr_err)?,
            0.5,
        )
        .map_err(map_numr_err)?;

    Ok((k_red_sym, m_mm_t, Some(cond_t)))
}

fn gather_block(mat: &[f64], dim: usize, rows: &[usize], cols: &[usize]) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len() * cols.len());
    for &r in rows {
        let row_off = r * dim;
        for &c in cols {
            out.push(mat[row_off + c]);
        }
    }
    out
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

fn build_rigid_body_vectors(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    free: &[usize],
) -> Result<[Vec<f64>; 6], FemrError> {
    let n_free = free.len();
    let mut r_vecs = [
        vec![0.0_f64; n_free],
        vec![0.0_f64; n_free],
        vec![0.0_f64; n_free],
        vec![0.0_f64; n_free],
        vec![0.0_f64; n_free],
        vec![0.0_f64; n_free],
    ];

    for (f_idx, &g_dof) in free.iter().enumerate() {
        let (nid, local_dof) = dof_map.dof_to_node(g_dof).ok_or_else(|| {
            FemrError::InvalidParameter(format!("free DOF index {g_dof} out of bounds"))
        })?;
        let pos = model
            .nodes
            .get(&nid)
            .ok_or(FemrError::NodeNotFound(nid))?
            .coords_m;

        if local_dof < 3 {
            r_vecs[local_dof][f_idx] = 1.0;
        }
        r_vecs[3][f_idx] = match local_dof {
            1 => -pos[2],
            2 => pos[1],
            3 => 1.0,
            _ => 0.0,
        };
        r_vecs[4][f_idx] = match local_dof {
            0 => pos[2],
            2 => -pos[0],
            4 => 1.0,
            _ => 0.0,
        };
        r_vecs[5][f_idx] = match local_dof {
            0 => -pos[1],
            1 => pos[0],
            5 => 1.0,
            _ => 0.0,
        };
    }

    Ok(r_vecs)
}

fn build_rigid_body_mass_products(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    m_ff: &[f64],
    free: &[usize],
) -> Result<([Vec<f64>; 6], [f64; 6]), FemrError> {
    let n_free = free.len();
    let r_vecs = build_rigid_body_vectors(model, dof_map, free)?;

    let mut m_r: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.0_f64; n_free]);
    let mut total_free_mass = [0.0_f64; 6];

    for d in 0..6 {
        for (i, out) in m_r[d].iter_mut().enumerate() {
            let row_off = i * n_free;
            let mut sum = 0.0_f64;
            for (j, &rj) in r_vecs[d].iter().enumerate() {
                sum += m_ff[row_off + j] * rj;
            }
            *out = sum;
        }
        total_free_mass[d] = dot_slice(&r_vecs[d], &m_r[d]);
    }

    Ok((m_r, total_free_mass))
}

fn build_rigid_body_mass_products_sparse(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    m_ff: &SparseCsrMatrix,
    free: &[usize],
) -> Result<([Vec<f64>; 6], [f64; 6]), FemrError> {
    let r_vecs = build_rigid_body_vectors(model, dof_map, free)?;
    let mut m_r: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::new());
    let mut total_free_mass = [0.0_f64; 6];

    for d in 0..6 {
        m_r[d] = m_ff.spmv(&r_vecs[d])?;
        total_free_mass[d] = dot_slice(&r_vecs[d], &m_r[d]);
    }

    Ok((m_r, total_free_mass))
}

fn quadratic_form(mat: &[f64], vec: &[f64], n: usize) -> f64 {
    let mut total = 0.0_f64;
    for (i, &vi) in vec.iter().enumerate() {
        let row_off = i * n;
        let mut row_dot = 0.0_f64;
        for (j, &vj) in vec.iter().enumerate() {
            row_dot += mat[row_off + j] * vj;
        }
        total += vi * row_dot;
    }
    total
}

#[cfg(test)]
mod tests {
    use femr_core::{
        BeamSection, DofMask, Element, ElementId, ElementKind, FemrError, Material, MaterialId,
        MaterialKind, Node, NodeId, Section, SectionId, StructuralModel,
    };

    use super::{ModalConfig, solve_modal_cpu};
    use crate::assembly::MassFormulation;

    #[test]
    fn guyan_condensation_massless_beam_with_tip_mass() -> Result<(), FemrError> {
        // Massless Euler-Bernoulli cantilever with lumped tip mass m -> omega = sqrt(3 E I / (m L^3)).
        let length = 3.0;
        let tip_mass = 250.0;
        let sec = BeamSection::rectangular(0.15, 0.25)?;
        let e = 210.0e9;
        let mat = Material::new(
            MaterialId(1),
            "MasslessSteel",
            MaterialKind::Isotropic {
                elastic_modulus_pa: e,
                poisson_ratio: 0.3,
                density_kg_m3: 0.0,
                thermal_coeff_per_k: 0.0,
            },
        )?;

        let mut model = StructuralModel::new();
        model.add_material(mat)?;
        model.add_section(Section::beam(SectionId(1), "Rect", sec)?)?;
        model.add_node(Node::with_restraint(
            NodeId(1),
            [0.0, 0.0, 0.0],
            DofMask::fixed(),
        ))?;
        let mut tip = Node::new(NodeId(2), [length, 0.0, 0.0]);
        tip.lumped_mass_kg = [tip_mass, tip_mass, tip_mass, 0.0, 0.0, 0.0];
        model.add_node(tip)?;
        model.add_element(Element::new(
            ElementId(1),
            ElementKind::Beam2 {
                nodes: [NodeId(1), NodeId(2)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;

        let modal = solve_modal_cpu(
            &model,
            &ModalConfig {
                num_modes: 3,
                mass_formulation: MassFormulation::Consistent,
                ..ModalConfig::default()
            },
        )?;
        assert_eq!(modal.modes.len(), 3);

        // Lowest mode is weak-axis bending (iz_m4), second is strong-axis bending (iy_m4).
        let omega_weak = (3.0 * e * sec.iz_m4 / (tip_mass * length.powi(3))).sqrt();
        let omega_strong = (3.0 * e * sec.iy_m4 / (tip_mass * length.powi(3))).sqrt();
        assert!((modal.modes[0].omega_rad_s - omega_weak).abs() / omega_weak < 1e-10);
        assert!((modal.modes[1].omega_rad_s - omega_strong).abs() / omega_strong < 1e-10);
        Ok(())
    }

    #[test]
    fn rejects_zero_mass_model_and_zero_modes() -> Result<(), FemrError> {
        let mut model = StructuralModel::new();
        model.add_material(Material::new(
            MaterialId(1),
            "ZeroRho",
            MaterialKind::Isotropic {
                elastic_modulus_pa: 210.0e9,
                poisson_ratio: 0.3,
                density_kg_m3: 0.0,
                thermal_coeff_per_k: 0.0,
            },
        )?)?;
        model.add_section(Section::beam(
            SectionId(1),
            "Rect",
            BeamSection::rectangular(0.2, 0.3)?,
        )?)?;
        model.add_node(Node::with_restraint(
            NodeId(1),
            [0.0, 0.0, 0.0],
            DofMask::fixed(),
        ))?;
        model.add_node(Node::new(NodeId(2), [2.0, 0.0, 0.0]))?;
        model.add_element(Element::new(
            ElementId(1),
            ElementKind::Beam2 {
                nodes: [NodeId(1), NodeId(2)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;

        assert!(matches!(
            solve_modal_cpu(&model, &ModalConfig::default()),
            Err(FemrError::InvalidParameter(_))
        ));
        assert!(matches!(
            solve_modal_cpu(
                &model,
                &ModalConfig {
                    num_modes: 0,
                    ..ModalConfig::default()
                }
            ),
            Err(FemrError::InvalidParameter(_))
        ));
        Ok(())
    }

    #[test]
    fn sparse_modal_large_cantilever_matches_analytical_frequencies() -> Result<(), FemrError> {
        use std::f64::consts::PI;

        use super::solve_modal_sparse_cpu;
        use crate::assembly::GlobalDofMap;
        use crate::sparse::SPARSE_DOF_THRESHOLD;

        // 120 Euler-Bernoulli beam elements -> 121 nodes -> n_dof = 726 > SPARSE_DOF_THRESHOLD (600).
        let n_elems: u32 = 120;
        let length = 6.0;
        let sec = BeamSection::rectangular(0.20, 0.30)?;
        let mat = Material::steel_s355(MaterialId(1));
        let e = 210.0e9;
        let rho = 7_850.0;

        let mut model = StructuralModel::new();
        model.add_material(mat)?;
        model.add_section(Section::beam(SectionId(1), "Rect", sec)?)?;
        for i in 0..=n_elems {
            let x = length * f64::from(i) / f64::from(n_elems);
            let nid = NodeId(i + 1);
            if i == 0 {
                model.add_node(Node::with_restraint(nid, [x, 0.0, 0.0], DofMask::fixed()))?;
            } else {
                model.add_node(Node::new(nid, [x, 0.0, 0.0]))?;
            }
        }
        for i in 0..n_elems {
            model.add_element(Element::new(
                ElementId(i + 1),
                ElementKind::Beam2 {
                    nodes: [NodeId(i + 1), NodeId(i + 2)],
                    section: SectionId(1),
                    material: MaterialId(1),
                    ref_vector: None,
                    timoshenko: false,
                },
            ))?;
        }

        let dof_map = GlobalDofMap::from_model(&model)?;
        assert!(dof_map.n_dof() > SPARSE_DOF_THRESHOLD);

        let cfg = ModalConfig {
            num_modes: 4,
            mass_formulation: MassFormulation::Consistent,
            ..ModalConfig::default()
        };

        // Automatic sparse routing via solve_modal_cpu above SPARSE_DOF_THRESHOLD.
        let sol_auto = solve_modal_cpu(&model, &cfg)?;
        // Explicit sparse entrypoint.
        let sol_sparse = solve_modal_sparse_cpu(&model, &cfg)?;

        // Analytical Euler-Bernoulli cantilever bending frequencies:
        // f_k = (beta_k L)^2 / (2 pi L^2) * sqrt(E I / (rho A))
        let beta1_l = 1.875_104_068_711_961_f64;
        let beta2_l = 4.694_091_132_974_174_f64;
        let f1_weak = (beta1_l * beta1_l) / (2.0 * PI * length * length)
            * (e * sec.iz_m4 / (rho * sec.area_m2)).sqrt();
        let f1_strong = (beta1_l * beta1_l) / (2.0 * PI * length * length)
            * (e * sec.iy_m4 / (rho * sec.area_m2)).sqrt();
        let f2_weak = (beta2_l * beta2_l) / (2.0 * PI * length * length)
            * (e * sec.iz_m4 / (rho * sec.area_m2)).sqrt();
        let f2_strong = (beta2_l * beta2_l) / (2.0 * PI * length * length)
            * (e * sec.iy_m4 / (rho * sec.area_m2)).sqrt();

        let expected = [f1_weak, f1_strong, f2_weak, f2_strong];

        for sol in [&sol_auto, &sol_sparse] {
            assert_eq!(sol.modes.len(), 4);
            for (mode, &f_exp) in sol.modes.iter().zip(expected.iter()) {
                let rel_err = (mode.frequency_hz - f_exp).abs() / f_exp;
                assert!(
                    rel_err < 0.01,
                    "mode {} freq {:.4} Hz vs analytical {:.4} Hz (rel_err {:.4e})",
                    mode.mode_index,
                    mode.frequency_hz,
                    f_exp,
                    rel_err
                );
            }
            assert!(sol.cumulative_mass_participation[1] > 0.75);
            assert!(sol.cumulative_mass_participation[2] > 0.75);
        }
        Ok(())
    }
}
