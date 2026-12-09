//! Incremental load-stepping Newton-Raphson driver with preconditioned conjugate-gradient tangent
//! solves and optional backtracking line search.

use femr_core::FemrError;
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use crate::options::{SolveOptions, check_cancelled};
use crate::solid::csr::{global_to_free_map, principal_submatrix};
use crate::solid::linear::{SparsePreconditioner, solve_spd_preconditioned};
use crate::solid::nonlinear::problem::NonlinearProblem;
use crate::sparse::SparseCsrMatrix;
use crate::tensor_bridge::{check_all_finite, check_float_dtype};

/// Sufficient-decrease constant `c` of the backtracking test
/// `||r(u + a du)|| <= (1 - c a) ||r(u)||`.
const SUFFICIENT_DECREASE: f64 = 1e-4;

/// Maximum step halvings of the backtracking line search (smallest step `2^-10`).
const MAX_HALVINGS: usize = 10;

/// Step-length control applied to each Newton correction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum LineSearch {
    /// Full Newton step `u += du`.
    #[default]
    None,
    /// Halves the step from `1` until the free-DOF residual norm satisfies
    /// `||r(u + a du)|| <= (1 - 1e-4 a) ||r(u)||`, accepting the smallest step `2^-10` if no step
    /// qualifies.
    Backtracking,
}

/// Configuration of [`solve_nonlinear_static`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonConfig {
    /// Number of equal load increments from `0` to `1` (`>= 1`).
    pub load_steps: usize,
    /// Maximum Newton-Raphson iterations per load step (`>= 1`).
    pub max_iterations: usize,
    /// Relative free-DOF residual tolerance: converged when
    /// `||r_f|| <= tolerance * max(||lambda f_ext,f||, 1 N)` (`> 0`).
    pub tolerance: f64,
    /// Conjugate-gradient preconditioner of the tangent solves.
    pub preconditioner: SparsePreconditioner,
    /// Step-length control of each Newton correction.
    pub line_search: LineSearch,
    /// Floating-point precision of the tangent solves on the runtime (`F64` or `F32`).
    pub dtype: DType,
}

impl Default for NewtonConfig {
    fn default() -> Self {
        Self {
            load_steps: 10,
            max_iterations: 25,
            tolerance: 1e-8,
            preconditioner: SparsePreconditioner::Jacobi,
            line_search: LineSearch::None,
            dtype: DType::F64,
        }
    }
}

impl NewtonConfig {
    /// Validates step count, iteration cap, and convergence tolerance.
    pub fn validate(&self) -> Result<(), FemrError> {
        if self.load_steps == 0 {
            return Err(FemrError::InvalidParameter(
                "NewtonConfig load_steps must be >= 1".to_string(),
            ));
        }
        if self.max_iterations == 0 {
            return Err(FemrError::InvalidParameter(
                "NewtonConfig max_iterations must be >= 1".to_string(),
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "NewtonConfig tolerance must be finite and > 0, got {}",
                self.tolerance
            )));
        }
        Ok(())
    }
}

/// Convergence record of one load step.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadStepSummary {
    /// Load factor `lambda` in `(0, 1]`.
    pub load_factor: f64,
    /// Newton corrections (tangent solves) taken in this step.
    pub iterations: usize,
    /// Last evaluated free-DOF residual norm `||lambda f_ext,f - f_int,f||_2` in N.
    pub residual_norm: f64,
    /// Free-DOF residual norm in N evaluated before each correction, plus the converged residual
    /// when the step converged.
    pub residual_history: Vec<f64>,
    /// `true` when the residual met the tolerance with an unchanged active set.
    pub converged: bool,
}

/// Result of [`solve_nonlinear_static`].
#[derive(Debug, Clone, PartialEq)]
pub struct NewtonSolution {
    /// Final global displacement vector (length `ndof`), m on translational DOFs.
    pub displacement: Vec<f64>,
    /// Last evaluated free-DOF residual norm of each load step in N.
    pub load_step_residuals: Vec<f64>,
    /// Per-load-step convergence records.
    pub load_steps: Vec<LoadStepSummary>,
    /// Newton corrections summed over all load steps.
    pub total_iterations: usize,
    /// `true` when every load step converged within `max_iterations`.
    pub converged: bool,
}

/// Solves `f_int(u) = f_ext` by incremental load stepping with Newton-Raphson iterations.
///
/// Each load step `lambda = step / load_steps` applies `lambda`-scaled prescribed DOFs and
/// external force, then iterates: assemble `K_t` and `f_int` at `u`, form the free-DOF residual
/// `r_f = lambda f_ext,f - f_int,f`, update the active set, stop when the active set is unchanged
/// and `||r_f|| <= tolerance * max(||lambda f_ext,f||, 1)`, otherwise solve `K_t,ff du_f = r_f`
/// by preconditioned conjugate gradient (relative tolerance `clamp(1e-2 tolerance, 1e-12, 1e-6)`,
/// `clamp(4 n_free, 2000, 12000)` iterations) and update `u` by `du_f` (scaled by the line
/// search). A step that exhausts `max_iterations` is still committed and the solve continues;
/// `converged` is then `false`.
///
/// Returns [`FemrError::Cancelled`] when `options.cancel` is set (polled per load step, per
/// iteration, and inside tangent solves) and [`FemrError::InvalidParameter`] for an invalid
/// config, inconsistent problem dimensions, non-finite residuals, or a failed tangent solve.
pub fn solve_nonlinear_static<R, P>(
    client: &R::Client,
    problem: &mut P,
    config: &NewtonConfig,
    options: &SolveOptions,
) -> Result<NewtonSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
    P: NonlinearProblem + ?Sized,
{
    let cancel = options.cancel.as_deref();
    check_cancelled(cancel)?;
    config.validate()?;
    check_float_dtype::<R>(config.dtype)?;

    let n_dof = problem.ndof();
    let free = problem.free_dofs().to_vec();
    let global_to_free = global_to_free_map(n_dof, &free)?;
    let linear_tol = (config.tolerance * 1e-2).clamp(1e-12, 1e-6);
    let linear_max_iter = (free.len() * 4).clamp(2_000, 12_000);

    let mut u = vec![0.0_f64; n_dof];
    let mut f_target = vec![0.0_f64; n_dof];
    let mut rhs_f = vec![0.0_f64; free.len()];
    let mut trial_u = Vec::new();
    let mut load_steps = Vec::with_capacity(config.load_steps);
    let mut load_step_residuals = Vec::with_capacity(config.load_steps);
    let mut total_iterations = 0usize;
    let mut all_converged = true;

    for step in 1..=config.load_steps {
        check_cancelled(cancel)?;
        let lambda = step as f64 / config.load_steps as f64;
        problem.apply_prescribed(lambda, &mut u);
        f_target.fill(0.0);
        problem.external_force(lambda, &mut f_target);
        let f_free_norm = free
            .iter()
            .map(|&g| f_target[g] * f_target[g])
            .sum::<f64>()
            .sqrt();
        if !f_free_norm.is_finite() {
            return Err(FemrError::InvalidParameter(format!(
                "external force at load factor {lambda} contains non-finite entries"
            )));
        }
        let res_scale = f_free_norm.max(1.0);

        let mut cached: Option<(SparseCsrMatrix, Vec<f64>)> = None;
        let mut history = Vec::with_capacity(config.max_iterations + 1);
        let mut step_converged = false;
        let mut final_res = 0.0_f64;
        let mut iterations = 0usize;

        for _ in 0..config.max_iterations {
            check_cancelled(cancel)?;
            let (k_t, f_int) = match cached.take() {
                Some(state) => state,
                None => assemble_checked(problem, &u, n_dof)?,
            };
            final_res = free_residual_into(&f_target, &f_int, &free, &mut rhs_f);
            if !final_res.is_finite() {
                return Err(FemrError::InvalidParameter(format!(
                    "non-finite Newton-Raphson residual at load factor {lambda}"
                )));
            }
            history.push(final_res);

            let active_set_changed = problem.update_active_set(&u);
            if !active_set_changed && final_res <= config.tolerance * res_scale {
                step_converged = true;
                break;
            }

            let k_ff = principal_submatrix(&k_t, &free, &global_to_free);
            let du_f = solve_spd_preconditioned::<R>(
                client,
                &k_ff,
                &rhs_f,
                config.preconditioner.to_numr(),
                linear_tol,
                linear_max_iter,
                config.dtype,
                cancel,
            )?;
            check_all_finite(&du_f, "Newton-Raphson increment")?;
            iterations += 1;

            match config.line_search {
                LineSearch::None => {
                    for (&g, &du) in free.iter().zip(du_f.iter()) {
                        u[g] += du;
                    }
                }
                LineSearch::Backtracking => {
                    let search = BacktrackInput {
                        free: &free,
                        du_f: &du_f,
                        f_target: &f_target,
                        res0: final_res,
                    };
                    cached = Some(backtrack(
                        problem,
                        &search,
                        &mut u,
                        &mut trial_u,
                        &mut rhs_f,
                        options,
                    )?);
                }
            }
        }

        if !step_converged {
            all_converged = false;
        }
        problem.commit(&u);
        total_iterations += iterations;
        load_step_residuals.push(final_res);
        load_steps.push(LoadStepSummary {
            load_factor: lambda,
            iterations,
            residual_norm: final_res,
            residual_history: history,
            converged: step_converged,
        });
    }

    Ok(NewtonSolution {
        displacement: u,
        load_step_residuals,
        load_steps,
        total_iterations,
        converged: all_converged,
    })
}

/// Calls [`NonlinearProblem::assemble`] and checks the returned dimensions.
fn assemble_checked<P: NonlinearProblem + ?Sized>(
    problem: &mut P,
    u: &[f64],
    n_dof: usize,
) -> Result<(SparseCsrMatrix, Vec<f64>), FemrError> {
    let (k_t, f_int) = problem.assemble(u)?;
    if k_t.nrows != n_dof || k_t.ncols != n_dof || k_t.row_ptrs.len() != n_dof + 1 {
        return Err(FemrError::InvalidParameter(format!(
            "tangent stiffness is {}x{}, expected {n_dof}x{n_dof}",
            k_t.nrows, k_t.ncols
        )));
    }
    if f_int.len() != n_dof {
        return Err(FemrError::InvalidParameter(format!(
            "internal force length {} does not match ndof ({n_dof})",
            f_int.len()
        )));
    }
    Ok((k_t, f_int))
}

/// Writes `r_f = f_target,f - f_int,f` into `rhs_f` and returns `||r_f||_2`.
fn free_residual_into(f_target: &[f64], f_int: &[f64], free: &[usize], rhs_f: &mut [f64]) -> f64 {
    let mut sq = 0.0_f64;
    for (&g, slot) in free.iter().zip(rhs_f.iter_mut()) {
        let r = f_target[g] - f_int[g];
        *slot = r;
        sq += r * r;
    }
    sq.sqrt()
}

/// Fixed inputs of one backtracking line search.
struct BacktrackInput<'a> {
    free: &'a [usize],
    du_f: &'a [f64],
    f_target: &'a [f64],
    res0: f64,
}

/// Backtracks along `du_f`, writes the accepted iterate into `u`, and returns the assembly at it
/// so the next iteration reuses it.
fn backtrack<P: NonlinearProblem + ?Sized>(
    problem: &mut P,
    search: &BacktrackInput<'_>,
    u: &mut [f64],
    trial_u: &mut Vec<f64>,
    scratch_rhs: &mut [f64],
    options: &SolveOptions,
) -> Result<(SparseCsrMatrix, Vec<f64>), FemrError> {
    let n_dof = u.len();
    let mut alpha = 1.0_f64;
    let mut halvings = 0usize;
    loop {
        options.check_cancelled()?;
        trial_u.clear();
        trial_u.extend_from_slice(u);
        for (&g, &du) in search.free.iter().zip(search.du_f.iter()) {
            trial_u[g] += alpha * du;
        }
        let (k_t, f_int) = assemble_checked(problem, trial_u, n_dof)?;
        let res = free_residual_into(search.f_target, &f_int, search.free, scratch_rhs);
        let accepted = res.is_finite() && res <= (1.0 - SUFFICIENT_DECREASE * alpha) * search.res0;
        if accepted || halvings >= MAX_HALVINGS {
            u.copy_from_slice(trial_u);
            return Ok((k_t, f_int));
        }
        alpha *= 0.5;
        halvings += 1;
    }
}
