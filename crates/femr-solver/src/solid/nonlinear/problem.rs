//! Problem interface consumed by the nonlinear static Newton-Raphson driver.

use femr_core::FemrError;

use crate::sparse::SparseCsrMatrix;

/// Nonlinear static problem `f_int(u) = lambda f_ext` solved by
/// [`solve_nonlinear_static`](crate::solid::nonlinear::solve_nonlinear_static).
///
/// The driver owns the global displacement vector `u` (length [`ndof`](Self::ndof)) and calls,
/// per load step `lambda = step / load_steps`:
///
/// 1. [`apply_prescribed`](Self::apply_prescribed) and [`external_force`](Self::external_force)
///    once;
/// 2. per Newton iteration: [`assemble`](Self::assemble), then
///    [`update_active_set`](Self::update_active_set), then the convergence check, then the
///    tangent solve on the free DOFs;
/// 3. [`commit`](Self::commit) once, whether or not the step converged.
///
/// Forces are in N and translational DOFs in m.
pub trait NonlinearProblem {
    /// Total number of global DOFs.
    fn ndof(&self) -> usize;

    /// Global indices of the unconstrained DOFs, each `< ndof` and unique.
    fn free_dofs(&self) -> &[usize];

    /// Writes the prescribed values scaled by `lambda` into the constrained entries of `u`.
    ///
    /// Called once at the start of every load step, before the first
    /// [`assemble`](Self::assemble) of that step. Must not modify free entries. Implementations
    /// may also reset per-step bookkeeping here (for example active-set history).
    fn apply_prescribed(&mut self, lambda: f64, u: &mut [f64]);

    /// Writes the external force vector scaled by `lambda` into `out` (length `ndof`, zeroed by
    /// the driver before the call).
    fn external_force(&self, lambda: f64, out: &mut [f64]);

    /// Assembles the full `ndof x ndof` tangent stiffness `K_t` and the length-`ndof` internal
    /// force vector `f_int` at trial displacement `u`.
    ///
    /// May update trial (uncommitted) state such as return-mapped plastic variables or the
    /// contact set evaluated at `u`. The driver may call this several times per iteration when a
    /// line search is enabled; the last call always corresponds to the accepted `u`.
    fn assemble(&mut self, u: &[f64]) -> Result<(SparseCsrMatrix, Vec<f64>), FemrError>;

    /// Promotes trial state to committed state at the end of a load step with final
    /// displacement `u`.
    ///
    /// Called even when the step did not converge, matching the incremental scheme in which the
    /// next step starts from the last iterate.
    fn commit(&mut self, u: &[f64]);

    /// Updates the active set after the residual at `u` has been evaluated and returns `true`
    /// if it changed.
    ///
    /// A `true` return marks the iteration as not converged, so the driver performs another
    /// tangent solve. Problems without an active set keep the default, which always returns
    /// `false`.
    fn update_active_set(&mut self, _u: &[f64]) -> bool {
        false
    }
}
