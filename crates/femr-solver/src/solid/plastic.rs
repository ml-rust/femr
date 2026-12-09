//! Small-strain J2 (von Mises) elastoplastic static analysis of `Tet4`/`Tet10` meshes: a
//! [`NonlinearProblem`] that return-maps every Gauss point with [`J2Plasticity`] and assembles
//! the consistent tangent `B^T C_ep B` and internal force `B^T sigma`, driven by
//! [`solve_nonlinear_static`].

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use femr_core::{FemrError, TetElements, TetMesh};
use femr_elements::{
    tet_accumulate_bt_d_b_upper, tet_gauss4, tet_strain_displacement_matrix, tet4_shape_gradients,
    tet10_jacobian, von_mises_stress,
};
use femr_material::{ConstitutiveModel, J2Plasticity, J2State};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use crate::options::{SolveOptions, check_cancelled};
use crate::solid::assembly::{assemble_loads, coords4, coords10, gather_u, poll_cancel};
use crate::solid::csr::TripletCsrBuilder;
use crate::solid::nonlinear::{
    LoadStepSummary, NewtonConfig, NewtonSolution, NonlinearProblem, solve_nonlinear_static,
};
use crate::solid::problem::{
    TetStructuralProblem, check_rigid_body_restraint, collect_support_maps, partition_dofs,
    validate_mesh,
};
use crate::solid::vec3::norm3;
use crate::sparse::SparseCsrMatrix;
use crate::tensor_bridge::check_float_dtype;

/// Element DOF count of a `Tet10` (the largest supported element).
const MAX_EDOF: usize = 30;

/// Gauss points per `Tet10` element (4-point degree-2 rule, [`tet_gauss4`]).
const TET10_GAUSS_POINTS: usize = 4;

/// Per-load-step record of a J2 elastoplastic tetrahedral solve.
#[derive(Debug, Clone, PartialEq)]
pub struct TetPlasticStepSummary {
    /// Newton-Raphson convergence record of the step (load factor, tangent solves, residuals).
    pub newton: LoadStepSummary,
    /// Maximum nodal displacement magnitude at the end of the step in m.
    pub max_displacement_m: f64,
    /// Maximum Gauss-point von Mises stress at the end of the step in Pa.
    pub max_von_mises_pa: f64,
    /// Maximum Gauss-point equivalent plastic strain at the end of the step (dimensionless).
    pub max_equivalent_plastic_strain: f64,
}

/// Result of [`solve_tet_elastoplastic`] in SI units.
///
/// Element fields reduce the element's Gauss points: one point for `Tet4`, four for `Tet10`.
#[derive(Debug, Clone, PartialEq)]
pub struct TetElastoplasticSolution {
    /// Final nodal displacements `[ux, uy, uz]` in m.
    pub displacements_m: Vec<[f64; 3]>,
    /// Maximum final nodal displacement magnitude in m.
    pub max_displacement_m: f64,
    /// Element von Mises stress in Pa (Gauss-point maximum).
    pub element_von_mises_pa: Vec<f64>,
    /// Element equivalent plastic strain (Gauss-point maximum, dimensionless).
    pub element_equivalent_plastic_strain: Vec<f64>,
    /// Element Cauchy stress `[sxx, syy, szz, sxy, syz, sxz]` in Pa (Gauss-point mean).
    pub element_stress_pa: Vec<[f64; 6]>,
    /// Gauss points per element (`1` for `Tet4`, `4` for `Tet10`).
    pub gauss_points_per_element: usize,
    /// Committed material state of every Gauss point (total and plastic strain, equivalent
    /// plastic strain, stress in Pa), element-major: point `g` of element `e` is at
    /// `e * gauss_points_per_element + g`, in [`tet_gauss4`] order for `Tet10`.
    pub gauss_states: Vec<J2State>,
    /// Maximum element von Mises stress in Pa.
    pub max_von_mises_pa: f64,
    /// Maximum element equivalent plastic strain (dimensionless).
    pub max_equivalent_plastic_strain: f64,
    /// Per-load-step records.
    pub load_steps: Vec<TetPlasticStepSummary>,
    /// Last evaluated free-DOF residual norm of each load step in N.
    pub load_step_residuals: Vec<f64>,
    /// Newton corrections (tangent solves) summed over all load steps.
    pub total_iterations: usize,
    /// `true` when every load step converged within the iteration cap.
    pub converged: bool,
}

/// Extremes recorded by [`TetElastoplasticProblem::commit`] at the end of a load step.
#[derive(Debug, Clone, Copy, PartialEq)]
struct StepExtrema {
    max_displacement_m: f64,
    max_von_mises_pa: f64,
    max_equivalent_plastic_strain: f64,
}

/// J2 elastoplastic static problem on a `Tet4`/`Tet10` mesh for [`solve_nonlinear_static`].
///
/// Keeps a committed and a trial [`J2State`] per Gauss point (one per `Tet4`, four per `Tet10`
/// on the [`tet_gauss4`] rule). [`assemble`](NonlinearProblem::assemble) return-maps every
/// Gauss point from its committed state to the strain at `u` and assembles `B^T C_ep B` and
/// `B^T sigma`; [`commit`](NonlinearProblem::commit) promotes the trial states of the last
/// assembly and records the step extremes. Loads and prescribed displacements scale with the
/// load factor. Build one problem per solve.
#[derive(Debug, Clone)]
pub struct TetElastoplasticProblem<'a> {
    mesh: &'a TetMesh,
    materials: &'a [J2Plasticity],
    element_material: Option<&'a [usize]>,
    free: Vec<usize>,
    constrained: Vec<usize>,
    prescribed_m: Vec<f64>,
    f_ext: Vec<f64>,
    gauss_per_element: usize,
    committed: Vec<J2State>,
    trial: Vec<J2State>,
    step_extrema: Vec<StepExtrema>,
    cancel: Option<Arc<AtomicBool>>,
}

impl<'a> TetElastoplasticProblem<'a> {
    /// Validates the mesh, rigid-body restraint, material assignment, and loads, and creates
    /// virgin Gauss-point states.
    ///
    /// `options.cancel` is polled during every assembly.
    pub fn new(
        problem: &TetStructuralProblem<'a, J2Plasticity>,
        options: &SolveOptions,
    ) -> Result<Self, FemrError> {
        let mesh = problem.mesh;
        validate_mesh(mesh)?;
        check_rigid_body_restraint(mesh, problem.supports)?;
        let (materials, element_material) = problem.materials.table(mesh.elements.len())?;
        let f_ext = assemble_loads(mesh, problem.nodal_loads, problem.tractions)?;
        let (fixed, prescribed) = collect_support_maps(mesh.nodes.len(), problem.supports)?;
        let (free, constrained, prescribed_m) = partition_dofs(&fixed, &prescribed);
        let gauss_per_element = match mesh.elements {
            TetElements::Tet4(_) => 1,
            TetElements::Tet10(_) => TET10_GAUSS_POINTS,
        };
        let committed = vec![J2State::default(); mesh.elements.len() * gauss_per_element];
        let trial = committed.clone();
        Ok(Self {
            mesh,
            materials,
            element_material,
            free,
            constrained,
            prescribed_m,
            f_ext,
            gauss_per_element,
            committed,
            trial,
            step_extrema: Vec::new(),
            cancel: options.cancel.clone(),
        })
    }

    /// Gauss points per element (`1` for `Tet4`, `4` for `Tet10`).
    #[must_use]
    pub const fn gauss_points_per_element(&self) -> usize {
        self.gauss_per_element
    }

    /// Committed Gauss-point states, element-major (see
    /// [`TetElastoplasticSolution::gauss_states`]).
    #[must_use]
    pub fn committed_states(&self) -> &[J2State] {
        &self.committed
    }

    /// Builds the solution from the driver result `newton` of a solve of this problem.
    ///
    /// Fails when `newton` does not match this problem (displacement length or load-step
    /// count).
    pub fn finish(self, newton: NewtonSolution) -> Result<TetElastoplasticSolution, FemrError> {
        if newton.displacement.len() != self.ndof() {
            return Err(FemrError::InvalidParameter(format!(
                "Newton displacement length ({}) does not match ndof ({})",
                newton.displacement.len(),
                self.ndof()
            )));
        }
        if newton.load_steps.len() != self.step_extrema.len() {
            return Err(FemrError::InvalidParameter(format!(
                "Newton load-step count ({}) does not match committed steps ({})",
                newton.load_steps.len(),
                self.step_extrema.len()
            )));
        }

        let n_elem = self.mesh.elements.len();
        let mut element_von_mises_pa = Vec::with_capacity(n_elem);
        let mut element_equivalent_plastic_strain = Vec::with_capacity(n_elem);
        let mut element_stress_pa = Vec::with_capacity(n_elem);
        let inv_gp = (self.gauss_per_element as f64).recip();
        for states in self.committed.chunks_exact(self.gauss_per_element) {
            let mut vm = 0.0_f64;
            let mut alpha = 0.0_f64;
            let mut mean = [0.0_f64; 6];
            for st in states {
                vm = vm.max(von_mises_stress(st.stress_pa));
                alpha = alpha.max(st.equivalent_plastic_strain);
                for (m, s) in mean.iter_mut().zip(st.stress_pa.iter()) {
                    *m += inv_gp * s;
                }
            }
            element_von_mises_pa.push(vm);
            element_equivalent_plastic_strain.push(alpha);
            element_stress_pa.push(mean);
        }

        let mut displacements_m = Vec::with_capacity(self.mesh.nodes.len());
        let mut max_displacement_m = 0.0_f64;
        for c in newton.displacement.as_chunks::<3>().0 {
            max_displacement_m = max_displacement_m.max(norm3(*c));
            displacements_m.push(*c);
        }

        let load_steps = newton
            .load_steps
            .into_iter()
            .zip(self.step_extrema.iter())
            .map(|(summary, ext)| TetPlasticStepSummary {
                newton: summary,
                max_displacement_m: ext.max_displacement_m,
                max_von_mises_pa: ext.max_von_mises_pa,
                max_equivalent_plastic_strain: ext.max_equivalent_plastic_strain,
            })
            .collect();

        Ok(TetElastoplasticSolution {
            displacements_m,
            max_displacement_m,
            max_von_mises_pa: element_von_mises_pa.iter().copied().fold(0.0, f64::max),
            max_equivalent_plastic_strain: element_equivalent_plastic_strain
                .iter()
                .copied()
                .fold(0.0, f64::max),
            element_von_mises_pa,
            element_equivalent_plastic_strain,
            element_stress_pa,
            gauss_points_per_element: self.gauss_per_element,
            gauss_states: self.committed,
            load_steps,
            load_step_residuals: newton.load_step_residuals,
            total_iterations: newton.total_iterations,
            converged: newton.converged,
        })
    }
}

impl NonlinearProblem for TetElastoplasticProblem<'_> {
    fn ndof(&self) -> usize {
        self.mesh.nodes.len() * 3
    }

    fn free_dofs(&self) -> &[usize] {
        &self.free
    }

    fn apply_prescribed(&mut self, lambda: f64, u: &mut [f64]) {
        for (&g, &val) in self.constrained.iter().zip(self.prescribed_m.iter()) {
            if let Some(slot) = u.get_mut(g) {
                *slot = lambda * val;
            }
        }
    }

    fn external_force(&self, lambda: f64, out: &mut [f64]) {
        for (o, &f) in out.iter_mut().zip(self.f_ext.iter()) {
            *o = lambda * f;
        }
    }

    fn assemble(&mut self, u: &[f64]) -> Result<(SparseCsrMatrix, Vec<f64>), FemrError> {
        let n_dof = self.ndof();
        if u.len() != n_dof {
            return Err(FemrError::InvalidParameter(format!(
                "displacement length ({}) does not match ndof ({n_dof})",
                u.len()
            )));
        }
        let mesh = self.mesh;
        let (materials, ids) = (self.materials, self.element_material);
        let cancel = self.cancel.as_deref();
        let mut builder = TripletCsrBuilder::new(n_dof, n_dof);
        let mut f_int = vec![0.0_f64; n_dof];
        let mut scratch = ElementScratch::new();

        match &mesh.elements {
            TetElements::Tet4(elements) => {
                for (ei, e) in elements.iter().enumerate() {
                    poll_cancel(ei, cancel)?;
                    let model = material_at(materials, ids, ei)?;
                    let (vol, grads) = tet4_shape_gradients(&coords4(&mesh.nodes, e))?;
                    let u_e = gather_u::<12>(e, u);
                    scratch.reset(12);
                    let state = integrate_gauss_point(
                        model,
                        &grads,
                        vol,
                        &u_e,
                        state_at(&self.committed, ei)?,
                        &mut scratch,
                    )
                    .map_err(|err| at_element(err, ei))?;
                    store_state(&mut self.trial, ei, state)?;
                    scatter_element(e, &scratch, &mut builder, &mut f_int);
                }
            }
            TetElements::Tet10(elements) => {
                let gauss = tet_gauss4();
                for (ei, e) in elements.iter().enumerate() {
                    poll_cancel(ei, cancel)?;
                    let model = material_at(materials, ids, ei)?;
                    let coords = coords10(&mesh.nodes, e);
                    let u_e = gather_u::<30>(e, u);
                    scratch.reset(MAX_EDOF);
                    for (gp, &(l, w_ref)) in gauss.iter().enumerate() {
                        let (det_j, _, grads) = tet10_jacobian(&coords, l);
                        if !det_j.is_finite() || det_j <= 0.0 {
                            return Err(FemrError::DegenerateGeometry(format!(
                                "non-positive Gauss Jacobian determinant {det_j} in Tet10 element {ei}"
                            )));
                        }
                        let idx = TET10_GAUSS_POINTS * ei + gp;
                        let state = integrate_gauss_point(
                            model,
                            &grads,
                            det_j * w_ref,
                            &u_e,
                            state_at(&self.committed, idx)?,
                            &mut scratch,
                        )
                        .map_err(|err| at_element(err, ei))?;
                        store_state(&mut self.trial, idx, state)?;
                    }
                    scatter_element(e, &scratch, &mut builder, &mut f_int);
                }
            }
        }
        check_cancelled(cancel)?;
        Ok((builder.build(), f_int))
    }

    fn commit(&mut self, u: &[f64]) {
        self.committed.clone_from(&self.trial);
        let mut max_von_mises_pa = 0.0_f64;
        let mut max_equivalent_plastic_strain = 0.0_f64;
        for st in &self.committed {
            max_von_mises_pa = max_von_mises_pa.max(von_mises_stress(st.stress_pa));
            max_equivalent_plastic_strain =
                max_equivalent_plastic_strain.max(st.equivalent_plastic_strain);
        }
        let max_displacement_m = u
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| norm3(*c))
            .fold(0.0_f64, f64::max);
        self.step_extrema.push(StepExtrema {
            max_displacement_m,
            max_von_mises_pa,
            max_equivalent_plastic_strain,
        });
    }
}

/// Element buffers sized for `Tet10`, reused across elements and Gauss points.
struct ElementScratch {
    /// Row-major `6 x edof` strain-displacement matrix of the current Gauss point.
    b: [f64; 6 * MAX_EDOF],
    /// Row-major `edof x edof` element tangent (upper triangle filled).
    ke: [f64; MAX_EDOF * MAX_EDOF],
    /// Element internal force.
    fe: [f64; MAX_EDOF],
    /// Element DOF count of the current element.
    edof: usize,
}

impl ElementScratch {
    const fn new() -> Self {
        Self {
            b: [0.0; 6 * MAX_EDOF],
            ke: [0.0; MAX_EDOF * MAX_EDOF],
            fe: [0.0; MAX_EDOF],
            edof: MAX_EDOF,
        }
    }

    /// Zeroes the tangent and force of an element with `edof <= MAX_EDOF` DOFs.
    fn reset(&mut self, edof: usize) {
        self.edof = edof.min(MAX_EDOF);
        let n = self.edof;
        self.ke[..n * n].fill(0.0);
        self.fe[..n].fill(0.0);
    }
}

/// Return-maps one Gauss point from `committed` to the strain `B u_e` and accumulates
/// `dv B^T C_ep B` (upper triangle) and `dv B^T sigma` into `scratch`; returns the trial state.
fn integrate_gauss_point(
    model: &J2Plasticity,
    grads: &[[f64; 3]],
    dv: f64,
    u_e: &[f64],
    committed: &J2State,
    scratch: &mut ElementScratch,
) -> Result<J2State, FemrError> {
    let edof = scratch.edof;
    if u_e.len() != edof || grads.len() * 3 != edof {
        return Err(FemrError::InvalidParameter(format!(
            "Gauss-point kernel expects {edof} element DOFs, got {} displacements and {} gradients",
            u_e.len(),
            grads.len()
        )));
    }
    let b = &mut scratch.b[..6 * edof];
    tet_strain_displacement_matrix(grads, b)?;

    let mut strain_increment = [0.0_f64; 6];
    for ((slot, row), &committed_strain) in strain_increment
        .iter_mut()
        .zip(b.chunks_exact(edof))
        .zip(committed.strain.iter())
    {
        let strain: f64 = row.iter().zip(u_e.iter()).map(|(bv, uv)| bv * uv).sum();
        *slot = strain - committed_strain;
    }
    let update = model
        .update(committed, &strain_increment)
        .map_err(|err| FemrError::SolverFailure(format!("J2 return mapping failed: {err}")))?;

    tet_accumulate_bt_d_b_upper(b, &update.tangent_pa, dv, &mut scratch.ke[..edof * edof])?;
    for (c, fe) in scratch.fe[..edof].iter_mut().enumerate() {
        let mut bt_sigma = 0.0_f64;
        for (row, &s) in b.chunks_exact(edof).zip(update.stress_pa.iter()) {
            bt_sigma += row[c] * s;
        }
        *fe += dv * bt_sigma;
    }
    Ok(update.state)
}

/// Scatters the element tangent (read from its upper triangle) and internal force.
fn scatter_element(
    elem: &[usize],
    scratch: &ElementScratch,
    builder: &mut TripletCsrBuilder,
    f_int: &mut [f64],
) {
    let edof = scratch.edof;
    let ke = &scratch.ke[..edof * edof];
    for (a, &na) in elem.iter().enumerate() {
        for da in 0..3 {
            let i = 3 * a + da;
            let gi = 3 * na + da;
            f_int[gi] += scratch.fe[i];
            for (bn, &nb) in elem.iter().enumerate() {
                for db in 0..3 {
                    let j = 3 * bn + db;
                    let v = if i <= j {
                        ke[i * edof + j]
                    } else {
                        ke[j * edof + i]
                    };
                    builder.add(gi, 3 * nb + db, v);
                }
            }
        }
    }
}

/// Returns the J2 model of element `ei` from a validated assignment.
fn material_at<'m>(
    materials: &'m [J2Plasticity],
    ids: Option<&[usize]>,
    ei: usize,
) -> Result<&'m J2Plasticity, FemrError> {
    let idx = match ids {
        Some(ids) => ids.get(ei).copied().ok_or_else(|| {
            FemrError::InvalidParameter(format!("element {ei} has no material index"))
        })?,
        None => 0,
    };
    materials.get(idx).ok_or_else(|| {
        FemrError::InvalidParameter(format!(
            "element {ei} material index {idx} >= material count ({})",
            materials.len()
        ))
    })
}

fn state_at(states: &[J2State], idx: usize) -> Result<&J2State, FemrError> {
    states.get(idx).ok_or_else(|| {
        FemrError::InvalidParameter(format!("Gauss-point state {idx} is out of range"))
    })
}

fn store_state(states: &mut [J2State], idx: usize, state: J2State) -> Result<(), FemrError> {
    let slot = states.get_mut(idx).ok_or_else(|| {
        FemrError::InvalidParameter(format!("Gauss-point state {idx} is out of range"))
    })?;
    *slot = state;
    Ok(())
}

/// Prefixes an element index to invalid-parameter errors.
fn at_element(err: FemrError, ei: usize) -> FemrError {
    match err {
        FemrError::InvalidParameter(msg) => {
            FemrError::InvalidParameter(format!("element {ei}: {msg}"))
        }
        FemrError::SolverFailure(msg) => FemrError::SolverFailure(format!("element {ei}: {msg}")),
        other => other,
    }
}

/// Solves small-strain J2 (von Mises) elastoplastic statics on a `Tet4` or `Tet10` mesh by
/// incremental load stepping and Newton-Raphson iterations with the consistent tangent.
///
/// Each element carries a [`J2Plasticity`] through `problem.materials`. Nodal loads, surface
/// tractions, and prescribed support displacements are applied proportionally in
/// `config.load_steps` equal increments; every Gauss point (one per `Tet4`, four per `Tet10`)
/// is integrated by radial return from its state at the end of the previous step. See
/// [`solve_nonlinear_static`] for the convergence test and tangent solves.
///
/// Returns [`FemrError::Cancelled`] when `options.cancel` is set, and
/// [`FemrError::InvalidParameter`] or [`FemrError::DegenerateGeometry`] for an invalid config,
/// dtype, mesh, support set, material assignment, or load. A step that does not converge is
/// still committed; check [`TetElastoplasticSolution::converged`].
pub fn solve_tet_elastoplastic<R>(
    client: &R::Client,
    problem: &TetStructuralProblem<'_, J2Plasticity>,
    config: &NewtonConfig,
    options: &SolveOptions,
) -> Result<TetElastoplasticSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    options.check_cancelled()?;
    config.validate()?;
    check_float_dtype::<R>(config.dtype)?;
    let mut plastic = TetElastoplasticProblem::new(problem, options)?;
    let newton = solve_nonlinear_static::<R, _>(client, &mut plastic, config, options)?;
    plastic.finish(newton)
}
