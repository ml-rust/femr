//! Frictionless penalty contact of an elastic tetrahedral body against rigid planes: a
//! [`NonlinearProblem`] whose active set is iterated by [`solve_nonlinear_static`].

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use femr_core::{FemrError, TetMesh};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use crate::options::{SolveOptions, check_cancelled};
use crate::solid::assembly::{assemble_loads, assemble_stiffness};
use crate::solid::contact::types::{PlaneContactConfig, PlaneContactSolution, RigidContactPlane};
use crate::solid::csr::{TripletCsrBuilder, add_rank1, matvec_into};
use crate::solid::nonlinear::{NewtonSolution, NonlinearProblem, solve_nonlinear_static};
use crate::solid::problem::{
    TetMaterials, TetStructuralProblem, collect_support_maps, partition_dofs, validate_mesh,
};
use crate::solid::stress::recover_stresses;
use crate::solid::vec3::{dot3, nodal_displacements, sub3};
use crate::sparse::SparseCsrMatrix;
use crate::tensor_bridge::check_float_dtype;

/// Gap below which a node enters the active set on the first pass of a load step, in m (the
/// millimetre reference uses `1e-12 mm`). Nodes resting exactly on a plane then stiffen the
/// first tangent, so a body held only by contact is not singular.
const FIRST_PASS_GAP_THRESHOLD_M: f64 = 1e-15;

/// Validated plane with unit normal.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PreparedPlane {
    origin_m: [f64; 3],
    normal: [f64; 3],
    penalty: f64,
}

/// Frictionless rigid-plane penalty contact problem on an elastic `Tet4`/`Tet10` mesh for
/// [`solve_nonlinear_static`].
///
/// [`assemble`](NonlinearProblem::assemble) returns `K + sum(k_p n n^T)` and
/// `K u + sum(k_p g n)` over node-plane pairs with gap `g` below the threshold (`1e-15 m` on
/// the first pass of a step, `0` after).
/// [`update_active_set`](NonlinearProblem::update_active_set) reports a change on the first
/// pass of every step, so at least one tangent solve runs, and afterwards whenever the active
/// set differs from the previous pass. Nodes restrained in all three directions never contact.
/// Build one problem per solve.
#[derive(Debug, Clone)]
pub struct PlaneContactProblem<'a> {
    mesh: &'a TetMesh,
    materials: TetMaterials<'a>,
    stiffness: SparseCsrMatrix,
    f_ext: Vec<f64>,
    fixed: Vec<[bool; 3]>,
    free: Vec<usize>,
    constrained: Vec<usize>,
    prescribed_m: Vec<f64>,
    contact_nodes: Vec<usize>,
    planes: Vec<PreparedPlane>,
    active: Vec<(usize, usize)>,
    previous_active: Vec<(usize, usize)>,
    first_pass: bool,
    cancel: Option<Arc<AtomicBool>>,
}

impl<'a> PlaneContactProblem<'a> {
    /// Validates the mesh, materials, supports, loads, and planes and assembles the elastic
    /// stiffness.
    ///
    /// Supports need not restrain rigid-body motion: the planes may carry it. `options.cancel`
    /// is polled during assembly.
    pub fn new(
        problem: &TetStructuralProblem<'a>,
        planes: &[RigidContactPlane],
        options: &SolveOptions,
    ) -> Result<Self, FemrError> {
        let cancel = options.cancel.as_deref();
        let mesh = problem.mesh;
        validate_mesh(mesh)?;
        if planes.is_empty() {
            return Err(FemrError::InvalidParameter(
                "plane contact requires at least one rigid contact plane".to_string(),
            ));
        }
        let mut prepared = Vec::with_capacity(planes.len());
        for plane in planes {
            prepared.push(PreparedPlane {
                origin_m: plane.origin_m,
                normal: plane.unit_normal()?,
                penalty: plane.penalty_stiffness_n_per_m,
            });
        }
        for bc in problem.supports {
            if !bc.prescribed_m.iter().all(|v| v.is_finite()) {
                return Err(FemrError::InvalidParameter(
                    "support prescribed_m contains a non-finite value".to_string(),
                ));
            }
        }
        let mats = problem.materials.resolve(mesh.elements.len())?;
        let stiffness = assemble_stiffness(mesh, &mats, cancel)?;
        let f_ext = assemble_loads(mesh, problem.nodal_loads, problem.tractions)?;
        let (fixed, prescribed) = collect_support_maps(mesh.nodes.len(), problem.supports)?;
        let (free, constrained, prescribed_m) = partition_dofs(&fixed, &prescribed);
        let contact_nodes = fixed
            .iter()
            .enumerate()
            .filter_map(|(ni, flags)| (!flags.iter().all(|&f| f)).then_some(ni))
            .collect();
        Ok(Self {
            mesh,
            materials: problem.materials,
            stiffness,
            f_ext,
            fixed,
            free,
            constrained,
            prescribed_m,
            contact_nodes,
            planes: prepared,
            active: Vec::new(),
            previous_active: Vec::new(),
            first_pass: true,
            cancel: options.cancel.clone(),
        })
    }

    /// Node-plane pairs `(node, plane)` found active by the last assembly, sorted.
    #[must_use]
    pub fn active_pairs(&self) -> &[(usize, usize)] {
        &self.active
    }

    /// Builds the solution from the driver result `newton` of a single-step solve of this
    /// problem, re-evaluating contact at the final displacement with gap threshold `0`.
    ///
    /// Fails when `newton` does not match this problem (displacement length or not exactly one
    /// load step).
    pub fn finish(self, newton: NewtonSolution) -> Result<PlaneContactSolution, FemrError> {
        let n_nodes = self.mesh.nodes.len();
        let n_dof = n_nodes * 3;
        let u = newton.displacement;
        if u.len() != n_dof {
            return Err(FemrError::InvalidParameter(format!(
                "Newton displacement length ({}) does not match ndof ({n_dof})",
                u.len()
            )));
        }
        let mut steps = newton.load_steps.into_iter();
        let (Some(step), None) = (steps.next(), steps.next()) else {
            return Err(FemrError::InvalidParameter(
                "plane contact expects exactly one Newton load step".to_string(),
            ));
        };

        let mut f_contact = vec![0.0_f64; n_dof];
        let mut contact_forces_n = vec![[0.0_f64; 3]; n_nodes];
        let mut active_contact_nodes = Vec::new();
        let mut max_penetration_m = 0.0_f64;
        let mut total_contact_reaction_n = 0.0_f64;
        for &ni in &self.contact_nodes {
            let x = current_position(self.mesh, &u, ni);
            let mut in_contact = false;
            for plane in &self.planes {
                let gap = dot3(sub3(x, plane.origin_m), plane.normal);
                if gap < 0.0 {
                    let penetration = -gap;
                    in_contact = true;
                    max_penetration_m = max_penetration_m.max(penetration);
                    total_contact_reaction_n += plane.penalty * penetration;
                    for d in 0..3 {
                        f_contact[3 * ni + d] += plane.penalty * gap * plane.normal[d];
                        contact_forces_n[ni][d] -= plane.penalty * gap * plane.normal[d];
                    }
                }
            }
            if in_contact {
                active_contact_nodes.push(ni);
            }
        }

        let mut ku = vec![0.0_f64; n_dof];
        matvec_into(&self.stiffness, &u, &mut ku)?;
        let mut res_sq = 0.0_f64;
        let mut reaction_forces_n = vec![[0.0_f64; 3]; n_nodes];
        let mut total_reaction_n = [0.0_f64; 3];
        for (ni, flags) in self.fixed.iter().enumerate() {
            for (d, &is_fixed) in flags.iter().enumerate() {
                let g = 3 * ni + d;
                let unbalanced = ku[g] + f_contact[g] - self.f_ext[g];
                if is_fixed {
                    reaction_forces_n[ni][d] = unbalanced;
                    total_reaction_n[d] += unbalanced;
                } else {
                    res_sq += unbalanced * unbalanced;
                }
            }
        }

        let (displacements_m, max_displacement_m) = nodal_displacements(&u);
        let mats = self.materials.resolve(self.mesh.elements.len())?;
        let stress = recover_stresses(self.mesh, &mats, &u)?;
        let max_von_mises_pa = stress
            .element_von_mises_pa
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);

        Ok(PlaneContactSolution {
            displacements_m,
            element_von_mises_pa: stress.element_von_mises_pa,
            nodal_stress_pa: stress.nodal_stress_pa,
            max_displacement_m,
            max_von_mises_pa,
            active_contact_nodes,
            max_penetration_m,
            total_contact_reaction_n,
            contact_forces_n,
            reaction_forces_n,
            total_reaction_n,
            equilibrium_residual: res_sq.sqrt(),
            iterations: step.residual_history.len(),
            converged: newton.converged && step.converged,
            newton: step,
        })
    }
}

/// Current position `X + u` of node `ni` (`ni < node count`, `u.len() == 3 * node count`).
fn current_position(mesh: &TetMesh, u: &[f64], ni: usize) -> [f64; 3] {
    let x0 = mesh.nodes[ni];
    [
        x0[0] + u[3 * ni],
        x0[1] + u[3 * ni + 1],
        x0[2] + u[3 * ni + 2],
    ]
}

impl NonlinearProblem for PlaneContactProblem<'_> {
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
        self.first_pass = true;
        self.previous_active.clear();
    }

    fn external_force(&self, lambda: f64, out: &mut [f64]) {
        for (o, &f) in out.iter_mut().zip(self.f_ext.iter()) {
            *o = lambda * f;
        }
    }

    fn assemble(&mut self, u: &[f64]) -> Result<(SparseCsrMatrix, Vec<f64>), FemrError> {
        check_cancelled(self.cancel.as_deref())?;
        let n_dof = self.ndof();
        if u.len() != n_dof {
            return Err(FemrError::InvalidParameter(format!(
                "displacement length ({}) does not match ndof ({n_dof})",
                u.len()
            )));
        }
        let threshold = if self.first_pass {
            FIRST_PASS_GAP_THRESHOLD_M
        } else {
            0.0
        };
        let mut f_int = vec![0.0_f64; n_dof];
        matvec_into(&self.stiffness, u, &mut f_int)?;
        let mut penalty = TripletCsrBuilder::new(n_dof, n_dof);
        self.active.clear();
        for &ni in &self.contact_nodes {
            let x = current_position(self.mesh, u, ni);
            for (pi, plane) in self.planes.iter().enumerate() {
                let gap = dot3(sub3(x, plane.origin_m), plane.normal);
                if gap < threshold {
                    self.active.push((ni, pi));
                    let coeffs = [
                        (3 * ni, plane.normal[0]),
                        (3 * ni + 1, plane.normal[1]),
                        (3 * ni + 2, plane.normal[2]),
                    ];
                    for &(dof, n_d) in &coeffs {
                        f_int[dof] += plane.penalty * gap * n_d;
                    }
                    add_rank1(&mut penalty, &coeffs, plane.penalty);
                }
            }
        }
        let tangent = self.stiffness.add(&penalty.build())?;
        Ok((tangent, f_int))
    }

    fn commit(&mut self, _u: &[f64]) {}

    fn update_active_set(&mut self, _u: &[f64]) -> bool {
        let changed = self.first_pass || self.active != self.previous_active;
        self.first_pass = false;
        self.previous_active.clone_from(&self.active);
        changed
    }
}

/// Solves frictionless penalty contact between an elastic `Tet4`/`Tet10` body and one or more
/// rigid planes by Newton-Raphson iteration on the active set.
///
/// The load is applied in one step. Each pass assembles `K + sum(k_p n n^T)` over node-plane
/// pairs with negative gap (gap `< 1e-15 m` on the first pass, so bodies resting on a plane
/// are not singular), and the solve stops when the active set is unchanged from the previous
/// pass and the free-DOF residual meets `config.tolerance`; at least one tangent solve always
/// runs. Tangent solves use [`solve_nonlinear_static`]. Supports need not restrain rigid-body
/// motion that the planes carry.
///
/// Returns [`FemrError::Cancelled`] when `options.cancel` is set, and
/// [`FemrError::InvalidParameter`] or [`FemrError::DegenerateGeometry`] for an invalid config,
/// dtype, mesh, material assignment, support, load, or plane, or a failed tangent solve. An
/// unconverged solve still returns; check [`PlaneContactSolution::converged`].
pub fn solve_tet_plane_contact<R>(
    client: &R::Client,
    problem: &TetStructuralProblem<'_>,
    planes: &[RigidContactPlane],
    config: &PlaneContactConfig,
    options: &SolveOptions,
) -> Result<PlaneContactSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    options.check_cancelled()?;
    config.validate()?;
    check_float_dtype::<R>(config.dtype)?;
    let mut contact = PlaneContactProblem::new(problem, planes, options)?;
    let newton =
        solve_nonlinear_static::<R, _>(client, &mut contact, &config.newton_config(), options)?;
    contact.finish(newton)
}
