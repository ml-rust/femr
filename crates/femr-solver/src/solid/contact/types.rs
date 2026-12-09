//! Inputs, configurations, and results of tetrahedral contact solves in SI units.

use femr_core::FemrError;
use numr::dtype::DType;

use crate::solid::linear::SparsePreconditioner;
use crate::solid::nonlinear::{LineSearch, LoadStepSummary, NewtonConfig};
use crate::solid::static_solve::TetStaticSolution;
use crate::solid::vec3::{norm3, scale3};

/// Rigid frictionless half-space bounded by a plane through `origin_m` with admissible-side
/// normal `normal`.
///
/// A node at current position `x` has signed gap `g = (x - origin_m) . n_hat`; when `g < 0` the
/// wall pushes it back with force `penalty_stiffness_n_per_m * (-g) * n_hat`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigidContactPlane {
    /// Point on the plane in m.
    pub origin_m: [f64; 3],
    /// Normal pointing from the wall into the admissible half-space (any non-zero length).
    pub normal: [f64; 3],
    /// Normal penalty stiffness per active node in N/m (`> 0`).
    pub penalty_stiffness_n_per_m: f64,
}

impl RigidContactPlane {
    /// Validates the plane and returns its unit normal.
    pub fn unit_normal(&self) -> Result<[f64; 3], FemrError> {
        if !self.origin_m.iter().all(|c| c.is_finite()) {
            return Err(FemrError::InvalidParameter(format!(
                "contact plane origin_m must be finite, got {:?}",
                self.origin_m
            )));
        }
        if !self.normal.iter().all(|c| c.is_finite()) {
            return Err(FemrError::InvalidParameter(format!(
                "contact plane normal must be finite, got {:?}",
                self.normal
            )));
        }
        let n_len = norm3(self.normal);
        if !n_len.is_finite() || n_len <= 1e-12 {
            return Err(FemrError::InvalidParameter(
                "contact plane normal must have non-zero length".to_string(),
            ));
        }
        if !self.penalty_stiffness_n_per_m.is_finite() || self.penalty_stiffness_n_per_m <= 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "contact plane penalty_stiffness_n_per_m must be finite and > 0, got {}",
                self.penalty_stiffness_n_per_m
            )));
        }
        Ok(scale3(self.normal, n_len.recip()))
    }
}

/// Configuration of [`solve_tet_plane_contact`](crate::solid::contact::solve_tet_plane_contact).
///
/// The load is applied in one step; the Newton-Raphson passes iterate the active set and the
/// displacement together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaneContactConfig {
    /// Maximum Newton-Raphson passes (`>= 1`).
    pub max_iterations: usize,
    /// Relative free-DOF residual tolerance: converged when the active set is unchanged and
    /// `||r_f|| <= tolerance * max(||f_ext,f||, 1 N)` (`> 0`).
    pub tolerance: f64,
    /// Conjugate-gradient preconditioner of the tangent solves.
    pub preconditioner: SparsePreconditioner,
    /// Floating-point precision of the tangent solves on the runtime (`F64` or `F32`).
    pub dtype: DType,
}

impl Default for PlaneContactConfig {
    fn default() -> Self {
        Self {
            max_iterations: 25,
            tolerance: 1e-8,
            preconditioner: SparsePreconditioner::Jacobi,
            dtype: DType::F64,
        }
    }
}

impl PlaneContactConfig {
    /// Validates the iteration cap and tolerance.
    pub fn validate(&self) -> Result<(), FemrError> {
        self.newton_config().validate()
    }

    /// Driver configuration: one load step, full Newton steps.
    pub(crate) const fn newton_config(&self) -> NewtonConfig {
        NewtonConfig {
            load_steps: 1,
            max_iterations: self.max_iterations,
            tolerance: self.tolerance,
            preconditioner: self.preconditioner,
            line_search: LineSearch::None,
            dtype: self.dtype,
        }
    }
}

/// Result of [`solve_tet_plane_contact`](crate::solid::contact::solve_tet_plane_contact) in SI
/// units. Contact quantities are evaluated at the final displacement with gap threshold `0`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneContactSolution {
    /// Nodal displacements `[ux, uy, uz]` in m.
    pub displacements_m: Vec<[f64; 3]>,
    /// Representative element von Mises stress in Pa.
    pub element_von_mises_pa: Vec<f64>,
    /// Averaged nodal Cauchy stress `[sxx, syy, szz, sxy, syz, szx]` in Pa.
    pub nodal_stress_pa: Vec<[f64; 6]>,
    /// Maximum nodal displacement magnitude in m.
    pub max_displacement_m: f64,
    /// Maximum element von Mises stress in Pa.
    pub max_von_mises_pa: f64,
    /// Sorted indices of nodes penetrating at least one plane (`g < 0`).
    pub active_contact_nodes: Vec<usize>,
    /// Maximum penetration depth `max(-g, 0)` over nodes and planes in m.
    pub max_penetration_m: f64,
    /// Sum of normal contact force magnitudes `sum(k_p * (-g))` over active node-plane pairs
    /// in N.
    pub total_contact_reaction_n: f64,
    /// Force exerted by the planes on each node in N (`[0, 0, 0]` when not in contact).
    pub contact_forces_n: Vec<[f64; 3]>,
    /// Support reaction forces `K u + f_contact - f_ext` on restrained DOFs in N (`0` on free
    /// DOFs).
    pub reaction_forces_n: Vec<[f64; 3]>,
    /// Sum of support reaction forces in N.
    pub total_reaction_n: [f64; 3],
    /// Free-DOF equilibrium residual `||f_ext - K u - f_contact||_2` in N.
    pub equilibrium_residual: f64,
    /// Newton-Raphson passes executed (each evaluates the residual and active set; every pass
    /// but a converged last one is followed by a tangent solve).
    pub iterations: usize,
    /// Convergence record of the load step (tangent solves and residual history in N).
    pub newton: LoadStepSummary,
    /// `true` when the active set and residual converged within `max_iterations`.
    pub converged: bool,
}

/// Node-to-face contact pair between a slave node and a master corner triangle.
///
/// The master normal follows the right-hand rule on `master_face` (`(x1 - x0) x (x2 - x0)`) and
/// must point from the master body toward the slave node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactPair {
    /// Slave mesh node index.
    pub slave_node: usize,
    /// Master triangle corner node indices `[m0, m1, m2]`.
    pub master_face: [usize; 3],
    /// Normal penalty stiffness `k_n` in N/m (`> 0`); the stick tangential stiffness is
    /// `0.5 k_n`.
    pub normal_stiffness_n_per_m: f64,
    /// Coulomb friction coefficient `mu >= 0` (`0` for frictionless contact).
    pub friction_coefficient: f64,
    /// Tributary area of the slave node in `m^2` (`> 0`), used for the contact pressure.
    pub contact_area_m2: f64,
}

/// Contact state of a pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContactState {
    /// Open contact with zero normal force.
    Separated,
    /// Closed contact with tangential force strictly inside the Coulomb cone (or frictionless
    /// closed contact).
    Stick,
    /// Closed contact sliding on the Coulomb cone (`||f_t|| = mu f_n`).
    Slip,
}

/// Contact quantities of one pair at the final iterate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactPairResult {
    /// Compressive normal contact force `f_n >= 0` in N.
    pub normal_force_n: f64,
    /// Normal contact pressure `f_n / A` in Pa.
    pub contact_pressure_pa: f64,
    /// Tangential friction force magnitude in N.
    pub tangential_force_n: f64,
    /// Final normal gap in m (`< 0` is residual interpenetration).
    pub final_gap_m: f64,
    /// Tangential relative displacement magnitude in m.
    pub slip_m: f64,
    /// Final contact state.
    pub state: ContactState,
}

/// Configuration of [`solve_tet_pair_contact`](crate::solid::contact::solve_tet_pair_contact).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairContactConfig {
    /// Maximum outer augmented-Lagrangian iterations, one linear solve each (`>= 1`).
    pub max_iterations: usize,
    /// Maximum residual interpenetration in m (`> 0`).
    pub gap_tolerance_m: f64,
    /// Relative contact force update tolerance (`> 0`): converged when the largest multiplier
    /// change is `<= force_tolerance * max(largest normal force, 1 N)`.
    pub force_tolerance: f64,
    /// Floating-point precision of the linear solves on the runtime (`F64` or `F32`).
    pub dtype: DType,
}

impl Default for PairContactConfig {
    fn default() -> Self {
        Self {
            max_iterations: 40,
            gap_tolerance_m: 1e-9,
            force_tolerance: 1e-6,
            dtype: DType::F64,
        }
    }
}

impl PairContactConfig {
    /// Validates the iteration cap and tolerances.
    pub fn validate(&self) -> Result<(), FemrError> {
        if self.max_iterations == 0 {
            return Err(FemrError::InvalidParameter(
                "PairContactConfig max_iterations must be >= 1".to_string(),
            ));
        }
        if !self.gap_tolerance_m.is_finite() || self.gap_tolerance_m <= 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "PairContactConfig gap_tolerance_m must be finite and > 0, got {}",
                self.gap_tolerance_m
            )));
        }
        if !self.force_tolerance.is_finite() || self.force_tolerance <= 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "PairContactConfig force_tolerance must be finite and > 0, got {}",
                self.force_tolerance
            )));
        }
        Ok(())
    }
}

/// Record of one outer augmented-Lagrangian iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactIterationRecord {
    /// Free-DOF residual of the linear solve in N.
    pub equilibrium_residual: f64,
    /// Largest penetration of a closed pair after the solve in m.
    pub max_penetration_m: f64,
    /// Largest normal or tangential multiplier change in N.
    pub max_force_change_n: f64,
    /// Force scale `max(largest normal force, 1 N)` of the force test in N.
    pub force_scale_n: f64,
    /// `true` when any pair changed state.
    pub state_changed: bool,
}

/// Result of [`solve_tet_pair_contact`](crate::solid::contact::solve_tet_pair_contact).
#[derive(Debug, Clone, PartialEq)]
pub struct PairContactSolution {
    /// Displacement, stress, and support reaction fields. `equilibrium_residual` is the
    /// free-DOF residual of the last linear solve; reactions are `K_c u - f_c` of that solve
    /// (contact terms included), so `reaction_balance_residual` checks global equilibrium.
    pub structural: TetStaticSolution,
    /// Per-pair forces, pressure, gap, slip, and state, in input order.
    pub pairs: Vec<ContactPairResult>,
    /// Outer augmented-Lagrangian iterations executed.
    pub iterations: usize,
    /// Per-iteration convergence records.
    pub history: Vec<ContactIterationRecord>,
    /// `true` when the states, gaps, and forces converged within `max_iterations`.
    pub converged: bool,
}

/// Pretensioned bolt across a split shank cross-section.
///
/// Each pair `(upper_node, lower_node)` links coincident nodes on the `+axis` and `-axis` sides
/// of the pretension cut. The preload step applies equal and opposite axial forces totalling
/// `pretension_force_n` that pull the two sides together; the service step locks the resulting
/// axial closure while the external loads act.
#[derive(Debug, Clone, PartialEq)]
pub struct BoltSpec {
    /// Target axial pretension force `F_p` in N (`>= 0`).
    pub pretension_force_n: f64,
    /// Bolt axis from the lower toward the upper side of the cut (any non-zero length).
    pub axis: [f64; 3],
    /// Split-section node pairs `(upper_node, lower_node)` across the cut (non-empty).
    pub split_node_pairs: Vec<(usize, usize)>,
    /// Penalty stiffness of the transverse tie, the planar-section coupling, and the
    /// service-step axial lock, per split pair in N/m (`> 0`).
    pub lock_stiffness_n_per_m: f64,
}

/// Configuration of [`solve_tet_bolt_preload`](crate::solid::contact::solve_tet_bolt_preload).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BoltPreloadConfig {
    /// Augmented-Lagrangian loop of each step (iteration cap, gap and force tolerances,
    /// precision of the linear solves).
    pub contact: PairContactConfig,
}

impl BoltPreloadConfig {
    /// Validates the contact loop configuration.
    pub fn validate(&self) -> Result<(), FemrError> {
        self.contact.validate()
    }
}

/// Per-bolt result of a two-step bolt preload solve.
#[derive(Debug, Clone, PartialEq)]
pub struct BoltResult {
    /// Target pretension force `F_p` of the input spec in N.
    pub target_force_n: f64,
    /// Preload-step axial closure `delta_p = (u_lower - u_upper) . axis` of every split pair
    /// in m, in input order.
    pub pair_closures_m: Vec<f64>,
    /// Mean of `pair_closures_m` in m.
    pub pretension_closure_m: f64,
    /// Axial bolt force after the service step,
    /// `sum(F_p / n_pairs + k_lock ((u_upper - u_lower) . axis + delta_p))`, in N.
    pub final_axial_force_n: f64,
}

/// Result of [`solve_tet_bolt_preload`](crate::solid::contact::solve_tet_bolt_preload).
#[derive(Debug, Clone, PartialEq)]
pub struct BoltPreloadSolution {
    /// Preload step: pretension forces and prescribed supports only, no external load.
    pub preload: PairContactSolution,
    /// Service step: axial closures locked, external loads applied. Its `pairs` are the final
    /// joint contact states.
    pub service: PairContactSolution,
    /// Per-bolt targets, closures, and final axial forces, in input order.
    pub bolts: Vec<BoltResult>,
    /// Sum of service-step normal contact forces over all pairs in N.
    pub flange_clamping_force_n: f64,
    /// `true` when at least one contact pair is given and every pair is `Separated` after the
    /// service step.
    pub flange_separated: bool,
    /// `true` when both steps converged.
    pub converged: bool,
}
