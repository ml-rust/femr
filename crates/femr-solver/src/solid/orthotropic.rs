//! Linear static analysis of orthotropic `Tet4`/`Tet10` meshes with per-element material-axis
//! orientation, material-axis stresses, Tsai-Wu failure indices, and Goodman fatigue safety
//! factors.

use femr_core::{FemrError, TetElements, TetMesh};
use femr_elements::{tet4_stress, tet10_gauss_stresses};
use femr_material::{
    FatigueSpec, MaterialOrientation, OrthotropicMaterial, TsaiWuStrengths, goodman_safety_factor,
};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use crate::options::{SolveOptions, check_cancelled};
use crate::solid::assembly::{assemble_loads, assemble_stiffness, coords4, coords10, gather_u};
use crate::solid::elasticity::{
    ElementStiffness, ResolvedStiffness, TetOrientations, material_error,
};
use crate::solid::problem::TetStructuralProblem;
use crate::solid::static_solve::{
    TetStaticConfig, check_static_inputs, max_von_mises, solve_static_system,
};
use crate::solid::stress::recover_stress_detail;

/// Optional failure and fatigue checks of [`solve_tet_orthotropic_static`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OrthotropicChecks<'a> {
    /// Tsai-Wu strengths (Pa, material axes) for the per-element failure index.
    pub tsai_wu: Option<&'a TsaiWuStrengths>,
    /// S-N and Goodman specification (Pa) for the per-element fatigue safety factor.
    pub fatigue: Option<&'a FatigueSpec>,
}

/// Linear static solution of an orthotropic tetrahedral problem in SI units.
///
/// Stress vectors use Voigt order `[s11/sxx, s22/syy, s33/szz, s12/sxy, s23/syz, s13/sxz]`
/// with tensor shear stresses.
#[derive(Debug, Clone, PartialEq)]
pub struct TetOrthotropicSolution {
    /// Nodal displacements `[ux, uy, uz]` in meters.
    pub displacements_m: Vec<[f64; 3]>,
    /// Maximum nodal displacement magnitude in meters.
    pub max_displacement_m: f64,
    /// Element Cauchy stress in global axes in Pa (constant for `Tet4`, Gauss-point mean for
    /// `Tet10`).
    pub element_stress_pa: Vec<[f64; 6]>,
    /// [`Self::element_stress_pa`] rotated into each element's material axes in Pa.
    pub element_material_stress_pa: Vec<[f64; 6]>,
    /// Representative element von Mises stress in Pa (constant for `Tet4`, Gauss-point maximum
    /// for `Tet10`).
    pub element_von_mises_pa: Vec<f64>,
    /// Averaged nodal Cauchy stress in global axes in Pa (`Tet10` Gauss values extrapolated
    /// to corners and edge-averaged to midsides first).
    pub nodal_stress_pa: Vec<[f64; 6]>,
    /// Maximum element von Mises stress in Pa.
    pub max_von_mises_pa: f64,
    /// Element Tsai-Wu failure index (Gauss-point maximum for `Tet10`; `>= 1` predicts
    /// failure) when [`OrthotropicChecks::tsai_wu`] is given.
    pub element_tsai_wu_index: Option<Vec<f64>>,
    /// Largest element Tsai-Wu index, floored at `0`.
    pub max_tsai_wu_index: Option<f64>,
    /// Element Goodman fatigue safety factor from the element von Mises stress as the peak of
    /// a cycle with the specification's stress ratio, when [`OrthotropicChecks::fatigue`] is
    /// given.
    pub element_fatigue_safety_factor: Option<Vec<f64>>,
    /// Smallest element fatigue safety factor.
    pub min_fatigue_safety_factor: Option<f64>,
    /// Free-DOF equilibrium residual `||K_ff u_f - (f_f - K_fc u_c)||_2` in N.
    pub equilibrium_residual: f64,
    /// Nodal reaction forces `[Rx, Ry, Rz]` in N (`[0, 0, 0]` on unrestrained DOFs).
    pub reaction_forces_n: Vec<[f64; 3]>,
    /// Sum of reaction forces in N.
    pub total_reaction_n: [f64; 3],
    /// Sum of applied nodal and traction loads in N.
    pub total_applied_load_n: [f64; 3],
    /// Translational reaction balance `||total_applied_load_n + total_reaction_n||_2` in N.
    pub reaction_balance_residual: f64,
}

/// Solves 3D linear static orthotropic elasticity `K u = f` on a `Tet4` or `Tet10` mesh.
///
/// Each element's material-axis stiffness is rotated to global axes by its orientation with
/// the 3D Bond transformation `D = M(Q) D_material M(Q)^T`. Reports global and material-axis
/// stresses, and optionally Tsai-Wu failure indices and Goodman fatigue safety factors.
/// Rejects an orientation count that does not match the element count, invalid check
/// parameters, degenerate meshes, and supports that leave a rigid-body mode free; polls
/// `options.cancel` during assembly and the iterative solve.
pub fn solve_tet_orthotropic_static<R>(
    client: &R::Client,
    problem: &TetStructuralProblem<'_, OrthotropicMaterial>,
    orientations: TetOrientations<'_>,
    checks: &OrthotropicChecks<'_>,
    config: &TetStaticConfig,
    options: &SolveOptions,
) -> Result<TetOrthotropicSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = options.cancel.as_deref();
    let mesh = problem.mesh;
    check_static_inputs::<R>(mesh, problem.supports, config, cancel)?;
    if let Some(strengths) = checks.tsai_wu {
        strengths.validate().map_err(material_error)?;
    }
    if let Some(spec) = checks.fatigue {
        spec.validate().map_err(material_error)?;
    }
    let n_elems = mesh.elements.len();
    let mats = problem.materials.resolve_oriented(orientations, n_elems)?;

    let k_global = assemble_stiffness(mesh, &mats, cancel)?;
    check_cancelled(cancel)?;
    let f_global = assemble_loads(mesh, problem.nodal_loads, problem.tractions)?;
    let sys = solve_static_system::<R>(
        client,
        mesh,
        problem.supports,
        &k_global,
        &f_global,
        config,
        cancel,
    )?;

    let stress = recover_stress_detail(mesh, &mats, &sys.full_u, None)?;
    let max_von_mises_pa = max_von_mises(&stress.field.element_von_mises_pa);
    let element_material_stress_pa = stress
        .element_stress_pa
        .iter()
        .enumerate()
        .map(|(ei, s)| -> Result<[f64; 6], FemrError> {
            Ok(orientation_of(orientations, ei)?.stress_to_material(s))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let element_tsai_wu_index = checks
        .tsai_wu
        .map(|strengths| element_tsai_wu(mesh, &mats, orientations, &sys.full_u, strengths))
        .transpose()?;
    let max_tsai_wu_index = element_tsai_wu_index.as_ref().map(|idx| {
        idx.iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .max(0.0)
    });
    let element_fatigue_safety_factor = checks
        .fatigue
        .map(|spec| element_fatigue(&stress.field.element_von_mises_pa, spec))
        .transpose()?;
    let min_fatigue_safety_factor = element_fatigue_safety_factor
        .as_ref()
        .map(|sf| sf.iter().copied().fold(f64::INFINITY, f64::min));

    Ok(TetOrthotropicSolution {
        displacements_m: sys.displacements_m,
        max_displacement_m: sys.max_displacement_m,
        element_stress_pa: stress.element_stress_pa,
        element_material_stress_pa,
        element_von_mises_pa: stress.field.element_von_mises_pa,
        nodal_stress_pa: stress.field.nodal_stress_pa,
        max_von_mises_pa,
        element_tsai_wu_index,
        max_tsai_wu_index,
        element_fatigue_safety_factor,
        min_fatigue_safety_factor,
        equilibrium_residual: sys.equilibrium_residual,
        reaction_forces_n: sys.report.reaction_forces_n,
        total_reaction_n: sys.report.net_reaction_force_n,
        total_applied_load_n: sys.report.net_applied_force_n,
        reaction_balance_residual: sys.report.force_imbalance_n,
    })
}

fn orientation_of(
    orientations: TetOrientations<'_>,
    element: usize,
) -> Result<&MaterialOrientation, FemrError> {
    orientations.of(element).ok_or_else(|| {
        FemrError::InvalidParameter(format!("element {element} has no material orientation"))
    })
}

/// Tsai-Wu index of each element from its Gauss-point stresses rotated to material axes
/// (`Tet4`: the constant stress; `Tet10`: maximum over the 4 Gauss points).
fn element_tsai_wu(
    mesh: &TetMesh,
    mats: &ResolvedStiffness<'_>,
    orientations: TetOrientations<'_>,
    full_u: &[f64],
    strengths: &TsaiWuStrengths,
) -> Result<Vec<f64>, FemrError> {
    let index = |ei: usize, stress: &[f64; 6]| -> Result<f64, FemrError> {
        let material_stress = orientation_of(orientations, ei)?.stress_to_material(stress);
        strengths.index(&material_stress).map_err(material_error)
    };
    let mut out = Vec::with_capacity(mesh.elements.len());
    match &mesh.elements {
        TetElements::Tet4(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                let u_e = gather_u::<12>(e, full_u);
                let s = tet4_stress(&coords4(&mesh.nodes, e), mats.element_d(ei), &u_e)?;
                out.push(index(ei, &s)?);
            }
        }
        TetElements::Tet10(elements) => {
            for (ei, e) in elements.iter().enumerate() {
                let u_e = gather_u::<30>(e, full_u);
                let gp = tet10_gauss_stresses(&coords10(&mesh.nodes, e), mats.element_d(ei), &u_e);
                let mut max_index = f64::NEG_INFINITY;
                for s in &gp {
                    max_index = max_index.max(index(ei, s)?);
                }
                out.push(max_index);
            }
        }
    }
    Ok(out)
}

/// Goodman safety factor of each element with its von Mises stress as the cycle peak:
/// `sigma_a = (1 - R) / 2 * sigma_max`, `sigma_m = (1 + R) / 2 * sigma_max`.
fn element_fatigue(
    element_von_mises_pa: &[f64],
    spec: &FatigueSpec,
) -> Result<Vec<f64>, FemrError> {
    element_von_mises_pa
        .iter()
        .map(|&sigma_max| {
            let sigma_a = 0.5 * (1.0 - spec.stress_ratio_r) * sigma_max;
            let sigma_m = 0.5 * (1.0 + spec.stress_ratio_r) * sigma_max;
            goodman_safety_factor(sigma_a, sigma_m, spec).map_err(material_error)
        })
        .collect()
}
