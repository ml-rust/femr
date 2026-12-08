//! Iterative P-Delta geometric nonlinear static solver (`(K + K_g(N)) u = F`) on `numr::Runtime`.

use std::collections::BTreeMap;

use femr_core::{ElementId, FemrError, LoadCase, NodeId, StructuralModel};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};

use crate::assembly::{
    GlobalDofMap, assemble_geometric_stiffness, assemble_geometric_stiffness_csr,
    assemble_load_vector, assemble_stiffness, assemble_stiffness_csr,
};
use crate::options::SolveOptions;
use crate::sparse::SPARSE_DOF_THRESHOLD;
use crate::static_solver::{
    StaticSolution, solve_with_sparse_stiffness_matrix, solve_with_stiffness_matrix,
};
use crate::tensor_bridge::check_float_dtype;

/// Configuration for iterative P-Delta geometric nonlinear static analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PDeltaConfig {
    /// Floating-point precision on `numr::Runtime` (`DType::F64` or `DType::F32`).
    pub dtype: DType,
    /// Maximum number of fixed-point tangent stiffness updates (`>= 1`).
    pub max_iterations: usize,
    /// Relative displacement convergence tolerance `||u^(k+1) - u^(k)||_2 / ||u^(k+1)||_2`.
    pub displacement_tol: f64,
}

impl Default for PDeltaConfig {
    fn default() -> Self {
        Self {
            dtype: DType::F64,
            max_iterations: 20,
            displacement_tol: 1e-6,
        }
    }
}

/// Output of a converged P-Delta geometric nonlinear static analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct PDeltaSolution {
    /// Final converged static solution under tangent stiffness `K + K_g(N)`.
    pub static_solution: StaticSolution,
    /// Number of P-Delta iterations performed.
    pub iterations: usize,
    /// Relative displacement norm change at convergence.
    pub max_relative_change: f64,
}

/// Solves geometric nonlinear P-Delta equilibrium `(K + K_g(N)) u = F` iteratively on `client`.
pub fn solve_pdelta<R>(
    client: &R::Client,
    model: &StructuralModel,
    load_case: &LoadCase,
    config: &PDeltaConfig,
) -> Result<PDeltaSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_pdelta_with_prescribed::<R>(client, model, load_case, None, config)
}

/// Solves geometric nonlinear P-Delta equilibrium `(K_ff + K_g_ff) u_f = F_f - (K_fc + K_g_fc) u_c`
/// iteratively on `client` with optional prescribed displacements `u_c`.
pub fn solve_pdelta_with_prescribed<R>(
    client: &R::Client,
    model: &StructuralModel,
    load_case: &LoadCase,
    prescribed: Option<&BTreeMap<NodeId, [Option<f64>; 6]>>,
    config: &PDeltaConfig,
) -> Result<PDeltaSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_pdelta_with_options::<R>(
        client,
        model,
        load_case,
        prescribed,
        config,
        &SolveOptions::default(),
    )
}

/// Solves geometric nonlinear P-Delta equilibrium `(K_ff + K_g_ff) u_f = F_f - (K_fc + K_g_fc) u_c`
/// iteratively on `client` with optional prescribed displacements `u_c` and runtime [`SolveOptions`].
pub fn solve_pdelta_with_options<R>(
    client: &R::Client,
    model: &StructuralModel,
    load_case: &LoadCase,
    prescribed: Option<&BTreeMap<NodeId, [Option<f64>; 6]>>,
    config: &PDeltaConfig,
    options: &SolveOptions,
) -> Result<PDeltaSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    options.check_cancelled()?;
    check_float_dtype::<R>(config.dtype)?;
    if config.max_iterations == 0 {
        return Err(FemrError::InvalidParameter(
            "P-Delta max_iterations must be >= 1".to_string(),
        ));
    }
    if !(config.displacement_tol.is_finite() && config.displacement_tol > 0.0) {
        return Err(FemrError::InvalidParameter(format!(
            "P-Delta displacement_tol must be finite and > 0, got {}",
            config.displacement_tol
        )));
    }
    model.validate()?;
    if model.elements.is_empty() {
        return Err(FemrError::InvalidParameter(
            "structural model contains no elements".to_string(),
        ));
    }

    let dof_map = GlobalDofMap::from_model(model)?;
    let f_global = assemble_load_vector(model, &dof_map, load_case)?;
    let u_c = dof_map.build_prescribed_vector(prescribed)?;
    options.check_cancelled()?;
    let cancel = options.cancel.as_deref();

    if dof_map.n_dof() > SPARSE_DOF_THRESHOLD {
        let k_elastic = assemble_stiffness_csr(model, &dof_map)?;
        return run_pdelta_iterations(
            &k_elastic,
            config.max_iterations,
            config.displacement_tol,
            options,
            |k_mat| {
                solve_with_sparse_stiffness_matrix::<R>(
                    client,
                    model,
                    load_case,
                    &dof_map,
                    k_mat,
                    &f_global,
                    &u_c,
                    config.dtype,
                    cancel,
                )
            },
            |k_base, axial_forces| {
                let kg = assemble_geometric_stiffness_csr(model, &dof_map, axial_forces)?;
                k_base.add(&kg)
            },
        );
    }

    let k_elastic = assemble_stiffness(model, &dof_map)?;
    run_pdelta_iterations(
        &k_elastic,
        config.max_iterations,
        config.displacement_tol,
        options,
        |k_mat| {
            solve_with_stiffness_matrix::<R>(
                client,
                model,
                load_case,
                &dof_map,
                k_mat,
                &f_global,
                &u_c,
                config.dtype,
                cancel,
            )
        },
        |k_base, axial_forces| {
            let mut k_tan = assemble_geometric_stiffness(model, &dof_map, axial_forces)?;
            for (g, &ke) in k_tan.iter_mut().zip(k_base.iter()) {
                *g += ke;
            }
            Ok(k_tan)
        },
    )
}

fn run_pdelta_iterations<K, FSolve, FTangent>(
    k_elastic: &K,
    max_iterations: usize,
    displacement_tol: f64,
    options: &SolveOptions,
    mut solve_step: FSolve,
    mut tangent_step: FTangent,
) -> Result<PDeltaSolution, FemrError>
where
    FSolve: FnMut(&K) -> Result<(StaticSolution, Vec<f64>), FemrError>,
    FTangent: FnMut(&K, &BTreeMap<ElementId, f64>) -> Result<K, FemrError>,
{
    let (sol_0, mut u_prev) = solve_step(k_elastic)?;
    let mut axial_forces = extract_beam_axial_forces(&sol_0.beam_end_forces);
    let mut last_change = f64::INFINITY;

    for iter in 1..=max_iterations {
        options.check_cancelled()?;
        let k_tan = tangent_step(k_elastic, &axial_forces)?;
        let (sol, u_curr) = solve_step(&k_tan)?;

        let rel_change = relative_l2_change(&u_prev, &u_curr);
        last_change = rel_change;
        if rel_change < displacement_tol {
            return Ok(PDeltaSolution {
                static_solution: sol,
                iterations: iter,
                max_relative_change: rel_change,
            });
        }

        u_prev = u_curr;
        axial_forces = extract_beam_axial_forces(&sol.beam_end_forces);
    }

    Err(FemrError::InvalidParameter(format!(
        "P-Delta analysis failed to converge in {max_iterations} iterations (relative change {last_change:.3e} >= tol {displacement_tol:.3e})"
    )))
}

/// Convenience wrapper running [`solve_pdelta`] on the default [`CpuRuntime`] client.
pub fn solve_pdelta_cpu(
    model: &StructuralModel,
    load_case: &LoadCase,
    config: &PDeltaConfig,
) -> Result<PDeltaSolution, FemrError> {
    solve_pdelta_cpu_with_options(model, load_case, config, &SolveOptions::default())
}

/// Convenience wrapper running [`solve_pdelta_with_options`] on the default [`CpuRuntime`] client.
pub fn solve_pdelta_cpu_with_options(
    model: &StructuralModel,
    load_case: &LoadCase,
    config: &PDeltaConfig,
    options: &SolveOptions,
) -> Result<PDeltaSolution, FemrError> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    solve_pdelta_with_options::<CpuRuntime>(&client, model, load_case, None, config, options)
}

fn extract_beam_axial_forces(
    end_forces: &BTreeMap<ElementId, [f64; 12]>,
) -> BTreeMap<ElementId, f64> {
    let mut axial = BTreeMap::new();
    for (&elem_id, forces) in end_forces {
        // Local end forces satisfy Fx1 = -N and Fx2 = +N under uniform axial force.
        axial.insert(elem_id, 0.5 * (forces[6] - forces[0]));
    }
    axial
}

fn relative_l2_change(u_prev: &[f64], u_curr: &[f64]) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut curr_sq = 0.0_f64;
    for (&prev, &curr) in u_prev.iter().zip(u_curr.iter()) {
        let diff = curr - prev;
        diff_sq += diff * diff;
        curr_sq += curr * curr;
    }
    let diff_norm = diff_sq.sqrt();
    if diff_norm == 0.0 {
        return 0.0;
    }
    let curr_norm = curr_sq.sqrt();
    if curr_norm == 0.0 {
        diff_norm
    } else {
        diff_norm / curr_norm
    }
}

#[cfg(test)]
mod tests {
    use femr_core::{
        BeamSection, DofMask, Element, ElementId, ElementKind, FemrError, LoadCase, LoadCaseId,
        Material, MaterialId, NodalLoad, Node, NodeId, Section, SectionId, StructuralModel,
    };

    use super::{PDeltaConfig, solve_pdelta_cpu};
    use crate::static_solver::{SolverConfig, solve_static_cpu};

    #[test]
    fn tension_stiffening_reduces_lateral_deflection_and_rejects_bad_config()
    -> Result<(), FemrError> {
        let mut model = StructuralModel::new();
        model.add_material(Material::steel_s355(MaterialId(1)))?;
        model.add_section(Section::beam(
            SectionId(1),
            "Rod",
            BeamSection::rectangular(0.15, 0.15)?,
        )?)?;
        model.add_node(Node::with_restraint(
            NodeId(1),
            [0.0, 0.0, 0.0],
            DofMask::fixed(),
        ))?;
        model.add_node(Node::new(NodeId(2), [2.5, 0.0, 0.0]))?;
        model.add_node(Node::new(NodeId(3), [5.0, 0.0, 0.0]))?;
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
        model.add_element(Element::new(
            ElementId(2),
            ElementKind::Beam2 {
                nodes: [NodeId(2), NodeId(3)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;

        let mut lc = LoadCase::new(LoadCaseId(1), "TensionAndShear");
        lc.nodal_loads.push(NodalLoad {
            node: NodeId(3),
            forces_nm: [500_000.0, 0.0, -5_000.0, 0.0, 0.0, 0.0],
        });

        let lin = solve_static_cpu(&model, &lc, &SolverConfig::default())?;
        let pdelta = solve_pdelta_cpu(&model, &lc, &PDeltaConfig::default())?;

        let uz_lin = lin.displacement(NodeId(3))?[2].abs();
        let uz_pd = pdelta.static_solution.displacement(NodeId(3))?[2].abs();
        assert!(uz_pd < uz_lin);
        assert!(pdelta.max_relative_change < 1e-6);

        let bad_iter = PDeltaConfig {
            max_iterations: 0,
            ..PDeltaConfig::default()
        };
        assert!(matches!(
            solve_pdelta_cpu(&model, &lc, &bad_iter),
            Err(FemrError::InvalidParameter(_))
        ));
        Ok(())
    }
}
