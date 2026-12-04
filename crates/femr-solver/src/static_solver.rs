//! Linear static finite element solver (`K_ff u_f = F_f - K_fc u_c`) on `numr::Runtime`.

use std::collections::BTreeMap;

use femr_core::{ElementId, FemrError, LoadCase, NodeId, StructuralModel};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};

use crate::assembly::{
    GlobalDofMap, MassFormulation, assemble_load_vector, assemble_stiffness, mat_vec_mul,
    recover_beam_end_forces,
};
use crate::tensor_bridge::{check_float_dtype, solve_partitioned_numr};

/// Configuration for linear static finite element analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolverConfig {
    /// Floating-point precision on `numr::Runtime` (`DType::F64` or `DType::F32`).
    pub dtype: DType,
    /// Mass discretization formulation used if mass assembly is requested.
    pub mass_formulation: MassFormulation,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            dtype: DType::F64,
            mass_formulation: MassFormulation::Consistent,
        }
    }
}

/// Output of a linear static structural finite element analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticSolution {
    /// Global nodal displacements `[ux, uy, uz, rx, ry, rz]` (`m`, `rad`) keyed by [`NodeId`].
    pub displacements: BTreeMap<NodeId, [f64; 6]>,
    /// Global support reactions `[Fx, Fy, Fz, Mx, My, Mz]` (`N`, `N*m`) keyed by [`NodeId`].
    pub reactions: BTreeMap<NodeId, [f64; 6]>,
    /// Net local beam element end forces `[Fx1, Fy1, Fz1, Mx1, My1, Mz1, Fx2, Fy2, Fz2, Mx2, My2, Mz2]`
    /// (`N`, `N*m`) keyed by [`ElementId`] for all `Beam2` elements.
    pub beam_end_forces: BTreeMap<ElementId, [f64; 12]>,
    /// Maximum translational displacement magnitude `max_i sqrt(ux^2 + uy^2 + uz^2)` in meters.
    pub max_displacement_m: f64,
    /// Euclidean global equilibrium residual norm `||K u - F - R||_2`.
    pub equilibrium_residual: f64,
}

impl StaticSolution {
    /// Returns the 6-DOF global displacement `[ux, uy, uz, rx, ry, rz]` for `node`.
    pub fn displacement(&self, node: NodeId) -> Result<[f64; 6], FemrError> {
        self.displacements
            .get(&node)
            .copied()
            .ok_or(FemrError::NodeNotFound(node))
    }

    /// Returns the 6-DOF global support reaction `[Fx, Fy, Fz, Mx, My, Mz]` for `node`.
    pub fn reaction(&self, node: NodeId) -> Result<[f64; 6], FemrError> {
        self.reactions
            .get(&node)
            .copied()
            .ok_or(FemrError::NodeNotFound(node))
    }

    /// Returns the 12-component local end forces for beam `element`.
    pub fn beam_end_force(&self, element: ElementId) -> Result<[f64; 12], FemrError> {
        self.beam_end_forces
            .get(&element)
            .copied()
            .ok_or(FemrError::ElementNotFound(element))
    }
}

/// Solves linear static equilibrium `K_ff u_f = F_f` on `client` for `model` and `load_case`.
pub fn solve_static<R>(
    client: &R::Client,
    model: &StructuralModel,
    load_case: &LoadCase,
    config: &SolverConfig,
) -> Result<StaticSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    solve_static_with_prescribed::<R>(client, model, load_case, None, config)
}

/// Solves linear static equilibrium `K_ff u_f = F_f - K_fc u_c` on `client` with optional
/// prescribed displacements `u_c` on restrained DOFs.
pub fn solve_static_with_prescribed<R>(
    client: &R::Client,
    model: &StructuralModel,
    load_case: &LoadCase,
    prescribed: Option<&BTreeMap<NodeId, [Option<f64>; 6]>>,
    config: &SolverConfig,
) -> Result<StaticSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    check_float_dtype::<R>(config.dtype)?;
    model.validate()?;
    if model.elements.is_empty() {
        return Err(FemrError::InvalidParameter(
            "structural model contains no elements".to_string(),
        ));
    }

    let dof_map = GlobalDofMap::from_model(model)?;
    let k_global = assemble_stiffness(model, &dof_map)?;
    let f_global = assemble_load_vector(model, &dof_map, load_case)?;
    let u_c = dof_map.build_prescribed_vector(prescribed)?;

    let (solution, _) = solve_with_stiffness_matrix::<R>(
        client,
        model,
        load_case,
        &dof_map,
        &k_global,
        &f_global,
        &u_c,
        config.dtype,
    )?;
    Ok(solution)
}

/// Convenience wrapper running [`solve_static`] on the default [`CpuRuntime`] client.
pub fn solve_static_cpu(
    model: &StructuralModel,
    load_case: &LoadCase,
    config: &SolverConfig,
) -> Result<StaticSolution, FemrError> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    solve_static::<CpuRuntime>(&client, model, load_case, config)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_with_stiffness_matrix<R>(
    client: &R::Client,
    model: &StructuralModel,
    load_case: &LoadCase,
    dof_map: &GlobalDofMap,
    k_mat: &[f64],
    f_global: &[f64],
    u_c: &[f64],
    dtype: DType,
) -> Result<(StaticSolution, Vec<f64>), FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let n_dof = dof_map.n_dof();
    let free = dof_map.free_dofs();
    let cons = dof_map.constrained_dofs();

    let k_ff = dof_map.extract_submatrix(k_mat, free, free)?;
    let k_fc = dof_map.extract_submatrix(k_mat, free, cons)?;
    let f_f = dof_map.extract_subvector(f_global, free)?;

    let u_f = solve_partitioned_numr::<R>(
        client,
        &k_ff,
        &k_fc,
        &f_f,
        u_c,
        free.len(),
        cons.len(),
        dtype,
    )?;

    let full_u = dof_map.assemble_full_displacements(&u_f, u_c)?;
    let ku = mat_vec_mul(k_mat, &full_u, n_dof);

    let mut full_r = vec![0.0_f64; n_dof];
    for &g in cons {
        full_r[g] = ku[g] - f_global[g];
    }

    let mut res_sq = 0.0_f64;
    for g in 0..n_dof {
        let diff = ku[g] - f_global[g] - full_r[g];
        res_sq += diff * diff;
    }
    let equilibrium_residual = res_sq.sqrt();

    let displacements = dof_map.vector_to_node_map(&full_u);
    let reactions = dof_map.vector_to_node_map(&full_r);

    let mut max_displacement_m = 0.0_f64;
    for disp in displacements.values() {
        let mag = (disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2]).sqrt();
        if mag > max_displacement_m {
            max_displacement_m = mag;
        }
    }

    let beam_end_forces = recover_beam_end_forces(model, load_case, dof_map, &full_u)?;

    Ok((
        StaticSolution {
            displacements,
            reactions,
            beam_end_forces,
            max_displacement_m,
            equilibrium_residual,
        },
        full_u,
    ))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use femr_core::{
        BeamSection, DofMask, Element, ElementId, ElementKind, FemrError, LoadCase, LoadCaseId,
        Material, MaterialId, Node, NodeId, Section, SectionId, StructuralModel,
    };
    use numr::dtype::DType;

    use super::{SolverConfig, solve_static_cpu, solve_static_with_prescribed};
    use crate::assembly::MassFormulation;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    #[test]
    fn prescribed_support_settlement_matches_exact_fixed_end_moments() -> Result<(), FemrError> {
        // Propped cantilever: fixed at node 1 (x=0), roller_z at node 2 (x=L) with settlement -delta.
        // Reaction at node 2: R_z = -3 E I delta / L^3, base moment M_y1 = -3 E I delta / L^2.
        let length = 4.0;
        let delta = 0.01;
        let sec = BeamSection::rectangular(0.2, 0.3)?;
        let mat = Material::steel_s355(MaterialId(1));
        let e = 210.0e9;

        let mut model = StructuralModel::new();
        model.add_material(mat)?;
        model.add_section(Section::beam(SectionId(1), "Rect", sec)?)?;
        model.add_node(Node::with_restraint(
            NodeId(1),
            [0.0, 0.0, 0.0],
            DofMask::fixed(),
        ))?;
        model.add_node(Node::with_restraint(
            NodeId(2),
            [length, 0.0, 0.0],
            DofMask::roller_z(),
        ))?;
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

        let lc = LoadCase::new(LoadCaseId(1), "Settlement");
        let mut prescribed = BTreeMap::new();
        prescribed.insert(NodeId(2), [None, None, Some(-delta), None, None, None]);

        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let sol = solve_static_with_prescribed::<CpuRuntime>(
            &client,
            &model,
            &lc,
            Some(&prescribed),
            &SolverConfig::default(),
        )?;

        let expected_rz2 = -3.0 * e * sec.iy_m4 * delta / length.powi(3);
        let expected_my1 = -3.0 * e * sec.iy_m4 * delta / length.powi(2);

        let r1 = sol.reaction(NodeId(1))?;
        let r2 = sol.reaction(NodeId(2))?;
        assert!((r2[2] - expected_rz2).abs() / expected_rz2.abs() < 1e-12);
        assert!((r1[2] + expected_rz2).abs() / expected_rz2.abs() < 1e-12);
        assert!((r1[4] - expected_my1).abs() / expected_my1.abs() < 1e-12);
        assert!(sol.equilibrium_residual < 1e-8);

        // Reject unsupported integer dtype cleanly.
        let bad_cfg = SolverConfig {
            dtype: DType::I32,
            mass_formulation: MassFormulation::Consistent,
        };
        assert!(matches!(
            solve_static_cpu(&model, &lc, &bad_cfg),
            Err(FemrError::InvalidParameter(_))
        ));
        Ok(())
    }
}
