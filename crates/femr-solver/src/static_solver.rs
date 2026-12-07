//! Linear static finite element solver (`K_ff u_f = F_f - K_fc u_c`) on `numr::Runtime`.

use std::collections::BTreeMap;

use femr_core::{ElementId, FemrError, LoadCase, NodeId, StructuralModel};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};

use crate::assembly::{
    GlobalDofMap, MassFormulation, assemble_load_vector, assemble_stiffness,
    assemble_stiffness_csr, mat_vec_mul, recover_beam_end_forces,
};
use crate::sparse::{SPARSE_DOF_THRESHOLD, SparseCsrMatrix};
use crate::tensor_bridge::{
    check_float_dtype, solve_partitioned_numr, solve_partitioned_sparse_numr,
};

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
///
/// Automatically routes models with `n_dof > SPARSE_DOF_THRESHOLD` through sparse CSR assembly
/// and preconditioned conjugate gradient (`IC(0)` with `Jacobi` fallback).
pub fn solve_static<R>(
    client: &R::Client,
    model: &StructuralModel,
    load_case: &LoadCase,
    config: &SolverConfig,
) -> Result<StaticSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_static_with_prescribed::<R>(client, model, load_case, None, config)
}

/// Solves linear static equilibrium `K_ff u_f = F_f - K_fc u_c` on `client` with optional
/// prescribed displacements `u_c` on restrained DOFs.
///
/// Automatically routes models with `n_dof > SPARSE_DOF_THRESHOLD` through sparse CSR assembly
/// and preconditioned conjugate gradient (`IC(0)` with `Jacobi` fallback).
pub fn solve_static_with_prescribed<R>(
    client: &R::Client,
    model: &StructuralModel,
    load_case: &LoadCase,
    prescribed: Option<&BTreeMap<NodeId, [Option<f64>; 6]>>,
    config: &SolverConfig,
) -> Result<StaticSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(config.dtype)?;
    model.validate()?;
    if model.elements.is_empty() {
        return Err(FemrError::InvalidParameter(
            "structural model contains no elements".to_string(),
        ));
    }

    let dof_map = GlobalDofMap::from_model(model)?;
    let f_global = assemble_load_vector(model, &dof_map, load_case)?;
    let u_c = dof_map.build_prescribed_vector(prescribed)?;

    let (solution, _) = if dof_map.n_dof() > SPARSE_DOF_THRESHOLD {
        let k_global = assemble_stiffness_csr(model, &dof_map)?;
        solve_with_sparse_stiffness_matrix::<R>(
            client,
            model,
            load_case,
            &dof_map,
            &k_global,
            &f_global,
            &u_c,
            config.dtype,
        )?
    } else {
        let k_global = assemble_stiffness(model, &dof_map)?;
        solve_with_stiffness_matrix::<R>(
            client,
            model,
            load_case,
            &dof_map,
            &k_global,
            &f_global,
            &u_c,
            config.dtype,
        )?
    };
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

/// Solves linear static equilibrium `K_ff u_f = F_f` unconditionally using sparse CSR assembly
/// and preconditioned conjugate gradient (`IC(0)` with `Jacobi` fallback) with zero dense
/// `O(n_dof^2)` allocation.
pub fn solve_static_sparse<R>(
    client: &R::Client,
    model: &StructuralModel,
    load_case: &LoadCase,
    config: &SolverConfig,
) -> Result<StaticSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: IterativeSolvers<R>,
{
    solve_static_sparse_with_prescribed::<R>(client, model, load_case, None, config)
}

/// Solves linear static equilibrium `K_ff u_f = F_f - K_fc u_c` unconditionally using sparse CSR
/// assembly and preconditioned conjugate gradient (`IC(0)` with `Jacobi` fallback).
pub fn solve_static_sparse_with_prescribed<R>(
    client: &R::Client,
    model: &StructuralModel,
    load_case: &LoadCase,
    prescribed: Option<&BTreeMap<NodeId, [Option<f64>; 6]>>,
    config: &SolverConfig,
) -> Result<StaticSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: IterativeSolvers<R>,
{
    check_float_dtype::<R>(config.dtype)?;
    model.validate()?;
    if model.elements.is_empty() {
        return Err(FemrError::InvalidParameter(
            "structural model contains no elements".to_string(),
        ));
    }

    let dof_map = GlobalDofMap::from_model(model)?;
    let k_global = assemble_stiffness_csr(model, &dof_map)?;
    let f_global = assemble_load_vector(model, &dof_map, load_case)?;
    let u_c = dof_map.build_prescribed_vector(prescribed)?;

    let (solution, _) = solve_with_sparse_stiffness_matrix::<R>(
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

/// Convenience wrapper running [`solve_static_sparse`] on the default [`CpuRuntime`] client.
pub fn solve_static_sparse_cpu(
    model: &StructuralModel,
    load_case: &LoadCase,
    config: &SolverConfig,
) -> Result<StaticSolution, FemrError> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    solve_static_sparse::<CpuRuntime>(&client, model, load_case, config)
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_with_sparse_stiffness_matrix<R>(
    client: &R::Client,
    model: &StructuralModel,
    load_case: &LoadCase,
    dof_map: &GlobalDofMap,
    k_csr: &SparseCsrMatrix,
    f_global: &[f64],
    u_c: &[f64],
    dtype: DType,
) -> Result<(StaticSolution, Vec<f64>), FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: IterativeSolvers<R>,
{
    let n_dof = dof_map.n_dof();
    let free = dof_map.free_dofs();
    let cons = dof_map.constrained_dofs();

    let k_ff = k_csr.extract_submatrix(free, dof_map.global_to_free_map(), free.len())?;
    let k_fc = k_csr.extract_submatrix(free, dof_map.global_to_constrained_map(), cons.len())?;
    let f_f = dof_map.extract_subvector(f_global, free)?;

    let u_f = solve_partitioned_sparse_numr::<R>(client, &k_ff, &k_fc, &f_f, u_c, dtype)?;

    let full_u = dof_map.assemble_full_displacements(&u_f, u_c)?;
    let ku = k_csr.spmv(&full_u)?;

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

    #[test]
    fn sparse_static_large_cantilever_matches_analytical_solution() -> Result<(), FemrError> {
        use femr_core::NodalLoad;

        use super::{solve_static_sparse_cpu, solve_static_sparse_with_prescribed};
        use crate::assembly::GlobalDofMap;
        use crate::sparse::SPARSE_DOF_THRESHOLD;

        // 120 Euler-Bernoulli beam elements -> 121 nodes -> n_dof = 726 > SPARSE_DOF_THRESHOLD (600).
        let n_elems: u32 = 120;
        let length = 6.0;
        let tip_load_z = -10_000.0;
        let sec = BeamSection::rectangular(0.20, 0.30)?;
        let mat = Material::steel_s355(MaterialId(1));
        let e = 210.0e9;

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

        let tip_node = NodeId(n_elems + 1);
        let mut lc = LoadCase::new(LoadCaseId(1), "TipShear");
        lc.nodal_loads.push(NodalLoad {
            node: tip_node,
            forces_nm: [0.0, 0.0, tip_load_z, 0.0, 0.0, 0.0],
        });

        // Automatic sparse routing via solve_static_cpu above SPARSE_DOF_THRESHOLD.
        let sol_auto = solve_static_cpu(&model, &lc, &SolverConfig::default())?;
        // Explicit sparse entrypoint.
        let sol_sparse = solve_static_sparse_cpu(&model, &lc, &SolverConfig::default())?;

        let expected_uz = tip_load_z * length.powi(3) / (3.0 * e * sec.iy_m4);
        let expected_ry = -tip_load_z * length.powi(2) / (2.0 * e * sec.iy_m4);
        let expected_rz_base = -tip_load_z;
        let expected_my_base = tip_load_z * length;

        for sol in [&sol_auto, &sol_sparse] {
            let u_tip = sol.displacement(tip_node)?;
            let r_base = sol.reaction(NodeId(1))?;
            assert!((u_tip[2] - expected_uz).abs() / expected_uz.abs() < 1e-6);
            assert!((u_tip[4] - expected_ry).abs() / expected_ry.abs() < 1e-6);
            assert!((r_base[2] - expected_rz_base).abs() / expected_rz_base.abs() < 1e-6);
            assert!((r_base[4] - expected_my_base).abs() / expected_my_base.abs() < 1e-6);
            assert!(sol.equilibrium_residual / tip_load_z.abs() < 1e-6);
        }

        // Verify sparse solver with prescribed base translation yields exact rigid-body shift.
        let delta = 0.005;
        let empty_lc = LoadCase::new(LoadCaseId(2), "BaseShift");
        let mut prescribed = BTreeMap::new();
        prescribed.insert(NodeId(1), [None, None, Some(delta), None, None, None]);
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let sol_shift = solve_static_sparse_with_prescribed::<CpuRuntime>(
            &client,
            &model,
            &empty_lc,
            Some(&prescribed),
            &SolverConfig::default(),
        )?;
        let u_tip_shift = sol_shift.displacement(tip_node)?;
        assert!((u_tip_shift[2] - delta).abs() / delta < 1e-6);
        Ok(())
    }
}
