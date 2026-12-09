//! `F32` dense frame solves on a badly conditioned stiffness: Jacobi equilibration plus `f64`
//! defect correction bring the result to `F64` accuracy.
//!
//! The model is one slender Euler-Bernoulli cantilever inclined in the `x-z` plane (direction
//! `(0.6, 0, 0.8)`, `L = 5 m`, square `12.5 mm` section, `E = 210 GPa`) with a `1 N` tip load
//! perpendicular to its axis. Axial stiffness `EA/L` exceeds the transverse tip stiffness
//! `3EI/L^3` by `4 (L/d)^2 = 6.4e5`, and the inclination mixes both into every global
//! translational entry. Rounding `K` to `f32` (unit roundoff `u = 6e-8`) perturbs the soft
//! transverse eigenvalue by about `u * 6.4e5 = 4e-2` of itself, so a plain `F32` solve carries a
//! relative error near `1e-2`: about a thousand times the `1e-5` tolerance below. Jacobi scaling
//! keeps that perturbation below one, so each `f64` residual correction contracts the error by
//! about `4e-2` and the refined result meets the `1e-6` residual stop within a few steps.

use femr_core::{
    BeamSection, DofMask, Element, ElementId, ElementKind, FemrError, LoadCase, LoadCaseId,
    Material, MaterialId, NodalLoad, Node, NodeId, Section, SectionId, StructuralModel,
};
use femr_solver::{
    DType, GlobalDofMap, SolverConfig, SparseCsrMatrix, assemble_load_vector, assemble_stiffness,
    solve_static_cpu, solve_symmetric_ldlt,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const E_PA: f64 = 210.0e9;
const LENGTH_M: f64 = 5.0;
const DEPTH_M: f64 = 0.0125;
const TIP_LOAD_N: f64 = 1.0;
const AXIS: [f64; 3] = [0.6, 0.0, 0.8];
const TRANSVERSE: [f64; 3] = [-0.8, 0.0, 0.6];
const BASE: NodeId = NodeId(1);
const TIP: NodeId = NodeId(2);

/// Documented `F32` tolerance: `max |u_f32 - u_f64| / max |u_f64|` over the tip DOFs.
const F32_REL_TOL: f64 = 1e-5;

fn inclined_cantilever() -> Result<(StructuralModel, LoadCase), FemrError> {
    let mut model = StructuralModel::new();
    model.add_material(Material::steel_s355(MaterialId(1)))?;
    model.add_section(Section::beam(
        SectionId(1),
        "Square12.5",
        BeamSection::rectangular(DEPTH_M, DEPTH_M)?,
    )?)?;
    model.add_node(Node::with_restraint(
        BASE,
        [0.0, 0.0, 0.0],
        DofMask::fixed(),
    ))?;
    model.add_node(Node::new(TIP, AXIS.map(|c| c * LENGTH_M)))?;
    model.add_element(Element::new(
        ElementId(1),
        ElementKind::Beam2 {
            nodes: [BASE, TIP],
            section: SectionId(1),
            material: MaterialId(1),
            ref_vector: Some([0.0, 1.0, 0.0]),
            timoshenko: false,
        },
    ))?;
    let mut lc = LoadCase::new(LoadCaseId(1), "TipShear");
    lc.nodal_loads.push(NodalLoad {
        node: TIP,
        forces_nm: [
            TIP_LOAD_N * TRANSVERSE[0],
            0.0,
            TIP_LOAD_N * TRANSVERSE[2],
            0.0,
            0.0,
            0.0,
        ],
    });
    Ok((model, lc))
}

fn max_rel_diff(approx: &[f64], reference: &[f64]) -> f64 {
    let scale = reference.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let diff = approx
        .iter()
        .zip(reference)
        .fold(0.0_f64, |m, (a, r)| m.max((a - r).abs()));
    diff / scale
}

#[test]
fn f32_dense_solve_of_stiff_inclined_cantilever_matches_f64() -> TestResult {
    let (model, lc) = inclined_cantilever()?;
    let sol64 = solve_static_cpu(&model, &lc, &SolverConfig::default())?;
    let config32 = SolverConfig {
        dtype: DType::F32,
        ..SolverConfig::default()
    };
    let sol32 = solve_static_cpu(&model, &lc, &config32)?;

    let tip64 = sol64.displacement(TIP)?;
    let i_m4 = DEPTH_M.powi(4) / 12.0;
    let w_exact = TIP_LOAD_N * LENGTH_M.powi(3) / (3.0 * E_PA * i_m4);
    let w64 = TRANSVERSE[0] * tip64[0] + TRANSVERSE[2] * tip64[2];
    assert!(
        ((w64 - w_exact) / w_exact).abs() < 1e-9,
        "F64 tip deflection {w64} vs closed form {w_exact}"
    );

    let tip32 = sol32.displacement(TIP)?;
    let rel = max_rel_diff(&tip32, &tip64);
    assert!(
        rel < F32_REL_TOL,
        "F32 tip DOFs differ from F64 by {rel:.3e} (tolerance {F32_REL_TOL:.0e})"
    );
    Ok(())
}

/// Witness that the tolerance above is out of reach without refinement: solving the `f32`-rounded
/// `K_ff` and `F_f` in `f64`, which is the best an unrefined `F32` factorization can do, already
/// misses it by more than a factor of 100.
#[test]
fn f32_rounded_stiffness_alone_misses_the_f32_tolerance() -> TestResult {
    let (model, lc) = inclined_cantilever()?;
    let dof_map = GlobalDofMap::from_model(&model)?;
    let free = dof_map.free_dofs();
    let n = free.len();
    let k_ff = dof_map.extract_submatrix(&assemble_stiffness(&model, &dof_map)?, free, free)?;
    let f_f = dof_map.extract_subvector(&assemble_load_vector(&model, &dof_map, &lc)?, free)?;

    let dense_csr = |values: Vec<f64>| SparseCsrMatrix {
        nrows: n,
        ncols: n,
        row_ptrs: (0..=n).map(|i| i * n).collect(),
        col_indices: (0..n * n).map(|k| k % n).collect(),
        values,
    };
    let round32 = |v: &f64| f64::from(*v as f32);

    let u_exact = solve_symmetric_ldlt(&dense_csr(k_ff.clone()), &f_f)?;
    let k_rounded: Vec<f64> = k_ff.iter().map(round32).collect();
    let f_rounded: Vec<f64> = f_f.iter().map(round32).collect();
    let u_rounded = solve_symmetric_ldlt(&dense_csr(k_rounded), &f_rounded)?;

    let rel = max_rel_diff(&u_rounded, &u_exact);
    assert!(
        rel > 100.0 * F32_REL_TOL,
        "f32 rounding of K moved the solution by only {rel:.3e}; the model is not stiff enough"
    );
    Ok(())
}
