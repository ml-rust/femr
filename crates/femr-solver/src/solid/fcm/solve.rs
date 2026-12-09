//! Linear static finite cell method solve: grid assembly, boundary conditions, partitioned solve,
//! reactions, and cell-centre stress recovery.

use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;

use femr_core::{FemrError, InsideOracle, SolidMaterial, SolidSupport};
use femr_elements::{
    hex8_box_stiffness_subdomain, hex8_box_stress_at, hex8_shape_ref, von_mises_stress,
};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use super::grid::{FcmBoundaryCondition, FcmCellClass, FcmConfig, FcmGrid, point_in_box};
use super::quadrature::{CellIntegrator, CellMatrix};
use crate::equilibrium::reaction_equilibrium_report;
use crate::options::{SolveOptions, check_cancelled};
use crate::solid::csr::TripletCsrBuilder;
use crate::solid::linear::solve_spd_auto;
use crate::solid::problem::{check_tet_supports, collect_support_maps, partition_dofs};
use crate::solid::static_solve::solve_partitioned;
use crate::solid::vec3::{nodal_displacements, norm3};
use crate::sparse::SparseCsrMatrix;
use crate::tensor_bridge::check_float_dtype;

/// Linear static finite cell method solution in SI units.
#[derive(Debug, Clone, PartialEq)]
pub struct FcmSolution {
    /// Background cell count along `X`.
    pub nx: usize,
    /// Background cell count along `Y`.
    pub ny: usize,
    /// Background cell count along `Z`.
    pub nz: usize,
    /// Number of [`FcmCellClass::Inside`] plus [`FcmCellClass::Cut`] cells.
    pub active_cells: usize,
    /// Number of [`FcmCellClass::Cut`] cells.
    pub cut_cells: usize,
    /// Class of every cell, indexed `iz * nx * ny + iy * nx + ix`.
    pub cell_classes: Vec<FcmCellClass>,
    /// Cell-centre Cauchy stress `[sxx, syy, szz, sxy, syz, szx]` in Pa of every active cell, from
    /// the solid (unscaled) constitutive matrix; `None` for outside cells. Indexed like
    /// `cell_classes`.
    pub cell_stress_pa: Vec<Option<[f64; 6]>>,
    /// Largest cell-centre von Mises stress over active cells in Pa.
    pub max_von_mises_pa: f64,
    /// Grid node coordinates `[x, y, z]` in m, indexed
    /// `iz * (nx+1)(ny+1) + iy * (nx+1) + ix`.
    pub node_coords_m: Vec<[f64; 3]>,
    /// `true` for nodes of at least one active cell. Indexed like `node_coords_m`.
    pub node_active: Vec<bool>,
    /// Displacements `[ux, uy, uz]` in m of every grid node, active or void.
    pub nodal_displacements_m: Vec<[f64; 3]>,
    /// Largest displacement magnitude over active nodes in m.
    pub max_displacement_m: f64,
    /// Free-DOF equilibrium residual `||K_ff u_f - (f_f - K_fc u_c)||_2` in N.
    pub equilibrium_residual: f64,
    /// Nodal reaction forces `[Rx, Ry, Rz]` in N (`[0, 0, 0]` on unrestrained DOFs).
    pub reaction_forces_n: Vec<[f64; 3]>,
    /// Sum of reaction forces in N.
    pub total_reaction_n: [f64; 3],
    /// Sum of applied nodal forces in N.
    pub total_applied_load_n: [f64; 3],
    /// Translational reaction balance `||total_applied_load_n + total_reaction_n||_2` in N.
    pub reaction_balance_residual: f64,
}

/// Solves 3D linear static elasticity on the domain described by `oracle` with the finite cell
/// method, without a body-fitted mesh.
///
/// A uniform grid of `config.nx x config.ny x config.nz` trilinear `Hex8` box cells spans
/// `bounds_m = (min, max)` in m. Each cell is probed at its centre and the eight corners of
/// `[-0.85, 0.85]^3`: all inside gives the full stiffness, none inside gives `alpha_void` times
/// it, and a mix is integrated by octree sub-cells up to `config.subcell_depth` with `2x2x2`
/// Gauss points per sub-cell. Supports are strong nodal constraints on grid nodes, void nodes
/// included. Stress is recovered at cell centres with the solid constitutive matrix.
///
/// The free system is solved by `numr` in `config.dtype` (`F64`, or `F32` for previews with
/// `f64` defect-correction refinement): dense direct factorization for small systems,
/// preconditioned conjugate gradient otherwise. Polls `options.cancel` per cell during assembly
/// and during the solve.
///
/// # Errors
///
/// [`FemrError::InvalidParameter`] for an invalid material, configuration, or boundary condition,
/// a `config.dtype` other than `F64`/`F32` or not computed by the runtime `R`,
/// a [`FcmBoundaryCondition::ForceBox`] that selects no grid node, or supports that leave a
/// rigid-body mode free by DOF count; [`FemrError::DegenerateGeometry`] for degenerate bounds or
/// when no cell is inside or cut; [`FemrError::Cancelled`] when cancelled.
pub fn solve_fcm_static<R>(
    client: &R::Client,
    oracle: &impl InsideOracle,
    bounds_m: ([f64; 3], [f64; 3]),
    material: &SolidMaterial,
    bcs: &[FcmBoundaryCondition],
    config: &FcmConfig,
    options: &SolveOptions,
) -> Result<FcmSolution, FemrError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = options.cancel.as_deref();
    check_cancelled(cancel)?;
    let d = material.elasticity_matrix()?;
    config.validate()?;
    check_float_dtype::<R>(config.dtype)?;
    let grid = FcmGrid::new(bounds_m, config)?;
    for bc in bcs {
        bc.validate()?;
    }

    let assembled = assemble_grid(oracle, &grid, &d, config, cancel)?;
    if assembled.active_cells == 0 {
        return Err(FemrError::DegenerateGeometry(
            "finite cell grid captured no inside or cut cells".to_string(),
        ));
    }

    let node_coords_m = grid.node_coords();
    let (supports, f_global) =
        apply_boundary_conditions(&grid, &node_coords_m, &assembled.node_active, bcs)?;
    check_tet_supports(grid.n_nodes, &supports)?;

    let (fixed, prescribed) = collect_support_maps(grid.n_nodes, &supports)?;
    let (free, cons, u_c) = partition_dofs(&fixed, &prescribed);
    let (full_u, equilibrium_residual) = solve_partitioned(
        &assembled.k_global,
        &f_global,
        &free,
        &cons,
        &u_c,
        grid.n_dof,
        cancel,
        |k_ff, rhs| solve_spd_auto::<R>(client, k_ff, rhs, config.dtype, cancel),
    )?;
    check_cancelled(cancel)?;

    let report = reaction_equilibrium_report(
        &assembled.k_global,
        &node_coords_m,
        &fixed,
        &f_global,
        &full_u,
        [0.0; 3],
    )?;

    let (nodal_displacements_m, _) = nodal_displacements(&full_u);
    let max_displacement_m = nodal_displacements_m
        .iter()
        .zip(assembled.node_active.iter())
        .filter(|&(_, &active)| active)
        .map(|(u, _)| norm3(*u))
        .fold(0.0_f64, f64::max);

    let (cell_stress_pa, max_von_mises_pa) =
        recover_cell_stresses(&grid, &d, &assembled.cells, &full_u);

    Ok(FcmSolution {
        nx: config.nx,
        ny: config.ny,
        nz: config.nz,
        active_cells: assembled.active_cells,
        cut_cells: assembled.cut_cells,
        cell_classes: assembled.cells.iter().map(|c| c.0).collect(),
        cell_stress_pa,
        max_von_mises_pa,
        node_coords_m,
        node_active: assembled.node_active,
        nodal_displacements_m,
        max_displacement_m,
        equilibrium_residual,
        reaction_forces_n: report.reaction_forces_n,
        total_reaction_n: report.net_reaction_force_n,
        total_applied_load_n: report.net_applied_force_n,
        reaction_balance_residual: report.force_imbalance_n,
    })
}

/// Assembled grid stiffness and cell classification.
struct AssembledGrid {
    k_global: SparseCsrMatrix,
    /// `(class, connectivity)` per cell in cell-index order.
    cells: Vec<(FcmCellClass, [usize; 8])>,
    node_active: Vec<bool>,
    active_cells: usize,
    cut_cells: usize,
}

/// Classifies and integrates every cell in `iz, iy, ix` order and scatters it into the global
/// stiffness.
fn assemble_grid<O: InsideOracle + ?Sized>(
    oracle: &O,
    grid: &FcmGrid,
    d: &[[f64; 6]; 6],
    config: &FcmConfig,
    cancel: Option<&AtomicBool>,
) -> Result<AssembledGrid, FemrError> {
    let full = [-1.0, 1.0];
    let ke_full = hex8_box_stiffness_subdomain(grid.cell_dims, d, full, full, full);
    let integrator = CellIntegrator {
        oracle,
        dims: grid.cell_dims,
        d,
        ke_full: &ke_full,
        alpha_void: config.alpha_void,
        max_depth: config.subcell_depth,
    };

    let mut builder = TripletCsrBuilder::new(grid.n_dof, grid.n_dof);
    let mut cells = Vec::with_capacity(grid.n_cells);
    let mut node_active = vec![false; grid.n_nodes];
    let mut active_cells = 0usize;
    let mut cut_cells = 0usize;

    let [nx, ny, nz] = grid.counts;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                check_cancelled(cancel)?;
                let conn = grid.cell_conn(ix, iy, iz);
                let (class, ke_cell) =
                    integrator.classify_and_integrate(grid.cell_origin(ix, iy, iz));
                match class {
                    FcmCellClass::Inside => active_cells += 1,
                    FcmCellClass::Cut => {
                        active_cells += 1;
                        cut_cells += 1;
                    }
                    FcmCellClass::Outside => {}
                }
                if class != FcmCellClass::Outside {
                    for &ni in &conn {
                        node_active[ni] = true;
                    }
                }
                scatter_cell(&conn, &ke_cell, &mut builder);
                cells.push((class, conn));
            }
        }
    }

    Ok(AssembledGrid {
        k_global: builder.build(),
        cells,
        node_active,
        active_cells,
        cut_cells,
    })
}

fn scatter_cell(conn: &[usize; 8], ke: &CellMatrix, builder: &mut TripletCsrBuilder) {
    for (a, &na) in conn.iter().enumerate() {
        for da in 0..3 {
            let ke_row = &ke[3 * a + da];
            let ga = 3 * na + da;
            for (b, &nb) in conn.iter().enumerate() {
                for db in 0..3 {
                    builder.add(ga, 3 * nb + db, ke_row[3 * b + db]);
                }
            }
        }
    }
}

/// Turns the boundary conditions into supports and a global load vector, in the given order.
fn apply_boundary_conditions(
    grid: &FcmGrid,
    node_coords_m: &[[f64; 3]],
    node_active: &[bool],
    bcs: &[FcmBoundaryCondition],
) -> Result<(Vec<SolidSupport>, Vec<f64>), FemrError> {
    let tol = grid.box_tol();
    let mut supports = Vec::new();
    let mut f_global = vec![0.0_f64; grid.n_dof];

    for bc in bcs {
        match bc {
            FcmBoundaryCondition::DirichletBox {
                min_m,
                max_m,
                fix,
                prescribed_m,
            } => {
                let nodes: BTreeSet<usize> = node_coords_m
                    .iter()
                    .enumerate()
                    .filter(|&(_, &p)| point_in_box(p, *min_m, *max_m, tol))
                    .map(|(ni, _)| ni)
                    .collect();
                supports.push(SolidSupport {
                    nodes,
                    fixed: *fix,
                    prescribed_m: *prescribed_m,
                });
            }
            FcmBoundaryCondition::ForceBox {
                min_m,
                max_m,
                total_force_n,
            } => {
                let in_box = |p: [f64; 3]| point_in_box(p, *min_m, *max_m, tol);
                let mut matches: Vec<usize> = node_coords_m
                    .iter()
                    .zip(node_active.iter())
                    .enumerate()
                    .filter(|&(_, (&p, &active))| active && in_box(p))
                    .map(|(ni, _)| ni)
                    .collect();
                if matches.is_empty() {
                    matches = node_coords_m
                        .iter()
                        .enumerate()
                        .filter(|&(_, &p)| in_box(p))
                        .map(|(ni, _)| ni)
                        .collect();
                }
                if matches.is_empty() {
                    return Err(FemrError::InvalidParameter(
                        "FCM ForceBox matched zero grid nodes".to_string(),
                    ));
                }
                let inv_cnt = (matches.len() as f64).recip();
                for ni in matches {
                    for (axis, &force) in total_force_n.iter().enumerate() {
                        f_global[3 * ni + axis] += force * inv_cnt;
                    }
                }
            }
            FcmBoundaryCondition::TractionPoints {
                points_m,
                weights_m2,
                traction_pa,
            } => {
                for (&q, &qw) in points_m.iter().zip(weights_m2.iter()) {
                    let (conn, rst) = grid.locate(q);
                    let (n_hex, _) = hex8_shape_ref(rst);
                    for (&ni, &n_a) in conn.iter().zip(n_hex.iter()) {
                        let w = qw * n_a;
                        for (axis, &t) in traction_pa.iter().enumerate() {
                            f_global[3 * ni + axis] += w * t;
                        }
                    }
                }
            }
        }
    }
    Ok((supports, f_global))
}

/// Cell-centre stress of every active cell and the largest von Mises stress among them.
fn recover_cell_stresses(
    grid: &FcmGrid,
    d: &[[f64; 6]; 6],
    cells: &[(FcmCellClass, [usize; 8])],
    full_u: &[f64],
) -> (Vec<Option<[f64; 6]>>, f64) {
    let mut stresses = Vec::with_capacity(cells.len());
    let mut max_vm = 0.0_f64;
    for (class, conn) in cells {
        if *class == FcmCellClass::Outside {
            stresses.push(None);
            continue;
        }
        let mut u_elem = [0.0_f64; 24];
        for (slot, &ni) in u_elem.as_chunks_mut::<3>().0.iter_mut().zip(conn.iter()) {
            slot.copy_from_slice(&full_u[3 * ni..3 * ni + 3]);
        }
        let s = hex8_box_stress_at(grid.cell_dims, d, &u_elem, [0.0, 0.0, 0.0]);
        max_vm = max_vm.max(von_mises_stress(s));
        stresses.push(Some(s));
    }
    (stresses, max_vm)
}
