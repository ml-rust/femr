//! Analytical and regression gates for the finite cell method static solver.

mod common;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use common::{TestResult, cpu};
use femr_core::{FemrError, InsideOracle, SolidMaterial};
use femr_solver::{
    CpuRuntime, DType, FcmBoundaryCondition, FcmCellClass, FcmConfig, FcmSolution, SolveOptions,
    solve_fcm_static,
};

/// Bar length, width, and height in m.
const L: f64 = 1.0;
const B: f64 = 0.1;
const H: f64 = 0.1;
/// Axial end force in N.
const F: f64 = 1.0e4;
/// Box-selection slack in m.
const SLACK: f64 = 1e-9;

/// `nu = 0` removes Poisson coupling, so a clamped end face does not restrain contraction and
/// a uniform axial stress state is exact in trilinear cells.
fn bar_material() -> SolidMaterial {
    SolidMaterial {
        elastic_modulus_pa: 200.0e9,
        poisson_ratio: 0.0,
        density_kg_m3: 7850.0,
        thermal_conductivity_w_mk: 50.0,
    }
}

fn bar_bounds() -> ([f64; 3], [f64; 3]) {
    ([0.0; 3], [L, B, H])
}

fn bar_config(nx: usize) -> FcmConfig {
    FcmConfig {
        nx,
        ny: 1,
        nz: 1,
        ..FcmConfig::default()
    }
}

fn clamp_plane_x(x: f64) -> FcmBoundaryCondition {
    FcmBoundaryCondition::DirichletBox {
        min_m: [x - SLACK, -SLACK, -SLACK],
        max_m: [x + SLACK, B + SLACK, H + SLACK],
        fix: [true; 3],
        prescribed_m: [0.0; 3],
    }
}

fn force_plane_x(x: f64, total_force_n: [f64; 3]) -> FcmBoundaryCondition {
    FcmBoundaryCondition::ForceBox {
        min_m: [x - SLACK, -SLACK, -SLACK],
        max_m: [x + SLACK, B + SLACK, H + SLACK],
        total_force_n,
    }
}

fn in_bar(p: [f64; 3]) -> bool {
    (0.0..=L).contains(&p[0]) && (0.0..=B).contains(&p[1]) && (0.0..=H).contains(&p[2])
}

fn solve(
    oracle: &impl InsideOracle,
    bounds: ([f64; 3], [f64; 3]),
    material: &SolidMaterial,
    bcs: &[FcmBoundaryCondition],
    config: &FcmConfig,
) -> Result<FcmSolution, FemrError> {
    solve_fcm_static::<CpuRuntime>(
        &cpu(),
        oracle,
        bounds,
        material,
        bcs,
        config,
        &SolveOptions::new(),
    )
}

/// `x` displacements of the grid nodes on the plane `x`.
fn ux_on_plane(sol: &FcmSolution, x: f64) -> Vec<f64> {
    sol.node_coords_m
        .iter()
        .zip(sol.nodal_displacements_m.iter())
        .filter(|(p, _)| (p[0] - x).abs() < 1e-9)
        .map(|(_, u)| u[0])
        .collect()
}

fn assert_rel(value: f64, expected: f64, tol: f64, label: &str) {
    let rel = (value - expected).abs() / expected.abs();
    assert!(
        rel <= tol,
        "{label}: {value:e} vs {expected:e} (rel {rel:e} > {tol:e})"
    );
}

/// Gate 1: the domain fills the grid, so every cell is inside and the FCM grid is an ordinary
/// fitted `Hex8` mesh. With one cell across the section the equal force split is the consistent
/// load of a uniform traction, so `u(L) = F L / (E A)` and `sigma_xx = F / A` are exact.
#[test]
fn fully_inside_box_matches_uniaxial_bar() -> TestResult {
    let mat = bar_material();
    let area = B * H;
    let u_exact = F * L / (mat.elastic_modulus_pa * area);
    let sol = solve(
        &in_bar,
        bar_bounds(),
        &mat,
        &[clamp_plane_x(0.0), force_plane_x(L, [F, 0.0, 0.0])],
        &bar_config(4),
    )?;

    assert_eq!(sol.active_cells, 4);
    assert_eq!(sol.cut_cells, 0);
    assert!(sol.cell_classes.iter().all(|&c| c == FcmCellClass::Inside));
    for ux in ux_on_plane(&sol, L) {
        assert_rel(ux, u_exact, 1e-9, "tip ux");
    }
    for ux in ux_on_plane(&sol, 0.5 * L) {
        assert_rel(ux, 0.5 * u_exact, 1e-9, "mid ux");
    }
    assert_rel(sol.max_displacement_m, u_exact, 1e-9, "max displacement");
    for s in sol.cell_stress_pa.iter().flatten() {
        assert_rel(s[0], F / area, 1e-9, "sigma_xx");
    }
    assert_rel(sol.max_von_mises_pa, F / area, 1e-9, "max von Mises");
    assert_rel(-sol.total_reaction_n[0], F, 1e-9, "reaction");
    assert!(sol.reaction_balance_residual <= 1e-9 * F);
    Ok(())
}

/// Gate 1 in `F32`: the CPU runtime computes `F32`, and the solve refines the `F32` solution
/// with `f64` defect correction. The tolerance `1e-4` allows for `F32` unit round-off (`~1.2e-7`)
/// amplified by the grid's condition number in case refinement stops early; assembly, loads,
/// and stresses stay in `f64`.
#[test]
fn f32_preview_matches_f64_bar() -> TestResult {
    let mat = bar_material();
    let bcs = [clamp_plane_x(0.0), force_plane_x(L, [F, 0.0, 0.0])];
    let f64_config = bar_config(4);
    let f32_config = FcmConfig {
        dtype: DType::F32,
        ..f64_config
    };
    let reference = solve(&in_bar, bar_bounds(), &mat, &bcs, &f64_config)?;
    let preview = solve(&in_bar, bar_bounds(), &mat, &bcs, &f32_config)?;
    assert_rel(
        preview.max_displacement_m,
        reference.max_displacement_m,
        1e-4,
        "F32 max displacement",
    );
    for (p, r) in ux_on_plane(&preview, L)
        .iter()
        .zip(ux_on_plane(&reference, L).iter())
    {
        assert_rel(*p, *r, 1e-4, "F32 tip ux");
    }
    assert_rel(
        preview.max_von_mises_pa,
        reference.max_von_mises_pa,
        1e-4,
        "F32 max von Mises",
    );
    Ok(())
}

/// Traction points: a `2x2` Gauss rule on the `x = L` face with weight `A / 4` per point is the
/// consistent load of `t = F / A`, so it reproduces gate 1. The points sit on the grid's upper
/// `x` bound, which exercises the clamp into the last cell (`r = +1`).
#[test]
fn traction_points_match_force_box_on_end_face() -> TestResult {
    let mat = bar_material();
    let area = B * H;
    let u_exact = F * L / (mat.elastic_modulus_pa * area);
    let g = 0.5 / 3.0_f64.sqrt();
    let mut points_m = Vec::new();
    for sy in [-g, g] {
        for sz in [-g, g] {
            points_m.push([L, B * (0.5 + sy), H * (0.5 + sz)]);
        }
    }
    let traction = FcmBoundaryCondition::TractionPoints {
        points_m,
        weights_m2: vec![0.25 * area; 4],
        traction_pa: [F / area, 0.0, 0.0],
    };
    let sol = solve(
        &in_bar,
        bar_bounds(),
        &mat,
        &[clamp_plane_x(0.0), traction],
        &bar_config(4),
    )?;
    for ux in ux_on_plane(&sol, L) {
        assert_rel(ux, u_exact, 1e-9, "tip ux");
    }
    assert_rel(sol.total_applied_load_n[0], F, 1e-12, "applied load");
    Ok(())
}

/// Gate 2: the domain is the half-space `x < L/2` on a grid spanning `[0, L]` with the cut on a
/// cell face, so cells are inside or outside with no cut cells. The end load at `x = L` selects
/// no active node and falls back to the void nodes there. Solid and void segments act as
/// springs in series and the bar is statically determinate, so the force through each is `F`
/// regardless of `alpha_void`: `u(L/2) = F (L/2) / (E A)` exactly and the void stretch is
/// `F (L/2) / (alpha E A)`. The tolerance covers round-off amplified by the `1 / alpha`
/// stiffness contrast (condition number about `1e6` times the solid grid's).
#[test]
fn half_space_cut_behaves_as_solid_half_in_series_with_void() -> TestResult {
    let mat = bar_material();
    let area = B * H;
    let config = bar_config(4);
    let u_solid = F * (0.5 * L) / (mat.elastic_modulus_pa * area);
    let void_stretch = u_solid / config.alpha_void;
    let half = 0.5 * L;
    let oracle = move |p: [f64; 3]| in_bar(p) && p[0] < half;
    let sol = solve(
        &oracle,
        bar_bounds(),
        &mat,
        &[clamp_plane_x(0.0), force_plane_x(L, [F, 0.0, 0.0])],
        &config,
    )?;

    assert_eq!(sol.active_cells, 2);
    assert_eq!(sol.cut_cells, 0);
    assert_eq!(
        sol.cell_classes,
        vec![
            FcmCellClass::Inside,
            FcmCellClass::Inside,
            FcmCellClass::Outside,
            FcmCellClass::Outside
        ]
    );
    for ux in ux_on_plane(&sol, half) {
        assert_rel(ux, u_solid, 1e-7, "solid tip ux");
    }
    for ux in ux_on_plane(&sol, L) {
        assert_rel(ux - u_solid, void_stretch, 1e-6, "void stretch");
    }
    // Only active nodes count: the void end moves far more but is excluded.
    assert_rel(
        sol.max_displacement_m,
        u_solid,
        1e-7,
        "max active displacement",
    );
    assert_rel(-sol.total_reaction_n[0], F, 1e-7, "reaction");
    assert!(sol.cell_stress_pa[2].is_none() && sol.cell_stress_pa[3].is_none());
    for s in sol.cell_stress_pa.iter().flatten() {
        assert_rel(s[0], F / area, 1e-7, "solid sigma_xx");
    }
    Ok(())
}

/// Compliance `f . u` of an equal-split axial load on the plane `x`.
fn axial_compliance(sol: &FcmSolution, x: f64, force: f64) -> f64 {
    let ux = ux_on_plane(sol, x);
    let share = force / (ux.len() as f64);
    ux.iter().map(|u| share * u).sum()
}

/// Gate 3: a cube with an enclosed spherical void under axial tension.
///
/// Every sub-box is integrated exactly by its `2x2x2` rule, so sub-boxes tiling a cell sum to its
/// full stiffness and the cut-cell matrix is the full one minus `(1 - alpha)` times the void
/// sub-boxes: `K_hole <= K_solid` in the positive semi-definite order at every depth. Under the
/// same load the compliance therefore cannot drop below the solid cube's. Refinement is not
/// monotone in general (leaf centre tests can flip either way), so depths 1 and 2 are held to
/// bands around depth 3 set from measured values: depth 1 is 1.66% above depth 3 and depth 2 is
/// 0.025% below it, giving bands of 2.5% and 0.1%.
#[test]
fn spherical_void_is_bounded_by_solid_and_converges_with_depth() -> TestResult {
    let mat = SolidMaterial::steel();
    let a = 0.1;
    let centre = [0.05; 3];
    let radius = 0.03;
    let bounds = ([0.0; 3], [a; 3]);
    let in_cube = move |p: [f64; 3]| p.iter().all(|&v| (0.0..=a).contains(&v));
    let with_hole = move |p: [f64; 3]| {
        let d2: f64 = p
            .iter()
            .zip(centre.iter())
            .map(|(x, c)| (x - c) * (x - c))
            .sum();
        in_cube(p) && d2 > radius * radius
    };
    let bcs = [
        FcmBoundaryCondition::DirichletBox {
            min_m: [-SLACK; 3],
            max_m: [SLACK, a + SLACK, a + SLACK],
            fix: [true; 3],
            prescribed_m: [0.0; 3],
        },
        FcmBoundaryCondition::ForceBox {
            min_m: [a - SLACK, -SLACK, -SLACK],
            max_m: [a + SLACK, a + SLACK, a + SLACK],
            total_force_n: [F, 0.0, 0.0],
        },
    ];
    let config = |depth: u8| FcmConfig {
        nx: 4,
        ny: 4,
        nz: 4,
        alpha_void: 1e-6,
        subcell_depth: depth,
        ..FcmConfig::default()
    };

    let solid = solve(&in_cube, bounds, &mat, &bcs, &config(2))?;
    assert_eq!(solid.cut_cells, 0);
    let c_solid = axial_compliance(&solid, a, F);

    let mut compliances = Vec::new();
    for depth in 1..=3 {
        let sol = solve(&with_hole, bounds, &mat, &bcs, &config(depth))?;
        assert!(sol.active_cells > 0 && sol.cut_cells > 0);
        assert!(sol.max_displacement_m.is_finite() && sol.max_displacement_m > 0.0);
        assert!(sol.max_von_mises_pa.is_finite());
        let c = axial_compliance(&sol, a, F);
        println!(
            "depth {depth}: active {}, cut {}, compliance {c:e} N*m (solid {c_solid:e})",
            sol.active_cells, sol.cut_cells
        );
        assert!(
            c >= c_solid * (1.0 - 1e-9),
            "depth {depth}: {c:e} < solid {c_solid:e}"
        );
        compliances.push(c);
    }
    let c3 = compliances[2];
    assert!(c3 > c_solid * (1.0 + 1e-6), "the void must soften the cube");
    assert!(c3 < 1.5 * c_solid);
    // Measured: depth 1 is +1.66% and depth 2 is -0.025% relative to depth 3.
    assert_rel(compliances[0], c3, 0.025, "depth 1 vs depth 3");
    assert_rel(compliances[1], c3, 1e-3, "depth 2 vs depth 3");
    Ok(())
}

/// Gate 4: a 50 x 12 x 10 mm steel block with a 2.5 mm radius through-hole at (25, 6) mm,
/// clamped at `x = 0` and loaded by -50 N along `z` at `x = 50` mm, on a `6 x 2 x 2` grid with
/// depth 2. The oracle is the exact geometry, so classification can differ from a tessellated
/// solid only in probes within the tessellation chord error of the hole.
#[test]
fn perforated_block_gate() -> TestResult {
    let mm = 1e-3;
    let (lx, ly, lz) = (50.0 * mm, 12.0 * mm, 10.0 * mm);
    let (hx, hy, r) = (25.0 * mm, 6.0 * mm, 2.5 * mm);
    let oracle = move |p: [f64; 3]| {
        let in_box =
            (0.0..=lx).contains(&p[0]) && (0.0..=ly).contains(&p[1]) && (0.0..=lz).contains(&p[2]);
        let dx = p[0] - hx;
        let dy = p[1] - hy;
        in_box && dx * dx + dy * dy > r * r
    };
    let tol = 0.01 * mm;
    let bcs = [
        FcmBoundaryCondition::DirichletBox {
            min_m: [-tol; 3],
            max_m: [tol, ly + tol, lz + tol],
            fix: [true; 3],
            prescribed_m: [0.0; 3],
        },
        FcmBoundaryCondition::ForceBox {
            min_m: [lx - tol, -tol, -tol],
            max_m: [lx + tol, ly + tol, lz + tol],
            total_force_n: [0.0, 0.0, -50.0],
        },
    ];
    let config = FcmConfig {
        nx: 6,
        ny: 2,
        nz: 2,
        alpha_void: 1e-6,
        subcell_depth: 2,
        ..FcmConfig::default()
    };
    let sol = solve(
        &oracle,
        ([0.0; 3], [lx, ly, lz]),
        &SolidMaterial::steel(),
        &bcs,
        &config,
    )?;
    println!(
        "gate 4: active {}, cut {}, max displacement {:e} m, max von Mises {:e} Pa",
        sol.active_cells, sol.cut_cells, sol.max_displacement_m, sol.max_von_mises_pa
    );
    assert!(sol.active_cells > 0);
    assert!(sol.cut_cells > 0);
    assert!(sol.max_displacement_m > 1e-6);
    assert!(sol.max_von_mises_pa > 0.0);
    assert_rel(-sol.total_reaction_n[2], -50.0, 1e-6, "z reaction");
    Ok(())
}

fn expect_invalid(result: Result<FcmSolution, FemrError>, label: &str) {
    assert!(
        matches!(result, Err(FemrError::InvalidParameter(_))),
        "{label}: expected InvalidParameter, got {result:?}"
    );
}

#[test]
fn rejects_invalid_input_and_honours_cancellation() -> TestResult {
    let mat = bar_material();
    let bcs = [clamp_plane_x(0.0), force_plane_x(L, [F, 0.0, 0.0])];
    let good = bar_config(4);

    for (cfg, label) in [
        (bar_config(0), "nx = 0"),
        (
            FcmConfig {
                alpha_void: 0.0,
                ..good
            },
            "alpha_void = 0",
        ),
        (
            FcmConfig {
                subcell_depth: 5,
                ..good
            },
            "depth 5",
        ),
    ] {
        expect_invalid(solve(&in_bar, bar_bounds(), &mat, &bcs, &cfg), label);
    }

    let soft = SolidMaterial {
        poisson_ratio: 0.5,
        ..mat
    };
    expect_invalid(solve(&in_bar, bar_bounds(), &soft, &bcs, &good), "nu = 0.5");
    expect_invalid(
        solve(
            &in_bar,
            bar_bounds(),
            &mat,
            &[clamp_plane_x(0.0), force_plane_x(2.0 * L, [F, 0.0, 0.0])],
            &good,
        ),
        "force box outside the grid",
    );
    expect_invalid(
        solve(
            &in_bar,
            bar_bounds(),
            &mat,
            &[force_plane_x(L, [F, 0.0, 0.0])],
            &good,
        ),
        "no supports",
    );
    expect_invalid(
        solve(
            &in_bar,
            bar_bounds(),
            &mat,
            &[
                clamp_plane_x(0.0),
                FcmBoundaryCondition::TractionPoints {
                    points_m: vec![[L, 0.5 * B, 0.5 * H]],
                    weights_m2: vec![],
                    traction_pa: [1.0, 0.0, 0.0],
                },
            ],
            &good,
        ),
        "traction point/weight mismatch",
    );
    expect_invalid(
        solve(
            &in_bar,
            bar_bounds(),
            &mat,
            &[clamp_plane_x(f64::NAN)],
            &good,
        ),
        "non-finite box",
    );

    assert!(matches!(
        solve(&in_bar, ([0.0; 3], [L, 0.0, H]), &mat, &bcs, &good),
        Err(FemrError::DegenerateGeometry(_))
    ));
    assert!(matches!(
        solve(&|_: [f64; 3]| false, bar_bounds(), &mat, &bcs, &good),
        Err(FemrError::DegenerateGeometry(_))
    ));

    let cancel = Arc::new(AtomicBool::new(true));
    let cancelled = solve_fcm_static::<CpuRuntime>(
        &cpu(),
        &in_bar,
        bar_bounds(),
        &mat,
        &bcs,
        &good,
        &SolveOptions::with_cancel(cancel),
    );
    assert!(matches!(cancelled, Err(FemrError::Cancelled)));
    Ok(())
}
