//! Analytical gates for orthotropic and anisotropic tetrahedral statics: isotropic constants
//! reproduce the isotropic solver, uniaxial tension along a material axis gives the closed-form
//! strains, a 90-degree material rotation swaps the axis response, the Bond rotation inverts
//! exactly, a 3D-printed cantilever stiffens and fails by build orientation, and invalid inputs
//! are rejected.
//!
//! Inputs ported from millimetre/MPa references are converted to SI: `1 mm = 1e-3 m`,
//! `1 MPa = 1e6 Pa`; forces in N and the dimensionless Tsai-Wu index and safety factors are
//! unchanged.

mod common;

use std::collections::BTreeSet;
use std::f64::consts::FRAC_PI_2;

use common::{EPS, TestResult, box_mesh_order, cpu, face_tris_where, nodes_where};
use femr_core::{FemrError, SolidMaterial, SolidNodalLoad, SolidSupport, SurfaceTraction, TetMesh};
use femr_material::{
    AnisotropicMaterial, FatigueSpec, MaterialOrientation, OrthotropicMaterial, TsaiWuStrengths,
    goodman_safety_factor, rotation_about_y, rotation_about_z,
};
use femr_solver::{
    CpuRuntime, OrthotropicChecks, SolveOptions, TetMaterials, TetOrientations, TetStaticConfig,
    TetStructuralProblem, solve_tet_orthotropic_static, solve_tet_static,
};

/// Printed-polymer constants: `E = [3.5, 3.2, 2.1] GPa`, `G = [1.3, 0.8, 0.85] GPa`,
/// `nu = [0.35, 0.3, 0.28]`, `rho = 1240 kg/m^3`.
fn printed_pla() -> Result<OrthotropicMaterial, Box<dyn std::error::Error>> {
    Ok(OrthotropicMaterial::new(
        [3.5e9, 3.2e9, 2.1e9],
        [1.3e9, 0.8e9, 0.85e9],
        [0.35, 0.3, 0.28],
        1240.0,
    )?)
}

/// Static solver settings with a tight conjugate-gradient tolerance for exact-solution gates.
fn tight() -> TetStaticConfig {
    TetStaticConfig {
        tolerance: 1e-13,
        max_iterations: 20_000,
        ..TetStaticConfig::default()
    }
}

/// 3-2-1 supports of a box with corner at the origin: the origin node fixed in X, Y, Z, the
/// `(len_x, 0, 0)` node in Y and Z, and the `(0, len_y, 0)` node in Z.
fn supports_321(mesh: &TetMesh, len_x: f64, len_y: f64) -> Vec<SolidSupport> {
    let at = |p: [f64; 3]| {
        nodes_where(mesh, |q| {
            (q[0] - p[0]).abs() < EPS && (q[1] - p[1]).abs() < EPS && (q[2] - p[2]).abs() < EPS
        })
    };
    let support = |nodes: BTreeSet<usize>, fixed: [bool; 3]| SolidSupport {
        nodes,
        fixed,
        prescribed_m: [0.0; 3],
    };
    vec![
        support(at([0.0, 0.0, 0.0]), [true, true, true]),
        support(at([len_x, 0.0, 0.0]), [false, true, true]),
        support(at([0.0, len_y, 0.0]), [false, false, true]),
    ]
}

/// Self-equilibrated uniaxial tension `sigma_pa` along global X on the `x = 0` and
/// `x = len_x` faces.
fn tension_x(mesh: &TetMesh, len_x: f64, sigma_pa: f64) -> Vec<SurfaceTraction> {
    vec![
        SurfaceTraction {
            triangles: face_tris_where(mesh, |p| (p[0] - len_x).abs() < EPS),
            traction_pa: [sigma_pa, 0.0, 0.0],
        },
        SurfaceTraction {
            triangles: face_tris_where(mesh, |p| p[0].abs() < EPS),
            traction_pa: [-sigma_pa, 0.0, 0.0],
        },
    ]
}

/// Asserts `u = (eps[0] x, eps[1] y, eps[2] z)` at every node to `1e-9` of `|eps|_max * size`.
fn assert_uniform_strain(mesh: &TetMesh, displacements_m: &[[f64; 3]], eps: [f64; 3], size: f64) {
    let scale = eps.iter().fold(0.0_f64, |m, e| m.max(e.abs())) * size;
    for (ni, (p, u)) in mesh.nodes.iter().zip(displacements_m.iter()).enumerate() {
        for d in 0..3 {
            let err = (u[d] - eps[d] * p[d]).abs() / scale;
            assert!(err < 1e-9, "node {ni} axis {d}: rel_err={err:.3e}");
        }
    }
}

fn assert_stress(got: &[f64; 6], expected: &[f64; 6], sigma_pa: f64, what: &str) {
    for k in 0..6 {
        let err = (got[k] - expected[k]).abs() / sigma_pa;
        assert!(err < 1e-8, "{what} component {k}: rel_err={err:.3e}");
    }
}

fn max_abs_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn isotropic_constants_reproduce_isotropic_solver() -> TestResult {
    let client = cpu();
    let (e, nu) = (210.0e9, 0.3);
    let g = e / (2.0 * (1.0 + nu));
    let solid = SolidMaterial {
        elastic_modulus_pa: e,
        poisson_ratio: nu,
        density_kg_m3: 7850.0,
        thermal_conductivity_w_mk: 50.0,
    };
    let ortho = OrthotropicMaterial::new([e; 3], [g; 3], [nu; 3], 7850.0)?;
    let tilted = AnisotropicMaterial::from_orthotropic(
        &ortho,
        &MaterialOrientation::new(rotation_about_y(0.37))?,
    );
    for quadratic in [false, true] {
        let mesh = box_mesh_order([0.01, 0.01, 0.02], [1, 1, 2], quadratic)?;
        let supports = vec![SolidSupport::clamped(nodes_where(&mesh, |p| {
            p[2].abs() < EPS
        }))];
        let tractions = vec![SurfaceTraction {
            triangles: face_tris_where(&mesh, |p| (p[2] - 0.02).abs() < EPS),
            traction_pa: [5.0e6, 0.0, 10.0e6],
        }];
        let opts = SolveOptions::new();
        let base = solve_tet_static::<CpuRuntime>(
            &client,
            &TetStructuralProblem::new(&mesh, &solid, &supports).with_loads(&[], &tractions),
            &tight(),
            &opts,
        )?;
        let ortho_problem =
            TetStructuralProblem::new(&mesh, &ortho, &supports).with_loads(&[], &tractions);
        let generic = solve_tet_static::<CpuRuntime>(&client, &ortho_problem, &tight(), &opts)?;
        let rotated = solve_tet_static::<CpuRuntime>(
            &client,
            &TetStructuralProblem::new(&mesh, &tilted, &supports).with_loads(&[], &tractions),
            &tight(),
            &opts,
        )?;
        let identity = MaterialOrientation::identity();
        let oriented = solve_tet_orthotropic_static::<CpuRuntime>(
            &client,
            &ortho_problem,
            TetOrientations::Uniform(&identity),
            &OrthotropicChecks::default(),
            &tight(),
            &opts,
        )?;

        let u_scale = base.max_displacement_m;
        let vm_scale = base.max_von_mises_pa;
        for (name, disp, vm) in [
            (
                "generic",
                &generic.displacements_m,
                &generic.element_von_mises_pa,
            ),
            (
                "rotated",
                &rotated.displacements_m,
                &rotated.element_von_mises_pa,
            ),
            (
                "oriented",
                &oriented.displacements_m,
                &oriented.element_von_mises_pa,
            ),
        ] {
            let u_err = max_abs_diff(&base.displacements_m, disp) / u_scale;
            assert!(
                u_err < 1e-10,
                "{name} quadratic={quadratic}: u rel_err={u_err:.3e}"
            );
            for (a, b) in base.element_von_mises_pa.iter().zip(vm.iter()) {
                let s_err = (a - b).abs() / vm_scale;
                assert!(
                    s_err < 1e-10,
                    "{name} quadratic={quadratic}: vm rel_err={s_err:.3e}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn uniaxial_tension_along_material_axis_one_gives_closed_form_strains() -> TestResult {
    let client = cpu();
    let mat = printed_pla()?;
    let [e1, _, _] = mat.e_pa();
    let [nu12, _, nu13] = mat.nu();
    let sigma = 10.0e6;
    let len = 0.01;
    let identity = MaterialOrientation::identity();
    for quadratic in [false, true] {
        let mesh = box_mesh_order([len; 3], [2, 2, 2], quadratic)?;
        let supports = supports_321(&mesh, len, len);
        let tractions = tension_x(&mesh, len, sigma);
        let problem = TetStructuralProblem::new(&mesh, &mat, &supports).with_loads(&[], &tractions);
        let sol = solve_tet_orthotropic_static::<CpuRuntime>(
            &client,
            &problem,
            TetOrientations::Uniform(&identity),
            &OrthotropicChecks::default(),
            &tight(),
            &SolveOptions::new(),
        )?;
        let eps = [sigma / e1, -nu12 * sigma / e1, -nu13 * sigma / e1];
        assert_uniform_strain(&mesh, &sol.displacements_m, eps, len);
        let expected = [sigma, 0.0, 0.0, 0.0, 0.0, 0.0];
        for (s, sm) in sol
            .element_stress_pa
            .iter()
            .zip(sol.element_material_stress_pa.iter())
        {
            assert_stress(s, &expected, sigma, "global stress");
            assert_stress(sm, &expected, sigma, "material stress");
        }
        assert!(sol.reaction_balance_residual < 1e-9 * sigma * len * len);
    }
    Ok(())
}

#[test]
fn material_rotated_90_degrees_about_z_loads_axis_two() -> TestResult {
    let client = cpu();
    let mat = printed_pla()?;
    let [e1, e2, _] = mat.e_pa();
    let [nu12, nu23, _] = mat.nu();
    let sigma = 10.0e6;
    let len = 0.01;
    let mesh = box_mesh_order([len; 3], [2, 2, 2], false)?;
    let supports = supports_321(&mesh, len, len);
    let tractions = tension_x(&mesh, len, sigma);
    let problem = TetStructuralProblem::new(&mesh, &mat, &supports).with_loads(&[], &tractions);
    // Material axis 1 along global Y, axis 2 along global -X: global X tension loads axis 2.
    let rot = MaterialOrientation::about_z(FRAC_PI_2);
    let sol = solve_tet_orthotropic_static::<CpuRuntime>(
        &client,
        &problem,
        TetOrientations::Uniform(&rot),
        &OrthotropicChecks::default(),
        &tight(),
        &SolveOptions::new(),
    )?;
    // Reciprocity nu21 / E2 = nu12 / E1.
    let eps = [sigma / e2, -nu12 * sigma / e1, -nu23 * sigma / e2];
    assert_uniform_strain(&mesh, &sol.displacements_m, eps, len);
    for sm in &sol.element_material_stress_pa {
        assert_stress(
            sm,
            &[0.0, sigma, 0.0, 0.0, 0.0, 0.0],
            sigma,
            "material stress",
        );
    }

    // The same orientation given per element reproduces the uniform assignment exactly.
    let per_element = vec![rot; mesh.element_count()];
    let sol_pe = solve_tet_orthotropic_static::<CpuRuntime>(
        &client,
        &problem,
        TetOrientations::PerElement(&per_element),
        &OrthotropicChecks::default(),
        &tight(),
        &SolveOptions::new(),
    )?;
    assert_eq!(sol_pe.displacements_m, sol.displacements_m);
    assert_eq!(
        sol_pe.element_material_stress_pa,
        sol.element_material_stress_pa
    );
    Ok(())
}

#[test]
#[allow(clippy::needless_range_loop)] // 6x6 matrix product reads clearest with explicit indices
fn bond_rotation_round_trip_is_identity() -> TestResult {
    let mat = printed_pla()?;
    let (rz, ry) = (rotation_about_z(0.7), rotation_about_y(-0.37));
    let q: [[f64; 3]; 3] = core::array::from_fn(|i| {
        core::array::from_fn(|j| (0..3).map(|k| rz[i][k] * ry[k][j]).sum())
    });
    let rot = MaterialOrientation::new(q)?;
    let d = mat.stiffness_pa();
    let back = rot.transpose().rotate_stiffness(&rot.rotate_stiffness(d));
    let scale = d[0][0];
    for r in 0..6 {
        for c in 0..6 {
            let err = (back[r][c] - d[r][c]).abs() / scale;
            assert!(err < 1e-12, "D({r},{c}) rel_err={err:.3e}");
        }
    }
    let rot_t = rot.transpose();
    let (m, mt) = (rot.bond_stress_matrix(), rot_t.bond_stress_matrix());
    for r in 0..6 {
        for c in 0..6 {
            let prod: f64 = (0..6).map(|k| m[r][k] * mt[k][c]).sum();
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!(
                (prod - expected).abs() < 1e-12,
                "M(Q) M(Q^T) ({r},{c}) = {prod}"
            );
        }
    }
    Ok(())
}

#[test]
fn invalid_materials_orientations_and_checks_are_rejected() -> TestResult {
    let (e, g, nu) = (
        [3.5e9, 3.2e9, 2.1e9],
        [1.3e9, 0.8e9, 0.85e9],
        [0.35, 0.3, 0.28],
    );
    assert!(OrthotropicMaterial::new([0.0, e[1], e[2]], g, nu, 1240.0).is_err());
    assert!(OrthotropicMaterial::new(e, [g[0], -1.0, g[2]], nu, 1240.0).is_err());
    assert!(OrthotropicMaterial::new(e, g, [f64::NAN, nu[1], nu[2]], 1240.0).is_err());
    assert!(OrthotropicMaterial::new(e, g, nu, -1.0).is_err());
    // Pairwise stable (nu^2 < 1) but 1 - 3 nu^2 - 2 nu^3 < 0: compliance not positive definite.
    assert!(OrthotropicMaterial::new([3.2e9; 3], g, [0.8; 3], 1240.0).is_err());
    // nu12 nu21 >= 1.
    assert!(OrthotropicMaterial::new([3.2e9, 0.8e9, 0.8e9], g, [2.5, 0.1, 0.1], 1240.0).is_err());

    assert!(MaterialOrientation::new([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).is_err());
    assert!(
        MaterialOrientation::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]).is_err()
    );
    assert!(
        MaterialOrientation::new([[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).is_err()
    );

    let mat = printed_pla()?;
    let mut skew = *mat.stiffness_pa();
    skew[0][1] *= 1.5;
    assert!(AnisotropicMaterial::new(skew, 1240.0).is_err());

    let client = cpu();
    let mesh = box_mesh_order([0.01; 3], [1, 1, 1], false)?;
    let supports = supports_321(&mesh, 0.01, 0.01);
    let problem = TetStructuralProblem::new(&mesh, &mat, &supports);
    let short = vec![MaterialOrientation::identity(); mesh.element_count() - 1];
    let res = solve_tet_orthotropic_static::<CpuRuntime>(
        &client,
        &problem,
        TetOrientations::PerElement(&short),
        &OrthotropicChecks::default(),
        &tight(),
        &SolveOptions::new(),
    );
    assert!(matches!(res, Err(FemrError::InvalidParameter(_))));

    let ids = vec![1usize; mesh.element_count()];
    let bad_ids = problem.with_materials(TetMaterials::PerElement {
        materials: std::slice::from_ref(&mat),
        element_material: &ids,
    });
    let identity = MaterialOrientation::identity();
    let res = solve_tet_orthotropic_static::<CpuRuntime>(
        &client,
        &bad_ids,
        TetOrientations::Uniform(&identity),
        &OrthotropicChecks::default(),
        &tight(),
        &SolveOptions::new(),
    );
    assert!(matches!(res, Err(FemrError::InvalidParameter(_))));

    let zero_strength = TsaiWuStrengths {
        xt_pa: 0.0,
        ..pla_strengths()
    };
    let res = solve_tet_orthotropic_static::<CpuRuntime>(
        &client,
        &problem,
        TetOrientations::Uniform(&identity),
        &OrthotropicChecks {
            tsai_wu: Some(&zero_strength),
            fatigue: None,
        },
        &tight(),
        &SolveOptions::new(),
    );
    assert!(matches!(res, Err(FemrError::InvalidParameter(_))));
    Ok(())
}

/// Tsai-Wu strengths of the reference printed polymer (MPa -> Pa).
fn pla_strengths() -> TsaiWuStrengths {
    TsaiWuStrengths {
        xt_pa: 60.0e6,
        xc_pa: 80.0e6,
        yt_pa: 55.0e6,
        yc_pa: 75.0e6,
        zt_pa: 25.0e6,
        zc_pa: 50.0e6,
        s_xy_pa: 35.0e6,
        s_yz_pa: 20.0e6,
        s_xz_pa: 20.0e6,
    }
}

#[test]
fn printed_cantilever_0_deg_vs_90_deg_and_tsai_wu() -> TestResult {
    let client = cpu();
    // FDM printed polymer: stiff in the XY raster plane, half as stiff along the Z build axis.
    let e_xy = 3.2e9;
    let e_z = 1.6e9;
    let mat = OrthotropicMaterial::new(
        [e_xy, e_xy, e_z],
        [1.2e9, 0.9e9, 0.9e9],
        [0.32, 0.30, 0.30],
        1240.0,
    )?;
    let strengths = pla_strengths();
    // Rotating +pi/2 about Y aligns the weak material Z axis with global X (the beam axis).
    let deg_0 = MaterialOrientation::identity();
    let deg_90 = MaterialOrientation::about_y(FRAC_PI_2);

    // Tsai-Wu index is exactly 1 at each uniaxial and shear strength.
    for stress in [
        [60.0e6, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-80.0e6, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 25.0e6, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 35.0e6, 0.0, 0.0],
    ] {
        assert!((strengths.index(&stress)? - 1.0).abs() < 1e-12);
    }

    let fatigue = FatigueSpec {
        ultimate_tensile_pa: 60.0e6,
        endurance_limit_pa: 22.0e6,
        basquin_exponent: -0.08,
        endurance_cycles: 1e6,
        target_cycles: 1e6,
        stress_ratio_r: 0.0,
    };
    let sf_check = goodman_safety_factor(11.0e6, 11.0e6, &fatigue)?;
    let expected_sf = (11.0 / 22.0 + 11.0 / 60.0_f64).recip();
    assert!((sf_check - expected_sf).abs() < 1e-12);

    // Slender cantilever 120 x 8 x 8 mm -> 0.12 x 0.008 x 0.008 m (aspect ratio 15).
    let length = 0.12;
    let mesh = box_mesh_order([length, 0.008, 0.008], [10, 2, 2], true)?;
    let supports = vec![SolidSupport::clamped(nodes_where(&mesh, |p| {
        p[0].abs() < EPS
    }))];
    let tip_nodes: Vec<usize> = nodes_where(&mesh, |p| (p[0] - length).abs() < EPS)
        .into_iter()
        .collect();
    let per_node = -5.0 / tip_nodes.len() as f64;
    let loads: Vec<SolidNodalLoad> = tip_nodes
        .iter()
        .map(|&node| SolidNodalLoad {
            node,
            force_n: [0.0, 0.0, per_node],
        })
        .collect();
    let problem = TetStructuralProblem::new(&mesh, &mat, &supports).with_loads(&loads, &[]);
    let checks = OrthotropicChecks {
        tsai_wu: Some(&strengths),
        fatigue: Some(&fatigue),
    };
    let config = TetStaticConfig::default();
    let solve = |orientation: &MaterialOrientation| {
        solve_tet_orthotropic_static::<CpuRuntime>(
            &client,
            &problem,
            TetOrientations::Uniform(orientation),
            &checks,
            &config,
            &SolveOptions::new(),
        )
    };
    let res_0 = solve(&deg_0)?;
    let res_90 = solve(&deg_90)?;

    let tip_w = |disps: &[[f64; 3]]| -> f64 {
        tip_nodes.iter().map(|&n| disps[n][2]).sum::<f64>() / tip_nodes.len() as f64
    };
    let w_0 = tip_w(&res_0.displacements_m).abs();
    let w_90 = tip_w(&res_90.displacements_m).abs();
    let expected_ratio = e_xy / e_z;
    let actual_ratio = w_90 / w_0;
    let rel_err = ((actual_ratio - expected_ratio) / expected_ratio).abs();
    assert!(
        rel_err < 0.01,
        "90-deg vs 0-deg deflection ratio {actual_ratio:.6} must match E_xy/E_z={expected_ratio:.6} within 1% (rel_err={rel_err:.4e})"
    );

    // The 90-degree build carries the bending stress across layers (Z_t = 25 MPa vs
    // X_t = 60 MPa), so its peak Tsai-Wu index must exceed the 0-degree one by > 2.5x.
    let tw_0 = res_0.max_tsai_wu_index.ok_or("missing Tsai-Wu index")?;
    let tw_90 = res_90.max_tsai_wu_index.ok_or("missing Tsai-Wu index")?;
    assert!(
        tw_90 > 2.5 * tw_0,
        "expected 90-deg Tsai-Wu ({tw_90:.4}) > 2.5 * 0-deg Tsai-Wu ({tw_0:.4})"
    );

    let min_sf_0 = res_0
        .min_fatigue_safety_factor
        .ok_or("missing fatigue safety factor")?;
    assert!(min_sf_0.is_finite() && min_sf_0 > 0.0);
    let per_element = res_0
        .element_fatigue_safety_factor
        .ok_or("missing element fatigue safety factors")?;
    assert_eq!(per_element.len(), mesh.element_count());
    Ok(())
}
