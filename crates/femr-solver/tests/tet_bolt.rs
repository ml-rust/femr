//! Analytical gates for two-step tetrahedral bolt preload: clamped-flange compression,
//! joint-diagram load sharing, separation threshold, dissimilar materials, a contact-pair joint
//! interface, cancellation, and input validation.
//!
//! Inputs ported from millimetre/MPa references are converted to SI: `1 mm = 1e-3 m`,
//! `1 MPa = 1e6 Pa`, `1 N/mm = 1e3 N/m`; forces (`MPa * mm^2 = N = Pa * m^2`) are unchanged.

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use common::{
    TestResult, box_parts, cpu, elastic, mean_uz, nodes_at_z, stacked_boxes, stacked_pairs,
};
use femr_core::{FemrError, SolidMaterial, SolidNodalLoad, SolidSupport, TetElements, TetMesh};
use femr_solver::{
    BoltPreloadConfig, BoltSpec, CpuRuntime, PairContactConfig, SolveOptions, TetMaterials,
    TetStructuralProblem, assemble_tet_stiffness_csr, solve_tet_bolt_preload,
    solve_tet_pair_contact,
};

/// Flange box `[0, 10] x [0, 10] x [0, L]` mm and bolt box `[0, 4] x [0, 4] x [0, L]` mm (one
/// cell each) in one mesh, both clamped at `z = 0` and laterally restrained everywhere; one
/// bolt with split pairs (flange top node, bolt top node) along `+z`.
struct BoltedFlange {
    mesh: TetMesh,
    flange_elements: usize,
    flange_top: Vec<usize>,
    supports: Vec<SolidSupport>,
    bolt: BoltSpec,
}

/// Builds [`BoltedFlange`] with length `l` in m and pretension `f_preload` in N.
fn bolted_flange(l: f64, f_preload: f64) -> Result<BoltedFlange, Box<dyn std::error::Error>> {
    // 10 mm -> 0.01 m flange side, 4 mm -> 0.004 m bolt side.
    let (mesh, bolt_off, flange_elements) = stacked_boxes(
        ([0.0; 3], [0.01, 0.01, l]),
        ([0.0; 3], [0.004, 0.004, l]),
        [1, 1, 1],
    )?;
    let n_nodes = mesh.node_count();
    let mut bottom: BTreeSet<usize> = nodes_at_z(&mesh, 0..bolt_off, 0.0).into_iter().collect();
    bottom.extend(nodes_at_z(&mesh, bolt_off..n_nodes, 0.0));
    let supports = vec![
        SolidSupport::clamped(bottom),
        // Lateral restraint isolates pure axial clamping.
        SolidSupport {
            nodes: (0..n_nodes).collect(),
            fixed: [true, true, false],
            prescribed_m: [0.0; 3],
        },
    ];
    let flange_top = nodes_at_z(&mesh, 0..bolt_off, l);
    let bolt_top = nodes_at_z(&mesh, bolt_off..n_nodes, l);
    assert_eq!(flange_top.len(), 4);
    assert_eq!(bolt_top.len(), 4);
    let bolt = BoltSpec {
        pretension_force_n: f_preload,
        axis: [0.0, 0.0, 1.0],
        split_node_pairs: flange_top
            .iter()
            .copied()
            .zip(bolt_top.iter().copied())
            .collect(),
        // 1e9 N/mm -> 1e12 N/m.
        lock_stiffness_n_per_m: 1.0e12,
    };
    Ok(BoltedFlange {
        mesh,
        flange_elements,
        flange_top,
        supports,
        bolt,
    })
}

/// Upward service load `f_total` in N split over `nodes`.
fn upward_loads(nodes: &[usize], f_total: f64) -> Vec<SolidNodalLoad> {
    nodes
        .iter()
        .map(|&node| SolidNodalLoad {
            node,
            force_n: [0.0, 0.0, f_total / nodes.len() as f64],
        })
        .collect()
}

#[test]
fn bolt_preload_clamped_flange_and_separation_threshold() -> TestResult {
    let client = cpu();
    // L = 10 mm -> 0.01 m; E = 200 000 MPa -> 200e9 Pa, nu = 0.
    let l = 0.01;
    let e_pa = 200.0e9;
    let material = elastic(e_pa, 7850.0, 50.0);
    let f_preload = 10_000.0;
    let joint = bolted_flange(l, f_preload)?;

    // k_f = E * 100 mm^2 / L = 2e6 N/mm -> 2e9 N/m; k_b = E * 16 mm^2 / L = 3.2e5 N/mm ->
    // 3.2e8 N/m.
    let k_flange = e_pa * (0.01 * 0.01) / l;
    let k_bolt = e_pa * (0.004 * 0.004) / l;
    let exact_flange_comp = -f_preload / k_flange;
    let exact_closure = f_preload * (1.0 / k_flange + 1.0 / k_bolt);
    let config = BoltPreloadConfig::default();
    let bolts = std::slice::from_ref(&joint.bolt);

    // Case 1: zero service load -> flange compression F_p / k_f.
    let problem = TetStructuralProblem::new(&joint.mesh, &material, &joint.supports);
    let res = solve_tet_bolt_preload::<CpuRuntime>(
        &client,
        &problem,
        bolts,
        &[],
        &config,
        &SolveOptions::new(),
    )?;
    assert!(res.converged);
    assert_eq!(res.bolts.len(), 1);
    assert_eq!(res.bolts[0].target_force_n, f_preload);
    assert_eq!(res.bolts[0].pair_closures_m.len(), 4);
    assert!(!res.flange_separated);
    assert_eq!(res.flange_clamping_force_n, 0.0);
    let flange_uz = mean_uz(&res.service.structural.displacements_m, &joint.flange_top);
    let comp_err = ((flange_uz - exact_flange_comp) / exact_flange_comp).abs();
    assert!(
        comp_err < 0.01,
        "clamped flange compression rel_err={comp_err:.6e} (got {flange_uz:.6e}, exact {exact_flange_comp:.6e})"
    );
    let closure_err = ((res.bolts[0].pretension_closure_m - exact_closure) / exact_closure).abs();
    assert!(
        closure_err < 0.01,
        "pretension closure rel_err={closure_err:.6e}"
    );
    let force_err = ((res.bolts[0].final_axial_force_n - f_preload) / f_preload).abs();
    assert!(force_err < 0.01, "bolt axial force rel_err={force_err:.6e}");

    // Case 2: service load below vs above F_sep = F_p (1 + k_b / k_f).
    let f_sep = f_preload * (1.0 + k_bolt / k_flange);
    let loads_below = upward_loads(&joint.flange_top, 0.5 * f_sep);
    let problem_below = problem.with_loads(&loads_below, &[]);
    let res_below = solve_tet_bolt_preload::<CpuRuntime>(
        &client,
        &problem_below,
        bolts,
        &[],
        &config,
        &SolveOptions::new(),
    )?;
    let uz_below = mean_uz(
        &res_below.service.structural.displacements_m,
        &joint.flange_top,
    );
    assert!(
        uz_below < 0.0,
        "flange must remain compressed below F_sep, got uz={uz_below:.6e}"
    );

    let loads_above = upward_loads(&joint.flange_top, 1.2 * f_sep);
    let problem_above = problem.with_loads(&loads_above, &[]);
    let res_above = solve_tet_bolt_preload::<CpuRuntime>(
        &client,
        &problem_above,
        bolts,
        &[],
        &config,
        &SolveOptions::new(),
    )?;
    let uz_above = mean_uz(
        &res_above.service.structural.displacements_m,
        &joint.flange_top,
    );
    assert!(
        uz_above > 0.0,
        "flange must cross zero compression above F_sep, got uz={uz_above:.6e}"
    );
    Ok(())
}

#[test]
fn multimaterial_bolted_flange_and_validation_errors() -> TestResult {
    let client = cpu();
    // Class 8.8 steel bolt (E = 210 000 MPa -> 210e9 Pa) clamping Al 6061-T6 flanges
    // (E = 68 900 MPa -> 68.9e9 Pa).
    let steel_bolt = SolidMaterial {
        elastic_modulus_pa: 210.0e9,
        poisson_ratio: 0.30,
        density_kg_m3: 7_850.0,
        thermal_conductivity_w_mk: 50.0,
    };
    let al_6061_t6 = SolidMaterial {
        elastic_modulus_pa: 68.9e9,
        poisson_ratio: 0.33,
        density_kg_m3: 2_700.0,
        thermal_conductivity_w_mk: 167.0,
    };
    let materials = [steel_bolt, al_6061_t6];

    // L = 20 mm -> 0.02 m.
    let l = 0.02;
    let f_preload = 10_000.0;
    let joint = bolted_flange(l, f_preload)?;
    let mut elem_mat_ids = vec![1usize; joint.flange_elements];
    elem_mat_ids.resize(joint.mesh.element_count(), 0);
    let bolts = std::slice::from_ref(&joint.bolt);
    let config = BoltPreloadConfig::default();
    let options = SolveOptions::new();

    // Uniaxial-strain modulus M = E (1 - nu) / ((1 + nu) (1 - 2 nu)) under lateral restraint.
    let m_mod = |m: &SolidMaterial| {
        m.elastic_modulus_pa * (1.0 - m.poisson_ratio)
            / ((1.0 + m.poisson_ratio) * (1.0 - 2.0 * m.poisson_ratio))
    };
    let m_bolt = m_mod(&steel_bolt);
    let m_flange = m_mod(&al_6061_t6);
    // 16 mm^2 -> 1.6e-5 m^2, 100 mm^2 -> 1e-4 m^2.
    let a_bolt = 1.6e-5;
    let a_flange = 1.0e-4;
    let k_bolt = m_bolt * a_bolt / l;
    let k_flange = m_flange * a_flange / l;
    let exact_flange_comp = -f_preload / k_flange;
    let exact_closure = f_preload * (1.0 / k_flange + 1.0 / k_bolt);

    let problem = TetStructuralProblem::new(&joint.mesh, &materials[0], &joint.supports)
        .with_materials(TetMaterials::PerElement {
            materials: &materials,
            element_material: &elem_mat_ids,
        });
    let res =
        solve_tet_bolt_preload::<CpuRuntime>(&client, &problem, bolts, &[], &config, &options)?;
    let mean_flange_uz = mean_uz(&res.service.structural.displacements_m, &joint.flange_top);
    assert!(
        ((mean_flange_uz - exact_flange_comp) / exact_flange_comp).abs() < 1e-4,
        "flange compression {mean_flange_uz} vs analytical {exact_flange_comp}"
    );
    assert!(
        ((res.bolts[0].pretension_closure_m - exact_closure) / exact_closure).abs() < 1e-4,
        "closure {} vs analytical {exact_closure}",
        res.bolts[0].pretension_closure_m
    );
    assert!(
        ((res.bolts[0].final_axial_force_n - f_preload) / f_preload).abs() < 1e-4,
        "bolt force {} vs {f_preload}",
        res.bolts[0].final_axial_force_n
    );

    // Per-material stress recovery: sigma_vm = (E / (1 + nu)) |eps_zz| in Pa.
    let vm_flange_exact = (al_6061_t6.elastic_modulus_pa / (1.0 + al_6061_t6.poisson_ratio))
        * (f_preload / (m_flange * a_flange));
    let vm_bolt_exact = (steel_bolt.elastic_modulus_pa / (1.0 + steel_bolt.poisson_ratio))
        * (f_preload / (m_bolt * a_bolt));
    for (ei, &vm) in res
        .service
        .structural
        .element_von_mises_pa
        .iter()
        .enumerate()
    {
        let expected_vm = if elem_mat_ids[ei] == 1 {
            vm_flange_exact
        } else {
            vm_bolt_exact
        };
        assert!(
            (vm - expected_vm).abs() / expected_vm < 1e-4,
            "element {ei} (mat {}) VM={vm} vs expected {expected_vm}",
            elem_mat_ids[ei]
        );
    }

    // Joint-diagram load sharing below F_sep = F_p (1 + k_b / k_f).
    let f_sep = f_preload * (1.0 + k_bolt / k_flange);
    let f_below = 0.5 * f_sep;
    let loads_below = upward_loads(&joint.flange_top, f_below);
    let res_below = solve_tet_bolt_preload::<CpuRuntime>(
        &client,
        &problem.with_loads(&loads_below, &[]),
        bolts,
        &[],
        &config,
        &options,
    )?;
    let uz_below = mean_uz(
        &res_below.service.structural.displacements_m,
        &joint.flange_top,
    );
    assert!(uz_below < 0.0, "flange must stay compressed below F_sep");
    let expected_fb_below = f_preload + (k_bolt / (k_bolt + k_flange)) * f_below;
    assert!(
        ((res_below.bolts[0].final_axial_force_n - expected_fb_below) / expected_fb_below).abs()
            < 1e-4,
        "bolt load sharing {} vs analytical {expected_fb_below}",
        res_below.bolts[0].final_axial_force_n
    );

    let loads_above = upward_loads(&joint.flange_top, 1.2 * f_sep);
    let res_above = solve_tet_bolt_preload::<CpuRuntime>(
        &client,
        &problem.with_loads(&loads_above, &[]),
        bolts,
        &[],
        &config,
        &options,
    )?;
    let uz_above = mean_uz(
        &res_above.service.structural.displacements_m,
        &joint.flange_top,
    );
    assert!(uz_above > 0.0, "flange must lift off above F_sep");

    // Validation errors: empty materials, mismatched assignment length, out-of-range IDs.
    let no_materials: [SolidMaterial; 0] = [];
    let short_ids = vec![0usize; joint.mesh.element_count() - 1];
    let mut oob_ids = elem_mat_ids.clone();
    oob_ids[0] = materials.len();
    let bad_assignments = [
        TetMaterials::PerElement {
            materials: &no_materials,
            element_material: &elem_mat_ids,
        },
        TetMaterials::PerElement {
            materials: &materials,
            element_material: &short_ids,
        },
        TetMaterials::PerElement {
            materials: &materials,
            element_material: &oob_ids,
        },
    ];
    for assignment in bad_assignments {
        assert!(matches!(
            assemble_tet_stiffness_csr(&joint.mesh, assignment),
            Err(FemrError::InvalidParameter(_))
        ));
        let bad = problem.with_materials(assignment);
        assert!(matches!(
            solve_tet_pair_contact::<CpuRuntime>(
                &client,
                &bad,
                &[],
                &PairContactConfig::default(),
                &options
            ),
            Err(FemrError::InvalidParameter(_))
        ));
        assert!(matches!(
            solve_tet_bolt_preload::<CpuRuntime>(&client, &bad, bolts, &[], &config, &options),
            Err(FemrError::InvalidParameter(_))
        ));
    }
    Ok(())
}

#[test]
fn bolt_preload_through_contact_interface_shares_load_and_separates() -> TestResult {
    let client = cpu();
    // Two 10 x 10 x 10 mm plates (0.01 m) stacked on a frictionless interface at z = 0.01 m,
    // clamped by a 4 x 4 mm (0.004 m) bolt of length 20 mm (0.02 m) tied to the upper plate top.
    // The lower plate has two cells in z so its top cell has odd split parity: its top-face
    // diagonal then matches the upper plate's bottom-face diagonal, and the uniaxial-strain
    // field is exactly representable across the interface. With one cell each the diagonals
    // cross, the equal nodal loads are no longer consistent with uniform stress, and the
    // coarse Tet4 stack is 5.3% softer than the series-spring model.
    let w = 0.01;
    let h = 0.01;
    let e_pa = 200.0e9;
    let material = elastic(e_pa, 7850.0, 50.0);
    let (mut nodes, mut tets) = box_parts([0.0; 3], [w, w, h], [1, 1, 2]);
    let upper_off = nodes.len();
    for (origin, dims) in [
        ([0.0, 0.0, h], [w, w, h]),
        ([0.0; 3], [0.004, 0.004, 2.0 * h]),
    ] {
        let off = nodes.len();
        let (n, t) = box_parts(origin, dims, [1, 1, 1]);
        nodes.extend_from_slice(&n);
        tets.extend(t.iter().map(|e| e.map(|ni| ni + off)));
    }
    let bolt_off = upper_off + 8;
    let mesh = TetMesh::new(nodes, TetElements::Tet4(tets))?;
    let n_nodes = mesh.node_count();

    let mut bottom: BTreeSet<usize> = nodes_at_z(&mesh, 0..upper_off, 0.0).into_iter().collect();
    bottom.extend(nodes_at_z(&mesh, bolt_off..n_nodes, 0.0));
    let supports = vec![
        SolidSupport::clamped(bottom),
        SolidSupport {
            nodes: (0..n_nodes).collect(),
            fixed: [true, true, false],
            prescribed_m: [0.0; 3],
        },
    ];
    let plate_top = nodes_at_z(&mesh, upper_off..bolt_off, 2.0 * h);
    let bolt_top = nodes_at_z(&mesh, bolt_off..n_nodes, 2.0 * h);
    let f_preload = 10_000.0;
    let bolt = BoltSpec {
        pretension_force_n: f_preload,
        axis: [0.0, 0.0, 1.0],
        split_node_pairs: plate_top
            .iter()
            .copied()
            .zip(bolt_top.iter().copied())
            .collect(),
        lock_stiffness_n_per_m: 1.0e12,
    };
    // Upper-plate bottom nodes on lower-plate top faces; the bolt has no node at z = h.
    // k_n = 1e7 N/mm -> 1e10 N/m, frictionless.
    let pairs = stacked_pairs(&mesh, upper_off, h, w * w, 1.0e10, 0.0)?;
    assert_eq!(pairs.len(), 4);

    // Plates in series: k_f = E w^2 / (2 h); bolt k_b = E (0.004)^2 / (2 h).
    let k_flange = e_pa * w * w / (2.0 * h);
    let k_bolt = e_pa * 0.004 * 0.004 / (2.0 * h);
    let config = BoltPreloadConfig::default();
    let bolts = std::slice::from_ref(&bolt);
    let problem = TetStructuralProblem::new(&mesh, &material, &supports);

    let pre = solve_tet_bolt_preload::<CpuRuntime>(
        &client,
        &problem,
        bolts,
        &pairs,
        &config,
        &SolveOptions::new(),
    )?;
    assert!(pre.converged);
    // Augmented-Lagrangian contact closes the gap (<= 1e-9 m), so the penalty springs add no
    // compliance and the plates act as exact series springs.
    let preload_clamp: f64 = pre.preload.pairs.iter().map(|p| p.normal_force_n).sum();
    assert!(((preload_clamp - f_preload) / f_preload).abs() < 1e-3);
    assert!(((pre.flange_clamping_force_n - f_preload) / f_preload).abs() < 1e-3);
    let exact_comp = -f_preload / k_flange;
    let uz = mean_uz(&pre.service.structural.displacements_m, &plate_top);
    assert!(
        ((uz - exact_comp) / exact_comp).abs() < 1e-3,
        "plate compression {uz} vs {exact_comp}"
    );

    // Half the separation load: clamping force F_p - k_f / (k_f + k_b) F_ext = F_p / 2 and bolt
    // force F_p + k_b / (k_f + k_b) F_ext.
    let f_sep = f_preload * (1.0 + k_bolt / k_flange);
    let f_below = 0.5 * f_sep;
    let loads_below = upward_loads(&plate_top, f_below);
    let below = solve_tet_bolt_preload::<CpuRuntime>(
        &client,
        &problem.with_loads(&loads_below, &[]),
        bolts,
        &pairs,
        &config,
        &SolveOptions::new(),
    )?;
    assert!(below.converged);
    assert!(!below.flange_separated);
    assert!(
        ((below.flange_clamping_force_n - 0.5 * f_preload) / (0.5 * f_preload)).abs() < 1e-3,
        "clamping force {} vs {}",
        below.flange_clamping_force_n,
        0.5 * f_preload
    );
    let expected_bolt = f_preload + k_bolt / (k_flange + k_bolt) * f_below;
    assert!(
        ((below.bolts[0].final_axial_force_n - expected_bolt) / expected_bolt).abs() < 1e-3,
        "bolt force {} vs {expected_bolt}",
        below.bolts[0].final_axial_force_n
    );

    let loads_above = upward_loads(&plate_top, 1.2 * f_sep);
    let above = solve_tet_bolt_preload::<CpuRuntime>(
        &client,
        &problem.with_loads(&loads_above, &[]),
        bolts,
        &pairs,
        &config,
        &SolveOptions::new(),
    )?;
    assert!(above.converged);
    assert!(above.flange_separated);
    assert_eq!(above.flange_clamping_force_n, 0.0);
    assert!(above.service.pairs.iter().all(|p| p.final_gap_m > 0.0));
    // Separated: the bolt carries the whole service load.
    let f_above = 1.2 * f_sep;
    assert!(
        ((above.bolts[0].final_axial_force_n - f_above) / f_above).abs() < 1e-3,
        "separated bolt force {} vs {f_above}",
        above.bolts[0].final_axial_force_n
    );
    Ok(())
}

#[test]
fn bolt_zero_preload_without_load_stays_undeformed() -> TestResult {
    let material = elastic(200.0e9, 7850.0, 50.0);
    let joint = bolted_flange(0.01, 0.0)?;
    let problem = TetStructuralProblem::new(&joint.mesh, &material, &joint.supports);
    let res = solve_tet_bolt_preload::<CpuRuntime>(
        &cpu(),
        &problem,
        std::slice::from_ref(&joint.bolt),
        &[],
        &BoltPreloadConfig::default(),
        &SolveOptions::new(),
    )?;
    assert!(res.converged);
    assert!(res.preload.structural.max_displacement_m <= 1e-18);
    assert!(res.service.structural.max_displacement_m <= 1e-18);
    assert!(res.bolts[0].pretension_closure_m.abs() <= 1e-18);
    assert!(res.bolts[0].final_axial_force_n.abs() <= 1e-6);
    Ok(())
}

#[test]
fn bolt_preload_cancellation_is_honoured() -> TestResult {
    let material = elastic(200.0e9, 7850.0, 50.0);
    let joint = bolted_flange(0.01, 10_000.0)?;
    let problem = TetStructuralProblem::new(&joint.mesh, &material, &joint.supports);
    let cancelled = SolveOptions::with_cancel(Arc::new(AtomicBool::new(true)));
    assert!(matches!(
        solve_tet_bolt_preload::<CpuRuntime>(
            &cpu(),
            &problem,
            std::slice::from_ref(&joint.bolt),
            &[],
            &BoltPreloadConfig::default(),
            &cancelled
        ),
        Err(FemrError::Cancelled)
    ));
    Ok(())
}

#[test]
fn invalid_bolt_inputs_are_rejected() -> TestResult {
    let client = cpu();
    let material = elastic(200.0e9, 7850.0, 50.0);
    let joint = bolted_flange(0.01, 10_000.0)?;
    let problem = TetStructuralProblem::new(&joint.mesh, &material, &joint.supports);
    let options = SolveOptions::new();
    let config = BoltPreloadConfig::default();
    let n_nodes = joint.mesh.node_count();
    let good = joint.bolt;
    let (up0, _) = good.split_node_pairs[0];

    assert!(matches!(
        solve_tet_bolt_preload::<CpuRuntime>(&client, &problem, &[], &[], &config, &options),
        Err(FemrError::InvalidParameter(_))
    ));
    let bad_bolts = [
        BoltSpec {
            pretension_force_n: -1.0,
            ..good.clone()
        },
        BoltSpec {
            pretension_force_n: f64::NAN,
            ..good.clone()
        },
        BoltSpec {
            lock_stiffness_n_per_m: 0.0,
            ..good.clone()
        },
        BoltSpec {
            lock_stiffness_n_per_m: f64::INFINITY,
            ..good.clone()
        },
        BoltSpec {
            axis: [0.0; 3],
            ..good.clone()
        },
        BoltSpec {
            axis: [f64::NAN, 0.0, 1.0],
            ..good.clone()
        },
        BoltSpec {
            split_node_pairs: Vec::new(),
            ..good.clone()
        },
        BoltSpec {
            split_node_pairs: vec![(up0, n_nodes)],
            ..good.clone()
        },
        BoltSpec {
            split_node_pairs: vec![(up0, up0)],
            ..good.clone()
        },
    ];
    for bad in &bad_bolts {
        assert!(
            matches!(
                solve_tet_bolt_preload::<CpuRuntime>(
                    &client,
                    &problem,
                    std::slice::from_ref(bad),
                    &[],
                    &config,
                    &options
                ),
                Err(FemrError::InvalidParameter(_))
            ),
            "bolt {bad:?} must be rejected"
        );
    }
    let bad_config = BoltPreloadConfig {
        contact: PairContactConfig {
            max_iterations: 0,
            ..PairContactConfig::default()
        },
    };
    assert!(matches!(
        solve_tet_bolt_preload::<CpuRuntime>(
            &client,
            &problem,
            std::slice::from_ref(&good),
            &[],
            &bad_config,
            &options
        ),
        Err(FemrError::InvalidParameter(_))
    ));
    Ok(())
}
