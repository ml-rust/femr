use std::collections::{BTreeMap, BTreeSet};

use femr_core::{
    BeamSection, DofMask, Element, ElementId, ElementKind, FemrError, Material, MaterialId, Node,
    NodeId, Section, SectionId, StructuralModel,
};
use numr::dtype::DType;

use super::{PlasticHingeSpec, PushoverConfig, solve_pushover};
use crate::assembly::MassFormulation;
use crate::modal::{ModalConfig, solve_modal_cpu};
use crate::response_spectrum::DesignSpectrum;

#[test]
fn bilinear_sdof_cantilever_matches_analytical_yield_and_post_yield_slope() -> Result<(), FemrError>
{
    let length_m = 4.0_f64;
    let e_pa = 210.0e9_f64;
    let width_m = 0.20_f64;
    let depth_m = 0.20_f64;
    let m_y = 120_000.0_f64;
    let alpha = 0.05_f64;

    let mut model = StructuralModel::new();
    model.add_material(Material::new(
        MaterialId(1),
        "Steel",
        femr_core::MaterialKind::Isotropic {
            elastic_modulus_pa: e_pa,
            poisson_ratio: 0.3,
            density_kg_m3: 7850.0,
            thermal_coeff_per_k: 1.2e-5,
        },
    )?)?;
    let sec = BeamSection::rectangular(width_m, depth_m)?;
    model.add_section(Section::beam(SectionId(1), "Cantilever", sec)?)?;
    model.add_node(Node::with_restraint(
        NodeId(1),
        [0.0, 0.0, 0.0],
        DofMask::fixed(),
    ))?;
    model.add_node(Node::new(NodeId(2), [0.0, 0.0, length_m]))?;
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

    let k_e = 3.0 * e_pa * sec.iy_m4 / (length_m * length_m * length_m);
    let p_y_ref = m_y / length_m;
    let delta_y_ref = p_y_ref / k_e;
    let target_disp = 3.0 * delta_y_ref;
    let k_post_ref = alpha * k_e;
    let p_target_ref = p_y_ref + k_post_ref * (target_disp - delta_y_ref);

    let mut lateral_pattern = BTreeMap::new();
    lateral_pattern.insert(NodeId(2), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

    let config = PushoverConfig {
        control_node: NodeId(2),
        control_dof: 0,
        target_displacement_m: target_disp,
        initial_steps: 20,
        max_newton_iters: 25,
        force_tol_n: 1e-6,
        max_step_halvings: 8,
        lateral_pattern: lateral_pattern.clone(),
        hinges: vec![PlasticHingeSpec {
            element_id: ElementId(1),
            yield_moment_n_m: m_y,
            post_yield_hardening_alpha: alpha,
            ultimate_rotation_rad: 0.05,
        }],
    };

    let sol = solve_pushover(&model, &config, None)?;
    assert!(sol.capacity_curve.iter().all(|s| s.converged));
    assert!(sol.performance_point.is_none());

    let rel_py = (sol.yield_base_shear_n - p_y_ref).abs() / p_y_ref;
    let rel_dy = (sol.yield_displacement_m - delta_y_ref).abs() / delta_y_ref;
    let rel_peak = (sol.peak_base_shear_n - p_target_ref).abs() / p_target_ref;

    let last = sol
        .capacity_curve
        .last()
        .copied()
        .ok_or_else(|| FemrError::InvalidParameter("missing final step".to_string()))?;
    let k_post_num = (last.base_shear_n - sol.yield_base_shear_n)
        / (last.control_displacement_m - sol.yield_displacement_m);
    let rel_k_post = (k_post_num - k_post_ref).abs() / k_post_ref;

    assert!(rel_py < 0.005, "yield load rel_err = {rel_py}");
    assert!(rel_dy < 0.005, "yield disp rel_err = {rel_dy}");
    assert!(
        rel_k_post < 0.005,
        "post-yield slope rel_err = {rel_k_post}"
    );
    assert!(rel_peak < 0.005, "peak load rel_err = {rel_peak}");
    assert_eq!(last.active_hinge_count, 1);
    assert!(last.max_hinge_rotation_rad > 0.0);

    // Strictly reject post_yield_hardening_alpha < 1e-3.
    let bad_config = PushoverConfig {
        hinges: vec![PlasticHingeSpec {
            element_id: ElementId(1),
            yield_moment_n_m: m_y,
            post_yield_hardening_alpha: 5.0e-4,
            ultimate_rotation_rad: 0.05,
        }],
        lateral_pattern,
        ..config
    };
    assert!(matches!(
        solve_pushover(&model, &bad_config, None),
        Err(FemrError::InvalidParameter(_))
    ));

    Ok(())
}

#[test]
fn two_story_portal_frame_sequential_hinges_and_n2_performance_point() -> Result<(), FemrError> {
    let bay_m = 6.0_f64;
    let story_h_m = 3.5_f64;

    let mut model = StructuralModel::new();
    model.add_material(Material::steel_s355(MaterialId(1)))?;
    model.add_section(Section::beam(
        SectionId(1),
        "Column",
        BeamSection::rectangular(0.30, 0.30)?,
    )?)?;
    model.add_section(Section::beam(
        SectionId(2),
        "Beam",
        BeamSection::rectangular(0.20, 0.28)?,
    )?)?;

    let planar_xz = DofMask {
        ux: false,
        uy: true,
        uz: false,
        rx: true,
        ry: false,
        rz: true,
    };

    // Base nodes (fixed).
    model.add_node(Node::with_restraint(
        NodeId(1),
        [0.0, 0.0, 0.0],
        DofMask::fixed(),
    ))?;
    model.add_node(Node::with_restraint(
        NodeId(2),
        [bay_m, 0.0, 0.0],
        DofMask::fixed(),
    ))?;

    // Story 1 and Story 2 nodes with lumped floor masses.
    let upper_nodes = [
        (NodeId(3), [0.0, 0.0, story_h_m], 25_000.0),
        (NodeId(4), [bay_m, 0.0, story_h_m], 25_000.0),
        (NodeId(5), [0.0, 0.0, 2.0 * story_h_m], 20_000.0),
        (NodeId(6), [bay_m, 0.0, 2.0 * story_h_m], 20_000.0),
    ];
    for (id, coords, mass_kg) in upper_nodes {
        let mut node = Node::with_restraint(id, coords, planar_xz);
        node.lumped_mass_kg = [mass_kg, 0.0, mass_kg, 0.0, 0.0, 0.0];
        model.add_node(node)?;
    }

    // Columns (elements 1..=4) and beams (elements 5..=6).
    let members = [
        (ElementId(1), [NodeId(1), NodeId(3)], SectionId(1)),
        (ElementId(2), [NodeId(2), NodeId(4)], SectionId(1)),
        (ElementId(3), [NodeId(3), NodeId(5)], SectionId(1)),
        (ElementId(4), [NodeId(4), NodeId(6)], SectionId(1)),
        (ElementId(5), [NodeId(3), NodeId(4)], SectionId(2)),
        (ElementId(6), [NodeId(5), NodeId(6)], SectionId(2)),
    ];
    for (id, nodes, section) in members {
        model.add_element(Element::new(
            id,
            ElementKind::Beam2 {
                nodes,
                section,
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;
    }

    let modal = solve_modal_cpu(
        &model,
        &ModalConfig {
            dtype: DType::F64,
            num_modes: 4,
            mass_formulation: MassFormulation::Lumped,
        },
    )?;
    let spectrum = DesignSpectrum::ec8_type1_soil_b(3.0, 1.0, 1.0);

    let mut lateral_pattern = BTreeMap::new();
    lateral_pattern.insert(NodeId(3), [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]);
    lateral_pattern.insert(NodeId(4), [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]);
    lateral_pattern.insert(NodeId(5), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    lateral_pattern.insert(NodeId(6), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

    let hinges = vec![
        PlasticHingeSpec {
            element_id: ElementId(1),
            yield_moment_n_m: 260_000.0,
            post_yield_hardening_alpha: 0.03,
            ultimate_rotation_rad: 0.04,
        },
        PlasticHingeSpec {
            element_id: ElementId(2),
            yield_moment_n_m: 260_000.0,
            post_yield_hardening_alpha: 0.03,
            ultimate_rotation_rad: 0.04,
        },
        PlasticHingeSpec {
            element_id: ElementId(3),
            yield_moment_n_m: 260_000.0,
            post_yield_hardening_alpha: 0.03,
            ultimate_rotation_rad: 0.04,
        },
        PlasticHingeSpec {
            element_id: ElementId(4),
            yield_moment_n_m: 260_000.0,
            post_yield_hardening_alpha: 0.03,
            ultimate_rotation_rad: 0.04,
        },
        PlasticHingeSpec {
            element_id: ElementId(5),
            yield_moment_n_m: 110_000.0,
            post_yield_hardening_alpha: 0.03,
            ultimate_rotation_rad: 0.05,
        },
        PlasticHingeSpec {
            element_id: ElementId(6),
            yield_moment_n_m: 110_000.0,
            post_yield_hardening_alpha: 0.03,
            ultimate_rotation_rad: 0.05,
        },
    ];

    let config = PushoverConfig {
        control_node: NodeId(5),
        control_dof: 0,
        target_displacement_m: 0.25,
        initial_steps: 25,
        max_newton_iters: 30,
        force_tol_n: 1e-4,
        max_step_halvings: 8,
        lateral_pattern,
        hinges,
    };

    let sol = solve_pushover(&model, &config, Some((&modal, &spectrum)))?;
    assert!(sol.capacity_curve.iter().all(|s| s.converged));

    // Verify monotonic displacement and base shear along the capacity curve.
    let mut distinct_positive_hinge_counts = BTreeSet::new();
    for pair in sol.capacity_curve.windows(2) {
        assert!(pair[1].control_displacement_m > pair[0].control_displacement_m);
        assert!(pair[1].base_shear_n >= pair[0].base_shear_n - 1e-3);
        assert!(pair[1].active_hinge_count >= pair[0].active_hinge_count);
        if pair[1].active_hinge_count > 0 {
            distinct_positive_hinge_counts.insert(pair[1].active_hinge_count);
        }
    }
    assert!(
        distinct_positive_hinge_counts.len() >= 2,
        "expected sequential plastic hinge formation, saw counts {distinct_positive_hinge_counts:?}"
    );

    let last = sol
        .capacity_curve
        .last()
        .copied()
        .ok_or_else(|| FemrError::InvalidParameter("missing final step".to_string()))?;
    assert!(last.active_hinge_count >= 4);
    assert!(last.max_hinge_rotation_rad > 0.0);
    assert!(sol.yield_displacement_m > 0.0 && sol.yield_displacement_m < 0.25);
    assert!(sol.peak_base_shear_n > sol.yield_base_shear_n);

    let pp = sol
        .performance_point
        .ok_or_else(|| FemrError::InvalidParameter("expected N2 performance point".to_string()))?;
    assert!(pp.target_displacement_m.is_finite() && pp.target_displacement_m > 0.0);
    assert!(pp.base_shear_n.is_finite() && pp.base_shear_n > 0.0);
    assert!(pp.ductility_demand.is_finite() && pp.ductility_demand > 0.0);
    assert!(pp.equivalent_period_s.is_finite() && pp.equivalent_period_s > 0.0);

    Ok(())
}
