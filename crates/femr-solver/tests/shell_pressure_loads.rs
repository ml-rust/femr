//! Assembly of load-case shell pressures into the global load vector for `Shell4` and `Shell3`.

use std::f64::consts::FRAC_1_SQRT_2;

use femr_core::{
    BeamSection, Element, ElementId, ElementKind, FemrError, LoadCase, LoadCaseId, Material,
    MaterialId, Node, NodeId, Section, SectionId, ShellPressureLoad, StructuralModel,
    TriShellFormulation,
};
use femr_elements::{dkt_shell_uniform_pressure_load_global, mitc4_uniform_pressure_load_global};
use femr_solver::{GlobalDofMap, assemble_load_vector};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const STEEL: MaterialId = MaterialId(1);
const SHELL_SECTION: SectionId = SectionId(1);
const BEAM_SECTION: SectionId = SectionId(2);

/// Skewed planar quad in the plane `y = z`, so `e3 = (0, -1, 1) / sqrt(2)` by the diagonal rule.
const QUAD: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [2.0, 0.0, 0.0],
    [2.5, 1.5, 1.5],
    [0.0, 1.0, 1.0],
];

fn quad_model() -> Result<StructuralModel, FemrError> {
    let mut model = StructuralModel::new();
    model.add_material(Material::steel_s355(STEEL))?;
    model.add_section(Section::shell(SHELL_SECTION, "Slab10mm", 0.01)?)?;
    model.add_section(Section::beam(
        BEAM_SECTION,
        "Edge100",
        BeamSection::rectangular(0.1, 0.1)?,
    )?)?;
    for (k, coords) in QUAD.into_iter().enumerate() {
        model.add_node(Node::new(NodeId(k as u32 + 1), coords))?;
    }
    let [n1, n2, n3, n4] = [NodeId(1), NodeId(2), NodeId(3), NodeId(4)];
    model.add_element(Element::new(
        ElementId(1),
        ElementKind::Shell4 {
            nodes: [n1, n2, n3, n4],
            section: SHELL_SECTION,
            material: STEEL,
        },
    ))?;
    model.add_element(Element::new(
        ElementId(2),
        ElementKind::Shell3 {
            nodes: [n1, n2, n3],
            section: SHELL_SECTION,
            material: STEEL,
            formulation: TriShellFormulation::Mitc3,
        },
    ))?;
    model.add_element(Element::new(
        ElementId(3),
        ElementKind::Beam2 {
            nodes: [n1, n2],
            section: BEAM_SECTION,
            material: STEEL,
            ref_vector: Some([0.0, 0.0, 1.0]),
            timoshenko: false,
        },
    ))?;
    Ok(model)
}

fn pressure_case(element: ElementId, pressure_pa: f64) -> LoadCase {
    let mut lc = LoadCase::new(LoadCaseId(1), "Pressure");
    lc.shell_pressure_loads.push(ShellPressureLoad {
        element,
        pressure_pa,
    });
    lc
}

#[test]
fn shell4_pressure_uses_consistent_mitc4_load_along_diagonal_normal() -> TestResult {
    let model = quad_model()?;
    let dof_map = GlobalDofMap::from_model(&model)?;
    let p = -3_000.0;
    let f = assemble_load_vector(&model, &dof_map, &pressure_case(ElementId(1), p))?;

    let f_el = mitc4_uniform_pressure_load_global(QUAD, p)?;
    for (a, nid) in [1_u32, 2, 3, 4].into_iter().enumerate() {
        let dofs = dof_map.node_dofs(NodeId(nid))?;
        for (d, &g) in dofs.iter().enumerate() {
            assert_eq!(
                f[g].to_bits(),
                f_el[6 * a + d].to_bits(),
                "node {nid} dof {d}"
            );
        }
    }

    // Area 5.5 * sqrt(2) / 2 from the diagonal cross product (0, -5.5, 5.5).
    let area = 5.5 * 2.0_f64.sqrt() / 2.0;
    let e3 = [0.0, -FRAC_1_SQRT_2, FRAC_1_SQRT_2];
    for (axis, e3_axis) in e3.iter().enumerate() {
        let total: f64 = f.iter().skip(axis).step_by(6).sum();
        let expected = p * area * e3_axis;
        assert!(
            (total - expected).abs() < 1e-9 * p.abs() * area,
            "axis {axis}: {total} vs {expected}"
        );
    }
    Ok(())
}

#[test]
fn shell3_pressure_uses_lumped_dkt_load_for_mitc3_formulation() -> TestResult {
    let model = quad_model()?;
    let dof_map = GlobalDofMap::from_model(&model)?;
    let p = 1_250.0;
    let f = assemble_load_vector(&model, &dof_map, &pressure_case(ElementId(2), p))?;
    let f_el = dkt_shell_uniform_pressure_load_global([QUAD[0], QUAD[1], QUAD[2]], p)?;
    for (a, nid) in [1_u32, 2, 3].into_iter().enumerate() {
        let dofs = dof_map.node_dofs(NodeId(nid))?;
        for (d, &g) in dofs.iter().enumerate() {
            assert_eq!(
                f[g].to_bits(),
                f_el[6 * a + d].to_bits(),
                "node {nid} dof {d}"
            );
        }
    }
    let untouched = dof_map.node_dofs(NodeId(4))?;
    assert!(untouched.iter().all(|&g| f[g] == 0.0));
    Ok(())
}

#[test]
fn shell_pressure_assembly_rejects_non_shell_and_missing_elements() -> TestResult {
    let model = quad_model()?;
    let dof_map = GlobalDofMap::from_model(&model)?;
    assert!(matches!(
        assemble_load_vector(&model, &dof_map, &pressure_case(ElementId(3), -1.0)),
        Err(FemrError::InvalidParameter(msg)) if msg.contains("non-shell element 3")
    ));
    assert!(matches!(
        assemble_load_vector(&model, &dof_map, &pressure_case(ElementId(42), -1.0)),
        Err(FemrError::ElementNotFound(ElementId(42)))
    ));
    assert!(matches!(
        assemble_load_vector(&model, &dof_map, &pressure_case(ElementId(1), f64::NAN)),
        Err(FemrError::InvalidParameter(_))
    ));
    Ok(())
}
