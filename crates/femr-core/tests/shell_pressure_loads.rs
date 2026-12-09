//! Shell pressure loads in load cases: model validation and JSON compatibility.

use femr_core::{
    BeamSection, Element, ElementId, ElementKind, FemrError, LoadCase, LoadCaseId, Material,
    MaterialId, NodalLoad, Node, NodeId, Section, SectionId, ShellPressureLoad, StructuralModel,
    TriShellFormulation,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const STEEL: MaterialId = MaterialId(1);
const SHELL_SECTION: SectionId = SectionId(1);
const BEAM_SECTION: SectionId = SectionId(2);
const SHELL4: ElementId = ElementId(1);
const SHELL3: ElementId = ElementId(2);
const BEAM: ElementId = ElementId(3);

/// Unit square with one `Shell4`, one `Shell3` on three of its corners, and one `Beam2` edge.
fn mixed_model() -> Result<StructuralModel, FemrError> {
    let mut model = StructuralModel::new();
    model.add_material(Material::steel_s355(STEEL))?;
    model.add_section(Section::shell(SHELL_SECTION, "Slab10mm", 0.01)?)?;
    model.add_section(Section::beam(
        BEAM_SECTION,
        "Edge100",
        BeamSection::rectangular(0.1, 0.1)?,
    )?)?;
    let corners = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    for (k, coords) in corners.into_iter().enumerate() {
        model.add_node(Node::new(NodeId(k as u32 + 1), coords))?;
    }
    let [n1, n2, n3, n4] = [NodeId(1), NodeId(2), NodeId(3), NodeId(4)];
    model.add_element(Element::new(
        SHELL4,
        ElementKind::Shell4 {
            nodes: [n1, n2, n3, n4],
            section: SHELL_SECTION,
            material: STEEL,
        },
    ))?;
    model.add_element(Element::new(
        SHELL3,
        ElementKind::Shell3 {
            nodes: [n1, n2, n3],
            section: SHELL_SECTION,
            material: STEEL,
            formulation: TriShellFormulation::Dkt,
        },
    ))?;
    model.add_element(Element::new(
        BEAM,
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

fn with_pressure(element: ElementId, pressure_pa: f64) -> Result<StructuralModel, FemrError> {
    let mut model = mixed_model()?;
    let mut lc = LoadCase::new(LoadCaseId(1), "Pressure");
    lc.shell_pressure_loads.push(ShellPressureLoad {
        element,
        pressure_pa,
    });
    model.add_load_case(lc)?;
    Ok(model)
}

#[test]
fn shell_pressure_on_shell3_and_shell4_validates() -> TestResult {
    let mut model = mixed_model()?;
    let mut lc = LoadCase::new(LoadCaseId(1), "Pressure");
    lc.shell_pressure_loads.push(ShellPressureLoad {
        element: SHELL4,
        pressure_pa: -2_500.0,
    });
    lc.shell_pressure_loads.push(ShellPressureLoad {
        element: SHELL3,
        pressure_pa: 1_000.0,
    });
    model.add_load_case(lc)?;
    model.validate()?;
    Ok(())
}

#[test]
fn shell_pressure_validation_rejects_bad_targets_and_values() -> TestResult {
    assert!(matches!(
        with_pressure(ElementId(99), -1_000.0)?.validate(),
        Err(FemrError::ElementNotFound(ElementId(99)))
    ));
    assert!(matches!(
        with_pressure(BEAM, -1_000.0)?.validate(),
        Err(FemrError::InvalidParameter(msg)) if msg.contains("non-shell element 3")
    ));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            with_pressure(SHELL4, bad)?.validate(),
            Err(FemrError::InvalidParameter(_))
        ));
        assert!(matches!(
            with_pressure(SHELL3, bad)?.validate(),
            Err(FemrError::InvalidParameter(_))
        ));
    }
    Ok(())
}

#[test]
fn load_case_json_without_shell_pressures_still_loads() -> TestResult {
    let legacy = r#"{
        "id": 7,
        "name": "Dead",
        "nodal_loads": [{ "node": 2, "forces_nm": [0.0, 0.0, -10.0, 0.0, 0.0, 0.0] }],
        "beam_loads": [],
        "gravity_m_s2": [0.0, 0.0, -9.80665]
    }"#;
    let lc: LoadCase = serde_json::from_str(legacy)?;
    assert_eq!(lc.id, LoadCaseId(7));
    assert!(lc.shell_pressure_loads.is_empty());
    assert_eq!(
        lc.nodal_loads,
        vec![NodalLoad {
            node: NodeId(2),
            forces_nm: [0.0, 0.0, -10.0, 0.0, 0.0, 0.0],
        }]
    );

    // Round trip: the re-serialized case carries an empty list and reads back unchanged.
    let json = serde_json::to_string(&lc)?;
    assert!(json.contains("\"shell_pressure_loads\":[]"));
    let back: LoadCase = serde_json::from_str(&json)?;
    assert_eq!(back, lc);
    Ok(())
}

#[test]
fn model_json_round_trip_preserves_shell_pressures() -> TestResult {
    let model = with_pressure(SHELL4, -2_500.0)?;
    let back = StructuralModel::from_json_str(&model.to_json()?)?;
    assert_eq!(back, model);
    let lc = back
        .load_cases
        .get(&LoadCaseId(1))
        .ok_or("load case 1 missing")?;
    assert_eq!(
        lc.shell_pressure_loads,
        vec![ShellPressureLoad {
            element: SHELL4,
            pressure_pa: -2_500.0,
        }]
    );
    Ok(())
}
