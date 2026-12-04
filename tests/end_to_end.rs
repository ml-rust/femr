//! End-to-end integration test exercising the `femr` facade crate across
//! `femr::core`, `femr::elements`, `femr::solver`, and `femr::design`.

use femr::core::{
    BeamSection, DofMask, Element, ElementId, ElementKind, LoadCase, LoadCaseId, Material,
    MaterialId, NodalLoad, Node, NodeId, Section, SectionId, StructuralModel,
};
use femr::design::{DesignCodePack, SteelMemberInput, check_steel_member};
use femr::solver::{
    MassFormulation, ModalConfig, PDeltaConfig, SolverConfig, solve_modal_cpu, solve_pdelta_cpu,
    solve_static_cpu,
};

#[test]
fn facade_end_to_end_analysis_and_steel_design() -> Result<(), Box<dyn std::error::Error>> {
    let col_h = 4.0;
    let sec = BeamSection::i_section(0.30, 0.15, 0.0107, 0.0071)?;
    let mat = Material::steel_s355(MaterialId(1));

    let mut model = StructuralModel::new();
    model.add_material(mat)?;
    model.add_section(Section::beam(SectionId(1), "IPE300", sec)?)?;
    model.add_node(Node::with_restraint(
        NodeId(1),
        [0.0, 0.0, 0.0],
        DofMask::fixed(),
    ))?;
    model.add_node(Node::new(NodeId(2), [0.0, 0.0, col_h]))?;
    model.add_element(Element::new(
        ElementId(1),
        ElementKind::Beam2 {
            nodes: [NodeId(1), NodeId(2)],
            section: SectionId(1),
            material: MaterialId(1),
            ref_vector: None,
            timoshenko: true,
        },
    ))?;

    let mut lc = LoadCase::new(LoadCaseId(1), "FactoredColumn");
    lc.nodal_loads.push(NodalLoad {
        node: NodeId(2),
        forces_nm: [2_000.0, 0.0, -50_000.0, 0.0, 0.0, 0.0],
    });

    let static_sol = solve_static_cpu(&model, &lc, &SolverConfig::default())?;
    let pdelta_sol = solve_pdelta_cpu(&model, &lc, &PDeltaConfig::default())?;
    assert!(
        pdelta_sol.static_solution.displacement(NodeId(2))?[0]
            > static_sol.displacement(NodeId(2))?[0]
    );

    let forces = pdelta_sol.static_solution.beam_end_force(ElementId(1))?;
    let pack = DesignCodePack::builtin("eurocode-generic")?;
    let check = check_steel_member(
        &SteelMemberInput {
            section: sec,
            fy_pa: 355.0e6,
            elastic_modulus_pa: 210.0e9,
            length_m: col_h,
            effective_length_factor_y: 2.0,
            effective_length_factor_z: 2.0,
            n_ed_n: -0.5 * (forces[6] - forces[0]),
            my_ed_nm: forces[4].abs().max(forces[10].abs()),
            mz_ed_nm: forces[5].abs().max(forces[11].abs()),
            vy_ed_n: forces[1].abs().max(forces[7].abs()),
            vz_ed_n: forces[2].abs().max(forces[8].abs()),
        },
        &pack,
    )?;
    assert!(check.passed);

    let modal = solve_modal_cpu(
        &model,
        &ModalConfig {
            num_modes: 3,
            mass_formulation: MassFormulation::Consistent,
            ..ModalConfig::default()
        },
    )?;
    assert_eq!(modal.modes.len(), 3);
    assert!(modal.modes[0].frequency_hz > 0.0);
    assert!(modal.modes[0].frequency_hz <= modal.modes[1].frequency_hz);
    Ok(())
}
