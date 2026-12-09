use std::collections::BTreeMap;

use femr_core::{
    BeamSection, ElementId, ElementKind, FemrError, NodeId, SectionKind, StructuralModel,
};
use femr_elements::{
    beam_global_stiffness, hex8_stiffness, shell4_global_stiffness, tri_shell_global_stiffness,
};

use super::PlasticHingeSpec;
use super::hinge::{HingedBeamElement, HingedBeamState, build_hinged_beam};
use crate::assembly::GlobalDofMap;
use crate::sparse::{CsrBuilder, SparseCsrMatrix};

#[derive(Debug, Clone)]
pub(super) enum ElasticElement {
    Beam {
        dofs: [usize; 12],
        k_global: [[f64; 12]; 12],
    },
    Shell {
        dofs: [usize; 24],
        k_global: [[f64; 24]; 24],
    },
    Shell3 {
        dofs: [usize; 18],
        k_global: [[f64; 18]; 18],
    },
    Hex {
        dofs: [usize; 24],
        k_global: [[f64; 24]; 24],
    },
}

pub(super) fn assemble_tangent_and_internal(
    dof_map: &GlobalDofMap,
    hinged_beams: &[HingedBeamElement],
    elastic_elements: &[ElasticElement],
    u_free: &[f64],
    states_prev: &[HingedBeamState],
) -> Result<(SparseCsrMatrix, Vec<f64>, Vec<HingedBeamState>), FemrError> {
    let n_dof = dof_map.n_dof();
    let n_free = dof_map.n_free();
    let free_map = dof_map.global_to_free_map();

    let mut u_full = vec![0.0_f64; n_dof];
    for (&g, &val) in dof_map.free_dofs().iter().zip(u_free.iter()) {
        u_full[g] = val;
    }

    let mut f_int_full = vec![0.0_f64; n_dof];
    let mut csr = CsrBuilder::new(n_free, n_free);
    let mut new_states = Vec::with_capacity(hinged_beams.len());

    for (elem, prev_state) in hinged_beams.iter().zip(states_prev.iter()) {
        let mut u_el = [0.0_f64; 12];
        for (i, &g) in elem.dofs.iter().enumerate() {
            u_el[i] = u_full[g];
        }
        let (f_el, k_el, next_state) = elem.evaluate(u_el, prev_state);
        new_states.push(next_state);
        for (i, &gi) in elem.dofs.iter().enumerate() {
            f_int_full[gi] += f_el[i];
            if let Some(fi) = free_map[gi] {
                for (j, &gj) in elem.dofs.iter().enumerate() {
                    if let Some(fj) = free_map[gj] {
                        csr.add_entry(fi, fj, k_el[i][j]);
                    }
                }
            }
        }
    }

    for elem in elastic_elements {
        match elem {
            ElasticElement::Beam { dofs, k_global } => {
                scatter_elastic(&mut csr, &mut f_int_full, free_map, &u_full, dofs, k_global);
            }
            ElasticElement::Shell { dofs, k_global } | ElasticElement::Hex { dofs, k_global } => {
                scatter_elastic(&mut csr, &mut f_int_full, free_map, &u_full, dofs, k_global);
            }
            ElasticElement::Shell3 { dofs, k_global } => {
                scatter_elastic(&mut csr, &mut f_int_full, free_map, &u_full, dofs, k_global);
            }
        }
    }

    Ok((csr.build(), f_int_full, new_states))
}

fn scatter_elastic<const N: usize>(
    csr: &mut CsrBuilder,
    f_int_full: &mut [f64],
    free_map: &[Option<usize>],
    u_full: &[f64],
    dofs: &[usize; N],
    k_global: &[[f64; N]; N],
) {
    for (i, &gi) in dofs.iter().enumerate() {
        let mut f_i = 0.0_f64;
        for (j, &gj) in dofs.iter().enumerate() {
            let k_ij = k_global[i][j];
            f_i += k_ij * u_full[gj];
        }
        f_int_full[gi] += f_i;
        if let Some(fi) = free_map[gi] {
            for (j, &gj) in dofs.iter().enumerate() {
                if let Some(fj) = free_map[gj] {
                    csr.add_entry(fi, fj, k_global[i][j]);
                }
            }
        }
    }
}

pub(super) fn build_pushover_elements(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    hinges: &[PlasticHingeSpec],
) -> Result<(Vec<HingedBeamElement>, Vec<ElasticElement>), FemrError> {
    let hinge_map: BTreeMap<ElementId, PlasticHingeSpec> =
        hinges.iter().map(|&h| (h.element_id, h)).collect();

    let mut hinged_beams = Vec::with_capacity(hinges.len());
    let mut elastic_elements = Vec::new();

    for element in model.elements.values() {
        match element.kind {
            ElementKind::Beam2 {
                nodes: [n0, n1],
                section,
                material,
                ref_vector,
                timoshenko,
            } => {
                let p0 = node_coords(model, n0)?;
                let p1 = node_coords(model, n1)?;
                let mat = model
                    .materials
                    .get(&material)
                    .ok_or(FemrError::MaterialNotFound(material))?;
                let beam_sec = get_beam_section(model, section, element.id)?;
                let dofs = beam_dofs(dof_map, [n0, n1])?;

                if let Some(&spec) = hinge_map.get(&element.id) {
                    hinged_beams.push(build_hinged_beam(
                        dofs, p0, p1, ref_vector, beam_sec, mat, timoshenko, spec,
                    )?);
                } else {
                    let k_global =
                        beam_global_stiffness(p0, p1, ref_vector, beam_sec, mat, timoshenko)?;
                    elastic_elements.push(ElasticElement::Beam { dofs, k_global });
                }
            }
            ElementKind::Shell4 {
                nodes,
                section,
                material,
            } => {
                let coords = [
                    node_coords(model, nodes[0])?,
                    node_coords(model, nodes[1])?,
                    node_coords(model, nodes[2])?,
                    node_coords(model, nodes[3])?,
                ];
                let mat = model
                    .materials
                    .get(&material)
                    .ok_or(FemrError::MaterialNotFound(material))?;
                let sec = model
                    .sections
                    .get(&section)
                    .ok_or(FemrError::SectionNotFound(section))?;
                let SectionKind::Shell(ref shell_sec) = sec.kind else {
                    return Err(FemrError::InvalidParameter(format!(
                        "element {} references non-shell section {section}",
                        element.id
                    )));
                };
                let k_global = shell4_global_stiffness(coords, shell_sec, mat)?;
                let dofs = shell4_dofs(dof_map, nodes)?;
                elastic_elements.push(ElasticElement::Shell { dofs, k_global });
            }
            ElementKind::Shell3 {
                nodes,
                section,
                material,
                formulation,
            } => {
                let coords = [
                    node_coords(model, nodes[0])?,
                    node_coords(model, nodes[1])?,
                    node_coords(model, nodes[2])?,
                ];
                let mat = model
                    .materials
                    .get(&material)
                    .ok_or(FemrError::MaterialNotFound(material))?;
                let sec = model
                    .sections
                    .get(&section)
                    .ok_or(FemrError::SectionNotFound(section))?;
                let SectionKind::Shell(ref shell_sec) = sec.kind else {
                    return Err(FemrError::InvalidParameter(format!(
                        "element {} references non-shell section {section}",
                        element.id
                    )));
                };
                let k_global = tri_shell_global_stiffness(coords, shell_sec, mat, formulation)?;
                let dofs = shell3_dofs(dof_map, nodes)?;
                elastic_elements.push(ElasticElement::Shell3 { dofs, k_global });
            }
            ElementKind::Hex8 { nodes, material } => {
                let coords = [
                    node_coords(model, nodes[0])?,
                    node_coords(model, nodes[1])?,
                    node_coords(model, nodes[2])?,
                    node_coords(model, nodes[3])?,
                    node_coords(model, nodes[4])?,
                    node_coords(model, nodes[5])?,
                    node_coords(model, nodes[6])?,
                    node_coords(model, nodes[7])?,
                ];
                let mat = model
                    .materials
                    .get(&material)
                    .ok_or(FemrError::MaterialNotFound(material))?;
                let k_global = hex8_stiffness(coords, mat)?;
                let dofs = hex8_dofs(dof_map, nodes)?;
                elastic_elements.push(ElasticElement::Hex { dofs, k_global });
            }
        }
    }

    Ok((hinged_beams, elastic_elements))
}

fn node_coords(model: &StructuralModel, id: NodeId) -> Result<[f64; 3], FemrError> {
    model
        .nodes
        .get(&id)
        .map(|n| n.coords_m)
        .ok_or(FemrError::NodeNotFound(id))
}

fn get_beam_section(
    model: &StructuralModel,
    section_id: femr_core::SectionId,
    elem_id: ElementId,
) -> Result<&BeamSection, FemrError> {
    let sec = model
        .sections
        .get(&section_id)
        .ok_or(FemrError::SectionNotFound(section_id))?;
    match &sec.kind {
        SectionKind::Beam(b) => Ok(b),
        SectionKind::Shell(_) | SectionKind::Solid => Err(FemrError::InvalidParameter(format!(
            "beam element {elem_id} references non-beam section {section_id}"
        ))),
    }
}

fn beam_dofs(dof_map: &GlobalDofMap, nodes: [NodeId; 2]) -> Result<[usize; 12], FemrError> {
    let d0 = dof_map.node_dofs(nodes[0])?;
    let d1 = dof_map.node_dofs(nodes[1])?;
    Ok([
        d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], d1[0], d1[1], d1[2], d1[3], d1[4], d1[5],
    ])
}

fn shell3_dofs(dof_map: &GlobalDofMap, nodes: [NodeId; 3]) -> Result<[usize; 18], FemrError> {
    let mut out = [0_usize; 18];
    for (k, &nid) in nodes.iter().enumerate() {
        let d = dof_map.node_dofs(nid)?;
        out[6 * k..6 * k + 6].copy_from_slice(&d);
    }
    Ok(out)
}

fn shell4_dofs(dof_map: &GlobalDofMap, nodes: [NodeId; 4]) -> Result<[usize; 24], FemrError> {
    let mut out = [0_usize; 24];
    for (k, &nid) in nodes.iter().enumerate() {
        let d = dof_map.node_dofs(nid)?;
        out[6 * k..6 * k + 6].copy_from_slice(&d);
    }
    Ok(out)
}

fn hex8_dofs(dof_map: &GlobalDofMap, nodes: [NodeId; 8]) -> Result<[usize; 24], FemrError> {
    let mut out = [0_usize; 24];
    for (k, &nid) in nodes.iter().enumerate() {
        let d = dof_map.node_dofs(nid)?;
        out[3 * k] = d[0];
        out[3 * k + 1] = d[1];
        out[3 * k + 2] = d[2];
    }
    Ok(out)
}

pub(super) fn rotate_vec_12_to_local(frame: &[[f64; 3]; 3], v_global: &[f64; 12]) -> [f64; 12] {
    let mut out = [0.0_f64; 12];
    for block in 0..4 {
        let base = 3 * block;
        for r in 0..3 {
            out[base + r] = frame[r][0] * v_global[base]
                + frame[r][1] * v_global[base + 1]
                + frame[r][2] * v_global[base + 2];
        }
    }
    out
}

pub(super) fn rotate_vec_12_to_global(frame: &[[f64; 3]; 3], v_local: &[f64; 12]) -> [f64; 12] {
    let mut out = [0.0_f64; 12];
    for block in 0..4 {
        let base = 3 * block;
        for c in 0..3 {
            out[base + c] = frame[0][c] * v_local[base]
                + frame[1][c] * v_local[base + 1]
                + frame[2][c] * v_local[base + 2];
        }
    }
    out
}

pub(super) fn rotate_mat_12_to_global(
    frame: &[[f64; 3]; 3],
    k_local: &[[f64; 12]; 12],
) -> [[f64; 12]; 12] {
    let mut out = [[0.0_f64; 12]; 12];
    for bi in 0..4 {
        let ri = 3 * bi;
        for bj in 0..4 {
            let cj = 3 * bj;
            let mut tmp = [[0.0_f64; 3]; 3];
            for p in 0..3 {
                for q in 0..3 {
                    tmp[p][q] = k_local[ri + p][cj] * frame[0][q]
                        + k_local[ri + p][cj + 1] * frame[1][q]
                        + k_local[ri + p][cj + 2] * frame[2][q];
                }
            }
            for r in 0..3 {
                for c in 0..3 {
                    out[ri + r][cj + c] =
                        frame[0][r] * tmp[0][c] + frame[1][r] * tmp[1][c] + frame[2][r] * tmp[2][c];
                }
            }
        }
    }
    out
}
