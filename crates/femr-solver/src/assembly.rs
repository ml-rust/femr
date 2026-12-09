//! Deterministic global DOF mapping, element matrix assembly (`K`, `M`, `K_g`),
//! consistent load vector assembly (`F`), and free/constrained system partitioning.

use std::collections::BTreeMap;

use femr_core::{
    BeamSection, ElementId, ElementKind, FemrError, LoadCase, Material, MaterialId, NodeId,
    SectionId, SectionKind, ShellPressureLoad, ShellSection, StructuralModel, TriShellFormulation,
};
use femr_elements::{
    beam_end_forces_local, beam_equivalent_nodal_load_global, beam_equivalent_nodal_load_local,
    beam_global_geometric_stiffness, beam_global_mass, beam_global_stiffness, beam_local_frame,
    beam_lumped_mass_local, dkt_shell_uniform_pressure_load_global, hex8_consistent_mass,
    hex8_stiffness, mitc4_uniform_pressure_load_global, shell4_global_mass,
    shell4_global_stiffness, tri_shell_global_mass, tri_shell_global_stiffness,
};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::sparse::CsrData;

use crate::sparse::{CsrBuilder, SparseCsrMatrix};

/// Mass matrix discretization formulation for dynamic and modal analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MassFormulation {
    /// Consistent mass matrix integrated with element shape functions.
    #[default]
    Consistent,
    /// Diagonal lumped mass matrix conserving total element mass.
    Lumped,
}

/// Deterministic mapping between `(NodeId, local_dof 0..6)` and full global DOF indices,
/// together with the partition into active unrestrained (`free`) and restrained (`constrained`) DOFs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalDofMap {
    nodes_order: Vec<NodeId>,
    node_to_index: BTreeMap<NodeId, usize>,
    n_dof: usize,
    active: Vec<bool>,
    restrained: Vec<bool>,
    free_dofs: Vec<usize>,
    constrained_dofs: Vec<usize>,
    global_to_free: Vec<Option<usize>>,
    global_to_constrained: Vec<Option<usize>>,
}

impl GlobalDofMap {
    /// Builds a deterministic global DOF map from `model`, sorting nodes by ascending [`NodeId`]
    /// and assigning 6 DOFs `[ux, uy, uz, rx, ry, rz]` per node.
    pub fn from_model(model: &StructuralModel) -> Result<Self, FemrError> {
        let nodes_order: Vec<NodeId> = model.nodes.keys().copied().collect();
        let mut node_to_index = BTreeMap::new();
        for (idx, &node_id) in nodes_order.iter().enumerate() {
            node_to_index.insert(node_id, idx);
        }

        let n_dof = 6 * nodes_order.len();
        let mut active = vec![false; n_dof];
        for element in model.elements.values() {
            let uses_rot = element.kind.uses_rotations();
            for &nid in element.kind.node_ids() {
                let &node_idx = node_to_index
                    .get(&nid)
                    .ok_or(FemrError::NodeNotFound(nid))?;
                let base = 6 * node_idx;
                active[base] = true;
                active[base + 1] = true;
                active[base + 2] = true;
                if uses_rot {
                    active[base + 3] = true;
                    active[base + 4] = true;
                    active[base + 5] = true;
                }
            }
        }

        let mut restrained = vec![false; n_dof];
        for (node_idx, &nid) in nodes_order.iter().enumerate() {
            let node = model.nodes.get(&nid).ok_or(FemrError::NodeNotFound(nid))?;
            let mask = node.restraint.as_array();
            restrained[6 * node_idx..6 * node_idx + 6].copy_from_slice(&mask);
        }

        let mut free_dofs = Vec::new();
        let mut constrained_dofs = Vec::new();
        let mut global_to_free = vec![None; n_dof];
        let mut global_to_constrained = vec![None; n_dof];

        for g in 0..n_dof {
            if restrained[g] {
                let c_idx = constrained_dofs.len();
                constrained_dofs.push(g);
                global_to_constrained[g] = Some(c_idx);
            } else if active[g] {
                let f_idx = free_dofs.len();
                free_dofs.push(g);
                global_to_free[g] = Some(f_idx);
            }
        }

        Ok(Self {
            nodes_order,
            node_to_index,
            n_dof,
            active,
            restrained,
            free_dofs,
            constrained_dofs,
            global_to_free,
            global_to_constrained,
        })
    }

    /// Returns the total number of nodal DOFs (`6 * n_nodes`).
    #[must_use]
    pub const fn n_dof(&self) -> usize {
        self.n_dof
    }

    /// Returns the number of nodes in the model.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.nodes_order.len()
    }

    /// Returns the number of active unrestrained (free) DOFs.
    #[must_use]
    pub fn n_free(&self) -> usize {
        self.free_dofs.len()
    }

    /// Returns the number of restrained (constrained) DOFs.
    #[must_use]
    pub fn n_constrained(&self) -> usize {
        self.constrained_dofs.len()
    }

    /// Returns node identifiers in deterministic ascending order.
    #[must_use]
    pub fn node_ids(&self) -> &[NodeId] {
        &self.nodes_order
    }

    /// Returns the zero-based node index (`0..n_nodes`) for `node`, if present.
    #[must_use]
    pub fn node_index(&self, node: NodeId) -> Option<usize> {
        self.node_to_index.get(&node).copied()
    }

    /// Returns the global DOF index (`0..n_dof`) for `(node, local_dof)` where `local_dof` is in `0..6`.
    pub fn global_dof(&self, node: NodeId, local_dof: usize) -> Result<usize, FemrError> {
        if local_dof >= 6 {
            return Err(FemrError::InvalidParameter(format!(
                "local_dof must be in 0..6, got {local_dof}"
            )));
        }
        let &node_idx = self
            .node_to_index
            .get(&node)
            .ok_or(FemrError::NodeNotFound(node))?;
        Ok(6 * node_idx + local_dof)
    }

    /// Returns all six global DOF indices `[ux, uy, uz, rx, ry, rz]` for `node`.
    pub fn node_dofs(&self, node: NodeId) -> Result<[usize; 6], FemrError> {
        let &node_idx = self
            .node_to_index
            .get(&node)
            .ok_or(FemrError::NodeNotFound(node))?;
        let base = 6 * node_idx;
        Ok([base, base + 1, base + 2, base + 3, base + 4, base + 5])
    }

    /// Returns the ordered global indices of active unrestrained DOFs.
    #[must_use]
    pub fn free_dofs(&self) -> &[usize] {
        &self.free_dofs
    }

    /// Returns the ordered global indices of restrained DOFs.
    #[must_use]
    pub fn constrained_dofs(&self) -> &[usize] {
        &self.constrained_dofs
    }

    /// Returns the index in `free_dofs` for `global_dof`, or `None` if not free.
    #[must_use]
    pub fn free_index(&self, global_dof: usize) -> Option<usize> {
        self.global_to_free.get(global_dof).copied().flatten()
    }

    /// Returns the index in `constrained_dofs` for `global_dof`, or `None` if not restrained.
    #[must_use]
    pub fn constrained_index(&self, global_dof: usize) -> Option<usize> {
        self.global_to_constrained
            .get(global_dof)
            .copied()
            .flatten()
    }

    pub(crate) fn global_to_free_map(&self) -> &[Option<usize>] {
        &self.global_to_free
    }

    pub(crate) fn global_to_constrained_map(&self) -> &[Option<usize>] {
        &self.global_to_constrained
    }

    /// Returns `true` if any element in the model contributes stiffness to `global_dof`.
    #[must_use]
    pub fn is_active(&self, global_dof: usize) -> bool {
        self.active.get(global_dof).copied().unwrap_or(false)
    }

    /// Returns `true` if `global_dof` is restrained by boundary conditions.
    #[must_use]
    pub fn is_restrained(&self, global_dof: usize) -> bool {
        self.restrained.get(global_dof).copied().unwrap_or(false)
    }

    /// Maps a `global_dof` index back to `(NodeId, local_dof 0..6)`.
    #[must_use]
    pub fn dof_to_node(&self, global_dof: usize) -> Option<(NodeId, usize)> {
        if global_dof >= self.n_dof {
            return None;
        }
        let node_idx = global_dof / 6;
        let local_dof = global_dof % 6;
        self.nodes_order.get(node_idx).map(|&id| (id, local_dof))
    }

    /// Extracts a row-major `rows.len() x cols.len()` submatrix from a row-major `n_dof x n_dof` matrix.
    pub fn extract_submatrix(
        &self,
        full: &[f64],
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Vec<f64>, FemrError> {
        let expected = self.n_dof * self.n_dof;
        if full.len() != expected {
            return Err(FemrError::InvalidParameter(format!(
                "matrix length {} does not match n_dof^2 ({expected})",
                full.len()
            )));
        }
        let mut out = Vec::with_capacity(rows.len() * cols.len());
        for &r in rows {
            if r >= self.n_dof {
                return Err(FemrError::InvalidParameter(format!(
                    "row DOF index {r} out of bounds (n_dof = {})",
                    self.n_dof
                )));
            }
            let row_off = r * self.n_dof;
            for &c in cols {
                if c >= self.n_dof {
                    return Err(FemrError::InvalidParameter(format!(
                        "column DOF index {c} out of bounds (n_dof = {})",
                        self.n_dof
                    )));
                }
                out.push(full[row_off + c]);
            }
        }
        Ok(out)
    }

    /// Extracts a subvector from a length-`n_dof` vector at the given global DOF indices.
    pub fn extract_subvector(
        &self,
        full: &[f64],
        indices: &[usize],
    ) -> Result<Vec<f64>, FemrError> {
        if full.len() != self.n_dof {
            return Err(FemrError::InvalidParameter(format!(
                "vector length {} does not match n_dof ({})",
                full.len(),
                self.n_dof
            )));
        }
        let mut out = Vec::with_capacity(indices.len());
        for &idx in indices {
            let &val = full.get(idx).ok_or_else(|| {
                FemrError::InvalidParameter(format!(
                    "DOF index {idx} out of bounds (n_dof = {})",
                    self.n_dof
                ))
            })?;
            out.push(val);
        }
        Ok(out)
    }

    /// Builds the constrained-DOF displacement vector `u_c` from an optional map of prescribed values.
    pub fn build_prescribed_vector(
        &self,
        prescribed: Option<&BTreeMap<NodeId, [Option<f64>; 6]>>,
    ) -> Result<Vec<f64>, FemrError> {
        let mut u_c = vec![0.0_f64; self.constrained_dofs.len()];
        let Some(map) = prescribed else {
            return Ok(u_c);
        };
        for (&node_id, values) in map {
            let node_dofs = self.node_dofs(node_id)?;
            for (local_dof, &maybe_val) in values.iter().enumerate() {
                if let Some(val) = maybe_val {
                    if !val.is_finite() {
                        return Err(FemrError::InvalidParameter(format!(
                            "prescribed displacement for node {node_id} DOF {local_dof} must be finite, got {val}"
                        )));
                    }
                    let g = node_dofs[local_dof];
                    let c_idx = self.constrained_index(g).ok_or_else(|| {
                        FemrError::InvalidParameter(format!(
                            "prescribed displacement set on unrestrained DOF {local_dof} of node {node_id}"
                        ))
                    })?;
                    u_c[c_idx] = val;
                }
            }
        }
        Ok(u_c)
    }

    /// Reconstructs the full `n_dof` displacement vector from free (`u_f`) and constrained (`u_c`) parts.
    pub fn assemble_full_displacements(
        &self,
        u_f: &[f64],
        u_c: &[f64],
    ) -> Result<Vec<f64>, FemrError> {
        if u_f.len() != self.free_dofs.len() {
            return Err(FemrError::InvalidParameter(format!(
                "u_f length {} does not match n_free ({})",
                u_f.len(),
                self.free_dofs.len()
            )));
        }
        if u_c.len() != self.constrained_dofs.len() {
            return Err(FemrError::InvalidParameter(format!(
                "u_c length {} does not match n_constrained ({})",
                u_c.len(),
                self.constrained_dofs.len()
            )));
        }
        let mut full = vec![0.0_f64; self.n_dof];
        for (&g, &val) in self.free_dofs.iter().zip(u_f.iter()) {
            full[g] = val;
        }
        for (&g, &val) in self.constrained_dofs.iter().zip(u_c.iter()) {
            full[g] = val;
        }
        Ok(full)
    }

    /// Converts a length-`n_dof` vector into a deterministic `BTreeMap<NodeId, [f64; 6]>`.
    #[must_use]
    pub fn vector_to_node_map(&self, full: &[f64]) -> BTreeMap<NodeId, [f64; 6]> {
        let mut map = BTreeMap::new();
        for (node_idx, &node_id) in self.nodes_order.iter().enumerate() {
            let base = 6 * node_idx;
            let mut arr = [0.0_f64; 6];
            if base + 6 <= full.len() {
                arr.copy_from_slice(&full[base..base + 6]);
            }
            map.insert(node_id, arr);
        }
        map
    }
}

/// Partitioned system matrices and vectors separated into free (`f`) and constrained (`c`) DOFs.
#[derive(Debug, Clone, PartialEq)]
pub struct SystemPartition {
    /// Number of active free DOFs (`n_f`).
    pub n_free: usize,
    /// Number of restrained DOFs (`n_c`).
    pub n_constrained: usize,
    /// Free-free stiffness submatrix `K_ff` (`n_f x n_f`, row-major).
    pub k_ff: Vec<f64>,
    /// Constrained-free stiffness coupling submatrix `K_cf` (`n_c x n_f`, row-major).
    pub k_cf: Vec<f64>,
    /// Free-constrained stiffness coupling submatrix `K_fc` (`n_f x n_c`, row-major).
    pub k_fc: Vec<f64>,
    /// Constrained-constrained stiffness submatrix `K_cc` (`n_c x n_c`, row-major).
    pub k_cc: Vec<f64>,
    /// Free-free mass submatrix `M_ff` (`n_f x n_f`, row-major).
    pub m_ff: Vec<f64>,
    /// Free-DOF load vector `F_f` (`n_f`).
    pub f_f: Vec<f64>,
    /// Constrained-DOF load vector `F_c` (`n_c`).
    pub f_c: Vec<f64>,
}

impl SystemPartition {
    /// Computes the effective free-DOF right-hand side `F_f - K_fc * u_c` for prescribed
    /// constrained displacements `u_c`.
    pub fn effective_free_rhs(&self, u_c: &[f64]) -> Result<Vec<f64>, FemrError> {
        if u_c.len() != self.n_constrained {
            return Err(FemrError::InvalidParameter(format!(
                "prescribed displacement vector length {} does not match n_constrained ({})",
                u_c.len(),
                self.n_constrained
            )));
        }
        let mut rhs = self.f_f.clone();
        for (i, rhs_i) in rhs.iter_mut().enumerate() {
            let row_off = i * self.n_constrained;
            let mut kfc_uc = 0.0_f64;
            for j in 0..self.n_constrained {
                kfc_uc += self.k_fc[row_off + j] * u_c[j];
            }
            *rhs_i -= kfc_uc;
        }
        Ok(rhs)
    }
}

/// Complete assembled global finite element matrices (`n_dof x n_dof`) and load vector (`n_dof`).
#[derive(Debug, Clone, PartialEq)]
pub struct AssembledSystem {
    /// Deterministic global DOF map and free/constrained index lists.
    pub dof_map: GlobalDofMap,
    /// Global elastic stiffness matrix `K` (`n_dof x n_dof`, row-major).
    pub k_global: Vec<f64>,
    /// Global mass matrix `M` (`n_dof x n_dof`, row-major).
    pub m_global: Vec<f64>,
    /// Global consistent nodal load vector `F` (`n_dof`).
    pub f_global: Vec<f64>,
}

impl AssembledSystem {
    /// Partitions `K`, `M`, and `F` into free (`f`) and constrained (`c`) blocks.
    pub fn partition(&self) -> Result<SystemPartition, FemrError> {
        let free = self.dof_map.free_dofs();
        let cons = self.dof_map.constrained_dofs();
        Ok(SystemPartition {
            n_free: free.len(),
            n_constrained: cons.len(),
            k_ff: self.dof_map.extract_submatrix(&self.k_global, free, free)?,
            k_cf: self.dof_map.extract_submatrix(&self.k_global, cons, free)?,
            k_fc: self.dof_map.extract_submatrix(&self.k_global, free, cons)?,
            k_cc: self.dof_map.extract_submatrix(&self.k_global, cons, cons)?,
            m_ff: self.dof_map.extract_submatrix(&self.m_global, free, free)?,
            f_f: self.dof_map.extract_subvector(&self.f_global, free)?,
            f_c: self.dof_map.extract_subvector(&self.f_global, cons)?,
        })
    }
}

/// Assembles the global elastic stiffness matrix `K` (`n_dof x n_dof`, row-major).
pub fn assemble_stiffness(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
) -> Result<Vec<f64>, FemrError> {
    let n_dof = dof_map.n_dof();
    let mut k_global = vec![0.0_f64; n_dof * n_dof];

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
                let mat = get_material(model, material)?;
                let beam_sec = get_beam_section(model, section, element.id)?;
                let k_el = beam_global_stiffness(p0, p1, ref_vector, beam_sec, mat, timoshenko)?;
                let dofs = beam_dof_indices(dof_map, [n0, n1])?;
                scatter_element_matrix(&mut k_global, n_dof, &dofs, &k_el);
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
                let mat = get_material(model, material)?;
                let shell_sec = get_shell_section(model, section, element.id)?;
                let k_el = shell4_global_stiffness(coords, shell_sec, mat)?;
                let dofs = shell4_dof_indices(dof_map, nodes)?;
                scatter_element_matrix(&mut k_global, n_dof, &dofs, &k_el);
            }
            ElementKind::Shell3 {
                nodes,
                section,
                material,
                formulation,
            } => {
                let k_el =
                    shell3_stiffness(model, element.id, nodes, section, material, formulation)?;
                let dofs = shell3_dof_indices(dof_map, nodes)?;
                scatter_element_matrix(&mut k_global, n_dof, &dofs, &k_el);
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
                let mat = get_material(model, material)?;
                let k_el = hex8_stiffness(coords, mat)?;
                let dofs = hex8_dof_indices(dof_map, nodes)?;
                scatter_element_matrix(&mut k_global, n_dof, &dofs, &k_el);
            }
        }
    }

    Ok(k_global)
}

/// Assembles the global mass matrix `M` (`n_dof x n_dof`, row-major) using `formulation`,
/// including nodal lumped masses [`femr_core::Node::lumped_mass_kg`].
pub fn assemble_mass(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    formulation: MassFormulation,
) -> Result<Vec<f64>, FemrError> {
    let n_dof = dof_map.n_dof();
    let mut m_global = vec![0.0_f64; n_dof * n_dof];

    for element in model.elements.values() {
        let rho = get_material(model, element.kind.material_id())?.density_kg_m3();
        match element.kind {
            ElementKind::Beam2 {
                nodes: [n0, n1],
                section,
                ref_vector,
                ..
            } => {
                let p0 = node_coords(model, n0)?;
                let p1 = node_coords(model, n1)?;
                let beam_sec = get_beam_section(model, section, element.id)?;
                let m_el = match formulation {
                    MassFormulation::Consistent => {
                        beam_global_mass(p0, p1, ref_vector, beam_sec, rho)?
                    }
                    MassFormulation::Lumped => {
                        let (frame, len) = beam_local_frame(p0, p1, ref_vector)?;
                        let m_local = beam_lumped_mass_local(len, beam_sec, rho);
                        rotate_block_diagonal_12(&frame, &m_local)
                    }
                };
                let dofs = beam_dof_indices(dof_map, [n0, n1])?;
                scatter_element_matrix(&mut m_global, n_dof, &dofs, &m_el);
            }
            ElementKind::Shell4 { nodes, section, .. } => {
                let coords = [
                    node_coords(model, nodes[0])?,
                    node_coords(model, nodes[1])?,
                    node_coords(model, nodes[2])?,
                    node_coords(model, nodes[3])?,
                ];
                let shell_sec = get_shell_section(model, section, element.id)?;
                let m_cons = shell4_global_mass(coords, shell_sec, rho)?;
                let m_el = match formulation {
                    MassFormulation::Consistent => m_cons,
                    MassFormulation::Lumped => lump_mass_hrz(&m_cons, 6),
                };
                let dofs = shell4_dof_indices(dof_map, nodes)?;
                scatter_element_matrix(&mut m_global, n_dof, &dofs, &m_el);
            }
            ElementKind::Shell3 { nodes, section, .. } => {
                let m_el = shell3_mass(model, element.id, nodes, section, rho, formulation)?;
                let dofs = shell3_dof_indices(dof_map, nodes)?;
                scatter_element_matrix(&mut m_global, n_dof, &dofs, &m_el);
            }
            ElementKind::Hex8 { nodes, .. } => {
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
                let m_cons = hex8_consistent_mass(coords, rho)?;
                let m_el = match formulation {
                    MassFormulation::Consistent => m_cons,
                    MassFormulation::Lumped => lump_mass_hrz(&m_cons, 3),
                };
                let dofs = hex8_dof_indices(dof_map, nodes)?;
                scatter_element_matrix(&mut m_global, n_dof, &dofs, &m_el);
            }
        }
    }

    for (&node_id, node) in &model.nodes {
        let dofs = dof_map.node_dofs(node_id)?;
        for (local_d, &g) in dofs.iter().enumerate() {
            m_global[g * n_dof + g] += node.lumped_mass_kg[local_d];
        }
    }

    Ok(m_global)
}

/// Assembles the global geometric stiffness matrix `K_g` (`n_dof x n_dof`, row-major)
/// from beam element axial forces (`> 0` tension, `< 0` compression).
///
/// Elements missing from `axial_forces` contribute zero geometric stiffness.
pub fn assemble_geometric_stiffness(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    axial_forces: &BTreeMap<ElementId, f64>,
) -> Result<Vec<f64>, FemrError> {
    for (&elem_id, &axial) in axial_forces {
        if !model.elements.contains_key(&elem_id) {
            return Err(FemrError::ElementNotFound(elem_id));
        }
        if !axial.is_finite() {
            return Err(FemrError::InvalidParameter(format!(
                "axial force for element {elem_id} must be finite, got {axial}"
            )));
        }
    }

    let n_dof = dof_map.n_dof();
    let mut kg_global = vec![0.0_f64; n_dof * n_dof];

    for element in model.elements.values() {
        if let ElementKind::Beam2 {
            nodes: [n0, n1],
            ref_vector,
            ..
        } = element.kind
        {
            let axial = axial_forces.get(&element.id).copied().unwrap_or(0.0);
            if axial == 0.0 {
                continue;
            }
            let p0 = node_coords(model, n0)?;
            let p1 = node_coords(model, n1)?;
            let kg_el = beam_global_geometric_stiffness(p0, p1, ref_vector, axial)?;
            let dofs = beam_dof_indices(dof_map, [n0, n1])?;
            scatter_element_matrix(&mut kg_global, n_dof, &dofs, &kg_el);
        }
    }

    Ok(kg_global)
}

/// Assembles the global elastic stiffness matrix `K` (`n_dof x n_dof`) directly in CSR format
/// without allocating a dense `n_dof x n_dof` buffer.
pub fn assemble_stiffness_csr(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
) -> Result<SparseCsrMatrix, FemrError> {
    let n_dof = dof_map.n_dof();
    let mut builder = CsrBuilder::new(n_dof, n_dof);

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
                let mat = get_material(model, material)?;
                let beam_sec = get_beam_section(model, section, element.id)?;
                let k_el = beam_global_stiffness(p0, p1, ref_vector, beam_sec, mat, timoshenko)?;
                let dofs = beam_dof_indices(dof_map, [n0, n1])?;
                builder.scatter_element(&dofs, &k_el);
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
                let mat = get_material(model, material)?;
                let shell_sec = get_shell_section(model, section, element.id)?;
                let k_el = shell4_global_stiffness(coords, shell_sec, mat)?;
                let dofs = shell4_dof_indices(dof_map, nodes)?;
                builder.scatter_element(&dofs, &k_el);
            }
            ElementKind::Shell3 {
                nodes,
                section,
                material,
                formulation,
            } => {
                let k_el =
                    shell3_stiffness(model, element.id, nodes, section, material, formulation)?;
                let dofs = shell3_dof_indices(dof_map, nodes)?;
                builder.scatter_element(&dofs, &k_el);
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
                let mat = get_material(model, material)?;
                let k_el = hex8_stiffness(coords, mat)?;
                let dofs = hex8_dof_indices(dof_map, nodes)?;
                builder.scatter_element(&dofs, &k_el);
            }
        }
    }

    Ok(builder.build())
}

/// Assembles the global mass matrix `M` (`n_dof x n_dof`) directly in CSR format using
/// `formulation`, including nodal lumped masses [`femr_core::Node::lumped_mass_kg`].
pub fn assemble_mass_csr(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    formulation: MassFormulation,
) -> Result<SparseCsrMatrix, FemrError> {
    let n_dof = dof_map.n_dof();
    let mut builder = CsrBuilder::new(n_dof, n_dof);

    for element in model.elements.values() {
        let rho = get_material(model, element.kind.material_id())?.density_kg_m3();
        match element.kind {
            ElementKind::Beam2 {
                nodes: [n0, n1],
                section,
                ref_vector,
                ..
            } => {
                let p0 = node_coords(model, n0)?;
                let p1 = node_coords(model, n1)?;
                let beam_sec = get_beam_section(model, section, element.id)?;
                let m_el = match formulation {
                    MassFormulation::Consistent => {
                        beam_global_mass(p0, p1, ref_vector, beam_sec, rho)?
                    }
                    MassFormulation::Lumped => {
                        let (frame, len) = beam_local_frame(p0, p1, ref_vector)?;
                        let m_local = beam_lumped_mass_local(len, beam_sec, rho);
                        rotate_block_diagonal_12(&frame, &m_local)
                    }
                };
                let dofs = beam_dof_indices(dof_map, [n0, n1])?;
                builder.scatter_element(&dofs, &m_el);
            }
            ElementKind::Shell4 { nodes, section, .. } => {
                let coords = [
                    node_coords(model, nodes[0])?,
                    node_coords(model, nodes[1])?,
                    node_coords(model, nodes[2])?,
                    node_coords(model, nodes[3])?,
                ];
                let shell_sec = get_shell_section(model, section, element.id)?;
                let m_cons = shell4_global_mass(coords, shell_sec, rho)?;
                let m_el = match formulation {
                    MassFormulation::Consistent => m_cons,
                    MassFormulation::Lumped => lump_mass_hrz(&m_cons, 6),
                };
                let dofs = shell4_dof_indices(dof_map, nodes)?;
                builder.scatter_element(&dofs, &m_el);
            }
            ElementKind::Shell3 { nodes, section, .. } => {
                let m_el = shell3_mass(model, element.id, nodes, section, rho, formulation)?;
                let dofs = shell3_dof_indices(dof_map, nodes)?;
                builder.scatter_element(&dofs, &m_el);
            }
            ElementKind::Hex8 { nodes, .. } => {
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
                let m_cons = hex8_consistent_mass(coords, rho)?;
                let m_el = match formulation {
                    MassFormulation::Consistent => m_cons,
                    MassFormulation::Lumped => lump_mass_hrz(&m_cons, 3),
                };
                let dofs = hex8_dof_indices(dof_map, nodes)?;
                builder.scatter_element(&dofs, &m_el);
            }
        }
    }

    for (&node_id, node) in &model.nodes {
        let dofs = dof_map.node_dofs(node_id)?;
        for (local_d, &g) in dofs.iter().enumerate() {
            builder.add_entry(g, g, node.lumped_mass_kg[local_d]);
        }
    }

    Ok(builder.build())
}

/// Assembles the global geometric stiffness matrix `K_g` (`n_dof x n_dof`) directly in CSR format
/// from beam element axial forces (`> 0` tension, `< 0` compression).
pub fn assemble_geometric_stiffness_csr(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    axial_forces: &BTreeMap<ElementId, f64>,
) -> Result<SparseCsrMatrix, FemrError> {
    for (&elem_id, &axial) in axial_forces {
        if !model.elements.contains_key(&elem_id) {
            return Err(FemrError::ElementNotFound(elem_id));
        }
        if !axial.is_finite() {
            return Err(FemrError::InvalidParameter(format!(
                "axial force for element {elem_id} must be finite, got {axial}"
            )));
        }
    }

    let n_dof = dof_map.n_dof();
    let mut builder = CsrBuilder::new(n_dof, n_dof);

    for element in model.elements.values() {
        if let ElementKind::Beam2 {
            nodes: [n0, n1],
            ref_vector,
            ..
        } = element.kind
        {
            let axial = axial_forces.get(&element.id).copied().unwrap_or(0.0);
            if axial == 0.0 {
                continue;
            }
            let p0 = node_coords(model, n0)?;
            let p1 = node_coords(model, n1)?;
            let kg_el = beam_global_geometric_stiffness(p0, p1, ref_vector, axial)?;
            let dofs = beam_dof_indices(dof_map, [n0, n1])?;
            builder.scatter_element(&dofs, &kg_el);
        }
    }

    Ok(builder.build())
}

/// Assembles the global elastic stiffness matrix `K` directly into a `numr::sparse::CsrData<R>`
/// on `device` with precision `dtype`.
pub fn assemble_stiffness_csr_numr<R: Runtime<DType = DType>>(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    dtype: DType,
    device: &R::Device,
) -> Result<CsrData<R>, FemrError> {
    assemble_stiffness_csr(model, dof_map)?.to_numr_csr::<R>(dtype, device)
}

/// Assembles the global mass matrix `M` directly into a `numr::sparse::CsrData<R>`
/// on `device` with precision `dtype`.
pub fn assemble_mass_csr_numr<R: Runtime<DType = DType>>(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    formulation: MassFormulation,
    dtype: DType,
    device: &R::Device,
) -> Result<CsrData<R>, FemrError> {
    assemble_mass_csr(model, dof_map, formulation)?.to_numr_csr::<R>(dtype, device)
}

/// Assembles the consistent global nodal load vector `F` (`n_dof`) from `load_case`
/// (nodal loads, beam distributed loads, shell surface pressures, and gravitational self-weight).
///
/// A `Shell3` pressure is lumped as `p * A / 3` per corner along `e3` for both bending
/// formulations ([`dkt_shell_uniform_pressure_load_global`]). A `Shell4` pressure uses the
/// consistent `2x2` Gauss load of [`mitc4_uniform_pressure_load_global`]. Neither adds nodal
/// moments.
pub fn assemble_load_vector(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    load_case: &LoadCase,
) -> Result<Vec<f64>, FemrError> {
    let n_dof = dof_map.n_dof();
    let mut f_global = vec![0.0_f64; n_dof];

    for nodal in &load_case.nodal_loads {
        let dofs = dof_map.node_dofs(nodal.node)?;
        for (local_d, &force) in nodal.forces_nm.iter().enumerate() {
            if !force.is_finite() {
                return Err(FemrError::InvalidParameter(format!(
                    "nodal load for node {} DOF {local_d} must be finite, got {force}",
                    nodal.node
                )));
            }
            f_global[dofs[local_d]] += force;
        }
    }

    for beam_load in &load_case.beam_loads {
        let elem = model
            .elements
            .get(&beam_load.element)
            .ok_or(FemrError::ElementNotFound(beam_load.element))?;
        let ElementKind::Beam2 {
            nodes: [n0, n1],
            ref_vector,
            ..
        } = elem.kind
        else {
            return Err(FemrError::InvalidParameter(format!(
                "distributed beam load targets non-Beam2 element {}",
                beam_load.element
            )));
        };
        let p0 = node_coords(model, n0)?;
        let p1 = node_coords(model, n1)?;
        let f_el =
            beam_equivalent_nodal_load_global(p0, p1, ref_vector, beam_load.local_force_n_per_m)?;
        let dofs = beam_dof_indices(dof_map, [n0, n1])?;
        for (&dof, &val) in dofs.iter().zip(f_el.iter()) {
            f_global[dof] += val;
        }
    }

    for shell_load in &load_case.shell_pressure_loads {
        add_shell_pressure_load(model, dof_map, shell_load, &mut f_global)?;
    }

    if let Some([gx, gy, gz]) = load_case.gravity_m_s2 {
        for g in [gx, gy, gz] {
            if !g.is_finite() {
                return Err(FemrError::InvalidParameter(format!(
                    "gravity acceleration must be finite, got {g}"
                )));
            }
        }
        if gx != 0.0 || gy != 0.0 || gz != 0.0 {
            let m_cons = assemble_mass_csr(model, dof_map, MassFormulation::Consistent)?;
            let n_nodes = dof_map.n_nodes();
            let mut g_vec = vec![0.0_f64; n_dof];
            for node_idx in 0..n_nodes {
                let base = 6 * node_idx;
                g_vec[base] = gx;
                g_vec[base + 1] = gy;
                g_vec[base + 2] = gz;
            }
            let f_grav = m_cons.spmv(&g_vec)?;
            for (f_r, fg_r) in f_global.iter_mut().zip(f_grav.iter()) {
                *f_r += *fg_r;
            }
        }
    }

    for (g, &f_val) in f_global.iter().enumerate() {
        if f_val.abs() > 0.0
            && !dof_map.is_active(g)
            && !dof_map.is_restrained(g)
            && let Some((node_id, local_dof)) = dof_map.dof_to_node(g)
        {
            return Err(FemrError::InvalidParameter(format!(
                "non-zero load ({f_val}) applied to unrestrained inactive DOF {local_dof} of node {node_id}"
            )));
        }
    }

    Ok(f_global)
}

/// Scatters the equivalent nodal forces of one uniform shell pressure into `f_global`.
fn add_shell_pressure_load(
    model: &StructuralModel,
    dof_map: &GlobalDofMap,
    load: &ShellPressureLoad,
    f_global: &mut [f64],
) -> Result<(), FemrError> {
    let elem = model
        .elements
        .get(&load.element)
        .ok_or(FemrError::ElementNotFound(load.element))?;
    match elem.kind {
        ElementKind::Shell3 { nodes, .. } => {
            let coords = shell3_coords(model, nodes)?;
            let f_el = dkt_shell_uniform_pressure_load_global(coords, load.pressure_pa)?;
            let dofs = shell3_dof_indices(dof_map, nodes)?;
            for (&dof, &val) in dofs.iter().zip(f_el.iter()) {
                f_global[dof] += val;
            }
        }
        ElementKind::Shell4 { nodes, .. } => {
            let coords = [
                node_coords(model, nodes[0])?,
                node_coords(model, nodes[1])?,
                node_coords(model, nodes[2])?,
                node_coords(model, nodes[3])?,
            ];
            let f_el = mitc4_uniform_pressure_load_global(coords, load.pressure_pa)?;
            let dofs = shell4_dof_indices(dof_map, nodes)?;
            for (&dof, &val) in dofs.iter().zip(f_el.iter()) {
                f_global[dof] += val;
            }
        }
        ElementKind::Beam2 { .. } | ElementKind::Hex8 { .. } => {
            return Err(FemrError::InvalidParameter(format!(
                "shell pressure load targets non-shell element {}",
                load.element
            )));
        }
    }
    Ok(())
}

/// Validates `model`, constructs the deterministic [`GlobalDofMap`], and assembles `K`, `M`, and `F`.
pub fn assemble_system(
    model: &StructuralModel,
    load_case: &LoadCase,
    mass_formulation: MassFormulation,
) -> Result<AssembledSystem, FemrError> {
    model.validate()?;
    if model.elements.is_empty() {
        return Err(FemrError::InvalidParameter(
            "structural model contains no elements".to_string(),
        ));
    }
    let dof_map = GlobalDofMap::from_model(model)?;
    let k_global = assemble_stiffness(model, &dof_map)?;
    let m_global = assemble_mass(model, &dof_map, mass_formulation)?;
    let f_global = assemble_load_vector(model, &dof_map, load_case)?;
    Ok(AssembledSystem {
        dof_map,
        k_global,
        m_global,
        f_global,
    })
}

/// Recovers net local element end forces `[Fx1..Mz1, Fx2..Mz2]` for every `Beam2` element,
/// subtracting fixed-end local loads from explicit `beam_loads` and beam gravitational self-weight.
pub(crate) fn recover_beam_end_forces(
    model: &StructuralModel,
    load_case: &LoadCase,
    dof_map: &GlobalDofMap,
    full_u: &[f64],
) -> Result<BTreeMap<ElementId, [f64; 12]>, FemrError> {
    let mut beam_q_map: BTreeMap<ElementId, [f64; 3]> = BTreeMap::new();
    for beam_load in &load_case.beam_loads {
        let entry = beam_q_map.entry(beam_load.element).or_insert([0.0; 3]);
        entry[0] += beam_load.local_force_n_per_m[0];
        entry[1] += beam_load.local_force_n_per_m[1];
        entry[2] += beam_load.local_force_n_per_m[2];
    }

    let mut end_forces_map = BTreeMap::new();
    for element in model.elements.values() {
        let ElementKind::Beam2 {
            nodes: [n0, n1],
            section,
            material,
            ref_vector,
            timoshenko,
        } = element.kind
        else {
            continue;
        };
        let p0 = node_coords(model, n0)?;
        let p1 = node_coords(model, n1)?;
        let mat = get_material(model, material)?;
        let beam_sec = get_beam_section(model, section, element.id)?;
        let dofs = beam_dof_indices(dof_map, [n0, n1])?;
        let mut u_el = [0.0_f64; 12];
        for (i, &g) in dofs.iter().enumerate() {
            u_el[i] = full_u[g];
        }
        let mut forces =
            beam_end_forces_local(p0, p1, ref_vector, beam_sec, mat, timoshenko, u_el)?;

        let mut q_local = beam_q_map.get(&element.id).copied().unwrap_or([0.0; 3]);
        let (frame, len) = beam_local_frame(p0, p1, ref_vector)?;
        if let Some(g_global) = load_case.gravity_m_s2 {
            let w_local = beam_self_weight_local(&frame, mat, beam_sec, g_global);
            for (q, w) in q_local.iter_mut().zip(w_local) {
                *q += w;
            }
        }
        if q_local[0] != 0.0 || q_local[1] != 0.0 || q_local[2] != 0.0 {
            let f_eq = beam_equivalent_nodal_load_local(len, q_local)?;
            for (f, &eq) in forces.iter_mut().zip(f_eq.iter()) {
                *f -= eq;
            }
        }
        end_forces_map.insert(element.id, forces);
    }

    Ok(end_forces_map)
}

/// Self-weight line load `rho * A * (frame * g)` (`N/m`) of a beam in its local axes.
pub(crate) fn beam_self_weight_local(
    frame: &[[f64; 3]; 3],
    material: &Material,
    section: &BeamSection,
    g_global: [f64; 3],
) -> [f64; 3] {
    let w_per_m = material.density_kg_m3() * section.area_m2;
    let mut w_local = [0.0_f64; 3];
    for (w, row) in w_local.iter_mut().zip(frame.iter()) {
        let g_loc = row[0] * g_global[0] + row[1] * g_global[1] + row[2] * g_global[2];
        *w = w_per_m * g_loc;
    }
    w_local
}

pub(crate) fn mat_vec_mul(mat: &[f64], vec: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; n];
    for (i, out_i) in out.iter_mut().enumerate() {
        let row_off = i * n;
        let mut sum = 0.0_f64;
        for (j, &v_j) in vec.iter().enumerate() {
            sum += mat[row_off + j] * v_j;
        }
        *out_i = sum;
    }
    out
}

pub(crate) fn node_coords(model: &StructuralModel, id: NodeId) -> Result<[f64; 3], FemrError> {
    model
        .nodes
        .get(&id)
        .map(|node| node.coords_m)
        .ok_or(FemrError::NodeNotFound(id))
}

pub(crate) fn get_material(
    model: &StructuralModel,
    id: MaterialId,
) -> Result<&Material, FemrError> {
    model
        .materials
        .get(&id)
        .ok_or(FemrError::MaterialNotFound(id))
}

pub(crate) fn get_beam_section(
    model: &StructuralModel,
    id: SectionId,
    elem_id: ElementId,
) -> Result<&BeamSection, FemrError> {
    let sec = model
        .sections
        .get(&id)
        .ok_or(FemrError::SectionNotFound(id))?;
    match &sec.kind {
        SectionKind::Beam(beam) => Ok(beam),
        _ => Err(FemrError::InvalidParameter(format!(
            "Beam2 element {elem_id} references non-beam section {id}"
        ))),
    }
}

fn get_shell_section(
    model: &StructuralModel,
    id: SectionId,
    elem_id: ElementId,
) -> Result<&ShellSection, FemrError> {
    let sec = model
        .sections
        .get(&id)
        .ok_or(FemrError::SectionNotFound(id))?;
    match &sec.kind {
        SectionKind::Shell(shell) => Ok(shell),
        _ => Err(FemrError::InvalidParameter(format!(
            "shell element {elem_id} references non-shell section {id}"
        ))),
    }
}

fn beam_dof_indices(dof_map: &GlobalDofMap, nodes: [NodeId; 2]) -> Result<[usize; 12], FemrError> {
    let d0 = dof_map.node_dofs(nodes[0])?;
    let d1 = dof_map.node_dofs(nodes[1])?;
    let mut out = [0_usize; 12];
    out[0..6].copy_from_slice(&d0);
    out[6..12].copy_from_slice(&d1);
    Ok(out)
}

fn shell4_dof_indices(
    dof_map: &GlobalDofMap,
    nodes: [NodeId; 4],
) -> Result<[usize; 24], FemrError> {
    let mut out = [0_usize; 24];
    for (local_n, &nid) in nodes.iter().enumerate() {
        let d = dof_map.node_dofs(nid)?;
        out[6 * local_n..6 * local_n + 6].copy_from_slice(&d);
    }
    Ok(out)
}

fn shell3_coords(model: &StructuralModel, nodes: [NodeId; 3]) -> Result<[[f64; 3]; 3], FemrError> {
    Ok([
        node_coords(model, nodes[0])?,
        node_coords(model, nodes[1])?,
        node_coords(model, nodes[2])?,
    ])
}

fn shell3_stiffness(
    model: &StructuralModel,
    elem_id: ElementId,
    nodes: [NodeId; 3],
    section: SectionId,
    material: MaterialId,
    formulation: TriShellFormulation,
) -> Result<[[f64; 18]; 18], FemrError> {
    let coords = shell3_coords(model, nodes)?;
    let mat = get_material(model, material)?;
    let shell_sec = get_shell_section(model, section, elem_id)?;
    tri_shell_global_stiffness(coords, shell_sec, mat, formulation)
}

fn shell3_mass(
    model: &StructuralModel,
    elem_id: ElementId,
    nodes: [NodeId; 3],
    section: SectionId,
    rho: f64,
    formulation: MassFormulation,
) -> Result<[[f64; 18]; 18], FemrError> {
    let coords = shell3_coords(model, nodes)?;
    let shell_sec = get_shell_section(model, section, elem_id)?;
    let m_cons = tri_shell_global_mass(coords, shell_sec, rho)?;
    Ok(match formulation {
        MassFormulation::Consistent => m_cons,
        MassFormulation::Lumped => lump_mass_hrz(&m_cons, 6),
    })
}

fn shell3_dof_indices(
    dof_map: &GlobalDofMap,
    nodes: [NodeId; 3],
) -> Result<[usize; 18], FemrError> {
    let mut out = [0_usize; 18];
    for (local_n, &nid) in nodes.iter().enumerate() {
        let d = dof_map.node_dofs(nid)?;
        out[6 * local_n..6 * local_n + 6].copy_from_slice(&d);
    }
    Ok(out)
}

fn hex8_dof_indices(dof_map: &GlobalDofMap, nodes: [NodeId; 8]) -> Result<[usize; 24], FemrError> {
    let mut out = [0_usize; 24];
    for (local_n, &nid) in nodes.iter().enumerate() {
        let d = dof_map.node_dofs(nid)?;
        out[3 * local_n] = d[0];
        out[3 * local_n + 1] = d[1];
        out[3 * local_n + 2] = d[2];
    }
    Ok(out)
}

fn scatter_element_matrix<const N: usize>(
    target: &mut [f64],
    n_dof: usize,
    dofs: &[usize; N],
    elem: &[[f64; N]; N],
) {
    for (i, &gi) in dofs.iter().enumerate() {
        let row_off = gi * n_dof;
        for (j, &gj) in dofs.iter().enumerate() {
            target[row_off + gj] += elem[i][j];
        }
    }
}

fn lump_mass_hrz<const N: usize>(m_cons: &[[f64; N]; N], stride: usize) -> [[f64; N]; N] {
    let mut lumped = [[0.0_f64; N]; N];
    let n_nodes = N / stride;
    for d in 0..stride {
        let mut total = 0.0_f64;
        let mut diag_sum = 0.0_f64;
        for a in 0..n_nodes {
            let idx_a = a * stride + d;
            diag_sum += m_cons[idx_a][idx_a];
            for b in 0..n_nodes {
                total += m_cons[idx_a][b * stride + d];
            }
        }
        if diag_sum > 0.0 && total > 0.0 {
            let scale = total / diag_sum;
            for a in 0..n_nodes {
                let idx = a * stride + d;
                lumped[idx][idx] = m_cons[idx][idx] * scale;
            }
        }
    }
    lumped
}

fn rotate_block_diagonal_12(frame: &[[f64; 3]; 3], local: &[[f64; 12]; 12]) -> [[f64; 12]; 12] {
    let mut global = [[0.0_f64; 12]; 12];
    for bi in 0..4 {
        let row0 = 3 * bi;
        for bj in bi..4 {
            let col0 = 3 * bj;
            let mut kr = [[0.0_f64; 3]; 3];
            for (r, kr_row) in kr.iter_mut().enumerate() {
                for (q, cell) in kr_row.iter_mut().enumerate() {
                    let mut sum = 0.0_f64;
                    for (s, f_row) in frame.iter().enumerate() {
                        sum += local[row0 + r][col0 + s] * f_row[q];
                    }
                    *cell = sum;
                }
            }
            for p in 0..3 {
                for q in 0..3 {
                    let mut sum = 0.0_f64;
                    for (r, f_row) in frame.iter().enumerate() {
                        sum += f_row[p] * kr[r][q];
                    }
                    global[row0 + p][col0 + q] = sum;
                    global[col0 + q][row0 + p] = sum;
                }
            }
        }
    }
    global
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use femr_core::{
        BeamDistributedLoad, BeamSection, DofMask, Element, ElementId, ElementKind, FemrError,
        LoadCase, LoadCaseId, Material, MaterialId, NodalLoad, Node, NodeId, Section, SectionId,
        StructuralModel,
    };

    use super::{
        GlobalDofMap, MassFormulation, assemble_geometric_stiffness, assemble_load_vector,
        assemble_mass, assemble_stiffness, assemble_system,
    };

    #[test]
    fn dof_map_partition_and_mass_conservation() -> Result<(), FemrError> {
        let mut model = StructuralModel::new();
        model.add_material(Material::steel_s355(MaterialId(1)))?;
        let sec = BeamSection::rectangular(0.2, 0.3)?;
        model.add_section(Section::beam(SectionId(1), "Rect", sec)?)?;
        model.add_node(Node::with_restraint(
            NodeId(10),
            [0.0, 0.0, 0.0],
            DofMask::fixed(),
        ))?;
        let mut n2 = Node::new(NodeId(2), [3.0, 0.0, 4.0]);
        n2.lumped_mass_kg = [50.0, 50.0, 50.0, 0.0, 0.0, 0.0];
        model.add_node(n2)?;
        model.add_element(Element::new(
            ElementId(1),
            ElementKind::Beam2 {
                nodes: [NodeId(10), NodeId(2)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;

        let mut lc = LoadCase::new(LoadCaseId(1), "Test");
        lc.gravity_m_s2 = Some([0.0, 0.0, -9.80665]);
        lc.beam_loads.push(BeamDistributedLoad {
            element: ElementId(1),
            local_force_n_per_m: [0.0, 0.0, -1_000.0],
        });

        let dof_map = GlobalDofMap::from_model(&model)?;
        // Deterministic ascending NodeId ordering: NodeId(2) first, NodeId(10) second.
        assert_eq!(dof_map.node_ids(), &[NodeId(2), NodeId(10)]);
        assert_eq!(dof_map.n_dof(), 12);
        assert_eq!(dof_map.n_free(), 6);
        assert_eq!(dof_map.n_constrained(), 6);
        assert_eq!(dof_map.global_dof(NodeId(2), 0)?, 0);
        assert_eq!(dof_map.global_dof(NodeId(10), 5)?, 11);

        let sys = assemble_system(&model, &lc, MassFormulation::Lumped)?;
        let part = sys.partition()?;
        assert_eq!(part.n_free, 6);
        assert_eq!(part.n_constrained, 6);
        assert_eq!(part.k_ff.len(), 36);
        assert_eq!(part.k_cf.len(), 36);
        assert_eq!(part.f_f.len(), 6);

        // Total translational mass along Z = 7850 * (0.2*0.3) * 5.0 + 50.0
        let total_elem_mass = 7850.0 * sec.area_m2 * 5.0;
        let expected_total_mass = total_elem_mass + 50.0;
        let m_cons = assemble_mass(&model, &dof_map, MassFormulation::Consistent)?;
        for axis in 0..3 {
            let mut sum_lump = 0.0;
            let mut sum_cons = 0.0;
            for i in 0..2 {
                for j in 0..2 {
                    let r = 6 * i + axis;
                    let c = 6 * j + axis;
                    sum_lump += sys.m_global[r * 12 + c];
                    sum_cons += m_cons[r * 12 + c];
                }
            }
            assert!((sum_lump - expected_total_mass).abs() < 1e-8);
            assert!((sum_cons - expected_total_mass).abs() < 1e-8);
        }

        // Geometric stiffness assembly validates missing elements and non-finite axial forces.
        let mut bad_axial = BTreeMap::new();
        bad_axial.insert(ElementId(99), -1000.0);
        assert!(matches!(
            assemble_geometric_stiffness(&model, &dof_map, &bad_axial),
            Err(FemrError::ElementNotFound(ElementId(99)))
        ));

        let k_only = assemble_stiffness(&model, &dof_map)?;
        assert_eq!(k_only, sys.k_global);
        let f_only = assemble_load_vector(&model, &dof_map, &lc)?;
        assert_eq!(f_only, sys.f_global);
        Ok(())
    }

    #[test]
    fn rejects_nonzero_load_on_orphan_unrestrained_node() -> Result<(), FemrError> {
        let mut model = StructuralModel::new();
        model.add_material(Material::steel_s355(MaterialId(1)))?;
        model.add_section(Section::beam(
            SectionId(1),
            "Rect",
            BeamSection::rectangular(0.2, 0.3)?,
        )?)?;
        model.add_node(Node::with_restraint(
            NodeId(1),
            [0.0, 0.0, 0.0],
            DofMask::fixed(),
        ))?;
        model.add_node(Node::new(NodeId(2), [2.0, 0.0, 0.0]))?;
        model.add_node(Node::new(NodeId(3), [5.0, 0.0, 0.0]))?;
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

        let mut lc = LoadCase::new(LoadCaseId(1), "OrphanLoad");
        lc.nodal_loads.push(NodalLoad {
            node: NodeId(3),
            forces_nm: [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        });
        assert!(matches!(
            assemble_system(&model, &lc, MassFormulation::Consistent),
            Err(FemrError::InvalidParameter(_))
        ));
        Ok(())
    }
}
