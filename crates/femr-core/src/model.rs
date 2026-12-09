//! Canonical SI structural FEA model: nodes, 6-DOF boundary conditions, elements, loads,
//! load combinations, validation, deterministic DOF mapping, and JSON serialization.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{FemrError, check_finite, check_non_negative};
use crate::ids::{ElementId, LoadCaseId, MaterialId, NodeId, SectionId};
use crate::material::Material;
use crate::section::{Section, SectionKind};

const GEOM_LEN_TOL: f64 = 1e-12;
const GEOM_SIN_TOL: f64 = 1e-9;

/// Six-DOF nodal boundary condition mask (`true` = restrained / fixed to zero, `false` = free).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct DofMask {
    /// Translational restraint along global `X`.
    pub ux: bool,
    /// Translational restraint along global `Y`.
    pub uy: bool,
    /// Translational restraint along global `Z`.
    pub uz: bool,
    /// Rotational restraint about global `X`.
    pub rx: bool,
    /// Rotational restraint about global `Y`.
    pub ry: bool,
    /// Rotational restraint about global `Z`.
    pub rz: bool,
}

impl DofMask {
    /// Restrains all six degrees of freedom (encastré / fully clamped support).
    #[must_use]
    pub const fn fixed() -> Self {
        Self {
            ux: true,
            uy: true,
            uz: true,
            rx: true,
            ry: true,
            rz: true,
        }
    }

    /// Restrains all three translational DOFs while leaving all rotations free (spherical pin).
    #[must_use]
    pub const fn pinned() -> Self {
        Self {
            ux: true,
            uy: true,
            uz: true,
            rx: false,
            ry: false,
            rz: false,
        }
    }

    /// Restrains vertical (`uz`) translation while leaving horizontal translations and all
    /// rotations free (roller support on a horizontal `X-Y` plane).
    #[must_use]
    pub const fn roller_z() -> Self {
        Self {
            ux: false,
            uy: false,
            uz: true,
            rx: false,
            ry: false,
            rz: false,
        }
    }

    /// Leaves all six degrees of freedom unrestrained.
    #[must_use]
    pub const fn free() -> Self {
        Self {
            ux: false,
            uy: false,
            uz: false,
            rx: false,
            ry: false,
            rz: false,
        }
    }

    /// Returns the restraint flags in canonical order `[ux, uy, uz, rx, ry, rz]`.
    #[must_use]
    pub const fn as_array(&self) -> [bool; 6] {
        [self.ux, self.uy, self.uz, self.rx, self.ry, self.rz]
    }
}

/// Structural finite element node in global Cartesian coordinates `(x, y, z)` in meters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Node {
    /// Unique identifier for this node.
    pub id: NodeId,
    /// Global Cartesian coordinates `[x, y, z]` in meters.
    pub coords_m: [f64; 3],
    /// Six-DOF boundary condition restraint mask.
    pub restraint: DofMask,
    /// Diagonal lumped nodal mass/inertia `[mx, my, mz, Ix, Iy, Iz]` (`kg` and `kg*m^2`).
    pub lumped_mass_kg: [f64; 6],
}

impl Node {
    /// Creates an unrestrained node with zero lumped mass.
    #[must_use]
    pub const fn new(id: NodeId, coords_m: [f64; 3]) -> Self {
        Self {
            id,
            coords_m,
            restraint: DofMask::free(),
            lumped_mass_kg: [0.0; 6],
        }
    }

    /// Creates a node with the given boundary condition restraint and zero lumped mass.
    #[must_use]
    pub const fn with_restraint(id: NodeId, coords_m: [f64; 3], restraint: DofMask) -> Self {
        Self {
            id,
            coords_m,
            restraint,
            lumped_mass_kg: [0.0; 6],
        }
    }

    /// Validates that coordinates are finite and lumped masses are finite and non-negative.
    pub fn validate(&self) -> Result<(), FemrError> {
        for coord in self.coords_m {
            check_finite(coord, "coords_m")?;
        }
        for mass in self.lumped_mass_kg {
            check_non_negative(mass, "lumped_mass_kg")?;
        }
        Ok(())
    }
}

/// Plate bending theory used by a [`ElementKind::Shell3`] triangular flat shell.
///
/// Both formulations use a constant-strain triangle (CST) membrane and the same consistent mass;
/// they differ in plate bending and drilling stabilization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TriShellFormulation {
    /// Discrete Kirchhoff Triangle (DKT) thin-plate bending. Neglects transverse shear, so it
    /// suits thin shells (small thickness-to-span ratio). Drilling is a diagonal penalty
    /// `1e-4 * E * t * A` on each local `rz`, uncoupled from the in-plane displacements.
    Dkt,
    /// Mindlin-Reissner bending with MITC3 assumed transverse shear and Hughes-Brezzi
    /// continuum-spin drilling stabilization (`alpha = 1e-4`). Captures transverse shear
    /// deformation, so it suits moderately thick shells. On coarse meshes of thin plates it is
    /// stiffer than `Dkt`.
    Mitc3,
}

/// Supported 3D finite element formulations and topology.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ElementKind {
    /// 2-node 3D beam-column element (Euler-Bernoulli or Timoshenko).
    Beam2 {
        /// Ordered end node identifiers `[start, end]`.
        nodes: [NodeId; 2],
        /// Cross-section identifier (must resolve to a beam section).
        section: SectionId,
        /// Material identifier.
        material: MaterialId,
        /// Optional global reference vector lying in the local `x-z` (or `x-y`) plane to orient
        /// the cross-section principal axes.
        ref_vector: Option<[f64; 3]>,
        /// Uses Timoshenko shear-deformable beam theory when `true`, Euler-Bernoulli when `false`.
        timoshenko: bool,
    },
    /// 4-node Mindlin-Reissner quadrilateral shell element (MITC4 with drilling stiffness).
    Shell4 {
        /// Counter-clockwise corner node identifiers `[n0, n1, n2, n3]`.
        nodes: [NodeId; 4],
        /// Shell thickness section identifier.
        section: SectionId,
        /// Material identifier.
        material: MaterialId,
    },
    /// 3-node flat triangular shell element (6 DOFs per node) with a selectable bending theory.
    Shell3 {
        /// Corner node identifiers `[n0, n1, n2]`, counter-clockwise about the positive normal.
        nodes: [NodeId; 3],
        /// Shell thickness section identifier.
        section: SectionId,
        /// Material identifier.
        material: MaterialId,
        /// Plate bending formulation.
        formulation: TriShellFormulation,
    },
    /// 8-node trilinear hexahedral 3D continuum solid element.
    Hex8 {
        /// Corner node identifiers `[n0..n7]` in standard isoparametric order.
        nodes: [NodeId; 8],
        /// Material identifier.
        material: MaterialId,
    },
}

impl ElementKind {
    /// Returns the slice of connected [`NodeId`]s for this element.
    #[must_use]
    pub fn node_ids(&self) -> &[NodeId] {
        match self {
            Self::Beam2 { nodes, .. } => nodes,
            Self::Shell4 { nodes, .. } => nodes,
            Self::Shell3 { nodes, .. } => nodes,
            Self::Hex8 { nodes, .. } => nodes,
        }
    }

    /// Returns the referenced [`MaterialId`].
    #[must_use]
    pub const fn material_id(&self) -> MaterialId {
        match *self {
            Self::Beam2 { material, .. }
            | Self::Shell4 { material, .. }
            | Self::Shell3 { material, .. }
            | Self::Hex8 { material, .. } => material,
        }
    }

    /// Returns the referenced [`SectionId`], or `None` for solid elements.
    #[must_use]
    pub const fn section_id(&self) -> Option<SectionId> {
        match *self {
            Self::Beam2 { section, .. }
            | Self::Shell4 { section, .. }
            | Self::Shell3 { section, .. } => Some(section),
            Self::Hex8 { .. } => None,
        }
    }

    /// Returns `true` if this element formulation contributes stiffness to rotational DOFs.
    #[must_use]
    pub const fn uses_rotations(&self) -> bool {
        match *self {
            Self::Beam2 { .. } | Self::Shell4 { .. } | Self::Shell3 { .. } => true,
            Self::Hex8 { .. } => false,
        }
    }
}

/// Finite element instance stored in a [`StructuralModel`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Element {
    /// Unique identifier for this element.
    pub id: ElementId,
    /// Element formulation, connectivity, and property references.
    pub kind: ElementKind,
}

impl Element {
    /// Creates a new [`Element`].
    #[must_use]
    pub const fn new(id: ElementId, kind: ElementKind) -> Self {
        Self { id, kind }
    }
}

/// Concentrated nodal force and moment vector in global coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NodalLoad {
    /// Target node identifier.
    pub node: NodeId,
    /// Generalized force vector `[Fx, Fy, Fz, Mx, My, Mz]` in `N` and `N*m`.
    pub forces_nm: [f64; 6],
}

/// Uniformly distributed force along a [`ElementKind::Beam2`] element in local coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BeamDistributedLoad {
    /// Target beam element identifier.
    pub element: ElementId,
    /// Distributed force per unit length `[qx, qy, qz]` in `N/m` in element local axes.
    pub local_force_n_per_m: [f64; 3],
}

/// Uniform surface pressure on a [`ElementKind::Shell3`] or [`ElementKind::Shell4`] element.
///
/// Positive `pressure_pa` acts along the element normal `e3`, negative against it:
/// - `Shell3`: `e3 = normalize((p1 - p0) x (p2 - p0))` for corners `[p0, p1, p2]`;
/// - `Shell4`: `e3 = normalize((p2 - p0) x (p3 - p1))`, the cross product of the diagonals.
///
/// For corners ordered counter-clockwise seen from `+z`, `e3 = +z`, so a downward pressure on
/// such a horizontal slab is negative.
///
/// The solver turns a `Shell3` pressure into `p * A / 3` per corner for both bending
/// formulations and a `Shell4` pressure into its consistent `2x2` Gauss nodal forces, with no
/// nodal moments. The direction is fixed by the undeformed geometry; it does not follow the
/// deformed shape in P-Delta analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShellPressureLoad {
    /// Target shell element identifier.
    pub element: ElementId,
    /// Uniform pressure in `Pa` (`N/m^2`), positive along the element normal `e3`.
    pub pressure_pa: f64,
}

/// Independent structural load case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadCase {
    /// Unique identifier for this load case.
    pub id: LoadCaseId,
    /// Human-readable load case name.
    pub name: String,
    /// Concentrated nodal forces and moments.
    pub nodal_loads: Vec<NodalLoad>,
    /// Uniformly distributed local beam loads.
    pub beam_loads: Vec<BeamDistributedLoad>,
    /// Uniform shell surface pressures. Defaults to empty when absent from JSON.
    #[serde(default)]
    pub shell_pressure_loads: Vec<ShellPressureLoad>,
    /// Optional uniform gravitational acceleration vector `[gx, gy, gz]` in `m/s^2`.
    pub gravity_m_s2: Option<[f64; 3]>,
}

impl LoadCase {
    /// Creates an empty [`LoadCase`].
    #[must_use]
    pub fn new(id: LoadCaseId, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            nodal_loads: Vec::new(),
            beam_loads: Vec::new(),
            shell_pressure_loads: Vec::new(),
            gravity_m_s2: None,
        }
    }
}

/// Linear superposition of load cases with scalar multipliers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadCombination {
    /// Unique combination name.
    pub name: String,
    /// Pairs `(load_case_id, factor)` summed during linear combination.
    pub factors: Vec<(LoadCaseId, f64)>,
}

impl LoadCombination {
    /// Creates a new [`LoadCombination`].
    #[must_use]
    pub fn new(name: impl Into<String>, factors: Vec<(LoadCaseId, f64)>) -> Self {
        Self {
            name: name.into(),
            factors,
        }
    }
}

/// Mapping between `(NodeId, local_dof 0..6)` and contiguous global free DOF indices.
///
/// Restrained DOFs and unused DOFs (such as rotations on solid-only nodes or unconnected nodes)
/// map to `None`, preventing singular zero rows/columns in the assembled stiffness matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DofMap {
    node_dofs: BTreeMap<NodeId, [Option<usize>; 6]>,
    inverse: Vec<(NodeId, usize)>,
}

impl DofMap {
    /// Returns the global free DOF index for `(node, local_dof)` where `local_dof` is in `0..6`,
    /// or `None` if restrained, unused, or out of range.
    #[must_use]
    pub fn get(&self, node: NodeId, local_dof: usize) -> Option<usize> {
        let dofs = self.node_dofs.get(&node)?;
        dofs.get(local_dof).copied().flatten()
    }

    /// Returns the six `[ux, uy, uz, rx, ry, rz]` optional global DOF indices for `node`.
    #[must_use]
    pub fn node_dofs(&self, node: NodeId) -> Option<[Option<usize>; 6]> {
        self.node_dofs.get(&node).copied()
    }

    /// Returns the total number of unrestrained active global degrees of freedom.
    #[must_use]
    pub fn dof_count(&self) -> usize {
        self.inverse.len()
    }

    /// Returns `true` when the system has zero free degrees of freedom.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inverse.is_empty()
    }

    /// Returns the inverse lookup slice mapping each global DOF index to `(NodeId, local_dof)`.
    #[must_use]
    pub fn inverse(&self) -> &[(NodeId, usize)] {
        &self.inverse
    }

    /// Iterates deterministically in ascending [`NodeId`] order over node DOF mappings.
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &[Option<usize>; 6])> {
        self.node_dofs.iter().map(|(&id, dofs)| (id, dofs))
    }
}

/// Complete canonical SI structural finite element model.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct StructuralModel {
    /// Nodal coordinates, boundary conditions, and lumped masses keyed by [`NodeId`].
    pub nodes: BTreeMap<NodeId, Node>,
    /// Material definitions keyed by [`MaterialId`].
    pub materials: BTreeMap<MaterialId, Material>,
    /// Cross-section and shell thickness definitions keyed by [`SectionId`].
    pub sections: BTreeMap<SectionId, Section>,
    /// Finite elements keyed by [`ElementId`].
    pub elements: BTreeMap<ElementId, Element>,
    /// Independent load cases keyed by [`LoadCaseId`].
    pub load_cases: BTreeMap<LoadCaseId, LoadCase>,
    /// Named load combinations keyed by combination name.
    pub combinations: BTreeMap<String, LoadCombination>,
}

impl StructuralModel {
    /// Creates an empty [`StructuralModel`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates and inserts a node, returning [`FemrError::DuplicateId`] if its ID already exists.
    pub fn add_node(&mut self, node: Node) -> Result<(), FemrError> {
        node.validate()?;
        insert_unique(&mut self.nodes, node.id, node, "node")
    }

    /// Validates and inserts a material, returning [`FemrError::DuplicateId`] if its ID exists.
    pub fn add_material(&mut self, material: Material) -> Result<(), FemrError> {
        material.validate()?;
        insert_unique(&mut self.materials, material.id, material, "material")
    }

    /// Validates and inserts a section, returning [`FemrError::DuplicateId`] if its ID exists.
    pub fn add_section(&mut self, section: Section) -> Result<(), FemrError> {
        section.validate()?;
        insert_unique(&mut self.sections, section.id, section, "section")
    }

    /// Inserts an element, returning [`FemrError::DuplicateId`] if its ID already exists.
    pub fn add_element(&mut self, element: Element) -> Result<(), FemrError> {
        insert_unique(&mut self.elements, element.id, element, "element")
    }

    /// Inserts a load case, returning [`FemrError::DuplicateId`] if its ID already exists.
    pub fn add_load_case(&mut self, load_case: LoadCase) -> Result<(), FemrError> {
        insert_unique(&mut self.load_cases, load_case.id, load_case, "load case")
    }

    /// Inserts a load combination, returning [`FemrError::DuplicateId`] if its name already exists.
    pub fn add_combination(&mut self, combination: LoadCombination) -> Result<(), FemrError> {
        insert_unique(
            &mut self.combinations,
            combination.name.clone(),
            combination,
            "load combination",
        )
    }

    /// Validates referential integrity, physical properties, element geometry, and loads.
    pub fn validate(&self) -> Result<(), FemrError> {
        for (&id, node) in &self.nodes {
            if id != node.id {
                return Err(FemrError::InvalidParameter(format!(
                    "node map key {id} does not match node.id {}",
                    node.id
                )));
            }
            node.validate()?;
        }

        for (&id, material) in &self.materials {
            if id != material.id {
                return Err(FemrError::InvalidParameter(format!(
                    "material map key {id} does not match material.id {}",
                    material.id
                )));
            }
            material.validate()?;
        }

        for (&id, section) in &self.sections {
            if id != section.id {
                return Err(FemrError::InvalidParameter(format!(
                    "section map key {id} does not match section.id {}",
                    section.id
                )));
            }
            section.validate()?;
        }

        for (&id, element) in &self.elements {
            if id != element.id {
                return Err(FemrError::InvalidParameter(format!(
                    "element map key {id} does not match element.id {}",
                    element.id
                )));
            }
            self.validate_element(element)?;
        }

        for (&id, load_case) in &self.load_cases {
            if id != load_case.id {
                return Err(FemrError::InvalidParameter(format!(
                    "load case map key {id} does not match load_case.id {}",
                    load_case.id
                )));
            }
            self.validate_load_case(load_case)?;
        }

        for (key, combo) in &self.combinations {
            if key != &combo.name {
                return Err(FemrError::InvalidParameter(format!(
                    "combination map key '{key}' does not match combination.name '{}'",
                    combo.name
                )));
            }
            for &(lc_id, factor) in &combo.factors {
                if !self.load_cases.contains_key(&lc_id) {
                    return Err(FemrError::LoadCaseNotFound(lc_id));
                }
                check_finite(factor, "load combination factor")?;
            }
        }

        Ok(())
    }

    /// Computes the deterministic mapping from active unrestrained nodal DOFs to global indices.
    ///
    /// Rotational DOFs on nodes attached exclusively to `Hex8` solid elements, as well as all DOFs
    /// on unconnected nodes, are marked unused (`None`) so the assembled stiffness matrix contains
    /// no unattached zero rows/columns.
    #[must_use]
    pub fn free_dof_map(&self) -> DofMap {
        let mut active_dofs: BTreeMap<NodeId, [bool; 6]> = BTreeMap::new();
        for element in self.elements.values() {
            let uses_rot = element.kind.uses_rotations();
            for &node_id in element.kind.node_ids() {
                let entry = active_dofs.entry(node_id).or_insert([false; 6]);
                entry[0] = true;
                entry[1] = true;
                entry[2] = true;
                if uses_rot {
                    entry[3] = true;
                    entry[4] = true;
                    entry[5] = true;
                }
            }
        }

        let mut node_dofs = BTreeMap::new();
        let mut inverse = Vec::new();
        for (&node_id, node) in &self.nodes {
            let restrained = node.restraint.as_array();
            let active = active_dofs.get(&node_id).copied().unwrap_or([false; 6]);
            let mut mapped = [None; 6];
            for (local_dof, ((slot, &is_active), &is_restrained)) in mapped
                .iter_mut()
                .zip(active.iter())
                .zip(restrained.iter())
                .enumerate()
            {
                if is_active && !is_restrained {
                    let global_idx = inverse.len();
                    *slot = Some(global_idx);
                    inverse.push((node_id, local_dof));
                }
            }
            node_dofs.insert(node_id, mapped);
        }

        DofMap { node_dofs, inverse }
    }

    /// Returns the total number of unrestrained active global degrees of freedom.
    #[must_use]
    pub fn dof_count(&self) -> usize {
        self.free_dof_map().dof_count()
    }

    /// Serializes the model to a canonical pretty-printed JSON string.
    pub fn to_json(&self) -> Result<String, FemrError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Deserializes a [`StructuralModel`] from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, FemrError> {
        Ok(serde_json::from_str(json)?)
    }

    fn validate_element(&self, element: &Element) -> Result<(), FemrError> {
        let mat_id = element.kind.material_id();
        if !self.materials.contains_key(&mat_id) {
            return Err(FemrError::MaterialNotFound(mat_id));
        }

        for &nid in element.kind.node_ids() {
            if !self.nodes.contains_key(&nid) {
                return Err(FemrError::NodeNotFound(nid));
            }
        }

        if has_duplicate_nodes(element.kind.node_ids()) {
            return Err(FemrError::DegenerateGeometry(format!(
                "element {} contains duplicate node identifiers",
                element.id
            )));
        }

        match element.kind {
            ElementKind::Beam2 {
                nodes: [n0, n1],
                section,
                ref_vector,
                ..
            } => {
                let sec = self
                    .sections
                    .get(&section)
                    .ok_or(FemrError::SectionNotFound(section))?;
                if !matches!(sec.kind, SectionKind::Beam(_)) {
                    return Err(FemrError::InvalidParameter(format!(
                        "Beam2 element {} references non-beam section {}",
                        element.id, section
                    )));
                }
                let p0 = self.node_coords(n0)?;
                let p1 = self.node_coords(n1)?;
                validate_beam2_geometry(element.id, p0, p1, ref_vector)
            }
            ElementKind::Shell4 {
                nodes: [n0, n1, n2, n3],
                section,
                ..
            } => {
                let sec = self
                    .sections
                    .get(&section)
                    .ok_or(FemrError::SectionNotFound(section))?;
                if !matches!(sec.kind, SectionKind::Shell(_)) {
                    return Err(FemrError::InvalidParameter(format!(
                        "Shell4 element {} references non-shell section {}",
                        element.id, section
                    )));
                }
                let coords = [
                    self.node_coords(n0)?,
                    self.node_coords(n1)?,
                    self.node_coords(n2)?,
                    self.node_coords(n3)?,
                ];
                validate_shell4_geometry(element.id, coords)
            }
            ElementKind::Shell3 {
                nodes: [n0, n1, n2],
                section,
                ..
            } => {
                let sec = self
                    .sections
                    .get(&section)
                    .ok_or(FemrError::SectionNotFound(section))?;
                if !matches!(sec.kind, SectionKind::Shell(_)) {
                    return Err(FemrError::InvalidParameter(format!(
                        "Shell3 element {} references non-shell section {}",
                        element.id, section
                    )));
                }
                let coords = [
                    self.node_coords(n0)?,
                    self.node_coords(n1)?,
                    self.node_coords(n2)?,
                ];
                validate_shell3_geometry(element.id, coords)
            }
            ElementKind::Hex8 {
                nodes: [n0, n1, n2, n3, n4, n5, n6, n7],
                ..
            } => {
                let coords = [
                    self.node_coords(n0)?,
                    self.node_coords(n1)?,
                    self.node_coords(n2)?,
                    self.node_coords(n3)?,
                    self.node_coords(n4)?,
                    self.node_coords(n5)?,
                    self.node_coords(n6)?,
                    self.node_coords(n7)?,
                ];
                validate_hex8_geometry(element.id, coords)
            }
        }
    }

    fn validate_load_case(&self, load_case: &LoadCase) -> Result<(), FemrError> {
        for nodal in &load_case.nodal_loads {
            if !self.nodes.contains_key(&nodal.node) {
                return Err(FemrError::NodeNotFound(nodal.node));
            }
            for force in nodal.forces_nm {
                check_finite(force, "nodal load force")?;
            }
        }
        for beam_load in &load_case.beam_loads {
            let elem = self
                .elements
                .get(&beam_load.element)
                .ok_or(FemrError::ElementNotFound(beam_load.element))?;
            if !matches!(elem.kind, ElementKind::Beam2 { .. }) {
                return Err(FemrError::InvalidParameter(format!(
                    "distributed beam load in load case {} targets non-beam element {}",
                    load_case.id, beam_load.element
                )));
            }
            for q in beam_load.local_force_n_per_m {
                check_finite(q, "beam distributed load")?;
            }
        }
        for shell_load in &load_case.shell_pressure_loads {
            let elem = self
                .elements
                .get(&shell_load.element)
                .ok_or(FemrError::ElementNotFound(shell_load.element))?;
            if !matches!(
                elem.kind,
                ElementKind::Shell3 { .. } | ElementKind::Shell4 { .. }
            ) {
                return Err(FemrError::InvalidParameter(format!(
                    "shell pressure load in load case {} targets non-shell element {}",
                    load_case.id, shell_load.element
                )));
            }
            check_finite(shell_load.pressure_pa, "shell pressure")?;
        }
        if let Some(gravity) = load_case.gravity_m_s2 {
            for g in gravity {
                check_finite(g, "gravity_m_s2")?;
            }
        }
        Ok(())
    }

    fn node_coords(&self, id: NodeId) -> Result<[f64; 3], FemrError> {
        self.nodes
            .get(&id)
            .map(|node| node.coords_m)
            .ok_or(FemrError::NodeNotFound(id))
    }
}

fn insert_unique<K: Ord + fmt::Display, V>(
    map: &mut BTreeMap<K, V>,
    key: K,
    value: V,
    kind: &str,
) -> Result<(), FemrError> {
    match map.entry(key) {
        Entry::Occupied(occupied) => {
            Err(FemrError::DuplicateId(format!("{kind} {}", occupied.key())))
        }
        Entry::Vacant(vacant) => {
            vacant.insert(value);
            Ok(())
        }
    }
}

fn has_duplicate_nodes(nodes: &[NodeId]) -> bool {
    for (i, &ni) in nodes.iter().enumerate() {
        if nodes.iter().skip(i + 1).any(|&nj| nj == ni) {
            return true;
        }
    }
    false
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

fn validate_beam2_geometry(
    id: ElementId,
    p0: [f64; 3],
    p1: [f64; 3],
    ref_vector: Option<[f64; 3]>,
) -> Result<(), FemrError> {
    let axis = sub3(p1, p0);
    let len = norm3(axis);
    if len <= GEOM_LEN_TOL {
        return Err(FemrError::DegenerateGeometry(format!(
            "Beam2 element {id} has zero length ({len})"
        )));
    }
    if let Some(rv) = ref_vector {
        for c in rv {
            check_finite(c, "ref_vector")?;
        }
        let rv_len = norm3(rv);
        if rv_len <= GEOM_LEN_TOL {
            return Err(FemrError::DegenerateGeometry(format!(
                "Beam2 element {id} has zero-length ref_vector"
            )));
        }
        let sin_angle = norm3(cross3(axis, rv)) / (len * rv_len);
        if sin_angle <= GEOM_SIN_TOL {
            return Err(FemrError::DegenerateGeometry(format!(
                "Beam2 element {id} ref_vector is collinear with beam axis"
            )));
        }
    }
    Ok(())
}

fn validate_shell4_geometry(id: ElementId, pts: [[f64; 3]; 4]) -> Result<(), FemrError> {
    let [p0, p1, p2, p3] = pts;
    let edges = [sub3(p1, p0), sub3(p2, p1), sub3(p3, p2), sub3(p0, p3)];
    for edge in edges {
        if norm3(edge) <= GEOM_LEN_TOL {
            return Err(FemrError::DegenerateGeometry(format!(
                "Shell4 element {id} has a zero-length edge"
            )));
        }
    }
    let d02 = sub3(p2, p0);
    let d13 = sub3(p3, p1);
    let l02 = norm3(d02);
    let l13 = norm3(d13);
    if l02 <= GEOM_LEN_TOL || l13 <= GEOM_LEN_TOL {
        return Err(FemrError::DegenerateGeometry(format!(
            "Shell4 element {id} has a collapsed diagonal"
        )));
    }
    let sin_diag = norm3(cross3(d02, d13)) / (l02 * l13);
    if sin_diag <= GEOM_SIN_TOL {
        return Err(FemrError::DegenerateGeometry(format!(
            "Shell4 element {id} has degenerate or self-intersecting area"
        )));
    }
    Ok(())
}

fn validate_shell3_geometry(id: ElementId, pts: [[f64; 3]; 3]) -> Result<(), FemrError> {
    let [p0, p1, p2] = pts;
    let e01 = sub3(p1, p0);
    let e02 = sub3(p2, p0);
    let l01 = norm3(e01);
    let l02 = norm3(e02);
    if l01 <= GEOM_LEN_TOL || l02 <= GEOM_LEN_TOL || norm3(sub3(p2, p1)) <= GEOM_LEN_TOL {
        return Err(FemrError::DegenerateGeometry(format!(
            "Shell3 element {id} has a zero-length edge"
        )));
    }
    let sin_angle = norm3(cross3(e01, e02)) / (l01 * l02);
    if sin_angle <= GEOM_SIN_TOL {
        return Err(FemrError::DegenerateGeometry(format!(
            "Shell3 element {id} has collinear vertices"
        )));
    }
    Ok(())
}

fn validate_hex8_geometry(id: ElementId, pts: [[f64; 3]; 8]) -> Result<(), FemrError> {
    let [p0, p1, p2, p3, p4, p5, p6, p7] = pts;
    let vecs = [
        sub3(p1, p0),
        sub3(p2, p0),
        sub3(p3, p0),
        sub3(p4, p0),
        sub3(p5, p0),
        sub3(p6, p0),
        sub3(p7, p0),
    ];

    let mut va = [0.0; 3];
    let mut max_na = 0.0_f64;
    for v in vecs {
        let n = norm3(v);
        if n > max_na {
            max_na = n;
            va = v;
        }
    }
    if max_na <= GEOM_LEN_TOL {
        return Err(FemrError::DegenerateGeometry(format!(
            "Hex8 element {id} is collapsed to a point"
        )));
    }

    let mut vb = [0.0; 3];
    let mut max_nab = 0.0_f64;
    for v in vecs {
        let nab = norm3(cross3(va, v));
        if nab > max_nab {
            max_nab = nab;
            vb = v;
        }
    }
    let nb = norm3(vb);
    if nb <= GEOM_LEN_TOL || max_nab / (max_na * nb) <= GEOM_SIN_TOL {
        return Err(FemrError::DegenerateGeometry(format!(
            "Hex8 element {id} nodes are collinear"
        )));
    }

    let ab = cross3(va, vb);
    let n = [ab[0] / max_nab, ab[1] / max_nab, ab[2] / max_nab];
    let mut max_out_of_plane = 0.0_f64;
    for v in vecs {
        let nv = norm3(v);
        if nv > GEOM_LEN_TOL {
            let sin_plane = dot3(n, v).abs() / nv;
            if sin_plane > max_out_of_plane {
                max_out_of_plane = sin_plane;
            }
        }
    }
    if max_out_of_plane <= GEOM_SIN_TOL {
        return Err(FemrError::DegenerateGeometry(format!(
            "Hex8 element {id} nodes are coplanar"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        BeamDistributedLoad, DofMask, Element, ElementKind, LoadCase, LoadCombination, NodalLoad,
        Node, StructuralModel, TriShellFormulation,
    };
    use crate::error::FemrError;
    use crate::ids::{ElementId, LoadCaseId, MaterialId, NodeId, SectionId};
    use crate::material::Material;
    use crate::section::{BeamSection, Section};

    fn sample_beam_model() -> Result<StructuralModel, FemrError> {
        let mut model = StructuralModel::new();
        model.add_material(Material::steel_s355(MaterialId(1)))?;
        model.add_section(Section::beam(
            SectionId(1),
            "Rect 300x500",
            BeamSection::rectangular(0.3, 0.5)?,
        )?)?;
        model.add_node(Node::with_restraint(
            NodeId(1),
            [0.0, 0.0, 0.0],
            DofMask::fixed(),
        ))?;
        model.add_node(Node::new(NodeId(2), [4.0, 0.0, 0.0]))?;
        model.add_element(Element::new(
            ElementId(1),
            ElementKind::Beam2 {
                nodes: [NodeId(1), NodeId(2)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: Some([0.0, 0.0, 1.0]),
                timoshenko: true,
            },
        ))?;

        let mut lc = LoadCase::new(LoadCaseId(1), "Dead");
        lc.nodal_loads.push(NodalLoad {
            node: NodeId(2),
            forces_nm: [0.0, 0.0, -10_000.0, 0.0, 0.0, 0.0],
        });
        lc.beam_loads.push(BeamDistributedLoad {
            element: ElementId(1),
            local_force_n_per_m: [0.0, 0.0, -2_500.0],
        });
        lc.gravity_m_s2 = Some([0.0, 0.0, -9.80665]);
        model.add_load_case(lc)?;
        model.add_combination(LoadCombination::new("ULS", vec![(LoadCaseId(1), 1.35)]))?;
        Ok(model)
    }

    #[test]
    fn dof_mask_presets_match_restraint_semantics() {
        assert_eq!(DofMask::fixed().as_array(), [true; 6]);
        assert_eq!(DofMask::free().as_array(), [false; 6]);
        assert_eq!(
            DofMask::pinned().as_array(),
            [true, true, true, false, false, false]
        );
        assert_eq!(
            DofMask::roller_z().as_array(),
            [false, false, true, false, false, false]
        );
    }

    #[test]
    fn model_validation_catches_missing_refs_and_degenerate_elements() -> Result<(), FemrError> {
        let valid = sample_beam_model()?;
        valid.validate()?;

        // Missing node
        let mut missing_node = valid.clone();
        missing_node.elements.insert(
            ElementId(2),
            Element::new(
                ElementId(2),
                ElementKind::Beam2 {
                    nodes: [NodeId(1), NodeId(99)],
                    section: SectionId(1),
                    material: MaterialId(1),
                    ref_vector: None,
                    timoshenko: false,
                },
            ),
        );
        assert!(matches!(
            missing_node.validate(),
            Err(FemrError::NodeNotFound(NodeId(99)))
        ));

        // Missing material
        let mut missing_mat = valid.clone();
        missing_mat.elements.insert(
            ElementId(2),
            Element::new(
                ElementId(2),
                ElementKind::Beam2 {
                    nodes: [NodeId(1), NodeId(2)],
                    section: SectionId(1),
                    material: MaterialId(99),
                    ref_vector: None,
                    timoshenko: false,
                },
            ),
        );
        assert!(matches!(
            missing_mat.validate(),
            Err(FemrError::MaterialNotFound(MaterialId(99)))
        ));

        // Missing section
        let mut missing_sec = valid.clone();
        missing_sec.elements.insert(
            ElementId(2),
            Element::new(
                ElementId(2),
                ElementKind::Beam2 {
                    nodes: [NodeId(1), NodeId(2)],
                    section: SectionId(99),
                    material: MaterialId(1),
                    ref_vector: None,
                    timoshenko: false,
                },
            ),
        );
        assert!(matches!(
            missing_sec.validate(),
            Err(FemrError::SectionNotFound(SectionId(99)))
        ));

        // Duplicate nodes in element
        let mut dup_nodes = valid.clone();
        dup_nodes.elements.insert(
            ElementId(2),
            Element::new(
                ElementId(2),
                ElementKind::Beam2 {
                    nodes: [NodeId(1), NodeId(1)],
                    section: SectionId(1),
                    material: MaterialId(1),
                    ref_vector: None,
                    timoshenko: false,
                },
            ),
        );
        assert!(matches!(
            dup_nodes.validate(),
            Err(FemrError::DegenerateGeometry(_))
        ));

        // Collinear ref_vector
        let mut collinear_ref = valid;
        collinear_ref.elements.insert(
            ElementId(2),
            Element::new(
                ElementId(2),
                ElementKind::Beam2 {
                    nodes: [NodeId(1), NodeId(2)],
                    section: SectionId(1),
                    material: MaterialId(1),
                    ref_vector: Some([2.0, 0.0, 0.0]),
                    timoshenko: false,
                },
            ),
        );
        assert!(matches!(
            collinear_ref.validate(),
            Err(FemrError::DegenerateGeometry(_))
        ));
        Ok(())
    }

    #[test]
    fn dof_map_omits_rotations_on_solid_only_and_orphan_nodes() -> Result<(), FemrError> {
        let mut model = StructuralModel::new();
        model.add_material(Material::steel_s355(MaterialId(1)))?;
        model.add_section(Section::beam(
            SectionId(1),
            "Beam",
            BeamSection::rectangular(0.2, 0.3)?,
        )?)?;

        let coords = [
            (1, [0.0, 0.0, 0.0], DofMask::pinned()),
            (2, [1.0, 0.0, 0.0], DofMask::roller_z()),
            (3, [1.0, 1.0, 0.0], DofMask::free()),
            (4, [0.0, 1.0, 0.0], DofMask::free()),
            (5, [0.0, 0.0, 1.0], DofMask::free()),
            (6, [1.0, 0.0, 1.0], DofMask::free()),
            (7, [1.0, 1.0, 1.0], DofMask::free()),
            (8, [0.0, 1.0, 1.0], DofMask::free()),
            // Node 9 connects to node 8 via a Beam2 -> node 8 gets 6 DOFs, node 9 gets 6 DOFs.
            (9, [0.0, 1.0, 3.0], DofMask::free()),
            // Orphan node 10 -> all 6 DOFs remain None.
            (10, [5.0, 5.0, 5.0], DofMask::free()),
        ];
        for (id, c, mask) in coords {
            model.add_node(Node::with_restraint(NodeId(id), c, mask))?;
        }

        model.add_element(Element::new(
            ElementId(1),
            ElementKind::Hex8 {
                nodes: [
                    NodeId(1),
                    NodeId(2),
                    NodeId(3),
                    NodeId(4),
                    NodeId(5),
                    NodeId(6),
                    NodeId(7),
                    NodeId(8),
                ],
                material: MaterialId(1),
            },
        ))?;
        model.add_element(Element::new(
            ElementId(2),
            ElementKind::Beam2 {
                nodes: [NodeId(8), NodeId(9)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;
        model.validate()?;

        let map = model.free_dof_map();
        // Node 1: pinned solid-only -> 0 free DOFs.
        assert_eq!(map.node_dofs(NodeId(1)), Some([None; 6]));
        // Node 2: roller_z solid-only -> ux=0, uy=1, uz=None, rotations=None.
        assert_eq!(
            map.node_dofs(NodeId(2)),
            Some([Some(0), Some(1), None, None, None, None])
        );
        // Node 3..7: 5 free solid-only nodes -> 3 translational DOFs each (15 DOFs, indices 2..17).
        assert_eq!(map.get(NodeId(3), 0), Some(2));
        assert_eq!(map.get(NodeId(3), 3), None);
        // Node 8: shared between Hex8 and Beam2 -> all 6 DOFs active (indices 17..23).
        assert_eq!(map.get(NodeId(8), 0), Some(17));
        assert_eq!(map.get(NodeId(8), 5), Some(22));
        // Node 9: beam node -> all 6 DOFs active (indices 23..29).
        assert_eq!(map.get(NodeId(9), 0), Some(23));
        assert_eq!(map.get(NodeId(9), 5), Some(28));
        // Node 10: orphan -> all None.
        assert_eq!(map.node_dofs(NodeId(10)), Some([None; 6]));

        assert_eq!(model.dof_count(), 29);
        assert_eq!(map.dof_count(), 29);
        assert_eq!(map.inverse().len(), 29);
        assert_eq!(map.inverse().get(17), Some(&(NodeId(8), 0)));
        Ok(())
    }

    #[test]
    fn json_roundtrip_preserves_model_exactly() -> Result<(), FemrError> {
        let model = sample_beam_model()?;
        let json = model.to_json()?;
        let decoded = StructuralModel::from_json_str(&json)?;
        decoded.validate()?;
        let json2 = decoded.to_json()?;
        let decoded2 = StructuralModel::from_json_str(&json2)?;
        assert_eq!(decoded2, decoded);
        assert_eq!(decoded.nodes, model.nodes);
        assert_eq!(decoded.elements, model.elements);
        assert_eq!(decoded.load_cases, model.load_cases);
        assert_eq!(decoded.combinations, model.combinations);
        Ok(())
    }

    #[test]
    fn shell4_and_hex8_degeneracy_and_cross_validation_checks() -> Result<(), FemrError> {
        let mut model = StructuralModel::new();
        model.add_material(Material::steel_s355(MaterialId(1)))?;
        model.add_section(Section::shell(SectionId(1), "Plate", 0.02)?)?;
        model.add_section(Section::beam(
            SectionId(2),
            "Rect",
            BeamSection::rectangular(0.2, 0.3)?,
        )?)?;
        for (id, c) in [
            (1, [0.0, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [1.0, 1.0, 0.0]),
            (4, [0.0, 1.0, 0.0]),
            (5, [0.5, 0.5, 0.0]),
            (6, [2.0, 0.0, 0.0]),
            (7, [2.0, 2.0, 0.0]),
            (8, [0.0, 2.0, 0.0]),
        ] {
            model.add_node(Node::new(NodeId(id), c))?;
        }

        // Duplicate node insert returns DuplicateId.
        assert!(matches!(
            model.add_node(Node::new(NodeId(1), [0.0, 0.0, 0.0])),
            Err(FemrError::DuplicateId(_))
        ));

        // Bow-tie Shell4 (self-intersecting diagonals are parallel/zero area vector).
        model.add_element(Element::new(
            ElementId(1),
            ElementKind::Shell4 {
                nodes: [NodeId(1), NodeId(3), NodeId(2), NodeId(4)],
                section: SectionId(1),
                material: MaterialId(1),
            },
        ))?;
        assert!(matches!(
            model.validate(),
            Err(FemrError::DegenerateGeometry(_))
        ));

        // Shell4 referencing Beam section is rejected.
        model.elements.clear();
        model.add_element(Element::new(
            ElementId(1),
            ElementKind::Shell4 {
                nodes: [NodeId(1), NodeId(2), NodeId(3), NodeId(4)],
                section: SectionId(2),
                material: MaterialId(1),
            },
        ))?;
        assert!(matches!(
            model.validate(),
            Err(FemrError::InvalidParameter(_))
        ));

        // Valid Shell4 activates all 6 DOFs on its nodes.
        model.elements.clear();
        model.add_element(Element::new(
            ElementId(1),
            ElementKind::Shell4 {
                nodes: [NodeId(1), NodeId(2), NodeId(3), NodeId(4)],
                section: SectionId(1),
                material: MaterialId(1),
            },
        ))?;
        model.validate()?;
        assert_eq!(model.dof_count(), 24);

        // Coplanar Hex8 (all z = 0) fails validation.
        model.elements.clear();
        model.add_element(Element::new(
            ElementId(2),
            ElementKind::Hex8 {
                nodes: [
                    NodeId(1),
                    NodeId(2),
                    NodeId(3),
                    NodeId(4),
                    NodeId(5),
                    NodeId(6),
                    NodeId(7),
                    NodeId(8),
                ],
                material: MaterialId(1),
            },
        ))?;
        assert!(matches!(
            model.validate(),
            Err(FemrError::DegenerateGeometry(_))
        ));

        // Missing load case in combination fails validation.
        model.elements.clear();
        model.add_combination(LoadCombination::new("Bad", vec![(LoadCaseId(42), 1.0)]))?;
        assert!(matches!(
            model.validate(),
            Err(FemrError::LoadCaseNotFound(LoadCaseId(42)))
        ));
        Ok(())
    }

    #[test]
    fn shell3_validation_rejects_bad_section_and_collinear_nodes() -> Result<(), FemrError> {
        let mut model = StructuralModel::new();
        model.add_material(Material::steel_s355(MaterialId(1)))?;
        model.add_section(Section::shell(SectionId(1), "Plate", 0.01)?)?;
        model.add_section(Section::beam(
            SectionId(2),
            "Rect",
            BeamSection::rectangular(0.2, 0.3)?,
        )?)?;
        for (id, c) in [
            (1, [0.0, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [0.0, 1.0, 0.0]),
            (4, [2.0, 0.0, 0.0]),
        ] {
            model.add_node(Node::new(NodeId(id), c))?;
        }
        let tri = |nodes: [u32; 3], section: u32, formulation| {
            Element::new(
                ElementId(1),
                ElementKind::Shell3 {
                    nodes: nodes.map(NodeId),
                    section: SectionId(section),
                    material: MaterialId(1),
                    formulation,
                },
            )
        };

        model.add_element(tri([1, 2, 4], 1, TriShellFormulation::Dkt))?;
        assert!(matches!(
            model.validate(),
            Err(FemrError::DegenerateGeometry(_))
        ));

        model.elements.clear();
        model.add_element(tri([1, 2, 3], 2, TriShellFormulation::Mitc3))?;
        assert!(matches!(
            model.validate(),
            Err(FemrError::InvalidParameter(_))
        ));

        for formulation in [TriShellFormulation::Dkt, TriShellFormulation::Mitc3] {
            model.elements.clear();
            model.add_element(tri([1, 2, 3], 1, formulation))?;
            model.validate()?;
            assert_eq!(model.dof_count(), 18);
            let json = model.to_json()?;
            assert_eq!(
                StructuralModel::from_json_str(&json)?.elements,
                model.elements
            );
        }
        Ok(())
    }
}
