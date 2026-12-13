//! Tetrahedral solid problem definitions, material assignment, mesh quality, and support
//! validation (including geometric rigid-body restraint checks).

use femr_core::{
    FemrError, FixedTemperature, LinearMpc, LocalFrame, LocalSupport, MpcDof, PilotNode,
    SolidMaterial, SolidNodalLoad, SolidSupport, SurfaceConvection, SurfaceHeatFlux,
    SurfaceTraction, SurfaceTractionField, TetElements, TetMesh, TractionFieldKind, WinklerSupport,
};
use femr_elements::{tet_min_scaled_jacobian, tet_signed_volume6, tet10_min_gauss_det_j};

use crate::solid::elasticity::ElementStiffness;
use crate::solid::vec3::{
    add3, cross3, dot3, norm3, normalize3, scale3, sub3, sym3_eigen_desc, triad_from_e0,
};

/// Material assignment for the elements of a tetrahedral mesh.
///
/// `M` is the material model: [`SolidMaterial`] (default) for the linear solvers, any
/// [`TetElasticity`](crate::solid::TetElasticity) material for
/// [`solve_tet_static`](crate::solid::solve_tet_static), `femr_material::OrthotropicMaterial`
/// for [`solve_tet_orthotropic_static`](crate::solid::solve_tet_orthotropic_static), or a
/// constitutive model such as `femr_material::J2Plasticity` for
/// [`solve_tet_elastoplastic`](crate::solid::solve_tet_elastoplastic).
#[derive(Debug, PartialEq)]
pub enum TetMaterials<'a, M = SolidMaterial> {
    /// One material for every element.
    Uniform(&'a M),
    /// Per-element material indices into `materials`.
    PerElement {
        /// Material table.
        materials: &'a [M],
        /// Material index for each element (`len == element_count`).
        element_material: &'a [usize],
    },
}

// Manual impls: the variants hold only references, so copying never requires `M: Copy`.
impl<M> Clone for TetMaterials<'_, M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<M> Copy for TetMaterials<'_, M> {}

impl<'a, M> TetMaterials<'a, M> {
    /// Validates the assignment against `n_elements` and returns the material table with the
    /// optional per-element index slice (every index `< table.len()`).
    pub(crate) fn table(
        self,
        n_elements: usize,
    ) -> Result<(&'a [M], Option<&'a [usize]>), FemrError> {
        let (materials, ids) = match self {
            Self::Uniform(m) => (std::slice::from_ref(m), None),
            Self::PerElement {
                materials,
                element_material,
            } => (materials, Some(element_material)),
        };
        if materials.is_empty() {
            return Err(FemrError::InvalidParameter(
                "material table must be non-empty".to_string(),
            ));
        }
        if let Some(ids) = ids {
            if ids.len() != n_elements {
                return Err(FemrError::InvalidParameter(format!(
                    "element material index count ({}) must match element count ({n_elements})",
                    ids.len()
                )));
            }
            for (ei, &mat_id) in ids.iter().enumerate() {
                if mat_id >= materials.len() {
                    return Err(FemrError::InvalidParameter(format!(
                        "element {ei} material index {mat_id} >= material count ({})",
                        materials.len()
                    )));
                }
            }
        }
        Ok((materials, ids))
    }
}

impl<'a> TetMaterials<'a> {
    pub(crate) fn resolve(self, n_elements: usize) -> Result<ResolvedMaterials<'a>, FemrError> {
        let (materials, ids) = self.table(n_elements)?;
        let mut d_mats = Vec::with_capacity(materials.len());
        for mat in materials {
            d_mats.push(mat.elasticity_matrix()?);
        }
        Ok(ResolvedMaterials {
            materials,
            ids,
            d_mats,
        })
    }
}

/// Validated material table with precomputed elasticity matrices.
pub(crate) struct ResolvedMaterials<'a> {
    materials: &'a [SolidMaterial],
    ids: Option<&'a [usize]>,
    d_mats: Vec<[[f64; 6]; 6]>,
}

impl ResolvedMaterials<'_> {
    #[inline]
    fn index(&self, element: usize) -> usize {
        self.ids.map_or(0, |ids| ids[element])
    }

    #[inline]
    pub(crate) fn d(&self, element: usize) -> &[[f64; 6]; 6] {
        &self.d_mats[self.index(element)]
    }

    #[inline]
    pub(crate) fn material(&self, element: usize) -> &SolidMaterial {
        &self.materials[self.index(element)]
    }

    pub(crate) fn all(&self) -> &[SolidMaterial] {
        self.materials
    }
}

impl ElementStiffness for ResolvedMaterials<'_> {
    #[inline]
    fn element_d(&self, element: usize) -> &[[f64; 6]; 6] {
        self.d(element)
    }
}

/// Tetrahedral structural problem: mesh, materials, supports, and loads.
///
/// `M` is the material model: [`SolidMaterial`] (default) for the linear solvers, an
/// orthotropic or anisotropic elastic material for
/// [`solve_tet_static`](crate::solid::solve_tet_static) and
/// [`solve_tet_orthotropic_static`](crate::solid::solve_tet_orthotropic_static), or
/// `femr_material::J2Plasticity` for
/// [`solve_tet_elastoplastic`](crate::solid::solve_tet_elastoplastic).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TetStructuralProblem<'a, M = SolidMaterial> {
    /// Tetrahedral mesh (meters).
    pub mesh: &'a TetMesh,
    /// Element material assignment.
    pub materials: TetMaterials<'a, M>,
    /// Displacement supports.
    pub supports: &'a [SolidSupport],
    /// Concentrated nodal forces.
    pub nodal_loads: &'a [SolidNodalLoad],
    /// Uniform surface tractions.
    pub tractions: &'a [SurfaceTraction],
}

impl<'a, M> TetStructuralProblem<'a, M> {
    /// Creates an unloaded single-material problem.
    #[must_use]
    pub const fn new(mesh: &'a TetMesh, material: &'a M, supports: &'a [SolidSupport]) -> Self {
        Self {
            mesh,
            materials: TetMaterials::Uniform(material),
            supports,
            nodal_loads: &[],
            tractions: &[],
        }
    }

    /// Returns this problem with the given nodal loads and surface tractions.
    #[must_use]
    pub fn with_loads(
        mut self,
        nodal_loads: &'a [SolidNodalLoad],
        tractions: &'a [SurfaceTraction],
    ) -> Self {
        self.nodal_loads = nodal_loads;
        self.tractions = tractions;
        self
    }

    /// Returns this problem with a per-element material assignment.
    #[must_use]
    pub fn with_materials(mut self, materials: TetMaterials<'a, M>) -> Self {
        self.materials = materials;
        self
    }
}

/// Extended tetrahedral structural problem supporting global supports, rotated local-frame
/// supports ([`LocalSupport`]), Winkler elastic foundations ([`WinklerSupport`]), linear
/// multipoint constraints ([`LinearMpc`]) with auxiliary 6-DOF pilot nodes ([`PilotNode`]),
/// concentrated nodal loads, uniform tractions, and spatially varying/normal-following traction
/// fields ([`SurfaceTractionField`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSolidProblem<'a, M = SolidMaterial> {
    /// Base tetrahedral structural problem (mesh, materials, global supports, nodal loads,
    /// uniform tractions).
    pub base: TetStructuralProblem<'a, M>,
    /// Local-frame displacement supports (planar roller/symmetry, cylindrical pin, local Cartesian).
    pub local_supports: &'a [LocalSupport],
    /// Elastic foundation (Winkler Robin spring) boundary supports.
    pub winkler_supports: &'a [WinklerSupport],
    /// Linear multipoint constraint equations (`Rbe2`, `Rbe3`, tie MPCs).
    pub mpcs: &'a [LinearMpc],
    /// Auxiliary 6-DOF pilot nodes referenced by `mpcs`.
    pub pilots: &'a [PilotNode],
    /// Normal-following or spatially varying surface traction fields.
    pub traction_fields: &'a [SurfaceTractionField],
}

impl<'a, M> StaticSolidProblem<'a, M> {
    /// Creates an unloaded single-material extended problem with no supports or MPCs.
    #[must_use]
    pub const fn new(mesh: &'a TetMesh, material: &'a M) -> Self {
        Self::from_structural(TetStructuralProblem::new(mesh, material, &[]))
    }

    /// Wraps an existing [`TetStructuralProblem`] with empty extended constraint and traction
    /// slices.
    #[must_use]
    pub const fn from_structural(base: TetStructuralProblem<'a, M>) -> Self {
        Self {
            base,
            local_supports: &[],
            winkler_supports: &[],
            mpcs: &[],
            pilots: &[],
            traction_fields: &[],
        }
    }

    /// Sets global axis displacement supports.
    #[must_use]
    pub fn with_supports(mut self, supports: &'a [SolidSupport]) -> Self {
        self.base.supports = supports;
        self
    }

    /// Sets local-frame displacement supports.
    #[must_use]
    pub fn with_local_supports(mut self, local_supports: &'a [LocalSupport]) -> Self {
        self.local_supports = local_supports;
        self
    }

    /// Sets Winkler elastic foundation supports.
    #[must_use]
    pub fn with_winkler_supports(mut self, winkler_supports: &'a [WinklerSupport]) -> Self {
        self.winkler_supports = winkler_supports;
        self
    }

    /// Sets linear multipoint constraints and auxiliary 6-DOF pilot nodes.
    #[must_use]
    pub fn with_mpcs(mut self, mpcs: &'a [LinearMpc], pilots: &'a [PilotNode]) -> Self {
        self.mpcs = mpcs;
        self.pilots = pilots;
        self
    }

    /// Sets concentrated nodal loads and uniform surface tractions.
    #[must_use]
    pub fn with_loads(
        mut self,
        nodal_loads: &'a [SolidNodalLoad],
        tractions: &'a [SurfaceTraction],
    ) -> Self {
        self.base.nodal_loads = nodal_loads;
        self.base.tractions = tractions;
        self
    }

    /// Sets normal-following and spatially varying surface traction fields.
    #[must_use]
    pub fn with_traction_fields(mut self, traction_fields: &'a [SurfaceTractionField]) -> Self {
        self.traction_fields = traction_fields;
        self
    }

    /// Sets a per-element material assignment.
    #[must_use]
    pub fn with_materials(mut self, materials: TetMaterials<'a, M>) -> Self {
        self.base.materials = materials;
        self
    }
}

/// Steady-state heat conduction problem on a tetrahedral mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TetThermalProblem<'a> {
    /// Tetrahedral mesh (meters).
    pub mesh: &'a TetMesh,
    /// Element material assignment (thermal conductivity used).
    pub materials: TetMaterials<'a>,
    /// Prescribed nodal temperatures.
    pub fixed_temperatures: &'a [FixedTemperature],
    /// Surface heat fluxes into the solid.
    pub heat_fluxes: &'a [SurfaceHeatFlux],
    /// Convective (film) boundaries exchanging heat with an ambient fluid.
    pub convections: &'a [SurfaceConvection],
}

impl<'a> TetThermalProblem<'a> {
    /// Creates a single-material problem with prescribed temperatures and no heat fluxes or
    /// convection.
    #[must_use]
    pub const fn new(
        mesh: &'a TetMesh,
        material: &'a SolidMaterial,
        fixed_temperatures: &'a [FixedTemperature],
    ) -> Self {
        Self {
            mesh,
            materials: TetMaterials::Uniform(material),
            fixed_temperatures,
            heat_fluxes: &[],
            convections: &[],
        }
    }

    /// Returns this problem with the given surface heat fluxes.
    #[must_use]
    pub fn with_heat_fluxes(mut self, heat_fluxes: &'a [SurfaceHeatFlux]) -> Self {
        self.heat_fluxes = heat_fluxes;
        self
    }

    /// Returns this problem with the given convective boundaries.
    #[must_use]
    pub fn with_convections(mut self, convections: &'a [SurfaceConvection]) -> Self {
        self.convections = convections;
        self
    }

    /// Returns this problem with a per-element material assignment.
    #[must_use]
    pub fn with_materials(mut self, materials: TetMaterials<'a>) -> Self {
        self.materials = materials;
        self
    }
}

/// Geometric quality metrics of a tetrahedral mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TetMeshQuality {
    /// Number of elements checked.
    pub element_count: usize,
    /// Number of mesh nodes.
    pub node_count: usize,
    /// Minimum signed corner-tetrahedron volume in `m^3`.
    pub min_volume_m3: f64,
    /// Maximum signed corner-tetrahedron volume in `m^3`.
    pub max_volume_m3: f64,
    /// Sum of signed corner-tetrahedron volumes in `m^3`.
    pub total_volume_m3: f64,
    /// Minimum corner scaled Jacobian (`<= 1`, must be `> 0`).
    pub min_scaled_jacobian: f64,
    /// Number of elements with non-positive volume, scaled Jacobian, or Gauss `det(J)`.
    pub inverted_elements: usize,
    /// Minimum Jacobian determinant over Gauss points (`6V` for `Tet4`).
    pub min_gauss_det_j: f64,
    /// `true` when the mesh is non-empty and every element is positively oriented.
    pub is_valid: bool,
}

/// Evaluates volume bounds, corner scaled Jacobians, and 4-point Gauss `det(J)` (for `Tet10`).
#[must_use]
pub fn tet_mesh_quality(mesh: &TetMesh) -> TetMeshQuality {
    let n_elem = mesh.elements.len();
    if n_elem == 0 || mesh.nodes.is_empty() {
        return TetMeshQuality {
            element_count: n_elem,
            node_count: mesh.nodes.len(),
            min_volume_m3: 0.0,
            max_volume_m3: 0.0,
            total_volume_m3: 0.0,
            min_scaled_jacobian: 0.0,
            inverted_elements: n_elem,
            min_gauss_det_j: 0.0,
            is_valid: false,
        };
    }

    let mut min_vol = f64::INFINITY;
    let mut max_vol = f64::NEG_INFINITY;
    let mut total_vol = 0.0_f64;
    let mut min_sj = f64::INFINITY;
    let mut min_det_j = f64::INFINITY;
    let mut inverted = 0usize;

    for ei in 0..n_elem {
        let Some(elem) = mesh.elements.element(ei) else {
            continue;
        };
        if elem.iter().any(|&idx| idx >= mesh.nodes.len()) {
            inverted += 1;
            min_vol = min_vol.min(-1.0);
            min_sj = min_sj.min(-1.0);
            min_det_j = min_det_j.min(-1.0);
            continue;
        }
        let c = [
            mesh.nodes[elem[0]],
            mesh.nodes[elem[1]],
            mesh.nodes[elem[2]],
            mesh.nodes[elem[3]],
        ];
        let linear_det = tet_signed_volume6(c[0], c[1], c[2], c[3]);
        let vol = linear_det / 6.0;
        let sj = tet_min_scaled_jacobian(c);
        let elem_min_det_j = match mesh.elements {
            TetElements::Tet4(_) => linear_det,
            TetElements::Tet10(_) => {
                let mut pts10 = [[0.0_f64; 3]; 10];
                for (slot, &ni) in pts10.iter_mut().zip(elem.iter()) {
                    *slot = mesh.nodes[ni];
                }
                tet10_min_gauss_det_j(&pts10)
            }
        };

        min_vol = min_vol.min(vol);
        max_vol = max_vol.max(vol);
        total_vol += vol;
        min_sj = min_sj.min(sj);
        min_det_j = min_det_j.min(elem_min_det_j);

        if !vol.is_finite()
            || vol <= 0.0
            || !sj.is_finite()
            || sj <= 0.0
            || !elem_min_det_j.is_finite()
            || elem_min_det_j <= 0.0
        {
            inverted += 1;
        }
    }

    let is_valid = inverted == 0
        && min_vol.is_finite()
        && min_vol > 0.0
        && min_sj.is_finite()
        && min_sj > 0.0
        && min_det_j.is_finite()
        && min_det_j > 0.0
        && total_vol.is_finite()
        && total_vol > 0.0;

    TetMeshQuality {
        element_count: n_elem,
        node_count: mesh.nodes.len(),
        min_volume_m3: min_vol,
        max_volume_m3: max_vol,
        total_volume_m3: total_vol,
        min_scaled_jacobian: min_sj,
        inverted_elements: inverted,
        min_gauss_det_j: min_det_j,
        is_valid,
    }
}

/// Rejects empty, out-of-range, inverted, or degenerate meshes.
pub(crate) fn validate_mesh(mesh: &TetMesh) -> Result<(), FemrError> {
    mesh.validate_topology()?;
    let rep = tet_mesh_quality(mesh);
    if !rep.is_valid {
        return Err(FemrError::DegenerateGeometry(format!(
            "tetrahedral mesh quality check failed: inverted={}, min_vol={:.3e}, min_det_j={:.3e}",
            rep.inverted_elements, rep.min_volume_m3, rep.min_gauss_det_j
        )));
    }
    Ok(())
}

/// Per-node fixed flags and prescribed displacements.
pub(crate) type SupportMaps = (Vec<[bool; 3]>, Vec<[f64; 3]>);

pub(crate) fn collect_support_maps(
    num_nodes: usize,
    supports: &[SolidSupport],
) -> Result<SupportMaps, FemrError> {
    let mut fixed = vec![[false; 3]; num_nodes];
    let mut values = vec![[0.0_f64; 3]; num_nodes];
    for bc in supports {
        for &n in &bc.nodes {
            if n >= num_nodes {
                return Err(FemrError::InvalidParameter(format!(
                    "support references node {n} >= {num_nodes}"
                )));
            }
            for d in 0..3 {
                if bc.fixed[d] {
                    fixed[n][d] = true;
                    values[n][d] = bc.prescribed_m[d];
                }
            }
        }
    }
    Ok((fixed, values))
}

/// Splits 3-DOF-per-node DOFs into `(free, constrained, prescribed values)`.
pub(crate) fn partition_dofs(
    fixed_mask: &[[bool; 3]],
    prescribed: &[[f64; 3]],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut free = Vec::new();
    let mut cons = Vec::new();
    let mut u_c = Vec::new();
    for (ni, (flags, vals)) in fixed_mask.iter().zip(prescribed.iter()).enumerate() {
        for d in 0..3 {
            let g = 3 * ni + d;
            if flags[d] {
                cons.push(g);
                u_c.push(vals[d]);
            } else {
                free.push(g);
            }
        }
    }
    (free, cons, u_c)
}

/// Rejects out-of-range nodes, non-finite prescribed values, and supports that cannot remove
/// the six rigid-body modes by DOF count (at least 6 DOFs, 3 nodes, every axis restrained, and
/// at least 2 nodes restraining rotation about each axis).
pub fn check_tet_supports(num_nodes: usize, supports: &[SolidSupport]) -> Result<(), FemrError> {
    if num_nodes == 0 {
        return Err(FemrError::InvalidParameter(
            "cannot validate supports on an empty mesh".to_string(),
        ));
    }

    let mut fixed = vec![[false; 3]; num_nodes];
    for bc in supports {
        for &p in &bc.prescribed_m {
            if !p.is_finite() {
                return Err(FemrError::InvalidParameter(format!(
                    "non-finite prescribed displacement {p} m"
                )));
            }
        }
        for &n in &bc.nodes {
            if n >= num_nodes {
                return Err(FemrError::InvalidParameter(format!(
                    "support references node {n} >= num_nodes ({num_nodes})"
                )));
            }
            for d in 0..3 {
                if bc.fixed[d] {
                    fixed[n][d] = true;
                }
            }
        }
    }

    let mut total_dofs = 0usize;
    let mut axis_counts = [0usize; 3];
    let mut constrained_nodes = 0usize;
    let mut perp_nodes = [0usize; 3];
    for flags in &fixed {
        let mut any = false;
        for d in 0..3 {
            if flags[d] {
                total_dofs += 1;
                axis_counts[d] += 1;
                any = true;
            }
        }
        if any {
            constrained_nodes += 1;
            if flags[1] || flags[2] {
                perp_nodes[0] += 1;
            }
            if flags[0] || flags[2] {
                perp_nodes[1] += 1;
            }
            if flags[0] || flags[1] {
                perp_nodes[2] += 1;
            }
        }
    }

    if total_dofs < 6 {
        return Err(FemrError::InvalidParameter(format!(
            "under-constrained supports: {total_dofs} fixed DOFs (< 6 rigid-body modes)"
        )));
    }
    if constrained_nodes < 3 {
        return Err(FemrError::InvalidParameter(format!(
            "under-constrained supports: only {constrained_nodes} constrained nodes (< 3 required to lock rotations)"
        )));
    }
    for d in 0..3 {
        if axis_counts[d] == 0 {
            return Err(FemrError::InvalidParameter(format!(
                "under-constrained supports: no nodal restraint along axis {d}"
            )));
        }
        if perp_nodes[d] < 2 {
            return Err(FemrError::InvalidParameter(format!(
                "under-constrained supports: fewer than 2 nodes restrain rotation about axis {d}"
            )));
        }
    }
    Ok(())
}

/// Per-node orthonormal rotation `Q = [e0, e1, e2]` (`u_global = Q u_local`) and local
/// constraint mask after `3 x m` SVD/eigendecomposition reduction of overlapping supports.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct NodalRotation {
    /// Orthonormal basis matrix `Q` (`Q[global_row][local_col]`).
    pub(crate) q: [[f64; 3]; 3],
    /// `true` when `q != I_3`.
    pub(crate) is_rotated: bool,
    /// Restrained local axes `[e0, e1, e2]`.
    pub(crate) fixed: [bool; 3],
    /// Prescribed displacements in meters along `[e0, e1, e2]` (or global when `is_rotated == false`).
    pub(crate) prescribed_m: [f64; 3],
}

const IDENTITY_3: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn resolve_local_frame_at_node(
    frame: &LocalFrame,
    node_pos: [f64; 3],
    fixed_local: [bool; 3],
    node_idx: usize,
) -> Result<[[f64; 3]; 3], FemrError> {
    match *frame {
        LocalFrame::PlanarNormal { normal } => {
            let n = normalize3(normal, "LocalFrame::PlanarNormal normal")?;
            Ok(triad_from_e0(n))
        }
        LocalFrame::Cylindrical { origin_m, axis_dir } => {
            if !origin_m.iter().all(|v| v.is_finite()) {
                return Err(FemrError::InvalidParameter(
                    "LocalFrame::Cylindrical origin_m must contain finite coordinates".to_string(),
                ));
            }
            let axis = normalize3(axis_dir, "LocalFrame::Cylindrical axis_dir")?;
            let p = sub3(node_pos, origin_m);
            let r_vec = sub3(p, scale3(axis, dot3(p, axis)));
            let r_norm = norm3(r_vec);
            let tol = 1e-12 * norm3(p).max(1.0);
            if r_norm <= tol {
                if fixed_local[0] || fixed_local[1] {
                    return Err(FemrError::InvalidParameter(format!(
                        "cylindrical radial/tangential support at node {node_idx} lies on the cylinder axis"
                    )));
                }
                let [_, e0, e1] = triad_from_e0(axis);
                return Ok([e0, e1, axis]);
            }
            let e_r = scale3(r_vec, r_norm.recip());
            let e_theta = cross3(axis, e_r);
            Ok([e_r, e_theta, axis])
        }
        LocalFrame::Cartesian { axes } => {
            let e0 = normalize3(axes[0], "LocalFrame::Cartesian axes[0]")?;
            let a1 = normalize3(axes[1], "LocalFrame::Cartesian axes[1]")?;
            let e1_raw = sub3(a1, scale3(e0, dot3(a1, e0)));
            let e1 = normalize3(e1_raw, "LocalFrame::Cartesian orthogonalized axes[1]")?;
            let a2 = normalize3(axes[2], "LocalFrame::Cartesian axes[2]")?;
            let e2_raw = sub3(sub3(a2, scale3(e0, dot3(a2, e0))), scale3(e1, dot3(a2, e1)));
            let e2 = normalize3(e2_raw, "LocalFrame::Cartesian orthogonalized axes[2]")?;
            Ok([e0, e1, e2])
        }
    }
}

/// Collects all global (`SolidSupport`) and local (`LocalSupport`) nodal constraints, reducing
/// overlapping planes/axes at shared nodes via `3 x m` SVD (`C_i C_i^T` eigendecomposition).
pub(crate) fn collect_nodal_rotations(
    mesh: &TetMesh,
    supports: &[SolidSupport],
    local_supports: &[LocalSupport],
) -> Result<Vec<NodalRotation>, FemrError> {
    let n_nodes = mesh.nodes.len();
    let (solid_fixed, solid_vals) = collect_support_maps(n_nodes, supports)?;
    for bc in supports {
        for &p in &bc.prescribed_m {
            if !p.is_finite() {
                return Err(FemrError::InvalidParameter(format!(
                    "non-finite prescribed displacement {p} m"
                )));
            }
        }
    }

    if local_supports.is_empty() {
        return Ok(solid_fixed
            .into_iter()
            .zip(solid_vals)
            .map(|(fixed, prescribed_m)| NodalRotation {
                q: IDENTITY_3,
                is_rotated: false,
                fixed,
                prescribed_m,
            })
            .collect());
    }

    let mut per_node: Vec<Vec<([f64; 3], f64)>> = vec![Vec::new(); n_nodes];
    for (ni, (flags, vals)) in solid_fixed.iter().zip(solid_vals.iter()).enumerate() {
        for d in 0..3 {
            if flags[d] {
                let mut e = [0.0; 3];
                e[d] = 1.0;
                per_node[ni].push((e, vals[d]));
            }
        }
    }

    let mut has_local = vec![false; n_nodes];
    for lbc in local_supports {
        for &p in &lbc.prescribed_local_m {
            if !p.is_finite() {
                return Err(FemrError::InvalidParameter(format!(
                    "non-finite local prescribed displacement {p} m"
                )));
            }
        }
        // Validate frame parameters even if node set is empty.
        if lbc.nodes.is_empty() {
            let _ = resolve_local_frame_at_node(&lbc.frame, [1.0, 0.0, 0.0], [false; 3], 0)?;
            continue;
        }
        for &ni in &lbc.nodes {
            if ni >= n_nodes {
                return Err(FemrError::InvalidParameter(format!(
                    "local support references node {ni} >= {n_nodes}"
                )));
            }
            let basis =
                resolve_local_frame_at_node(&lbc.frame, mesh.nodes[ni], lbc.fixed_local, ni)?;
            for d in 0..3 {
                if lbc.fixed_local[d] {
                    has_local[ni] = true;
                    per_node[ni].push((basis[d], lbc.prescribed_local_m[d]));
                }
            }
        }
    }

    let mut out = Vec::with_capacity(n_nodes);
    for ni in 0..n_nodes {
        if !has_local[ni] {
            let flags = solid_fixed[ni];
            out.push(NodalRotation {
                q: IDENTITY_3,
                is_rotated: false,
                fixed: flags,
                prescribed_m: solid_vals[ni],
            });
            continue;
        }
        let cons = &per_node[ni];
        if cons.is_empty() {
            out.push(NodalRotation {
                q: IDENTITY_3,
                is_rotated: false,
                fixed: [false; 3],
                prescribed_m: [0.0; 3],
            });
            continue;
        }

        // Form 3x3 C C^T and right-hand side C d.
        let mut g = [[0.0_f64; 3]; 3];
        let mut rhs = [0.0_f64; 3];
        let mut max_d = 0.0_f64;
        for &(c, d) in cons {
            max_d = max_d.max(d.abs());
            for r in 0..3 {
                rhs[r] += c[r] * d;
                for col in 0..3 {
                    g[r][col] += c[r] * c[col];
                }
            }
        }

        let (evals, vecs) = sym3_eigen_desc(g);
        let lam_max = evals[0].max(0.0);
        if lam_max <= 1e-16 {
            out.push(NodalRotation {
                q: IDENTITY_3,
                is_rotated: false,
                fixed: [false; 3],
                prescribed_m: [0.0; 3],
            });
            continue;
        }

        let mut rank = 0usize;
        let mut prescribed_local = [0.0_f64; 3];
        let mut u_r = [0.0_f64; 3];
        for j in 0..3 {
            if evals[j] > 1e-12 * lam_max {
                rank += 1;
                let v_j = [vecs[0][j], vecs[1][j], vecs[2][j]];
                let d_tilde = dot3(v_j, rhs) / evals[j];
                prescribed_local[j] = d_tilde;
                u_r = add3(u_r, scale3(v_j, d_tilde));
            }
        }

        let conflict_tol = 1e-8 * max_d.max(1.0);
        for &(c, d) in cons {
            if (dot3(c, u_r) - d).abs() > conflict_tol {
                return Err(FemrError::InvalidParameter(format!(
                    "conflicting displacement constraints at node {ni}"
                )));
            }
        }

        if rank == 3 {
            out.push(NodalRotation {
                q: IDENTITY_3,
                is_rotated: false,
                fixed: [true; 3],
                prescribed_m: u_r,
            });
        } else {
            let fixed = [rank >= 1, rank >= 2, false];
            out.push(NodalRotation {
                q: vecs,
                is_rotated: true,
                fixed,
                prescribed_m: prescribed_local,
            });
        }
    }
    Ok(out)
}

/// Validates [`WinklerSupport`] parameters, node indices, and triangle areas.
pub(crate) fn validate_winkler_supports(
    mesh: &TetMesh,
    winkler_supports: &[WinklerSupport],
) -> Result<(), FemrError> {
    let n_nodes = mesh.nodes.len();
    for (wi, w) in winkler_supports.iter().enumerate() {
        if !w.k_n_n_m3.is_finite() || w.k_n_n_m3 < 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "winkler support {wi} k_n_n_m3 must be finite and >= 0, got {}",
                w.k_n_n_m3
            )));
        }
        if !w.k_t_n_m3.is_finite() || w.k_t_n_m3 < 0.0 {
            return Err(FemrError::InvalidParameter(format!(
                "winkler support {wi} k_t_n_m3 must be finite and >= 0, got {}",
                w.k_t_n_m3
            )));
        }
        for &tri in &w.triangles {
            if tri.iter().any(|&n| n >= n_nodes) {
                return Err(FemrError::InvalidParameter(format!(
                    "winkler support {wi} triangle references out-of-range node"
                )));
            }
            let e1 = sub3(mesh.nodes[tri[1]], mesh.nodes[tri[0]]);
            let e2 = sub3(mesh.nodes[tri[2]], mesh.nodes[tri[0]]);
            if norm3(cross3(e1, e2)) <= 1e-30 {
                return Err(FemrError::DegenerateGeometry(format!(
                    "winkler support {wi} contains a degenerate zero-area triangle"
                )));
            }
        }
    }
    Ok(())
}

/// Validates auxiliary 6-DOF pilot nodes and [`LinearMpc`] constraint equations.
pub(crate) fn validate_mpcs_and_pilots(
    n_nodes: usize,
    mpcs: &[LinearMpc],
    pilots: &[PilotNode],
) -> Result<(), FemrError> {
    for (pi, pilot) in pilots.iter().enumerate() {
        if !pilot.position_m.iter().all(|v| v.is_finite())
            || !pilot.force_n.iter().all(|v| v.is_finite())
            || !pilot.moment_nm.iter().all(|v| v.is_finite())
            || !pilot.prescribed.iter().all(|v| v.is_finite())
        {
            return Err(FemrError::InvalidParameter(format!(
                "pilot node {pi} contains non-finite coordinates, loads, or prescribed values"
            )));
        }
    }
    for (mi, mpc) in mpcs.iter().enumerate() {
        if mpc.terms.is_empty() {
            return Err(FemrError::InvalidParameter(format!(
                "linear MPC {mi} must contain at least one term"
            )));
        }
        if !mpc.rhs.is_finite() {
            return Err(FemrError::InvalidParameter(format!(
                "linear MPC {mi} rhs must be finite, got {}",
                mpc.rhs
            )));
        }
        let mut any_nonzero = false;
        for term in &mpc.terms {
            if !term.coeff.is_finite() {
                return Err(FemrError::InvalidParameter(format!(
                    "linear MPC {mi} contains non-finite coefficient {}",
                    term.coeff
                )));
            }
            if term.coeff != 0.0 {
                any_nonzero = true;
            }
            match term.dof {
                MpcDof::Node { node, component } => {
                    if node >= n_nodes {
                        return Err(FemrError::InvalidParameter(format!(
                            "linear MPC {mi} references node {node} >= {n_nodes}"
                        )));
                    }
                    if component >= 3 {
                        return Err(FemrError::InvalidParameter(format!(
                            "linear MPC {mi} node component {component} must be < 3"
                        )));
                    }
                }
                MpcDof::Pilot { pilot, component } => {
                    if pilot >= pilots.len() {
                        return Err(FemrError::InvalidParameter(format!(
                            "linear MPC {mi} references pilot {pilot} >= {}",
                            pilots.len()
                        )));
                    }
                    if component >= 6 {
                        return Err(FemrError::InvalidParameter(format!(
                            "linear MPC {mi} pilot component {component} must be < 6"
                        )));
                    }
                }
            }
        }
        if !any_nonzero {
            return Err(FemrError::InvalidParameter(format!(
                "linear MPC {mi} has all zero coefficients"
            )));
        }
    }
    Ok(())
}

/// Validates [`SurfaceTractionField`] inputs against mesh node bounds.
pub(crate) fn validate_traction_fields(
    n_nodes: usize,
    fields: &[SurfaceTractionField],
) -> Result<(), FemrError> {
    for (fi, field) in fields.iter().enumerate() {
        for &tri in &field.triangles {
            if tri.iter().any(|&n| n >= n_nodes) {
                return Err(FemrError::InvalidParameter(format!(
                    "surface traction field {fi} triangle references out-of-range node"
                )));
            }
        }
        match &field.field {
            TractionFieldKind::UniformNormal { pressure_pa } => {
                if !pressure_pa.is_finite() {
                    return Err(FemrError::InvalidParameter(format!(
                        "traction field {fi} pressure_pa must be finite"
                    )));
                }
            }
            TractionFieldKind::Hydrostatic {
                p0_pa,
                ref_point_m,
                fluid_density_kg_m3,
                gravity_m_s2,
                ..
            } => {
                if !p0_pa.is_finite()
                    || !ref_point_m.iter().all(|v| v.is_finite())
                    || !fluid_density_kg_m3.is_finite()
                    || *fluid_density_kg_m3 < 0.0
                    || !gravity_m_s2.iter().all(|v| v.is_finite())
                {
                    return Err(FemrError::InvalidParameter(format!(
                        "traction field {fi} hydrostatic parameters must be finite with density >= 0"
                    )));
                }
            }
            TractionFieldKind::Spatial { nodal_traction_pa } => {
                for (&ni, t) in nodal_traction_pa {
                    if ni >= n_nodes {
                        return Err(FemrError::InvalidParameter(format!(
                            "traction field {fi} spatial node {ni} >= {n_nodes}"
                        )));
                    }
                    if !t.iter().all(|v| v.is_finite()) {
                        return Err(FemrError::InvalidParameter(format!(
                            "traction field {fi} spatial traction at node {ni} is non-finite"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

fn check_dense_gram_spd(dim: usize, gram: &[f64]) -> Result<(), FemrError> {
    let diag_max = (0..dim).map(|i| gram[i * dim + i]).fold(0.0_f64, f64::max);
    if !diag_max.is_finite() || diag_max <= 0.0 {
        return Err(FemrError::InvalidParameter(
            "geometric rigid-body constraint matrix is zero".to_string(),
        ));
    }
    let mut l_mat = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        let mut s = gram[i * dim + i];
        for k in 0..i {
            let v = l_mat[i * dim + k];
            s -= v * v;
        }
        if !s.is_finite() || s <= 1e-10 * diag_max {
            return Err(FemrError::InvalidParameter(
                "supports leave a rigid-body or pilot mode unrestrained".to_string(),
            ));
        }
        l_mat[i * dim + i] = s.sqrt();
        for j in (i + 1)..dim {
            let mut off = gram[j * dim + i];
            for k in 0..i {
                off -= l_mat[j * dim + k] * l_mat[i * dim + k];
            }
            l_mat[j * dim + i] = off / l_mat[i * dim + i];
        }
    }
    Ok(())
}

fn add_gram_row(dim: usize, row: &[f64], gram: &mut [f64]) {
    for (r, &rr) in row.iter().enumerate() {
        if rr == 0.0 {
            continue;
        }
        let gram_row = &mut gram[r * dim..(r + 1) * dim];
        for (cell, &rc) in gram_row.iter_mut().zip(row.iter()) {
            *cell += rr * rc;
        }
    }
}

/// Validates global supports, local-frame supports, Winkler foundations, linear MPCs, and pilot
/// nodes against `mesh`, checking full rank-`(6 + 6 * n_pilots)` geometric stability.
pub fn check_tet_constraints(
    mesh: &TetMesh,
    supports: &[SolidSupport],
    local_supports: &[LocalSupport],
    winkler_supports: &[WinklerSupport],
    mpcs: &[LinearMpc],
    pilots: &[PilotNode],
) -> Result<(), FemrError> {
    mesh.validate_topology()?;
    let rotations = collect_nodal_rotations(mesh, supports, local_supports)?;
    validate_winkler_supports(mesh, winkler_supports)?;
    validate_mpcs_and_pilots(mesh.nodes.len(), mpcs, pilots)?;
    check_rigid_body_restraint_with_rotations(mesh, &rotations, winkler_supports, mpcs, pilots)
}

/// Checks full rank-6 geometric rigid-body restraint of supports using nodal coordinates.
pub(crate) fn check_rigid_body_restraint(
    mesh: &TetMesh,
    supports: &[SolidSupport],
) -> Result<(), FemrError> {
    check_tet_supports(mesh.nodes.len(), supports)?;
    let rotations = collect_nodal_rotations(mesh, supports, &[])?;
    check_rigid_body_restraint_with_rotations(mesh, &rotations, &[], &[], &[])
}

pub(crate) fn check_rigid_body_restraint_with_rotations(
    mesh: &TetMesh,
    rotations: &[NodalRotation],
    winkler_supports: &[WinklerSupport],
    mpcs: &[LinearMpc],
    pilots: &[PilotNode],
) -> Result<(), FemrError> {
    let mut centroid = [0.0_f64; 3];
    for &p in &mesh.nodes {
        centroid = add3(centroid, p);
    }
    let inv_n = (mesh.nodes.len() as f64).recip();
    centroid = scale3(centroid, inv_n);

    let mut char_len = 0.0_f64;
    for &p in &mesh.nodes {
        char_len = char_len.max(norm3(sub3(p, centroid)));
    }
    let inv_l = if char_len > 1e-12 {
        char_len.recip()
    } else {
        1.0
    };

    let dim = 6 + 6 * pilots.len();
    let mut gram = vec![0.0_f64; dim * dim];
    let mut row = vec![0.0_f64; dim];

    let push_solid_dir = |ni: usize, dir: [f64; 3], row: &mut [f64], gram: &mut [f64]| {
        row.fill(0.0);
        let p = scale3(sub3(mesh.nodes[ni], centroid), inv_l);
        let rot = cross3(p, dir);
        row[0..3].copy_from_slice(&dir);
        row[3..6].copy_from_slice(&rot);
        add_gram_row(dim, row, gram);
    };

    for (ni, rot) in rotations.iter().enumerate() {
        for d in 0..3 {
            if !rot.fixed[d] {
                continue;
            }
            let dir = [rot.q[0][d], rot.q[1][d], rot.q[2][d]];
            push_solid_dir(ni, dir, &mut row, &mut gram);
        }
    }

    for w in winkler_supports {
        if w.k_n_n_m3 <= 0.0 && w.k_t_n_m3 <= 0.0 {
            continue;
        }
        for &tri in &w.triangles {
            let e1 = sub3(mesh.nodes[tri[1]], mesh.nodes[tri[0]]);
            let e2 = sub3(mesh.nodes[tri[2]], mesh.nodes[tri[0]]);
            let n_vec = cross3(e1, e2);
            let n_norm = norm3(n_vec);
            if n_norm <= 1e-30 {
                continue;
            }
            let n_hat = scale3(n_vec, n_norm.recip());
            let [_, t1, t2] = triad_from_e0(n_hat);
            for &ni in &tri {
                if w.k_n_n_m3 > 0.0 {
                    push_solid_dir(ni, n_hat, &mut row, &mut gram);
                }
                if w.k_t_n_m3 > 0.0 {
                    push_solid_dir(ni, t1, &mut row, &mut gram);
                    push_solid_dir(ni, t2, &mut row, &mut gram);
                }
            }
        }
    }

    for (pi, pilot) in pilots.iter().enumerate() {
        for (d, &is_fixed) in pilot.fixed.iter().enumerate() {
            if is_fixed {
                row.fill(0.0);
                row[6 + 6 * pi + d] = 1.0;
                add_gram_row(dim, &row, &mut gram);
            }
        }
    }

    for mpc in mpcs {
        row.fill(0.0);
        for term in &mpc.terms {
            let c = term.coeff;
            match term.dof {
                MpcDof::Node { node, component } => {
                    let p = scale3(sub3(mesh.nodes[node], centroid), inv_l);
                    let mut dir = [0.0_f64; 3];
                    dir[component] = c;
                    let r_cross = cross3(p, dir);
                    row[component] += c;
                    row[3] += r_cross[0];
                    row[4] += r_cross[1];
                    row[5] += r_cross[2];
                }
                MpcDof::Pilot { pilot, component } => {
                    if component < 3 {
                        row[6 + 6 * pilot + component] += c;
                    } else {
                        // Scale pilot rotation by inv_l to match omega_scaled = L * omega.
                        row[6 + 6 * pilot + component] += c * inv_l;
                    }
                }
            }
        }
        let r_norm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        if r_norm > 1e-30 {
            let inv_r = r_norm.recip();
            for v in &mut row {
                *v *= inv_r;
            }
            add_gram_row(dim, &row, &mut gram);
        }
    }

    check_dense_gram_spd(dim, &gram)
}
