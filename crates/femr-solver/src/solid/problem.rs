//! Tetrahedral solid problem definitions, material assignment, mesh quality, and support
//! validation (including geometric rigid-body restraint checks).

use femr_core::{
    FemrError, FixedTemperature, SolidMaterial, SolidNodalLoad, SolidSupport, SurfaceConvection,
    SurfaceHeatFlux, SurfaceTraction, TetElements, TetMesh,
};
use femr_elements::{tet_min_scaled_jacobian, tet_signed_volume6, tet10_min_gauss_det_j};

use crate::solid::elasticity::ElementStiffness;
use crate::solid::vec3::{norm3, scale3, sub3};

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

/// Checks full rank-6 geometric rigid-body restraint of supports using nodal coordinates.
pub(crate) fn check_rigid_body_restraint(
    mesh: &TetMesh,
    supports: &[SolidSupport],
) -> Result<(), FemrError> {
    check_tet_supports(mesh.nodes.len(), supports)?;
    let (fixed, _) = collect_support_maps(mesh.nodes.len(), supports)?;

    let mut centroid = [0.0_f64; 3];
    for &p in &mesh.nodes {
        centroid[0] += p[0];
        centroid[1] += p[1];
        centroid[2] += p[2];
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

    // Gram matrix G = R^T R of restrained rigid-body rows in dimensionless centered coordinates.
    let mut gram = [[0.0_f64; 6]; 6];
    for (ni, flags) in fixed.iter().enumerate() {
        let p = scale3(sub3(mesh.nodes[ni], centroid), inv_l);
        for (d, &is_fixed) in flags.iter().enumerate() {
            if !is_fixed {
                continue;
            }
            let row = match d {
                0 => [1.0, 0.0, 0.0, 0.0, p[2], -p[1]],
                1 => [0.0, 1.0, 0.0, -p[2], 0.0, p[0]],
                _ => [0.0, 0.0, 1.0, p[1], -p[0], 0.0],
            };
            for (gram_row, &rr) in gram.iter_mut().zip(row.iter()) {
                for (cell, &rc) in gram_row.iter_mut().zip(row.iter()) {
                    *cell += rr * rc;
                }
            }
        }
    }

    let diag_max = (0..6).map(|i| gram[i][i]).fold(0.0_f64, f64::max);
    if diag_max <= 0.0 {
        return Err(FemrError::InvalidParameter(
            "geometric rigid-body constraint matrix is zero".to_string(),
        ));
    }
    let mut l_mat = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        let mut s = gram[i][i];
        for &k_val in l_mat[i].iter().take(i) {
            s -= k_val * k_val;
        }
        if s <= 1e-10 * diag_max {
            return Err(FemrError::InvalidParameter(
                "supports leave a collinear or planar rigid-body mode unrestrained".to_string(),
            ));
        }
        l_mat[i][i] = s.sqrt();
        for j in (i + 1)..6 {
            let mut off = gram[j][i];
            for (&ljk, &lik) in l_mat[j].iter().zip(l_mat[i].iter()).take(i) {
                off -= ljk * lik;
            }
            l_mat[j][i] = off / l_mat[i][i];
        }
    }
    Ok(())
}
