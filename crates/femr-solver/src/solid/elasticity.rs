//! Linear elastic stiffness sources for tetrahedral assembly and stress recovery: isotropic
//! [`SolidMaterial`], orthotropic, and general anisotropic materials, and per-element
//! material-axis orientations.

use femr_core::{FemrError, SolidMaterial};
use femr_material::{
    AnisotropicMaterial, MaterialError, MaterialOrientation, Matrix6, OrthotropicMaterial,
};

use crate::solid::problem::TetMaterials;

/// Linear elastic material whose stiffness the tetrahedral static solver can assemble.
///
/// Implemented for [`SolidMaterial`] (isotropic), [`OrthotropicMaterial`] (material axes
/// aligned with the global axes), and [`AnisotropicMaterial`] (any rotated or general
/// anisotropic stiffness).
pub trait TetElasticity {
    /// Elasticity matrix `D` (Pa) in global axes, Voigt order `[xx, yy, zz, xy, yz, xz]` with
    /// engineering shear strains (`sigma = D * eps`).
    ///
    /// Implementations must validate their parameters and return a finite, symmetric,
    /// positive-definite matrix.
    fn elasticity_matrix_pa(&self) -> Result<Matrix6, FemrError>;
}

impl TetElasticity for SolidMaterial {
    fn elasticity_matrix_pa(&self) -> Result<Matrix6, FemrError> {
        self.elasticity_matrix()
    }
}

impl TetElasticity for OrthotropicMaterial {
    fn elasticity_matrix_pa(&self) -> Result<Matrix6, FemrError> {
        Ok(*self.stiffness_pa())
    }
}

impl TetElasticity for AnisotropicMaterial {
    fn elasticity_matrix_pa(&self) -> Result<Matrix6, FemrError> {
        Ok(*self.stiffness_pa())
    }
}

/// Material-axis orientation of the elements of a tetrahedral mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TetOrientations<'a> {
    /// One orientation for every element.
    Uniform(&'a MaterialOrientation),
    /// One orientation per element (`len == element_count`).
    PerElement(&'a [MaterialOrientation]),
}

impl<'a> TetOrientations<'a> {
    /// Validates the orientation count against `n_elements`.
    pub(crate) fn check(self, n_elements: usize) -> Result<Self, FemrError> {
        if let Self::PerElement(list) = self
            && list.len() != n_elements
        {
            return Err(FemrError::InvalidParameter(format!(
                "element orientation count ({}) must match element count ({n_elements})",
                list.len()
            )));
        }
        Ok(self)
    }

    /// Orientation of `element` (`< n_elements` after [`Self::check`]).
    #[inline]
    pub(crate) fn of(self, element: usize) -> Option<&'a MaterialOrientation> {
        match self {
            Self::Uniform(o) => Some(o),
            Self::PerElement(list) => list.get(element),
        }
    }
}

/// Source of the element elasticity matrices used by stiffness assembly and stress recovery.
///
/// Internal counterpart of the public [`TetElasticity`]: that trait describes one material,
/// this one is its resolved per-element lookup (validated once, indexed by element).
/// [`ResolvedMaterials`](crate::solid::problem::ResolvedMaterials) is the isotropic
/// implementation that also keeps the materials for thermal and plastic solvers.
pub(crate) trait ElementStiffness {
    /// Elasticity matrix of `element` (Pa).
    fn element_d(&self, element: usize) -> &Matrix6;
}

/// How [`ResolvedStiffness`] maps elements to its matrix table.
enum StiffnessIndex<'a> {
    /// Every element uses entry `0`.
    Shared,
    /// Element `e` uses entry `ids[e]`.
    Table(&'a [usize]),
    /// Element `e` uses entry `e`.
    PerElement,
}

/// Validated element elasticity matrices (one per material, or one per element).
pub(crate) struct ResolvedStiffness<'a> {
    d_mats: Vec<Matrix6>,
    index: StiffnessIndex<'a>,
}

impl ElementStiffness for ResolvedStiffness<'_> {
    #[inline]
    fn element_d(&self, element: usize) -> &Matrix6 {
        match self.index {
            StiffnessIndex::Shared => &self.d_mats[0],
            StiffnessIndex::Table(ids) => &self.d_mats[ids[element]],
            StiffnessIndex::PerElement => &self.d_mats[element],
        }
    }
}

impl<'a, M: TetElasticity> TetMaterials<'a, M> {
    /// Validates the assignment and evaluates each material's elasticity matrix once.
    pub(crate) fn resolve_stiffness(
        self,
        n_elements: usize,
    ) -> Result<ResolvedStiffness<'a>, FemrError> {
        let (materials, ids) = self.table(n_elements)?;
        let d_mats = materials
            .iter()
            .map(TetElasticity::elasticity_matrix_pa)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ResolvedStiffness {
            d_mats,
            index: ids.map_or(StiffnessIndex::Shared, StiffnessIndex::Table),
        })
    }
}

impl<'a> TetMaterials<'a, OrthotropicMaterial> {
    /// Rotates each material-axis stiffness to global axes with `orientations` (validated
    /// against `n_elements`): one matrix per material for a uniform orientation, one per
    /// element otherwise.
    pub(crate) fn resolve_oriented(
        self,
        orientations: TetOrientations<'_>,
        n_elements: usize,
    ) -> Result<ResolvedStiffness<'a>, FemrError> {
        let orientations = orientations.check(n_elements)?;
        let (materials, ids) = self.table(n_elements)?;
        match orientations {
            TetOrientations::Uniform(o) => Ok(ResolvedStiffness {
                d_mats: materials
                    .iter()
                    .map(|m| m.rotated_stiffness_pa(o))
                    .collect(),
                index: ids.map_or(StiffnessIndex::Shared, StiffnessIndex::Table),
            }),
            TetOrientations::PerElement(list) => {
                let mut d_mats = Vec::with_capacity(n_elements);
                for (ei, o) in list.iter().enumerate() {
                    let mi = ids.map_or(Some(0), |ids| ids.get(ei).copied());
                    let Some(m) = mi.and_then(|mi| materials.get(mi)) else {
                        return Err(FemrError::InvalidParameter(format!(
                            "element {ei} has no material"
                        )));
                    };
                    d_mats.push(m.rotated_stiffness_pa(o));
                }
                Ok(ResolvedStiffness {
                    d_mats,
                    index: StiffnessIndex::PerElement,
                })
            }
        }
    }
}

/// Maps a material-point error to [`FemrError`], keeping wrapped core errors intact.
pub(crate) fn material_error(err: MaterialError) -> FemrError {
    match err {
        MaterialError::Core(inner) => inner,
        other => FemrError::InvalidParameter(other.to_string()),
    }
}
