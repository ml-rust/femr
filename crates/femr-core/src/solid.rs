//! Tetrahedral continuum meshes, isotropic solid materials, and nodal boundary conditions and
//! loads for 3-DOF-per-node solid analysis in canonical SI units.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{FemrError, check_finite, check_non_negative, check_positive};
use crate::material::isotropic_elasticity_matrix;

/// Linear elastic isotropic solid material with thermal conductivity, in SI units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolidMaterial {
    /// Young's modulus `E` in Pa (`> 0`).
    pub elastic_modulus_pa: f64,
    /// Poisson's ratio `nu` (`-1 < nu < 0.5`).
    pub poisson_ratio: f64,
    /// Mass density in `kg/m^3` (`>= 0`).
    pub density_kg_m3: f64,
    /// Isotropic thermal conductivity `k` in `W/(m*K)` (`>= 0`; `> 0` for thermal analysis).
    pub thermal_conductivity_w_mk: f64,
}

impl SolidMaterial {
    /// Structural steel (`E = 210 GPa`, `nu = 0.3`, `rho = 7850 kg/m^3`, `k = 50 W/(m*K)`).
    #[must_use]
    pub const fn steel() -> Self {
        Self {
            elastic_modulus_pa: 210.0e9,
            poisson_ratio: 0.3,
            density_kg_m3: 7850.0,
            thermal_conductivity_w_mk: 50.0,
        }
    }

    /// Validates elastic, inertial, and thermal bounds.
    pub fn validate(&self) -> Result<(), FemrError> {
        check_positive(self.elastic_modulus_pa, "elastic_modulus_pa")?;
        check_finite(self.poisson_ratio, "poisson_ratio")?;
        if self.poisson_ratio <= -1.0 || self.poisson_ratio >= 0.5 {
            return Err(FemrError::InvalidParameter(format!(
                "poisson_ratio must lie in (-1, 0.5), got {}",
                self.poisson_ratio
            )));
        }
        check_non_negative(self.density_kg_m3, "density_kg_m3")?;
        check_non_negative(self.thermal_conductivity_w_mk, "thermal_conductivity_w_mk")?;
        Ok(())
    }

    /// Validates the material, then builds the `6x6` isotropic linear elasticity matrix `D`
    /// (Pa) in Voigt strain order `[eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx]`.
    ///
    /// Uses the same formula as [`crate::MaterialKind::elasticity_matrix`] for an isotropic
    /// material with the same `E` and `nu`.
    pub fn elasticity_matrix(&self) -> Result<[[f64; 6]; 6], FemrError> {
        self.validate()?;
        Ok(isotropic_elasticity_matrix(
            self.elastic_modulus_pa,
            self.poisson_ratio,
        ))
    }
}

/// Polynomial order of a tetrahedral mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TetOrder {
    /// Four-node linear tetrahedron.
    Tet4,
    /// Ten-node quadratic tetrahedron.
    Tet10,
}

/// Element connectivity of a tetrahedral mesh.
///
/// `Tet10` node ordering follows `C3D10`:
/// `[n0, n1, n2, n3, (0,1), (1,2), (2,0), (0,3), (1,3), (2,3)]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TetElements {
    /// Four-node linear tetrahedra.
    Tet4(Vec<[usize; 4]>),
    /// Ten-node quadratic tetrahedra (straight or curved midside nodes).
    Tet10(Vec<[usize; 10]>),
}

impl TetElements {
    /// Returns the number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Tet4(e) => e.len(),
            Self::Tet10(e) => e.len(),
        }
    }

    /// Returns `true` when there are no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the polynomial order.
    #[must_use]
    pub const fn order(&self) -> TetOrder {
        match self {
            Self::Tet4(_) => TetOrder::Tet4,
            Self::Tet10(_) => TetOrder::Tet10,
        }
    }

    /// Returns the node indices of element `index`, or `None` if out of range.
    #[must_use]
    pub fn element(&self, index: usize) -> Option<&[usize]> {
        match self {
            Self::Tet4(e) => e.get(index).map(|n| n.as_slice()),
            Self::Tet10(e) => e.get(index).map(|n| n.as_slice()),
        }
    }

    /// Returns the number of nodes per element (`4` or `10`).
    #[must_use]
    pub const fn nodes_per_element(&self) -> usize {
        match self {
            Self::Tet4(_) => 4,
            Self::Tet10(_) => 10,
        }
    }
}

/// Conforming tetrahedral continuum mesh with nodal coordinates in meters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TetMesh {
    /// Nodal coordinates `[x, y, z]` in meters.
    pub nodes: Vec<[f64; 3]>,
    /// Element connectivity referencing indices into `nodes`.
    pub elements: TetElements,
}

impl TetMesh {
    /// Creates a mesh and validates finite coordinates and in-range connectivity.
    pub fn new(nodes: Vec<[f64; 3]>, elements: TetElements) -> Result<Self, FemrError> {
        let mesh = Self { nodes, elements };
        mesh.validate_topology()?;
        Ok(mesh)
    }

    /// Returns the number of nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the number of elements.
    #[must_use]
    pub fn element_count(&self) -> usize {
        self.elements.len()
    }

    /// Returns the polynomial order.
    #[must_use]
    pub const fn order(&self) -> TetOrder {
        self.elements.order()
    }

    /// Checks that the mesh is non-empty, all coordinates are finite, and every element
    /// references existing nodes.
    pub fn validate_topology(&self) -> Result<(), FemrError> {
        if self.nodes.is_empty() || self.elements.is_empty() {
            return Err(FemrError::DegenerateGeometry(
                "tetrahedral mesh contains zero nodes or elements".to_string(),
            ));
        }
        for (ni, p) in self.nodes.iter().enumerate() {
            if !p.iter().all(|v| v.is_finite()) {
                return Err(FemrError::InvalidParameter(format!(
                    "tetrahedral mesh node {ni} has non-finite coordinates"
                )));
            }
        }
        let n_nodes = self.nodes.len();
        for ei in 0..self.elements.len() {
            let Some(elem) = self.elements.element(ei) else {
                continue;
            };
            if elem.iter().any(|&n| n >= n_nodes) {
                return Err(FemrError::InvalidParameter(format!(
                    "tetrahedral element {ei} references a node index >= {n_nodes}"
                )));
            }
        }
        Ok(())
    }

    /// Maps each sorted corner edge `(a, b)` to its `Tet10` midside node (empty for `Tet4`).
    #[must_use]
    pub fn edge_midside_lookup(&self) -> BTreeMap<(usize, usize), usize> {
        let mut map = BTreeMap::new();
        if let TetElements::Tet10(elements) = &self.elements {
            for e in elements {
                let pairs = [
                    (e[0], e[1], e[4]),
                    (e[1], e[2], e[5]),
                    (e[2], e[0], e[6]),
                    (e[0], e[3], e[7]),
                    (e[1], e[3], e[8]),
                    (e[2], e[3], e[9]),
                ];
                for (a, b, m) in pairs {
                    map.insert(sorted_edge_key(a, b), m);
                }
            }
        }
        map
    }
}

/// Returns the edge key `(min(a, b), max(a, b))`.
#[must_use]
pub const fn sorted_edge_key(a: usize, b: usize) -> (usize, usize) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Translational displacement support applied to a set of mesh node indices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolidSupport {
    /// Restrained mesh node indices.
    pub nodes: BTreeSet<usize>,
    /// Restrained translations along `[X, Y, Z]`.
    pub fixed: [bool; 3],
    /// Prescribed displacements `[ux, uy, uz]` in meters for restrained axes.
    pub prescribed_m: [f64; 3],
}

impl SolidSupport {
    /// Creates a fully clamped (`ux = uy = uz = 0`) support on `nodes`.
    #[must_use]
    pub fn clamped(nodes: BTreeSet<usize>) -> Self {
        Self {
            nodes,
            fixed: [true; 3],
            prescribed_m: [0.0; 3],
        }
    }
}

/// Concentrated nodal force applied to a single mesh node.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolidNodalLoad {
    /// Target mesh node index.
    pub node: usize,
    /// Global force components `[Fx, Fy, Fz]` in Newtons.
    pub force_n: [f64; 3],
}

/// Uniform surface traction integrated over boundary corner triangles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceTraction {
    /// Corner triangles `[n0, n1, n2]` on the loaded surface (`Tet10` midsides resolved from the mesh).
    pub triangles: Vec<[usize; 3]>,
    /// Traction vector `[tx, ty, tz]` in Pa.
    pub traction_pa: [f64; 3],
}

/// Prescribed nodal temperature boundary condition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FixedTemperature {
    /// Mesh node indices held at `temperature_k`.
    pub nodes: BTreeSet<usize>,
    /// Prescribed temperature in K.
    pub temperature_k: f64,
}

/// Uniform normal heat flux into the solid integrated over boundary corner triangles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceHeatFlux {
    /// Corner triangles `[n0, n1, n2]` receiving heat flux.
    pub triangles: Vec<[usize; 3]>,
    /// Heat flux into the solid in `W/m^2`.
    pub flux_w_m2: f64,
}

/// Convective (Robin) surface heat transfer `q_n = h (T_ambient - T)` into the solid, integrated
/// over boundary corner triangles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceConvection {
    /// Corner triangles `[n0, n1, n2]` on the convecting surface (`Tet10` midsides resolved
    /// from the mesh).
    pub triangles: Vec<[usize; 3]>,
    /// Film coefficient `h` in `W/(m^2*K)` (`>= 0`).
    pub film_coefficient_w_m2k: f64,
    /// Ambient fluid temperature in K.
    pub ambient_temperature_k: f64,
}

#[cfg(test)]
mod tests {
    use super::{SolidMaterial, TetElements, TetMesh, TetOrder, sorted_edge_key};
    use crate::error::FemrError;
    use crate::material::MaterialKind;

    #[test]
    fn solid_material_bounds_and_mesh_topology() -> Result<(), FemrError> {
        SolidMaterial::steel().validate()?;
        let bad = SolidMaterial {
            poisson_ratio: 0.5,
            ..SolidMaterial::steel()
        };
        assert!(bad.validate().is_err());

        let nodes = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mesh = TetMesh::new(nodes.clone(), TetElements::Tet4(vec![[0, 1, 2, 3]]))?;
        assert_eq!(mesh.order(), TetOrder::Tet4);
        assert_eq!(mesh.element_count(), 1);
        assert!(mesh.edge_midside_lookup().is_empty());
        assert!(TetMesh::new(nodes, TetElements::Tet4(vec![[0, 1, 2, 4]])).is_err());
        assert_eq!(sorted_edge_key(5, 2), (2, 5));
        Ok(())
    }

    #[test]
    fn solid_material_elasticity_matches_material_kind() -> Result<(), FemrError> {
        let steel = SolidMaterial::steel();
        let kind = MaterialKind::Isotropic {
            elastic_modulus_pa: steel.elastic_modulus_pa,
            poisson_ratio: steel.poisson_ratio,
            density_kg_m3: steel.density_kg_m3,
            thermal_coeff_per_k: 0.0,
        };
        assert_eq!(steel.elasticity_matrix()?, kind.elasticity_matrix()?);

        let bad = SolidMaterial {
            elastic_modulus_pa: -1.0,
            ..steel
        };
        assert!(bad.elasticity_matrix().is_err());
        Ok(())
    }
}
