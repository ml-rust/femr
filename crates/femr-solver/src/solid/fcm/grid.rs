//! Finite cell method configuration, boundary conditions, cell classes, and the uniform Cartesian
//! background grid of trilinear `Hex8` cells.

use femr_core::FemrError;
use numr::dtype::DType;

/// Configuration of the finite cell method solver [`super::solve_fcm_static`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FcmConfig {
    /// Background cell count along global `X` (`>= 1`).
    pub nx: usize,
    /// Background cell count along global `Y` (`>= 1`).
    pub ny: usize,
    /// Background cell count along global `Z` (`>= 1`).
    pub nz: usize,
    /// Stiffness factor of void material, `0 < alpha_void < 1`. Cells and sub-cells outside the
    /// domain keep `alpha_void` times the solid stiffness so the grid system stays non-singular.
    pub alpha_void: f64,
    /// Octree subdivision depth for cut-cell integration (`0..=4`). Depth `0` integrates a cut
    /// cell as one box scaled by its centre test.
    pub subcell_depth: u8,
    /// Floating-point precision of the linear solve on the runtime: `F64` (default), or `F32`
    /// for previews where the runtime computes it. Assembly and post-processing stay in `f64`.
    pub dtype: DType,
}

impl Default for FcmConfig {
    /// `8 x 4 x 4` cells, `alpha_void = 1e-6`, `subcell_depth = 2`, `dtype = F64`.
    fn default() -> Self {
        Self {
            nx: 8,
            ny: 4,
            nz: 4,
            alpha_void: 1e-6,
            subcell_depth: 2,
            dtype: DType::F64,
        }
    }
}

impl FcmConfig {
    /// Rejects a zero cell count, `alpha_void` outside `(0, 1)`, and `subcell_depth > 4`.
    ///
    /// `dtype` depends on the runtime and is checked by [`super::solve_fcm_static`].
    pub fn validate(&self) -> Result<(), FemrError> {
        if self.nx == 0 || self.ny == 0 || self.nz == 0 {
            return Err(FemrError::InvalidParameter(
                "FcmConfig grid counts (nx, ny, nz) must all be >= 1".to_string(),
            ));
        }
        if !self.alpha_void.is_finite() || self.alpha_void <= 0.0 || self.alpha_void >= 1.0 {
            return Err(FemrError::InvalidParameter(format!(
                "FcmConfig alpha_void must lie in (0, 1), got {}",
                self.alpha_void
            )));
        }
        if self.subcell_depth > 4 {
            return Err(FemrError::InvalidParameter(format!(
                "FcmConfig subcell_depth must be <= 4, got {}",
                self.subcell_depth
            )));
        }
        Ok(())
    }
}

/// Support or load applied to the finite cell grid in global coordinates (m, N, Pa).
///
/// Box selections are inclusive and widened by `1e-6` of the smallest cell edge.
#[derive(Debug, Clone, PartialEq)]
pub enum FcmBoundaryCondition {
    /// Restrains the flagged displacement components of every grid node inside the box, active
    /// or void, to `prescribed_m`.
    DirichletBox {
        /// Minimum `[x, y, z]` corner of the selection box in m.
        min_m: [f64; 3],
        /// Maximum `[x, y, z]` corner of the selection box in m.
        max_m: [f64; 3],
        /// Restrained components along `[X, Y, Z]`.
        fix: [bool; 3],
        /// Prescribed displacements `[ux, uy, uz]` in m for restrained components.
        prescribed_m: [f64; 3],
    },
    /// Splits `total_force_n` equally over the active grid nodes inside the box, or over all grid
    /// nodes inside the box when none of them is active. No node inside the box is an error.
    ForceBox {
        /// Minimum `[x, y, z]` corner of the load box in m.
        min_m: [f64; 3],
        /// Maximum `[x, y, z]` corner of the load box in m.
        max_m: [f64; 3],
        /// Total force `[Fx, Fy, Fz]` in N.
        total_force_n: [f64; 3],
    },
    /// Applies a uniform traction through surface quadrature points supplied by the caller.
    ///
    /// Each point adds `weights_m2[i] * N_a * traction_pa` to the 8 nodes `a` of the cell that
    /// contains it, with `N_a` the trilinear shape functions. Points outside the grid are moved
    /// into the nearest boundary cell and their natural coordinates are clamped to `[-1, 1]`.
    TractionPoints {
        /// Quadrature points `[x, y, z]` on the loaded surface in m.
        points_m: Vec<[f64; 3]>,
        /// Quadrature weights (surface area per point) in `m^2`, one per point, each `>= 0`.
        weights_m2: Vec<f64>,
        /// Uniform traction `[tx, ty, tz]` in Pa.
        traction_pa: [f64; 3],
    },
}

impl FcmBoundaryCondition {
    /// Rejects non-finite coordinates, values, or weights, negative weights, and a point/weight
    /// count mismatch.
    pub(crate) fn validate(&self) -> Result<(), FemrError> {
        match self {
            Self::DirichletBox {
                min_m,
                max_m,
                prescribed_m,
                ..
            } => {
                check_finite3(min_m, "DirichletBox min_m")?;
                check_finite3(max_m, "DirichletBox max_m")?;
                check_finite3(prescribed_m, "DirichletBox prescribed_m")
            }
            Self::ForceBox {
                min_m,
                max_m,
                total_force_n,
            } => {
                check_finite3(min_m, "ForceBox min_m")?;
                check_finite3(max_m, "ForceBox max_m")?;
                check_finite3(total_force_n, "ForceBox total_force_n")
            }
            Self::TractionPoints {
                points_m,
                weights_m2,
                traction_pa,
            } => {
                check_finite3(traction_pa, "TractionPoints traction_pa")?;
                if points_m.len() != weights_m2.len() {
                    return Err(FemrError::InvalidParameter(format!(
                        "TractionPoints has {} points but {} weights",
                        points_m.len(),
                        weights_m2.len()
                    )));
                }
                for p in points_m {
                    check_finite3(p, "TractionPoints point")?;
                }
                if let Some(w) = weights_m2.iter().find(|w| !(w.is_finite() && **w >= 0.0)) {
                    return Err(FemrError::InvalidParameter(format!(
                        "TractionPoints weights must be finite and >= 0, got {w}"
                    )));
                }
                Ok(())
            }
        }
    }
}

fn check_finite3(v: &[f64; 3], field: &str) -> Result<(), FemrError> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(FemrError::InvalidParameter(format!(
            "{field} must be finite, got {v:?}"
        )))
    }
}

/// Classification of a background cell against the domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FcmCellClass {
    /// All nine probes (centre and eight corners of `[-0.85, 0.85]^3`) lie inside the domain.
    Inside,
    /// Some probes lie inside and some outside; integrated by octree sub-cells.
    Cut,
    /// No probe lies inside; carries `alpha_void` times the solid stiffness.
    Outside,
}

/// Uniform Cartesian grid of `nx x ny x nz` box cells spanning the bounds.
///
/// Nodes are numbered `iz * (nx+1)(ny+1) + iy * (nx+1) + ix`; cells `iz * nx ny + iy nx + ix`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FcmGrid {
    /// Minimum corner of the grid in m.
    pub(crate) origin: [f64; 3],
    /// Cell edge lengths `[dx, dy, dz]` in m.
    pub(crate) cell_dims: [f64; 3],
    /// Cell counts `[nx, ny, nz]`.
    pub(crate) counts: [usize; 3],
    /// Total node count `(nx+1)(ny+1)(nz+1)`.
    pub(crate) n_nodes: usize,
    /// Total DOF count `3 * n_nodes`.
    pub(crate) n_dof: usize,
    /// Total cell count `nx ny nz`.
    pub(crate) n_cells: usize,
}

impl FcmGrid {
    /// Builds the grid over `bounds_m = (min, max)`, rejecting non-finite or degenerate bounds and
    /// node or DOF counts that overflow `usize`. `config` must already be validated.
    pub(crate) fn new(
        bounds_m: ([f64; 3], [f64; 3]),
        config: &FcmConfig,
    ) -> Result<Self, FemrError> {
        let (bmin, bmax) = bounds_m;
        check_finite3(&bmin, "FCM bounds minimum")?;
        check_finite3(&bmax, "FCM bounds maximum")?;
        let lx = bmax[0] - bmin[0];
        let ly = bmax[1] - bmin[1];
        let lz = bmax[2] - bmin[2];
        if !(lx > 0.0 && ly > 0.0 && lz > 0.0 && lx.is_finite() && ly.is_finite() && lz.is_finite())
        {
            return Err(FemrError::DegenerateGeometry(format!(
                "FCM bounding box is degenerate: min {bmin:?}, max {bmax:?}"
            )));
        }
        let counts = [config.nx, config.ny, config.nz];
        let overflow = || FemrError::InvalidParameter("FCM grid size overflows usize".to_string());
        let n_nodes = counts
            .iter()
            .try_fold(1_usize, |acc, &n| {
                n.checked_add(1).and_then(|m| acc.checked_mul(m))
            })
            .ok_or_else(overflow)?;
        let n_dof = n_nodes.checked_mul(3).ok_or_else(overflow)?;
        let n_cells = counts
            .iter()
            .try_fold(1_usize, |acc, &n| acc.checked_mul(n))
            .ok_or_else(overflow)?;
        Ok(Self {
            origin: bmin,
            cell_dims: [
                lx / (config.nx as f64),
                ly / (config.ny as f64),
                lz / (config.nz as f64),
            ],
            counts,
            n_nodes,
            n_dof,
            n_cells,
        })
    }

    /// Global node index of grid node `(ix, iy, iz)`.
    #[inline]
    pub(crate) fn node_id(&self, ix: usize, iy: usize, iz: usize) -> usize {
        let stride_y = self.counts[0] + 1;
        let stride_z = stride_y * (self.counts[1] + 1);
        iz * stride_z + iy * stride_y + ix
    }

    /// Node coordinates in m, `x = origin + ix * dx` per axis, in node-index order.
    pub(crate) fn node_coords(&self) -> Vec<[f64; 3]> {
        let [nx, ny, nz] = self.counts;
        let [dx, dy, dz] = self.cell_dims;
        let mut nodes = Vec::with_capacity(self.n_nodes);
        for iz in 0..=nz {
            let z = self.origin[2] + (iz as f64) * dz;
            for iy in 0..=ny {
                let y = self.origin[1] + (iy as f64) * dy;
                for ix in 0..=nx {
                    let x = self.origin[0] + (ix as f64) * dx;
                    nodes.push([x, y, z]);
                }
            }
        }
        nodes
    }

    /// Minimum corner of cell `(ix, iy, iz)` in m.
    #[inline]
    pub(crate) fn cell_origin(&self, ix: usize, iy: usize, iz: usize) -> [f64; 3] {
        [
            self.origin[0] + (ix as f64) * self.cell_dims[0],
            self.origin[1] + (iy as f64) * self.cell_dims[1],
            self.origin[2] + (iz as f64) * self.cell_dims[2],
        ]
    }

    /// Node indices of cell `(ix, iy, iz)` in `Hex8` order (bottom face counter-clockwise, then
    /// top face).
    pub(crate) fn cell_conn(&self, ix: usize, iy: usize, iz: usize) -> [usize; 8] {
        [
            self.node_id(ix, iy, iz),
            self.node_id(ix + 1, iy, iz),
            self.node_id(ix + 1, iy + 1, iz),
            self.node_id(ix, iy + 1, iz),
            self.node_id(ix, iy, iz + 1),
            self.node_id(ix + 1, iy, iz + 1),
            self.node_id(ix + 1, iy + 1, iz + 1),
            self.node_id(ix, iy + 1, iz + 1),
        ]
    }

    /// Node indices (`Hex8` order) of the cell containing `q` and the natural coordinates of `q` in
    /// that cell. A `q` outside the grid selects the nearest boundary cell, and each natural
    /// coordinate is clamped to `[-1, 1]`, so the result never extrapolates. `q` must be finite.
    pub(crate) fn locate(&self, q: [f64; 3]) -> ([usize; 8], [f64; 3]) {
        let mut idx = [0_usize; 3];
        let mut rst = [0.0_f64; 3];
        for (axis, (i_slot, r_slot)) in idx.iter_mut().zip(rst.iter_mut()).enumerate() {
            let d = self.cell_dims[axis];
            let lo = self.origin[axis];
            let max_cell = self.counts[axis] as isize - 1;
            let i = (((q[axis] - lo) / d).floor() as isize).clamp(0, max_cell) as usize;
            let local = 2.0 * ((q[axis] - (lo + (i as f64) * d)) / d) - 1.0;
            *i_slot = i;
            *r_slot = local.clamp(-1.0, 1.0);
        }
        (self.cell_conn(idx[0], idx[1], idx[2]), rst)
    }

    /// Inclusive box-selection tolerance in m: `1e-6` of the smallest cell edge.
    pub(crate) fn box_tol(&self) -> f64 {
        1e-6 * self.cell_dims[0]
            .min(self.cell_dims[1])
            .min(self.cell_dims[2])
    }
}

/// `true` when `p` lies in the box `[min_m - tol, max_m + tol]` on every axis.
#[inline]
pub(crate) fn point_in_box(p: [f64; 3], min_m: [f64; 3], max_m: [f64; 3], tol: f64) -> bool {
    p[0] >= min_m[0] - tol
        && p[0] <= max_m[0] + tol
        && p[1] >= min_m[1] - tol
        && p[1] <= max_m[1] + tol
        && p[2] >= min_m[2] - tol
        && p[2] <= max_m[2] + tol
}

#[cfg(test)]
mod tests {
    use femr_core::FemrError;

    use super::{FcmBoundaryCondition, FcmConfig, FcmGrid};

    #[test]
    fn grid_numbering_and_locate_match_cell_layout() -> Result<(), FemrError> {
        let config = FcmConfig {
            nx: 3,
            ny: 2,
            nz: 1,
            ..FcmConfig::default()
        };
        let grid = FcmGrid::new(([0.0, 0.0, 0.0], [3.0, 1.0, 0.5]), &config)?;
        assert_eq!(grid.n_nodes, 4 * 3 * 2);
        assert_eq!(grid.n_cells, 6);
        let nodes = grid.node_coords();
        assert_eq!(nodes.len(), grid.n_nodes);
        let conn = grid.cell_conn(1, 1, 0);
        assert_eq!(nodes[conn[0]], [1.0, 0.5, 0.0]);
        assert_eq!(nodes[conn[6]], [2.0, 1.0, 0.5]);

        let (located, rst) = grid.locate([1.25, 0.75, 0.25]);
        assert_eq!(located, conn);
        assert!((rst[0] + 0.5).abs() < 1e-12);
        assert!(rst[1].abs() < 1e-12 && rst[2].abs() < 1e-12);

        let (clamped, rst_out) = grid.locate([-1.0, 5.0, 0.25]);
        assert_eq!(clamped, grid.cell_conn(0, 1, 0));
        assert_eq!([rst_out[0], rst_out[1]], [-1.0, 1.0]);
        Ok(())
    }

    #[test]
    fn config_and_bounds_validation_rejects_bad_input() {
        let bad = [
            FcmConfig {
                nx: 0,
                ..FcmConfig::default()
            },
            FcmConfig {
                alpha_void: 1.0,
                ..FcmConfig::default()
            },
            FcmConfig {
                alpha_void: f64::NAN,
                ..FcmConfig::default()
            },
            FcmConfig {
                subcell_depth: 5,
                ..FcmConfig::default()
            },
        ];
        for cfg in bad {
            assert!(matches!(
                cfg.validate(),
                Err(FemrError::InvalidParameter(_))
            ));
        }
        let cfg = FcmConfig::default();
        assert!(matches!(
            FcmGrid::new(([0.0; 3], [1.0, 0.0, 1.0]), &cfg),
            Err(FemrError::DegenerateGeometry(_))
        ));
        let mismatch = FcmBoundaryCondition::TractionPoints {
            points_m: vec![[0.0; 3]],
            weights_m2: vec![],
            traction_pa: [1.0, 0.0, 0.0],
        };
        assert!(matches!(
            mismatch.validate(),
            Err(FemrError::InvalidParameter(_))
        ));
    }
}
