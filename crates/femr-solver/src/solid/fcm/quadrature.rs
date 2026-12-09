//! Finite cell classification by point probes and recursive octree sub-cell integration of cut
//! cells.

use femr_core::InsideOracle;
use femr_elements::hex8_box_stiffness_subdomain;

use super::grid::FcmCellClass;

/// `24x24` cell stiffness block.
pub(crate) type CellMatrix = [[f64; 24]; 24];

/// Probe offsets in natural coordinates: the corners of `[-0.85, 0.85]^3` stay strictly inside
/// the cell so probes never graze its faces.
const PROBES: [f64; 2] = [-0.85, 0.85];

/// Fixed inputs shared by every cell of one grid.
pub(crate) struct CellIntegrator<'a, O: InsideOracle + ?Sized> {
    /// Domain membership oracle.
    pub(crate) oracle: &'a O,
    /// Cell edge lengths `[dx, dy, dz]` in m.
    pub(crate) dims: [f64; 3],
    /// Constitutive matrix in Pa.
    pub(crate) d: &'a [[f64; 6]; 6],
    /// Full-cell stiffness `hex8_box_stiffness_subdomain(dims, d, [-1,1]^3)`.
    pub(crate) ke_full: &'a CellMatrix,
    /// Void stiffness factor.
    pub(crate) alpha_void: f64,
    /// Maximum octree depth for cut cells.
    pub(crate) max_depth: u8,
}

impl<O: InsideOracle + ?Sized> CellIntegrator<'_, O> {
    /// Classifies the cell with minimum corner `origin` by its centre and the eight corners of
    /// `[-0.85, 0.85]^3`, and returns its class and stiffness: the full stiffness when every probe
    /// is inside, `alpha_void` times it when none is, and the octree integral otherwise.
    pub(crate) fn classify_and_integrate(&self, origin: [f64; 3]) -> (FcmCellClass, CellMatrix) {
        let dims = self.dims;
        let mut inside_cnt = 0usize;
        let mut total_cnt = 0usize;

        let center = [
            origin[0] + 0.5 * dims[0],
            origin[1] + 0.5 * dims[1],
            origin[2] + 0.5 * dims[2],
        ];
        if self.oracle.contains(center) {
            inside_cnt += 1;
        }
        total_cnt += 1;

        for &rz in &PROBES {
            for &ry in &PROBES {
                for &rx in &PROBES {
                    let p = [
                        origin[0] + 0.5 * (1.0 + rx) * dims[0],
                        origin[1] + 0.5 * (1.0 + ry) * dims[1],
                        origin[2] + 0.5 * (1.0 + rz) * dims[2],
                    ];
                    if self.oracle.contains(p) {
                        inside_cnt += 1;
                    }
                    total_cnt += 1;
                }
            }
        }

        if inside_cnt == total_cnt {
            return (FcmCellClass::Inside, *self.ke_full);
        }
        if inside_cnt == 0 {
            let mut ke_void = *self.ke_full;
            for v in ke_void.iter_mut().flatten() {
                *v *= self.alpha_void;
            }
            return (FcmCellClass::Outside, ke_void);
        }

        let mut ke_cut = [[0.0_f64; 24]; 24];
        let full = [-1.0, 1.0];
        self.integrate_subcell(origin, 0, full, full, full, &mut ke_cut);
        (FcmCellClass::Cut, ke_cut)
    }

    /// Adds the stiffness of natural sub-box `rb x sb x tb` of the cell at `origin` to `ke_out`.
    ///
    /// At `max_depth` the sub-box is scaled by its centre test. Above it, the sub-box is scaled
    /// as a whole when the centres of its eight children agree, and split into the eight
    /// children otherwise.
    fn integrate_subcell(
        &self,
        origin: [f64; 3],
        depth: u8,
        rb: [f64; 2],
        sb: [f64; 2],
        tb: [f64; 2],
        ke_out: &mut CellMatrix,
    ) {
        let dims = self.dims;
        let rc = 0.5 * (rb[0] + rb[1]);
        let sc = 0.5 * (sb[0] + sb[1]);
        let tc = 0.5 * (tb[0] + tb[1]);

        if depth >= self.max_depth {
            let sub_center = [
                origin[0] + 0.5 * (1.0 + rc) * dims[0],
                origin[1] + 0.5 * (1.0 + sc) * dims[1],
                origin[2] + 0.5 * (1.0 + tc) * dims[2],
            ];
            let scale = if self.oracle.contains(sub_center) {
                1.0
            } else {
                self.alpha_void
            };
            self.add_scaled_subbox(rb, sb, tb, scale, ke_out);
            return;
        }

        let r_halves = [[rb[0], rc], [rc, rb[1]]];
        let s_halves = [[sb[0], sc], [sc, sb[1]]];
        let t_halves = [[tb[0], tc], [tc, tb[1]]];
        let mut sub_inside = 0usize;
        for t_sub in &t_halves {
            for s_sub in &s_halves {
                for r_sub in &r_halves {
                    let c = [
                        origin[0] + 0.25 * (2.0 + r_sub[0] + r_sub[1]) * dims[0],
                        origin[1] + 0.25 * (2.0 + s_sub[0] + s_sub[1]) * dims[1],
                        origin[2] + 0.25 * (2.0 + t_sub[0] + t_sub[1]) * dims[2],
                    ];
                    if self.oracle.contains(c) {
                        sub_inside += 1;
                    }
                }
            }
        }

        if sub_inside == 8 || sub_inside == 0 {
            let scale = if sub_inside == 8 {
                1.0
            } else {
                self.alpha_void
            };
            self.add_scaled_subbox(rb, sb, tb, scale, ke_out);
            return;
        }

        for &t_sub in &t_halves {
            for &s_sub in &s_halves {
                for &r_sub in &r_halves {
                    self.integrate_subcell(origin, depth + 1, r_sub, s_sub, t_sub, ke_out);
                }
            }
        }
    }

    fn add_scaled_subbox(
        &self,
        rb: [f64; 2],
        sb: [f64; 2],
        tb: [f64; 2],
        scale: f64,
        ke_out: &mut CellMatrix,
    ) {
        let ke_sub = hex8_box_stiffness_subdomain(self.dims, self.d, rb, sb, tb);
        for (dst, &val) in ke_out.iter_mut().flatten().zip(ke_sub.iter().flatten()) {
            *dst += scale * val;
        }
    }
}

#[cfg(test)]
mod tests {
    use femr_core::{FemrError, SolidMaterial};
    use femr_elements::hex8_box_stiffness_subdomain;

    use super::{CellIntegrator, CellMatrix};
    use crate::solid::fcm::grid::FcmCellClass;

    const DIMS: [f64; 3] = [0.2, 0.1, 0.1];
    const ALPHA: f64 = 1e-6;

    fn max_rel_diff(a: &CellMatrix, b: &CellMatrix) -> f64 {
        let scale = b.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
        let diff = a
            .iter()
            .flatten()
            .zip(b.iter().flatten())
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        diff / scale
    }

    /// `(class, cell stiffness, full-cell stiffness, D)` of one integrated test cell.
    type Integrated = (FcmCellClass, CellMatrix, CellMatrix, [[f64; 6]; 6]);

    fn integrate(
        oracle: &(dyn Fn([f64; 3]) -> bool + Sync),
        depth: u8,
    ) -> Result<Integrated, FemrError> {
        let d = SolidMaterial::steel().elasticity_matrix()?;
        let full = [-1.0, 1.0];
        let ke_full = hex8_box_stiffness_subdomain(DIMS, &d, full, full, full);
        let wrapped = |p: [f64; 3]| oracle(p);
        let integrator = CellIntegrator {
            oracle: &wrapped,
            dims: DIMS,
            d: &d,
            ke_full: &ke_full,
            alpha_void: ALPHA,
            max_depth: depth,
        };
        let (class, ke) = integrator.classify_and_integrate([0.0; 3]);
        Ok((class, ke, ke_full, d))
    }

    #[test]
    fn inside_and_outside_cells_use_scaled_full_stiffness() -> Result<(), FemrError> {
        let (class, ke, ke_full, _) = integrate(&|_| true, 2)?;
        assert_eq!(class, FcmCellClass::Inside);
        assert_eq!(ke, ke_full);

        let (class, ke, ke_full, _) = integrate(&|_| false, 2)?;
        assert_eq!(class, FcmCellClass::Outside);
        for (v, f) in ke.iter().flatten().zip(ke_full.iter().flatten()) {
            assert_eq!(*v, f * ALPHA);
        }
        Ok(())
    }

    #[test]
    fn mid_plane_cut_integrates_solid_half_and_void_half() -> Result<(), FemrError> {
        // Inside for x < dx/2: the cell's mid-plane. The root's eight child centres split 4/4,
        // so the root recurses once; each half-cell child then agrees and exits early.
        let half_x = 0.5 * DIMS[0];
        for depth in 1..=4 {
            let (class, ke, _, d) = integrate(&|p| p[0] < half_x, depth)?;
            assert_eq!(class, FcmCellClass::Cut);
            let solid =
                hex8_box_stiffness_subdomain(DIMS, &d, [-1.0, 0.0], [-1.0, 1.0], [-1.0, 1.0]);
            let void = hex8_box_stiffness_subdomain(DIMS, &d, [0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]);
            let mut expected = solid;
            for (e, v) in expected.iter_mut().flatten().zip(void.iter().flatten()) {
                *e += ALPHA * v;
            }
            let rel = max_rel_diff(&ke, &expected);
            assert!(rel <= 1e-12, "depth {depth}: rel diff {rel:e}");
        }
        Ok(())
    }

    #[test]
    fn depth_zero_cut_cell_uses_centre_test() -> Result<(), FemrError> {
        // Centre inside (x < 0.6 dx), but the +x probes are outside: cut, weighted by the centre.
        let edge = 0.6 * DIMS[0];
        let (class, ke, ke_full, _) = integrate(&|p| p[0] < edge, 0)?;
        assert_eq!(class, FcmCellClass::Cut);
        assert_eq!(ke, ke_full);
        Ok(())
    }
}
