//! 8-node trilinear isoparametric hexahedral (`Hex8`) 3D continuum solid element in SI units.
//!
//! Each node carries three translational DOFs in canonical order `[ux, uy, uz]`.
//! Stiffness and consistent mass matrices use `2x2x2` Gauss-Legendre integration with
//! strict positivity validation of the `3x3` Jacobian determinant at every quadrature point.

use femr_core::{FemrError, Material};

use crate::math::{
    GEOM_LEN_TOL, check_coords_finite, check_non_negative, det3, dot3, gauss_points_2, inv3, sub3,
    symmetrize_from_upper,
};

const NAT_HEX: [(f64, f64, f64); 8] = [
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
];

/// Builds the exact `6x6` 3D linear elasticity constitutive matrix `D` (`Pa`) in Voigt strain
/// order `[eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx]`.
///
/// Validates the material and delegates to [`femr_core::MaterialKind::elasticity_matrix`].
pub fn hex8_elasticity_matrix(material: &Material) -> Result<[[f64; 6]; 6], FemrError> {
    material.kind.elasticity_matrix()
}

/// Integrates the volume (`m^3`) of an 8-node hexahedron via `2x2x2` Gauss-Legendre quadrature,
/// rejecting inverted or degenerate geometries where `det(J) <= 0`.
pub fn hex8_volume(coords: [[f64; 3]; 8]) -> Result<f64, FemrError> {
    check_coords_finite(&coords, "hex8 node coordinates")?;
    let vol_scale = hex8_volume_scale(&coords)?;
    let gp = gauss_points_2();

    let mut volume = 0.0_f64;
    for &xi in &gp {
        for &eta in &gp {
            for &zeta in &gp {
                let (det_j, _, _) = hex8_shape_derivatives(&coords, [xi, eta, zeta], vol_scale)?;
                volume += det_j;
            }
        }
    }
    Ok(volume)
}

/// Computes the `24x24` stiffness matrix for an 8-node hexahedral 3D solid element via
/// `2x2x2` Gauss-Legendre integration.
///
/// Rejects inverted, coplanar, or degenerate hexahedra with [`FemrError::DegenerateGeometry`].
pub fn hex8_stiffness(
    coords: [[f64; 3]; 8],
    material: &Material,
) -> Result<[[f64; 24]; 24], FemrError> {
    check_coords_finite(&coords, "hex8 node coordinates")?;
    let d = hex8_elasticity_matrix(material)?;
    let vol_scale = hex8_volume_scale(&coords)?;
    let gp = gauss_points_2();

    let mut k = [[0.0_f64; 24]; 24];
    for &xi in &gp {
        for &eta in &gp {
            for &zeta in &gp {
                let (det_j, _, grad) = hex8_shape_derivatives(&coords, [xi, eta, zeta], vol_scale)?;
                let b = hex8_b_matrix(&grad);
                let db = mul_6x24(&d, &b);
                for i in 0..24 {
                    for j in i..24 {
                        let mut sum = 0.0_f64;
                        for r in 0..6 {
                            sum += b[r][i] * db[r][j];
                        }
                        k[i][j] += sum * det_j;
                    }
                }
            }
        }
    }

    symmetrize_from_upper(&mut k);
    Ok(k)
}

/// Computes the `24x24` stiffness matrix for an 8-node hexahedral 3D solid element using
/// the Hughes (1980) `B-bar` volumetric-deviatoric split (`2x2x2` Gauss-Legendre integration).
///
/// Replaces the pointwise volumetric strain-displacement operator `B_vol(xi, eta, zeta)` with
/// its volume-averaged counterpart `B_bar_vol = (1 / V) * int B_vol dV`, eliminating volumetric
/// locking in nearly incompressible bending (`nu -> 0.5`) while preserving exact constant-strain
/// patch tests, all six rigid-body modes, and full rank (`18`) with no hourglass modes.
///
/// Rejects inverted, coplanar, or degenerate hexahedra with [`FemrError::DegenerateGeometry`].
pub fn hex8_stiffness_bbar(
    coords: [[f64; 3]; 8],
    material: &Material,
) -> Result<[[f64; 24]; 24], FemrError> {
    check_coords_finite(&coords, "hex8 node coordinates")?;
    let d = hex8_elasticity_matrix(material)?;
    let vol_scale = hex8_volume_scale(&coords)?;
    let gp = gauss_points_2();

    // Pass 1: evaluate Jacobian determinants and shape gradients at all 8 Gauss points
    // and compute the volume-averaged gradients grad_bar[a] = (1 / V) * int grad(N_a) dV.
    let mut dets = [0.0_f64; 8];
    let mut grads = [[[0.0_f64; 3]; 8]; 8];
    let mut grad_bar = [[0.0_f64; 3]; 8];
    let mut volume = 0.0_f64;

    let mut gp_idx = 0_usize;
    for &xi in &gp {
        for &eta in &gp {
            for &zeta in &gp {
                let (det_j, _, grad) = hex8_shape_derivatives(&coords, [xi, eta, zeta], vol_scale)?;
                dets[gp_idx] = det_j;
                grads[gp_idx] = grad;
                volume += det_j;
                for (gb, g) in grad_bar.iter_mut().zip(grad.iter()) {
                    gb[0] += g[0] * det_j;
                    gb[1] += g[1] * det_j;
                    gb[2] += g[2] * det_j;
                }
                gp_idx += 1;
            }
        }
    }

    let inv_vol = 1.0 / volume;
    for gb in &mut grad_bar {
        gb[0] *= inv_vol;
        gb[1] *= inv_vol;
        gb[2] *= inv_vol;
    }

    // Pass 2: assemble K = sum_g B_bar_g^T * D * B_bar_g * det_j_g.
    let mut k = [[0.0_f64; 24]; 24];
    for g_idx in 0..8 {
        let det_j = dets[g_idx];
        let grad = &grads[g_idx];
        let mut b_bar = [[0.0_f64; 24]; 6];

        for a in 0..8 {
            let [dx, dy, dz] = grad[a];
            let [dx_bar, dy_bar, dz_bar] = grad_bar[a];
            let ddx = (dx_bar - dx) / 3.0;
            let ddy = (dy_bar - dy) / 3.0;
            let ddz = (dz_bar - dz) / 3.0;

            let c = 3 * a;
            b_bar[0][c] = dx + ddx;
            b_bar[0][c + 1] = ddy;
            b_bar[0][c + 2] = ddz;

            b_bar[1][c] = ddx;
            b_bar[1][c + 1] = dy + ddy;
            b_bar[1][c + 2] = ddz;

            b_bar[2][c] = ddx;
            b_bar[2][c + 1] = ddy;
            b_bar[2][c + 2] = dz + ddz;

            b_bar[3][c] = dy;
            b_bar[3][c + 1] = dx;
            b_bar[4][c + 1] = dz;
            b_bar[4][c + 2] = dy;
            b_bar[5][c] = dz;
            b_bar[5][c + 2] = dx;
        }

        let db = mul_6x24(&d, &b_bar);
        for i in 0..24 {
            for j in i..24 {
                let mut sum = 0.0_f64;
                for r in 0..6 {
                    sum += b_bar[r][i] * db[r][j];
                }
                k[i][j] += sum * det_j;
            }
        }
    }

    symmetrize_from_upper(&mut k);
    Ok(k)
}

/// Computes the `24x24` consistent mass matrix for an 8-node hexahedral 3D solid element via
/// `2x2x2` Gauss-Legendre integration.
pub fn hex8_consistent_mass(
    coords: [[f64; 3]; 8],
    density_kg_m3: f64,
) -> Result<[[f64; 24]; 24], FemrError> {
    check_coords_finite(&coords, "hex8 node coordinates")?;
    check_non_negative(density_kg_m3, "density_kg_m3")?;
    let vol_scale = hex8_volume_scale(&coords)?;
    let gp = gauss_points_2();

    let mut m = [[0.0_f64; 24]; 24];
    for &xi in &gp {
        for &eta in &gp {
            for &zeta in &gp {
                let (det_j, n, _) = hex8_shape_derivatives(&coords, [xi, eta, zeta], vol_scale)?;
                let factor = density_kg_m3 * det_j;
                for a in 0..8 {
                    for b in a..8 {
                        let m_ab = factor * n[a] * n[b];
                        let ra = 3 * a;
                        let cb = 3 * b;
                        m[ra][cb] += m_ab;
                        m[ra + 1][cb + 1] += m_ab;
                        m[ra + 2][cb + 2] += m_ab;
                    }
                }
            }
        }
    }

    symmetrize_from_upper(&mut m);
    Ok(m)
}

fn hex8_volume_scale(coords: &[[f64; 3]; 8]) -> Result<f64, FemrError> {
    let p0 = coords[0];
    let mut max_len_sq = 0.0_f64;
    for &pt in &coords[1..] {
        let diff = sub3(pt, p0);
        let len_sq = dot3(diff, diff);
        if len_sq > max_len_sq {
            max_len_sq = len_sq;
        }
    }
    if !(max_len_sq.is_finite() && max_len_sq > GEOM_LEN_TOL * GEOM_LEN_TOL) {
        return Err(FemrError::DegenerateGeometry(
            "Hex8 element is collapsed to a point".to_string(),
        ));
    }
    Ok(max_len_sq * max_len_sq.sqrt())
}

type Hex8ShapeDerivatives = (f64, [f64; 8], [[f64; 3]; 8]);

fn hex8_shape_derivatives(
    coords: &[[f64; 3]; 8],
    nat: [f64; 3],
    vol_scale: f64,
) -> Result<Hex8ShapeDerivatives, FemrError> {
    let (n, dn_nat) = hex8_shape_ref(nat);
    let mut j = [[0.0_f64; 3]; 3];
    for (d_nat, pt) in dn_nat.iter().zip(coords.iter()) {
        for (j_row, &d) in j.iter_mut().zip(d_nat.iter()) {
            j_row[0] += d * pt[0];
            j_row[1] += d * pt[1];
            j_row[2] += d * pt[2];
        }
    }

    let det = det3(&j);
    if !(det.is_finite() && det > 1e-12 * vol_scale) {
        return Err(FemrError::DegenerateGeometry(format!(
            "Hex8 element has non-positive Jacobian determinant ({det})"
        )));
    }

    let inv_j = inv3(&j, det);
    let mut grad = [[0.0_f64; 3]; 8];
    for (g, d_nat) in grad.iter_mut().zip(dn_nat.iter()) {
        for (coord_idx, inv_row) in inv_j.iter().enumerate() {
            g[coord_idx] = inv_row[0] * d_nat[0] + inv_row[1] * d_nat[1] + inv_row[2] * d_nat[2];
        }
    }

    Ok((det, n, grad))
}

/// Evaluates the trilinear `Hex8` shape functions `N_a` and their natural-coordinate
/// derivatives `[dN_a/dr, dN_a/ds, dN_a/dt]` at `rst = [r, s, t]`.
///
/// Node `a` sits at the reference corner `(r_a, s_a, t_a)` in the order
/// `(-,-,-), (+,-,-), (+,+,-), (-,+,-), (-,-,+), (+,-,+), (+,+,+), (-,+,+)`, so
/// `N_a = (1 + r_a r)(1 + s_a s)(1 + t_a t) / 8`. Coordinates outside `[-1, 1]^3` extrapolate.
#[must_use]
pub fn hex8_shape_ref(rst: [f64; 3]) -> ([f64; 8], [[f64; 3]; 8]) {
    let [r, s, t] = rst;
    let mut n = [0.0_f64; 8];
    let mut dn = [[0.0_f64; 3]; 8];
    for (a, &(ri, si, ti)) in NAT_HEX.iter().enumerate() {
        let fr = 1.0 + ri * r;
        let fs = 1.0 + si * s;
        let ft = 1.0 + ti * t;
        n[a] = 0.125 * fr * fs * ft;
        dn[a][0] = 0.125 * ri * fs * ft;
        dn[a][1] = 0.125 * fr * si * ft;
        dn[a][2] = 0.125 * fr * fs * ti;
    }
    (n, dn)
}

/// Integrates the `24x24` stiffness of an axis-aligned box `Hex8` cell over the natural-coordinate
/// sub-box `r x s x t` (each a `[lo, hi]` interval inside `[-1, 1]`) with `2x2x2` Gauss-Legendre
/// quadrature mapped onto the sub-box.
///
/// The cell has edge lengths `dims_m = [dx, dy, dz]` in m, so its Jacobian is
/// `diag(dx/2, dy/2, dz/2)`. `d` is the `6x6` constitutive matrix in Pa with Voigt strain order
/// `[eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx]`. The integrand is quadratic in each
/// natural coordinate, so the rule is exact per sub-box and sub-boxes that tile `[-1, 1]^3` sum
/// to [`hex8_stiffness`] of the same box. The finite cell method uses this to integrate cut cells
/// piece by piece. Node and DOF order match [`hex8_stiffness`].
///
/// Pure arithmetic with no validation: pass finite, positive `dims_m`, a finite `d`, and finite
/// bounds; other inputs propagate non-finite values into the result.
#[must_use]
pub fn hex8_box_stiffness_subdomain(
    dims_m: [f64; 3],
    d: &[[f64; 6]; 6],
    r: [f64; 2],
    s: [f64; 2],
    t: [f64; 2],
) -> [[f64; 24]; 24] {
    let g = 1.0 / 3.0_f64.sqrt();
    let gp2 = [-g, g];

    let hr = 0.5 * (r[1] - r[0]);
    let cr = 0.5 * (r[0] + r[1]);
    let hs = 0.5 * (s[1] - s[0]);
    let cs = 0.5 * (s[0] + s[1]);
    let ht = 0.5 * (t[1] - t[0]);
    let ct = 0.5 * (t[0] + t[1]);

    let [dx, dy, dz] = dims_m;
    let inv_rx = 2.0 / dx;
    let inv_sy = 2.0 / dy;
    let inv_tz = 2.0 / dz;
    let det_j_cell = 0.125 * dx * dy * dz;
    let sub_vol_factor = hr * hs * ht * det_j_cell;

    let mut ke = [[0.0_f64; 24]; 24];
    for &gr in &gp2 {
        let rr = cr + hr * gr;
        for &gs in &gp2 {
            let ss = cs + hs * gs;
            for &gt in &gp2 {
                let tt = ct + ht * gt;
                let (_, dn) = hex8_shape_ref([rr, ss, tt]);
                let grads = box_grads(&dn, [inv_rx, inv_sy, inv_tz]);
                let b = hex8_b_matrix(&grads);
                add_bt_d_b_scaled_upper(&b, d, sub_vol_factor, &mut ke);
            }
        }
    }
    symmetrize_from_upper(&mut ke);
    ke
}

/// Evaluates the Cauchy stress `[sxx, syy, szz, sxy, syz, szx]` in Pa at natural coordinates
/// `rst` of an axis-aligned box `Hex8` cell with edge lengths `dims_m` in m, constitutive matrix
/// `d` in Pa, and element displacements `u_elem` (`[ux, uy, uz]` per node in m, node order of
/// [`hex8_shape_ref`]).
///
/// Computes `sigma = D B(rst) u_elem` with the box Jacobian `diag(dx/2, dy/2, dz/2)`. Pure
/// arithmetic with no validation: pass finite, positive `dims_m`.
#[must_use]
pub fn hex8_box_stress_at(
    dims_m: [f64; 3],
    d: &[[f64; 6]; 6],
    u_elem: &[f64; 24],
    rst: [f64; 3],
) -> [f64; 6] {
    let [dx, dy, dz] = dims_m;
    let (_, dn) = hex8_shape_ref(rst);
    let grads = box_grads(&dn, [2.0 / dx, 2.0 / dy, 2.0 / dz]);
    let b = hex8_b_matrix(&grads);

    let mut eps = [0.0_f64; 6];
    for (eps_slot, b_row) in eps.iter_mut().zip(b.iter()) {
        let mut sum = 0.0_f64;
        for (&b_val, &u_val) in b_row.iter().zip(u_elem.iter()) {
            sum += b_val * u_val;
        }
        *eps_slot = sum;
    }
    let mut sig = [0.0_f64; 6];
    for (sig_slot, d_row) in sig.iter_mut().zip(d.iter()) {
        let mut sum = 0.0_f64;
        for (&d_val, &e_val) in d_row.iter().zip(eps.iter()) {
            sum += d_val * e_val;
        }
        *sig_slot = sum;
    }
    sig
}

fn box_grads(dn: &[[f64; 3]; 8], inv: [f64; 3]) -> [[f64; 3]; 8] {
    let mut grads = [[0.0_f64; 3]; 8];
    for (g_slot, dn_a) in grads.iter_mut().zip(dn.iter()) {
        *g_slot = [dn_a[0] * inv[0], dn_a[1] * inv[1], dn_a[2] * inv[2]];
    }
    grads
}

fn hex8_b_matrix(grads: &[[f64; 3]; 8]) -> [[f64; 24]; 6] {
    let mut b = [[0.0_f64; 24]; 6];
    for (a, &[gx, gy, gz]) in grads.iter().enumerate() {
        let c = 3 * a;
        b[0][c] = gx;
        b[1][c + 1] = gy;
        b[2][c + 2] = gz;
        b[3][c] = gy;
        b[3][c + 1] = gx;
        b[4][c + 1] = gz;
        b[4][c + 2] = gy;
        b[5][c] = gz;
        b[5][c + 2] = gx;
    }
    b
}

/// Accumulates the upper triangle of `B^T (dv D) B` into `ke`, scaling `D` by `dv` first.
fn add_bt_d_b_scaled_upper(
    b: &[[f64; 24]; 6],
    d: &[[f64; 6]; 6],
    dv: f64,
    ke: &mut [[f64; 24]; 24],
) {
    let mut db = [[0.0_f64; 24]; 6];
    for (db_row, d_row) in db.iter_mut().zip(d.iter()) {
        for (b_row, &d_rm) in b.iter().zip(d_row.iter()) {
            let drm = d_rm * dv;
            if drm == 0.0 {
                continue;
            }
            for (slot, &b_val) in db_row.iter_mut().zip(b_row.iter()) {
                *slot += drm * b_val;
            }
        }
    }
    for (i, ke_row) in ke.iter_mut().enumerate() {
        for (b_row, db_row) in b.iter().zip(db.iter()) {
            let b_mi = b_row[i];
            if b_mi == 0.0 {
                continue;
            }
            for (slot, &db_val) in ke_row.iter_mut().zip(db_row.iter()).skip(i) {
                *slot += b_mi * db_val;
            }
        }
    }
}

fn mul_6x24(d: &[[f64; 6]; 6], b: &[[f64; 24]; 6]) -> [[f64; 24]; 6] {
    let mut out = [[0.0_f64; 24]; 6];
    for (r, d_row) in d.iter().enumerate() {
        for j in 0..24 {
            let mut sum = 0.0_f64;
            for (k, &d_rk) in d_row.iter().enumerate() {
                sum += d_rk * b[k][j];
            }
            out[r][j] = sum;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use femr_core::{FemrError, Material, MaterialId, MaterialKind};

    use super::{
        hex8_consistent_mass, hex8_elasticity_matrix, hex8_stiffness, hex8_stiffness_bbar,
        hex8_volume,
    };
    use crate::math::cross3;

    fn skewed_hex_coords() -> [[f64; 3]; 8] {
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.1, 0.05],
            [2.1, 1.6, 0.1],
            [0.1, 1.5, 0.05],
            [0.1, 0.05, 1.2],
            [2.1, 0.15, 1.25],
            [2.2, 1.65, 1.3],
            [0.2, 1.55, 1.25],
        ]
    }

    fn max_abs_24(m: &[[f64; 24]; 24]) -> f64 {
        let mut max_v = 0.0_f64;
        for row in m {
            for &v in row {
                let a = v.abs();
                if a > max_v {
                    max_v = a;
                }
            }
        }
        max_v
    }

    fn quad_form_24(m: &[[f64; 24]; 24], u: &[f64; 24]) -> f64 {
        let mut sum = 0.0_f64;
        for (row, &ui) in m.iter().zip(u.iter()) {
            let mut row_dot = 0.0_f64;
            for (&m_ij, &uj) in row.iter().zip(u.iter()) {
                row_dot += m_ij * uj;
            }
            sum += ui * row_dot;
        }
        sum
    }

    /// Previous standalone orthotropic formula, kept as the reference for the delegation.
    fn legacy_orthotropic_d(kind: MaterialKind) -> Option<[[f64; 6]; 6]> {
        let MaterialKind::Orthotropic {
            ex_pa,
            ey_pa,
            ez_pa,
            nu_xy,
            nu_yz,
            nu_xz,
            g_xy_pa,
            g_yz_pa,
            g_xz_pa,
            ..
        } = kind
        else {
            return None;
        };
        let mut d = [[0.0_f64; 6]; 6];
        let nu_yx = nu_xy * (ey_pa / ex_pa);
        let nu_zy = nu_yz * (ez_pa / ey_pa);
        let nu_zx = nu_xz * (ez_pa / ex_pa);
        let delta =
            1.0 - nu_xy * nu_yx - nu_yz * nu_zy - nu_xz * nu_zx - 2.0 * nu_xy * nu_yz * nu_zx;

        let c01 = (nu_xy * ey_pa + nu_yz * nu_xz * ez_pa) / delta;
        let c02 = ez_pa * (nu_xz + nu_xy * nu_yz) / delta;
        let c12 = ez_pa * (nu_yz + nu_yx * nu_xz) / delta;

        d[0][0] = ex_pa * (1.0 - nu_yz * nu_zy) / delta;
        d[1][1] = ey_pa * (1.0 - nu_xz * nu_zx) / delta;
        d[2][2] = ez_pa * (1.0 - nu_xy * nu_yx) / delta;
        d[0][1] = c01;
        d[1][0] = c01;
        d[0][2] = c02;
        d[2][0] = c02;
        d[1][2] = c12;
        d[2][1] = c12;
        d[3][3] = g_xy_pa;
        d[4][4] = g_yz_pa;
        d[5][5] = g_xz_pa;
        Some(d)
    }

    #[test]
    fn orthotropic_elasticity_matches_legacy_hex8_formula() -> Result<(), FemrError> {
        let kinds = [
            MaterialKind::Orthotropic {
                ex_pa: 140.0e9,
                ey_pa: 10.0e9,
                ez_pa: 12.0e9,
                nu_xy: 0.3,
                nu_yz: 0.4,
                nu_xz: 0.25,
                g_xy_pa: 5.0e9,
                g_yz_pa: 3.5e9,
                g_xz_pa: 4.5e9,
                density_kg_m3: 1600.0,
            },
            MaterialKind::Orthotropic {
                ex_pa: 3.5e9,
                ey_pa: 2.1e9,
                ez_pa: 1.4e9,
                nu_xy: 0.36,
                nu_yz: 0.31,
                nu_xz: 0.28,
                g_xy_pa: 1.2e9,
                g_yz_pa: 0.6e9,
                g_xz_pa: 0.8e9,
                density_kg_m3: 1240.0,
            },
            MaterialKind::Orthotropic {
                ex_pa: 10.0e9,
                ey_pa: 10.0e9,
                ez_pa: 10.0e9,
                nu_xy: 0.2,
                nu_yz: 0.2,
                nu_xz: 0.2,
                g_xy_pa: 4.0e9,
                g_yz_pa: 4.0e9,
                g_xz_pa: 4.0e9,
                density_kg_m3: 1000.0,
            },
        ];
        for (id, kind) in (1_u32..).zip(kinds) {
            let material = Material::new(MaterialId(id), "ortho", kind)?;
            let d_new = hex8_elasticity_matrix(&material)?;
            let d_old = legacy_orthotropic_d(kind).ok_or_else(|| {
                FemrError::InvalidParameter("reference requires an orthotropic material".into())
            })?;
            for (r, (row_new, row_old)) in d_new.iter().zip(d_old.iter()).enumerate() {
                for (c, (&a, &b)) in row_new.iter().zip(row_old.iter()).enumerate() {
                    let scale = a.abs().max(b.abs());
                    if scale == 0.0 {
                        assert!(a == 0.0 && b == 0.0, "D[{r}][{c}]: {a} vs {b}");
                    } else {
                        assert!(
                            (a - b).abs() <= 1e-12 * scale,
                            "D[{r}][{c}] material {id}: new {a} vs legacy {b}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn elasticity_matrix_isotropic_and_orthotropic_identities() -> Result<(), FemrError> {
        let steel = Material::steel_s355(MaterialId(1));
        let d_iso = hex8_elasticity_matrix(&steel)?;
        let lambda = steel.lame_lambda_pa()?;
        let g = steel.shear_modulus_pa()?;
        assert!((d_iso[0][0] - (lambda + 2.0 * g)).abs() < 1e-2);
        assert!((d_iso[0][1] - lambda).abs() < 1e-2);
        assert!((d_iso[3][3] - g).abs() < 1e-2);

        let (ex, ey, ez) = (140.0e9, 10.0e9, 12.0e9);
        let (nuxy, nuyz, nuxz) = (0.3, 0.4, 0.25);
        let cfrp = Material::new(
            MaterialId(2),
            "CFRP",
            MaterialKind::Orthotropic {
                ex_pa: ex,
                ey_pa: ey,
                ez_pa: ez,
                nu_xy: nuxy,
                nu_yz: nuyz,
                nu_xz: nuxz,
                g_xy_pa: 5.0e9,
                g_yz_pa: 3.5e9,
                g_xz_pa: 4.5e9,
                density_kg_m3: 1600.0,
            },
        )?;
        let d_ortho = hex8_elasticity_matrix(&cfrp)?;
        let s = [
            [1.0 / ex, -nuxy / ex, -nuxz / ex],
            [-nuxy / ex, 1.0 / ey, -nuyz / ey],
            [-nuxz / ex, -nuyz / ey, 1.0 / ez],
        ];
        for (i, s_row) in s.iter().enumerate() {
            for j in 0..3 {
                let dot: f64 = s_row
                    .iter()
                    .zip(d_ortho.iter())
                    .map(|(&s_ik, d_row)| s_ik * d_row[j])
                    .sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((dot - target).abs() < 1e-13);
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_inverted_and_degenerate_hex8() -> Result<(), FemrError> {
        let steel = Material::steel_s355(MaterialId(1));
        let unit_cube = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        assert!((hex8_volume(unit_cube)? - 1.0).abs() < 1e-12);

        // Swap top and bottom faces => inverted element with det(J) < 0.
        let inverted = [
            unit_cube[4],
            unit_cube[5],
            unit_cube[6],
            unit_cube[7],
            unit_cube[0],
            unit_cube[1],
            unit_cube[2],
            unit_cube[3],
        ];
        assert!(matches!(
            hex8_volume(inverted),
            Err(FemrError::DegenerateGeometry(_))
        ));
        assert!(matches!(
            hex8_stiffness(inverted, &steel),
            Err(FemrError::DegenerateGeometry(_))
        ));
        assert!(matches!(
            hex8_consistent_mass(inverted, 7850.0),
            Err(FemrError::DegenerateGeometry(_))
        ));
        Ok(())
    }

    #[test]
    fn symmetry_and_six_rigid_body_modes() -> Result<(), FemrError> {
        let coords = skewed_hex_coords();
        let steel = Material::steel_s355(MaterialId(1));
        let unit = Material::new(
            MaterialId(2),
            "Unit",
            MaterialKind::Isotropic {
                elastic_modulus_pa: 1.0,
                poisson_ratio: 0.25,
                density_kg_m3: 1.0,
                thermal_coeff_per_k: 0.0,
            },
        )?;

        for (mat, abs_tol) in [(&steel, None), (&unit, Some(1e-9))] {
            let k = hex8_stiffness(coords, mat)?;
            let max_k = max_abs_24(&k);
            assert!(max_k > 0.0);

            for (i, row) in k.iter().enumerate() {
                for (j, &k_ij) in row.iter().enumerate() {
                    assert!((k_ij - k[j][i]).abs() < 1e-9 * max_k);
                }
            }

            for axis in 0..3 {
                let mut u_trans = [0.0_f64; 24];
                for a in 0..8 {
                    u_trans[3 * a + axis] = 1.0;
                }
                let e_trans = quad_form_24(&k, &u_trans);
                assert!(e_trans.abs() < 1e-12 * max_k * 8.0);
                if let Some(tol) = abs_tol {
                    assert!(e_trans.abs() < tol);
                }

                let mut omega = [0.0_f64; 3];
                omega[axis] = 1.0;
                let mut u_rot = [0.0_f64; 24];
                let mut norm_sq = 0.0_f64;
                for (a, &pt) in coords.iter().enumerate() {
                    let d = cross3(omega, pt);
                    u_rot[3 * a] = d[0];
                    u_rot[3 * a + 1] = d[1];
                    u_rot[3 * a + 2] = d[2];
                    norm_sq += d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                }
                let e_rot = quad_form_24(&k, &u_rot);
                assert!(e_rot.abs() < 1e-12 * max_k * norm_sq);
                if let Some(tol) = abs_tol {
                    assert!(e_rot.abs() < tol);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn hex8_mass_conservation_and_constant_strain_patch_test() -> Result<(), FemrError> {
        let coords = skewed_hex_coords();
        let vol = hex8_volume(coords)?;
        let rho = 2500.0;
        let exact_mass = rho * vol;

        let m = hex8_consistent_mass(coords, rho)?;
        for axis in 0..3 {
            let mut u = [0.0_f64; 24];
            for a in 0..8 {
                u[3 * a + axis] = 1.0;
            }
            assert!((quad_form_24(&m, &u) - exact_mass).abs() < 1e-11 * exact_mass);
        }

        // Uniaxial constant-stress patch test on skewed hex: sigma_x = E * eps_x.
        let e = 210.0e9;
        let nu = 0.3;
        let steel = Material::steel_s355(MaterialId(1));
        let k = hex8_stiffness(coords, &steel)?;
        let eps = 1e-3;
        let mut u_uni = [0.0_f64; 24];
        for (a, &[x, y, z]) in coords.iter().enumerate() {
            u_uni[3 * a] = eps * x;
            u_uni[3 * a + 1] = -nu * eps * y;
            u_uni[3 * a + 2] = -nu * eps * z;
        }
        let u_uni_energy = 0.5 * quad_form_24(&k, &u_uni);
        let exact_uni_energy = 0.5 * e * eps * eps * vol;
        assert!((u_uni_energy - exact_uni_energy).abs() / exact_uni_energy < 1e-11);

        // Pure shear patch test: gamma_xy = gamma.
        let g = steel.shear_modulus_pa()?;
        let gamma = 2e-3;
        let mut u_shear = [0.0_f64; 24];
        for (a, &[x, y, _]) in coords.iter().enumerate() {
            u_shear[3 * a] = 0.5 * gamma * y;
            u_shear[3 * a + 1] = 0.5 * gamma * x;
        }
        let shear_energy = 0.5 * quad_form_24(&k, &u_shear);
        let exact_shear_energy = 0.5 * g * gamma * gamma * vol;
        assert!((shear_energy - exact_shear_energy).abs() / exact_shear_energy < 1e-11);
        Ok(())
    }

    fn solve_banded_cholesky(
        n: usize,
        bw: usize,
        upper_band: &mut [f64],
        rhs: &[f64],
    ) -> Result<Vec<f64>, FemrError> {
        let stride = bw + 1;
        // In-place Cholesky factorization U^T * U = A on upper banded storage
        // where entry (i, j) with i <= j <= i + bw is stored at upper_band[i * stride + (j - i)].
        for i in 0..n {
            let mut diag = upper_band[i * stride];
            let k_start = i.saturating_sub(bw);
            for k in k_start..i {
                let u_ki = upper_band[k * stride + (i - k)];
                diag -= u_ki * u_ki;
            }
            if !(diag.is_finite() && diag > 0.0) {
                return Err(FemrError::InvalidParameter(format!(
                    "banded Cholesky non-positive pivot {diag} at row {i}"
                )));
            }
            let u_ii = diag.sqrt();
            upper_band[i * stride] = u_ii;

            let j_end = (i + bw + 1).min(n);
            for j in (i + 1)..j_end {
                let mut sum = upper_band[i * stride + (j - i)];
                let k_min = j.saturating_sub(bw);
                for k in k_min..i {
                    sum -= upper_band[k * stride + (i - k)] * upper_band[k * stride + (j - k)];
                }
                upper_band[i * stride + (j - i)] = sum / u_ii;
            }
        }

        // Forward solve U^T * y = rhs.
        let mut y = rhs.to_vec();
        for i in 0..n {
            let mut sum = y[i];
            let k_start = i.saturating_sub(bw);
            for k in k_start..i {
                sum -= upper_band[k * stride + (i - k)] * y[k];
            }
            y[i] = sum / upper_band[i * stride];
        }

        // Backward solve U * x = y.
        let mut x = y;
        for i in (0..n).rev() {
            let mut sum = x[i];
            let j_end = (i + bw + 1).min(n);
            for j in (i + 1)..j_end {
                sum -= upper_band[i * stride + (j - i)] * x[j];
            }
            x[i] = sum / upper_band[i * stride];
        }
        Ok(x)
    }

    fn solve_cooks_membrane_hex8(
        nx: usize,
        ny: usize,
        material: &Material,
        use_bbar: bool,
    ) -> Result<f64, FemrError> {
        let ny_nodes = ny + 1;
        let node_coords = |ix: usize, iy: usize, iz: usize| -> [f64; 3] {
            let u = (ix as f64) / (nx as f64);
            let v = (iy as f64) / (ny as f64);
            let x = 48.0 * u;
            let y_bot = 44.0 * u;
            let y_top = 44.0 + 16.0 * u;
            let y = y_bot + (y_top - y_bot) * v;
            [x, y, iz as f64]
        };

        // Free DOFs: ux, uy for all nodes with ix >= 1 (ix == 0 clamped; uz == 0 everywhere for
        // plane strain). Ordered by (ix, iy, iz, comp) for narrow bandwidth.
        let dof_idx = |ix: usize, iy: usize, iz: usize, comp: usize| -> Option<usize> {
            if ix == 0 || comp == 2 {
                None
            } else {
                Some((((ix - 1) * ny_nodes + iy) * 2 + iz) * 2 + comp)
            }
        };

        let n_free = nx * ny_nodes * 2 * 2;
        let bw = (ny_nodes + 2) * 4;
        let stride = bw + 1;
        let mut k_band = vec![0.0_f64; n_free * stride];
        let mut f = vec![0.0_f64; n_free];

        for ix in 0..nx {
            for iy in 0..ny {
                let corners = [
                    (ix, iy, 0),
                    (ix + 1, iy, 0),
                    (ix + 1, iy + 1, 0),
                    (ix, iy + 1, 0),
                    (ix, iy, 1),
                    (ix + 1, iy, 1),
                    (ix + 1, iy + 1, 1),
                    (ix, iy + 1, 1),
                ];
                let mut coords = [[0.0_f64; 3]; 8];
                let mut map = [None; 24];
                for (a, &(cx, cy, cz)) in corners.iter().enumerate() {
                    coords[a] = node_coords(cx, cy, cz);
                    map[3 * a] = dof_idx(cx, cy, cz, 0);
                    map[3 * a + 1] = dof_idx(cx, cy, cz, 1);
                }

                let ke = if use_bbar {
                    hex8_stiffness_bbar(coords, material)?
                } else {
                    hex8_stiffness(coords, material)?
                };

                for (i, &gi_opt) in map.iter().enumerate() {
                    let Some(gi) = gi_opt else { continue };
                    for (j, &gj_opt) in map.iter().enumerate() {
                        let Some(gj) = gj_opt else { continue };
                        if gi <= gj {
                            k_band[gi * stride + (gj - gi)] += ke[i][j];
                        }
                    }
                }

                // Uniform upward shear traction on right edge (total F_y = 1.0).
                if ix + 1 == nx {
                    let fy_node = 0.25 / (ny as f64);
                    for &(cx, cy, cz) in
                        &[(nx, iy, 0), (nx, iy + 1, 0), (nx, iy, 1), (nx, iy + 1, 1)]
                    {
                        if let Some(gy) = dof_idx(cx, cy, cz, 1) {
                            f[gy] += fy_node;
                        }
                    }
                }
            }
        }

        let u = solve_banded_cholesky(n_free, bw, &mut k_band, &f)?;
        // Return vertical deflection at right-edge midpoint (x = 48, y = 52).
        let mid_iy = ny / 2;
        let gy_mid = dof_idx(nx, mid_iy, 0, 1).ok_or_else(|| {
            FemrError::InvalidParameter("midpoint DOF unexpectedly restrained".to_string())
        })?;
        Ok(u[gy_mid])
    }

    #[test]
    fn hex8_bbar_preserves_rbm_and_constant_strain_patch_test() -> Result<(), FemrError> {
        let coords = skewed_hex_coords();
        let vol = hex8_volume(coords)?;
        let steel = Material::steel_s355(MaterialId(1));
        let k = hex8_stiffness_bbar(coords, &steel)?;
        let max_k = max_abs_24(&k);

        // Symmetry and 6 rigid-body modes.
        for (i, row) in k.iter().enumerate() {
            for (j, &k_ij) in row.iter().enumerate() {
                assert!((k_ij - k[j][i]).abs() < 1e-13 * max_k);
            }
        }
        for axis in 0..3 {
            let mut u_trans = [0.0_f64; 24];
            for a in 0..8 {
                u_trans[3 * a + axis] = 1.0;
            }
            assert!(quad_form_24(&k, &u_trans).abs() < 1e-12 * max_k * 8.0);

            let mut omega = [0.0_f64; 3];
            omega[axis] = 1.0;
            let mut u_rot = [0.0_f64; 24];
            let mut norm_sq = 0.0_f64;
            for (a, &pt) in coords.iter().enumerate() {
                let d = cross3(omega, pt);
                u_rot[3 * a] = d[0];
                u_rot[3 * a + 1] = d[1];
                u_rot[3 * a + 2] = d[2];
                norm_sq += d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            }
            assert!(quad_form_24(&k, &u_rot).abs() < 1e-12 * max_k * norm_sq);
        }

        // Exact uniaxial constant-strain patch test on skewed hexahedron.
        let e = 210.0e9;
        let nu = 0.3;
        let eps = 1e-3;
        let mut u_uni = [0.0_f64; 24];
        for (a, &[x, y, z]) in coords.iter().enumerate() {
            u_uni[3 * a] = eps * x;
            u_uni[3 * a + 1] = -nu * eps * y;
            u_uni[3 * a + 2] = -nu * eps * z;
        }
        let energy = 0.5 * quad_form_24(&k, &u_uni);
        let exact = 0.5 * e * eps * eps * vol;
        assert!((energy - exact).abs() / exact < 1e-11);
        Ok(())
    }

    #[test]
    fn hex8_bbar_eliminates_volumetric_locking_on_cooks_membrane_nu_04999() -> Result<(), FemrError>
    {
        let nearly_incomp = Material::new(
            MaterialId(99),
            "NearlyIncompressible",
            MaterialKind::Isotropic {
                elastic_modulus_pa: 1.0,
                poisson_ratio: 0.4999,
                density_kg_m3: 1.0,
                thermal_coeff_per_k: 0.0,
            },
        )?;

        let tip_full_8 = solve_cooks_membrane_hex8(8, 8, &nearly_incomp, false)?;
        let tip_bbar_8 = solve_cooks_membrane_hex8(8, 8, &nearly_incomp, true)?;
        let tip_bbar_16 = solve_cooks_membrane_hex8(16, 16, &nearly_incomp, true)?;

        // Plane-strain incompressible Cook's membrane reference (E = 1, nu -> 0.5, F = 1):
        // converged midpoint tip deflection is 18.30 (full-Gauss Hex8 locks at ~5.35 on 8x8).
        let ref_tip = 18.30;
        assert!(
            tip_full_8 < 0.35 * ref_tip,
            "expected full-Gauss Hex8 to lock severely at nu=0.4999, got {tip_full_8}"
        );
        assert!(
            tip_bbar_8 > 3.0 * tip_full_8,
            "expected B-bar ({tip_bbar_8}) to dramatically outperform locked full-Gauss ({tip_full_8})"
        );
        let rel_err_16 = (tip_bbar_16 - ref_tip).abs() / ref_tip;
        assert!(
            rel_err_16 < 0.02,
            "B-bar 16x16 tip deflection {tip_bbar_16} deviates from reference {ref_tip} by {:.2}%",
            rel_err_16 * 100.0
        );
        Ok(())
    }
}

#[cfg(test)]
mod box_subdomain_tests {
    use femr_core::{FemrError, Material, MaterialId};

    use super::{
        NAT_HEX, hex8_box_stiffness_subdomain, hex8_box_stress_at, hex8_elasticity_matrix,
        hex8_shape_ref, hex8_stiffness,
    };

    const DIMS: [f64; 3] = [0.8, 0.5, 0.3];
    const FULL: [f64; 2] = [-1.0, 1.0];

    fn box_coords(origin: [f64; 3]) -> [[f64; 3]; 8] {
        let mut coords = [[0.0_f64; 3]; 8];
        for (c, &(r, s, t)) in coords.iter_mut().zip(NAT_HEX.iter()) {
            *c = [
                origin[0] + 0.5 * (1.0 + r) * DIMS[0],
                origin[1] + 0.5 * (1.0 + s) * DIMS[1],
                origin[2] + 0.5 * (1.0 + t) * DIMS[2],
            ];
        }
        coords
    }

    fn max_rel_diff(a: &[[f64; 24]; 24], b: &[[f64; 24]; 24]) -> f64 {
        let scale = a.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
        let diff = a
            .iter()
            .flatten()
            .zip(b.iter().flatten())
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        diff / scale
    }

    #[test]
    fn shape_functions_partition_unity_and_interpolate_corners() {
        let (n, dn) = hex8_shape_ref([0.3, -0.4, 0.7]);
        assert!((n.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        for k in 0..3 {
            assert!(dn.iter().map(|g| g[k]).sum::<f64>().abs() < 1e-15);
        }
        for (a, &(r, s, t)) in NAT_HEX.iter().enumerate() {
            let (na, _) = hex8_shape_ref([r, s, t]);
            for (b, &v) in na.iter().enumerate() {
                let expected = if a == b { 1.0 } else { 0.0 };
                assert!((v - expected).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn full_subdomain_matches_hex8_stiffness() -> Result<(), FemrError> {
        let steel = Material::steel_s355(MaterialId(1));
        let d = hex8_elasticity_matrix(&steel)?;
        let k_box = hex8_box_stiffness_subdomain(DIMS, &d, FULL, FULL, FULL);
        let k_ref = hex8_stiffness(box_coords([1.5, -2.0, 0.25]), &steel)?;
        let rel = max_rel_diff(&k_box, &k_ref);
        assert!(
            rel <= 1e-12,
            "full sub-box vs hex8_stiffness: rel diff {rel:e}"
        );
        Ok(())
    }

    #[test]
    fn octant_subdomains_sum_to_full_cell() -> Result<(), FemrError> {
        let steel = Material::steel_s355(MaterialId(1));
        let d = hex8_elasticity_matrix(&steel)?;
        let k_full = hex8_box_stiffness_subdomain(DIMS, &d, FULL, FULL, FULL);
        let halves = [[-1.0, 0.0], [0.0, 1.0]];
        let mut k_sum = [[0.0_f64; 24]; 24];
        for &t in &halves {
            for &s in &halves {
                for &r in &halves {
                    let k_sub = hex8_box_stiffness_subdomain(DIMS, &d, r, s, t);
                    for (row_sum, row_sub) in k_sum.iter_mut().zip(k_sub.iter()) {
                        for (acc, &v) in row_sum.iter_mut().zip(row_sub.iter()) {
                            *acc += v;
                        }
                    }
                }
            }
        }
        let rel = max_rel_diff(&k_full, &k_sum);
        assert!(rel <= 1e-12, "octant sum vs full cell: rel diff {rel:e}");
        Ok(())
    }

    #[test]
    fn box_stress_is_exact_for_linear_displacement() -> Result<(), FemrError> {
        let steel = Material::steel_s355(MaterialId(1));
        let d = hex8_elasticity_matrix(&steel)?;
        // u = G x with a general displacement gradient G (constant strain).
        let grad = [
            [1e-4, 2e-5, -3e-5],
            [4e-5, -2e-4, 1e-5],
            [-6e-5, 3e-5, 5e-5],
        ];
        let coords = box_coords([0.0; 3]);
        let mut u_elem = [0.0_f64; 24];
        for (a, x) in coords.iter().enumerate() {
            for (i, g_row) in grad.iter().enumerate() {
                u_elem[3 * a + i] = g_row[0] * x[0] + g_row[1] * x[1] + g_row[2] * x[2];
            }
        }
        let eps = [
            grad[0][0],
            grad[1][1],
            grad[2][2],
            grad[0][1] + grad[1][0],
            grad[1][2] + grad[2][1],
            grad[2][0] + grad[0][2],
        ];
        let sig = hex8_box_stress_at(DIMS, &d, &u_elem, [0.3, -0.6, 0.2]);
        for (r, d_row) in d.iter().enumerate() {
            let expected: f64 = d_row.iter().zip(eps.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (sig[r] - expected).abs() <= 1e-9 * expected.abs().max(1.0),
                "sigma[{r}] = {} vs {expected}",
                sig[r]
            );
        }
        Ok(())
    }
}
