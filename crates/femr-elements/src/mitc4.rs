//! 4-node Mindlin-Reissner MITC4 (Mixed Interpolation of Tensorial Components)
//! quadrilateral shell element formulation in SI units.
//!
//! Each node carries six DOFs in canonical order `[ux, uy, uz, rx, ry, rz]`.
//! Membrane and bending stiffnesses use `2x2` Gauss-Legendre integration, transverse shear
//! uses the Bathe-Dvorkin (1985) MITC4 covariant tying scheme at the four edge midpoints
//! (`A, B, C, D` at `xi = +-1` and `eta = +-1`) to eliminate shear locking on thin plates
//! (`t / L = 1e-3`), and drilling rotations are stabilized via a continuum-spin penalty
//! (`alpha * E * t * A`, `alpha = 1e-4`) that preserves all six rigid-body nullspace modes.

use femr_core::{FemrError, Material, MaterialKind, ShellSection};

use crate::math::{
    GEOM_LEN_TOL, GEOM_SIN_TOL, check_coords_finite, check_finite, check_non_negative, cross3,
    dot3, gauss_points_2, norm3, normalize3, rotate_block_diagonal, rotate_vec_blocks, sub3,
    symmetrize, symmetrize_from_upper,
};

const SHEAR_CORRECTION: f64 = 5.0 / 6.0;
const DRILL_ALPHA: f64 = 1e-4;
const DRILL_MASS_FACTOR: f64 = 1e-3;
const NAT_NODES: [(f64, f64); 4] = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];

struct ShellGeometry {
    frame: [[f64; 3]; 3],
    local_coords: [[f64; 3]; 4],
    area_m2: f64,
    diag_scale: f64,
}

/// Computes the orthonormal local tangent-plane frame `[e1, e2, e3]` and projected element
/// area (`m^2`) for a 4-node quadrilateral shell element in counter-clockwise node order.
///
/// The normal `e3` is aligned with `d02 x d13`, `e1` bisects the normalized diagonal
/// difference `d02 / |d02| - d13 / |d13|` projected orthogonal to `e3`, and `e2 = e3 x e1`.
pub fn shell4_local_frame(coords: [[f64; 3]; 4]) -> Result<([[f64; 3]; 3], f64), FemrError> {
    let geom = shell4_geometry(coords)?;
    Ok((geom.frame, geom.area_m2))
}

/// Computes the `24x24` global elastic stiffness matrix for a 4-node Mindlin-Reissner MITC4
/// quadrilateral shell element.
///
/// Includes `2x2` Gauss-integrated plane-stress membrane stiffness, Mindlin-Reissner bending
/// stiffness (`D_b = t^3 / 12 * D_m`), MITC4 assumed covariant transverse shear strain, and
/// Hughes-Brezzi drilling rotation stabilization (`alpha * E * t * A`, `alpha = 1e-4`).
pub fn shell4_global_stiffness(
    coords: [[f64; 3]; 4],
    section: &ShellSection,
    material: &Material,
) -> Result<[[f64; 24]; 24], FemrError> {
    section.validate()?;
    material.validate()?;

    let geom = shell4_geometry(coords)?;
    let (dm_t, db, ds_diag, k_drill) = shell_constitutive(section.thickness_m, material)?;

    let ga = mitc4_edge_gamma(&geom.local_coords, 0, 1);
    let gc = mitc4_edge_gamma(&geom.local_coords, 3, 2);
    let gb = mitc4_edge_gamma(&geom.local_coords, 1, 2);
    let gd = mitc4_edge_gamma(&geom.local_coords, 0, 3);

    let gp = gauss_points_2();
    let mut k_local = [[0.0_f64; 24]; 24];

    for &xi in &gp {
        for &eta in &gp {
            let (det_j, inv_j, n, dn_dx, dn_dy) =
                shell_jacobian_2d(&geom.local_coords, xi, eta, geom.diag_scale)?;

            let mut bm = [[0.0_f64; 24]; 3];
            let mut bb = [[0.0_f64; 24]; 3];
            let mut b_drill = [0.0_f64; 24];

            for a in 0..4 {
                let off = 6 * a;
                bm[0][off] = dn_dx[a];
                bm[1][off + 1] = dn_dy[a];
                bm[2][off] = dn_dy[a];
                bm[2][off + 1] = dn_dx[a];

                bb[0][off + 4] = dn_dx[a];
                bb[1][off + 3] = -dn_dy[a];
                bb[2][off + 4] = dn_dy[a];
                bb[2][off + 3] = -dn_dx[a];

                b_drill[off] = 0.5 * dn_dy[a];
                b_drill[off + 1] = -0.5 * dn_dx[a];
                b_drill[off + 5] = n[a];
            }

            let mut bs = [[0.0_f64; 24]; 2];
            for j in 0..24 {
                let g_xi = 0.5 * (1.0 - eta) * ga[j] + 0.5 * (1.0 + eta) * gc[j];
                let g_eta = 0.5 * (1.0 + xi) * gb[j] + 0.5 * (1.0 - xi) * gd[j];
                bs[0][j] = inv_j[0][0] * g_xi + inv_j[0][1] * g_eta;
                bs[1][j] = inv_j[1][0] * g_xi + inv_j[1][1] * g_eta;
            }

            let d_bm = mul_3x24(&dm_t, &bm);
            let d_bb = mul_3x24(&db, &bb);

            for i in 0..24 {
                for j in i..24 {
                    let km = bm[0][i] * d_bm[0][j] + bm[1][i] * d_bm[1][j] + bm[2][i] * d_bm[2][j];
                    let kb = bb[0][i] * d_bb[0][j] + bb[1][i] * d_bb[1][j] + bb[2][i] * d_bb[2][j];
                    let ks = ds_diag[0] * bs[0][i] * bs[0][j] + ds_diag[1] * bs[1][i] * bs[1][j];
                    let kd = k_drill * b_drill[i] * b_drill[j];
                    k_local[i][j] += (km + kb + ks + kd) * det_j;
                }
            }
        }
    }

    symmetrize_from_upper(&mut k_local);
    apply_warping_offset(&mut k_local, &geom.local_coords);
    symmetrize(&mut k_local);
    Ok(rotate_block_diagonal(&geom.frame, &k_local))
}

/// Alias for [`shell4_global_stiffness`] naming the MITC4 formulation explicitly.
pub fn mitc4_global_stiffness(
    coords: [[f64; 3]; 4],
    section: &ShellSection,
    material: &Material,
) -> Result<[[f64; 24]; 24], FemrError> {
    shell4_global_stiffness(coords, section, material)
}

/// Computes the consistent `24`-DOF global nodal load vector for a uniform surface pressure
/// `normal_pressure_pa` (`Pa = N/m^2`) acting along the local element normal `+e3`.
///
/// Integrates `int N^T * q * e3 dA` via `2x2` Gauss-Legendre quadrature and rotates to
/// global coordinates. Total nodal force sums to `normal_pressure_pa * area * e3`.
pub fn mitc4_uniform_pressure_load_global(
    coords: [[f64; 3]; 4],
    normal_pressure_pa: f64,
) -> Result<[f64; 24], FemrError> {
    check_finite(normal_pressure_pa, "normal_pressure_pa")?;
    let geom = shell4_geometry(coords)?;
    let gp = gauss_points_2();
    let mut f_local = [0.0_f64; 24];

    for &xi in &gp {
        for &eta in &gp {
            let (det_j, _, n, _, _) =
                shell_jacobian_2d(&geom.local_coords, xi, eta, geom.diag_scale)?;
            for (a, &na) in n.iter().enumerate() {
                f_local[6 * a + 2] += na * normal_pressure_pa * det_j;
            }
        }
    }

    Ok(rotate_vec_blocks(&geom.frame, &f_local, true))
}

/// Computes the `24x24` global consistent mass matrix for a 4-node Mindlin-Reissner shell
/// element using `2x2` Gauss-Legendre integration.
///
/// Assigns translational mass density `rho * t` to `[ux, uy, uz]`, Mindlin rotary inertia
/// `rho * t^3 / 12` to `[rx, ry]`, and stabilized inertia `1e-3 * rho * t^3 / 12` to `rz`.
pub fn shell4_global_mass(
    coords: [[f64; 3]; 4],
    section: &ShellSection,
    density_kg_m3: f64,
) -> Result<[[f64; 24]; 24], FemrError> {
    section.validate()?;
    check_non_negative(density_kg_m3, "density_kg_m3")?;
    let geom = shell4_geometry(coords)?;

    let t = section.thickness_m;
    let m_trans = density_kg_m3 * t;
    let m_rot = density_kg_m3 * t.powi(3) / 12.0;
    let m_drill = DRILL_MASS_FACTOR * m_rot;

    let gp = gauss_points_2();
    let mut m_local = [[0.0_f64; 24]; 24];

    for &xi in &gp {
        for &eta in &gp {
            let (det_j, _, n, _, _) =
                shell_jacobian_2d(&geom.local_coords, xi, eta, geom.diag_scale)?;
            for a in 0..4 {
                for b in a..4 {
                    let nn = n[a] * n[b] * det_j;
                    let ra = 6 * a;
                    let cb = 6 * b;
                    m_local[ra][cb] += m_trans * nn;
                    m_local[ra + 1][cb + 1] += m_trans * nn;
                    m_local[ra + 2][cb + 2] += m_trans * nn;
                    m_local[ra + 3][cb + 3] += m_rot * nn;
                    m_local[ra + 4][cb + 4] += m_rot * nn;
                    m_local[ra + 5][cb + 5] += m_drill * nn;
                }
            }
        }
    }

    symmetrize_from_upper(&mut m_local);
    apply_warping_offset(&mut m_local, &geom.local_coords);
    symmetrize(&mut m_local);
    Ok(rotate_block_diagonal(&geom.frame, &m_local))
}

fn shell4_geometry(coords: [[f64; 3]; 4]) -> Result<ShellGeometry, FemrError> {
    check_coords_finite(&coords, "shell4 node coordinates")?;
    let [p0, p1, p2, p3] = coords;

    let edges = [sub3(p1, p0), sub3(p2, p1), sub3(p3, p2), sub3(p0, p3)];
    for edge in edges {
        if norm3(edge) <= GEOM_LEN_TOL {
            return Err(FemrError::DegenerateGeometry(
                "Shell4 element has a zero-length edge".to_string(),
            ));
        }
    }

    let d02 = sub3(p2, p0);
    let d13 = sub3(p3, p1);
    let l02 = norm3(d02);
    let l13 = norm3(d13);
    if l02 <= GEOM_LEN_TOL || l13 <= GEOM_LEN_TOL {
        return Err(FemrError::DegenerateGeometry(
            "Shell4 element has a collapsed diagonal".to_string(),
        ));
    }

    let n_raw = cross3(d02, d13);
    let n_len = norm3(n_raw);
    let diag_scale = l02 * l13;
    if n_len / diag_scale <= GEOM_SIN_TOL {
        return Err(FemrError::DegenerateGeometry(
            "Shell4 element has degenerate or self-intersecting area".to_string(),
        ));
    }
    let e3 = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];

    let u02 = [d02[0] / l02, d02[1] / l02, d02[2] / l02];
    let u13 = [d13[0] / l13, d13[1] / l13, d13[2] / l13];
    let d_xi = sub3(u02, u13);
    let proj_xi = dot3(d_xi, e3);
    let v1_cand = [
        d_xi[0] - proj_xi * e3[0],
        d_xi[1] - proj_xi * e3[1],
        d_xi[2] - proj_xi * e3[2],
    ];

    let v1 = if norm3(v1_cand) > GEOM_LEN_TOL {
        v1_cand
    } else {
        let e01 = sub3(p1, p0);
        let proj_01 = dot3(e01, e3);
        [
            e01[0] - proj_01 * e3[0],
            e01[1] - proj_01 * e3[1],
            e01[2] - proj_01 * e3[2],
        ]
    };

    let e1 = normalize3(v1, "Shell4 local e1")?;
    let e2 = normalize3(cross3(e3, e1), "Shell4 local e2")?;
    let frame = [e1, e2, e3];

    let mut center = [0.0_f64; 3];
    for pt in &coords {
        center[0] += 0.25 * pt[0];
        center[1] += 0.25 * pt[1];
        center[2] += 0.25 * pt[2];
    }

    let mut local_coords = [[0.0_f64; 3]; 4];
    for (pt, out) in coords.iter().zip(local_coords.iter_mut()) {
        let rel = sub3(*pt, center);
        *out = [dot3(rel, e1), dot3(rel, e2), dot3(rel, e3)];
    }

    let gp = gauss_points_2();
    let mut area_m2 = 0.0_f64;
    for &xi in &gp {
        for &eta in &gp {
            let (det_j, _, _, _, _) = shell_jacobian_2d(&local_coords, xi, eta, diag_scale)?;
            area_m2 += det_j;
        }
    }

    Ok(ShellGeometry {
        frame,
        local_coords,
        area_m2,
        diag_scale,
    })
}

type ShellJacobian2d = (f64, [[f64; 2]; 2], [f64; 4], [f64; 4], [f64; 4]);
type ShellConstitutive = ([[f64; 3]; 3], [[f64; 3]; 3], [f64; 2], f64);

fn shell_jacobian_2d(
    local_coords: &[[f64; 3]; 4],
    xi: f64,
    eta: f64,
    diag_scale: f64,
) -> Result<ShellJacobian2d, FemrError> {
    let mut n = [0.0_f64; 4];
    let mut dn_dxi = [0.0_f64; 4];
    let mut dn_deta = [0.0_f64; 4];
    let mut j = [[0.0_f64; 2]; 2];

    for (a, &(na, nb)) in NAT_NODES.iter().enumerate() {
        n[a] = 0.25 * (1.0 + na * xi) * (1.0 + nb * eta);
        let dxi = 0.25 * na * (1.0 + nb * eta);
        let deta = 0.25 * nb * (1.0 + na * xi);
        dn_dxi[a] = dxi;
        dn_deta[a] = deta;
        j[0][0] += dxi * local_coords[a][0];
        j[0][1] += dxi * local_coords[a][1];
        j[1][0] += deta * local_coords[a][0];
        j[1][1] += deta * local_coords[a][1];
    }

    let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    if !(det.is_finite() && det > 1e-12 * diag_scale) {
        return Err(FemrError::DegenerateGeometry(format!(
            "Shell4 element has non-positive 2D Jacobian determinant ({det})"
        )));
    }

    let inv_det = 1.0 / det;
    let inv_j = [
        [j[1][1] * inv_det, -j[0][1] * inv_det],
        [-j[1][0] * inv_det, j[0][0] * inv_det],
    ];

    let mut dn_dx = [0.0_f64; 4];
    let mut dn_dy = [0.0_f64; 4];
    for a in 0..4 {
        dn_dx[a] = inv_j[0][0] * dn_dxi[a] + inv_j[0][1] * dn_deta[a];
        dn_dy[a] = inv_j[1][0] * dn_dxi[a] + inv_j[1][1] * dn_deta[a];
    }

    Ok((det, inv_j, n, dn_dx, dn_dy))
}

fn mitc4_edge_gamma(local_coords: &[[f64; 3]; 4], start: usize, end: usize) -> [f64; 24] {
    let dx = 0.5 * (local_coords[end][0] - local_coords[start][0]);
    let dy = 0.5 * (local_coords[end][1] - local_coords[start][1]);
    let mut row = [0.0_f64; 24];
    row[6 * start + 2] -= 0.5;
    row[6 * end + 2] += 0.5;
    row[6 * start + 4] += 0.5 * dx;
    row[6 * end + 4] += 0.5 * dx;
    row[6 * start + 3] -= 0.5 * dy;
    row[6 * end + 3] -= 0.5 * dy;
    row
}

fn shell_constitutive(
    thickness_m: f64,
    material: &Material,
) -> Result<ShellConstitutive, FemrError> {
    let bend_scale = thickness_m.powi(3) / 12.0;

    let (dm, g_xz, g_yz, e_drill) = match material.kind {
        MaterialKind::Isotropic {
            elastic_modulus_pa,
            poisson_ratio,
            ..
        } => {
            let c = elastic_modulus_pa / (1.0 - poisson_ratio * poisson_ratio);
            let g = material.shear_modulus_pa()?;
            let dm = [
                [c, c * poisson_ratio, 0.0],
                [c * poisson_ratio, c, 0.0],
                [0.0, 0.0, c * 0.5 * (1.0 - poisson_ratio)],
            ];
            (dm, g, g, elastic_modulus_pa)
        }
        MaterialKind::Orthotropic {
            ex_pa,
            ey_pa,
            nu_xy,
            g_xy_pa,
            g_yz_pa,
            g_xz_pa,
            ..
        } => {
            let nu_yx = nu_xy * (ey_pa / ex_pa);
            let denom = 1.0 - nu_xy * nu_yx;
            let dm = [
                [ex_pa / denom, nu_xy * ey_pa / denom, 0.0],
                [nu_xy * ey_pa / denom, ey_pa / denom, 0.0],
                [0.0, 0.0, g_xy_pa],
            ];
            (dm, g_xz_pa, g_yz_pa, 0.5 * (ex_pa + ey_pa))
        }
    };

    let mut dm_t = [[0.0_f64; 3]; 3];
    let mut db = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            dm_t[r][c] = thickness_m * dm[r][c];
            db[r][c] = bend_scale * dm[r][c];
        }
    }

    let ds_diag = [
        SHEAR_CORRECTION * g_xz * thickness_m,
        SHEAR_CORRECTION * g_yz * thickness_m,
    ];
    let k_drill = DRILL_ALPHA * e_drill * thickness_m;
    Ok((dm_t, db, ds_diag, k_drill))
}

fn mul_3x24(d: &[[f64; 3]; 3], b: &[[f64; 24]; 3]) -> [[f64; 24]; 3] {
    let mut out = [[0.0_f64; 24]; 3];
    for (r, d_row) in d.iter().enumerate() {
        for j in 0..24 {
            out[r][j] = d_row[0] * b[0][j] + d_row[1] * b[1][j] + d_row[2] * b[2][j];
        }
    }
    out
}

/// Applies rigid-link offset `u_plane = H * u_node` (`H^T * M * H`) when nodes lie off
/// the projected mean plane (`z_a != 0`), preserving exact 3D rigid-body rotational invariance.
fn apply_warping_offset(m: &mut [[f64; 24]; 24], local_coords: &[[f64; 3]; 4]) {
    if local_coords.iter().all(|c| c[2].abs() <= GEOM_LEN_TOL) {
        return;
    }

    for row in m.iter_mut() {
        for (b, loc_b) in local_coords.iter().enumerate() {
            let zb = loc_b[2];
            let off = 6 * b;
            row[off + 4] -= zb * row[off];
            row[off + 3] += zb * row[off + 1];
        }
    }

    for (a, loc_a) in local_coords.iter().enumerate() {
        let za = loc_a[2];
        let off = 6 * a;
        for c in 0..24 {
            m[off + 4][c] -= za * m[off][c];
            m[off + 3][c] += za * m[off + 1][c];
        }
    }
}

#[cfg(test)]
mod tests {
    use femr_core::{FemrError, Material, MaterialId, MaterialKind, ShellSection};

    use super::{
        mitc4_global_stiffness, mitc4_uniform_pressure_load_global, shell4_global_mass,
        shell4_global_stiffness, shell4_local_frame,
    };
    use crate::math::{cross3, dot3};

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

    fn jacobi_eigenvalues_24(mat: &[[f64; 24]; 24]) -> [f64; 24] {
        let mut a = *mat;
        let max_v = max_abs_24(&a);
        let tol = 1e-14 * max_v.max(1.0);

        for _ in 0..10_000 {
            let mut p = 0_usize;
            let mut q = 1_usize;
            let mut max_off = 0.0_f64;
            for (i, row) in a.iter().enumerate() {
                for (j, &val) in row.iter().enumerate().skip(i + 1) {
                    if val.abs() > max_off {
                        max_off = val.abs();
                        p = i;
                        q = j;
                    }
                }
            }
            if max_off <= tol {
                break;
            }
            let app = a[p][p];
            let aqq = a[q][q];
            let apq = a[p][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = (1.0 + t * t).sqrt().recip();
            let s = t * c;

            for i in 0..24 {
                if i != p && i != q {
                    let aip = a[i][p];
                    let aiq = a[i][q];
                    a[i][p] = c * aip - s * aiq;
                    a[p][i] = a[i][p];
                    a[i][q] = s * aip + c * aiq;
                    a[q][i] = a[i][q];
                }
            }
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
        }

        let mut eigs = [0.0_f64; 24];
        for (i, out) in eigs.iter_mut().enumerate() {
            *out = a[i][i];
        }
        eigs.sort_by(f64::total_cmp);
        eigs
    }

    fn solve_dense(a: &mut [Vec<f64>], b: &mut [f64]) -> Result<Vec<f64>, FemrError> {
        let n = b.len();
        for col in 0..n {
            let mut piv = col;
            let mut max_val = a[col][col].abs();
            for (r, row) in a.iter().enumerate().skip(col + 1) {
                if row[col].abs() > max_val {
                    max_val = row[col].abs();
                    piv = r;
                }
            }
            if max_val <= 1e-18 {
                return Err(FemrError::DegenerateGeometry(
                    "singular test matrix".to_string(),
                ));
            }
            a.swap(col, piv);
            b.swap(col, piv);
            let diag = a[col][col];
            for r in (col + 1)..n {
                let factor = a[r][col] / diag;
                for c in col..n {
                    a[r][c] -= factor * a[col][c];
                }
                b[r] -= factor * b[col];
            }
        }
        let mut x = vec![0.0_f64; n];
        for r in (0..n).rev() {
            let mut rhs = b[r];
            for c in (r + 1)..n {
                rhs -= a[r][c] * x[c];
            }
            x[r] = rhs / a[r][r];
        }
        Ok(x)
    }

    fn check_rbm_and_symmetry(
        coords: [[f64; 3]; 4],
        section: &ShellSection,
        material: &Material,
        abs_tol: Option<f64>,
    ) -> Result<(), FemrError> {
        let k = shell4_global_stiffness(coords, section, material)?;
        let max_k = max_abs_24(&k);
        assert!(max_k > 0.0);

        for (i, row) in k.iter().enumerate() {
            for (j, &k_ij) in row.iter().enumerate() {
                assert!((k_ij - k[j][i]).abs() < 1e-14 * max_k);
            }
        }

        for axis in 0..3 {
            let mut u_trans = [0.0_f64; 24];
            for a in 0..4 {
                u_trans[6 * a + axis] = 1.0;
            }
            let e_trans = quad_form_24(&k, &u_trans);
            assert!(e_trans.abs() < 1e-11 * max_k * 4.0);
            if let Some(tol) = abs_tol {
                assert!(e_trans.abs() < tol);
            }

            let mut omega = [0.0_f64; 3];
            omega[axis] = 1.0;
            let mut u_rot = [0.0_f64; 24];
            let mut norm_sq = 0.0_f64;
            for (a, &pt) in coords.iter().enumerate() {
                let d = cross3(omega, pt);
                u_rot[6 * a] = d[0];
                u_rot[6 * a + 1] = d[1];
                u_rot[6 * a + 2] = d[2];
                u_rot[6 * a + 3] = omega[0];
                u_rot[6 * a + 4] = omega[1];
                u_rot[6 * a + 5] = omega[2];
            }
            for val in u_rot {
                norm_sq += val * val;
            }
            let e_rot = quad_form_24(&k, &u_rot);
            assert!(e_rot.abs() < 1e-11 * max_k * norm_sq);
            if let Some(tol) = abs_tol {
                assert!(e_rot.abs() < tol);
            }
        }
        Ok(())
    }

    #[test]
    fn frame_and_degeneracy_checks() -> Result<(), FemrError> {
        let coords = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.5, 0.0],
            [0.0, 1.5, 0.0],
        ];
        let (frame, area) = shell4_local_frame(coords)?;
        assert!((area - 3.0).abs() < 1e-12);
        assert!((dot3(cross3(frame[0], frame[1]), frame[2]) - 1.0).abs() < 1e-12);

        let bowtie = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        assert!(matches!(
            shell4_local_frame(bowtie),
            Err(FemrError::DegenerateGeometry(_))
        ));
        Ok(())
    }

    #[test]
    fn exact_six_zero_eigenvalues_and_symmetry() -> Result<(), FemrError> {
        let steel = Material::steel_s355(MaterialId(1));
        let cases = [
            (
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                0.05,
            ),
            (
                [
                    [1.0, 2.0, 0.5],
                    [2.2, 2.3, 0.8],
                    [2.0, 3.5, 1.15],
                    [0.9, 3.1, 0.85],
                ],
                0.02,
            ),
            (
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.05, 0.95, 0.0],
                    [0.05, 1.0, 0.0],
                ],
                0.001,
            ),
        ];

        for (coords, thickness) in cases {
            let sec = ShellSection::new(thickness)?;
            let k = mitc4_global_stiffness(coords, &sec, &steel)?;
            let max_k = max_abs_24(&k);
            for (i, row) in k.iter().enumerate() {
                for (j, &k_ij) in row.iter().enumerate() {
                    assert!((k_ij - k[j][i]).abs() <= 1e-15 * max_k);
                }
            }

            let eigs = jacobi_eigenvalues_24(&k);
            let lambda_max = eigs[23];
            assert!(lambda_max > 0.0);

            // Exactly 6 rigid-body zero eigenvalues.
            for &zero_ev in &eigs[0..6] {
                assert!(zero_ev.abs() < 1e-10 * lambda_max);
            }
            // All remaining 18 deformation modes are strictly positive (no hourglass modes).
            for &pos_ev in &eigs[6..24] {
                assert!(pos_ev > 1e-12 * lambda_max);
            }
        }
        Ok(())
    }

    #[test]
    fn rigid_body_nullspace_inclined_and_warped_3d() -> Result<(), FemrError> {
        let planar_3d = [
            [1.0, 2.0, 0.5],
            [2.2, 2.3, 0.8],
            [2.0, 3.5, 1.15],
            [0.9, 3.1, 0.85],
        ];
        let warped_3d = [
            [1.0, 2.0, 0.5],
            [2.2, 2.3, 0.8],
            [2.0, 3.5, 1.35],
            [0.9, 3.1, 1.0],
        ];
        let sec = ShellSection::new(0.02)?;
        let steel = Material::steel_s355(MaterialId(1));
        let unit = Material::new(
            MaterialId(2),
            "Unit",
            MaterialKind::Isotropic {
                elastic_modulus_pa: 1.0,
                poisson_ratio: 0.3,
                density_kg_m3: 1.0,
                thermal_coeff_per_k: 0.0,
            },
        )?;

        check_rbm_and_symmetry(planar_3d, &sec, &steel, None)?;
        check_rbm_and_symmetry(warped_3d, &sec, &steel, None)?;
        check_rbm_and_symmetry(planar_3d, &sec, &unit, Some(1e-9))?;
        check_rbm_and_symmetry(warped_3d, &sec, &unit, Some(1e-9))?;
        Ok(())
    }

    #[test]
    fn shell_mass_conservation_and_uniform_pressure_load_3d() -> Result<(), FemrError> {
        let coords = [
            [0.0, 0.0, 0.0],
            [2.0, 1.0, 0.5],
            [1.5, 3.0, 1.5],
            [-0.5, 2.0, 1.0],
        ];
        let sec = ShellSection::new(0.15)?;
        let rho = 2500.0;
        let (frame, area) = shell4_local_frame(coords)?;
        let exact_mass = rho * sec.thickness_m * area;

        let m = shell4_global_mass(coords, &sec, rho)?;
        for axis in 0..3 {
            let mut u = [0.0_f64; 24];
            for a in 0..4 {
                u[6 * a + axis] = 1.0;
            }
            assert!((quad_form_24(&m, &u) - exact_mass).abs() < 1e-10 * exact_mass);
        }

        let pressure = -5_000.0;
        let f_glob = mitc4_uniform_pressure_load_global(coords, pressure)?;
        let mut f_sum = [0.0_f64; 3];
        for a in 0..4 {
            f_sum[0] += f_glob[6 * a];
            f_sum[1] += f_glob[6 * a + 1];
            f_sum[2] += f_glob[6 * a + 2];
        }
        for axis in 0..3 {
            let expected = pressure * area * frame[2][axis];
            assert!((f_sum[axis] - expected).abs() < 1e-9 * (pressure.abs() * area));
        }
        Ok(())
    }

    #[test]
    fn thin_plate_mitc4_patch_test_zero_shear_locking() -> Result<(), FemrError> {
        // Distorted quadrilateral thin plate (L / t = 1000).
        let coords = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.1, 0.9, 0.0],
            [0.1, 1.0, 0.0],
        ];
        let t = 0.001;
        let sec = ShellSection::new(t)?;
        let e = 210.0e9;
        let nu = 0.3;
        let mat = Material::steel_s355(MaterialId(1));

        let k = shell4_global_stiffness(coords, &sec, &mat)?;
        let (_, area) = shell4_local_frame(coords)?;

        // Constant curvature field: w = 0.5*kx*x^2 + 0.5*ky*y^2 + kxy*x*y.
        let (kx, ky, kxy) = (1.0_f64, 0.5_f64, 0.3_f64);
        let mut u_patch = [0.0_f64; 24];
        for (a, &pt) in coords.iter().enumerate() {
            let (x, y) = (pt[0], pt[1]);
            u_patch[6 * a + 2] = 0.5 * kx * x * x + 0.5 * ky * y * y + kxy * x * y;
            u_patch[6 * a + 3] = ky * y + kxy * x;
            u_patch[6 * a + 4] = -(kx * x + kxy * y);
        }
        let num_energy = 0.5 * quad_form_24(&k, &u_patch);

        let cb = e / (1.0 - nu * nu) * t.powi(3) / 12.0;
        let kappa = [-kx, -ky, -2.0 * kxy];
        let db = [
            [cb, cb * nu, 0.0],
            [cb * nu, cb, 0.0],
            [0.0, 0.0, cb * 0.5 * (1.0 - nu)],
        ];
        let mut exact_density = 0.0_f64;
        for r in 0..3 {
            for c in 0..3 {
                exact_density += kappa[r] * db[r][c] * kappa[c];
            }
        }
        let exact_energy = 0.5 * area * exact_density;
        assert!((num_energy - exact_energy).abs() / exact_energy < 1e-8);

        // Multi-element thin cantilever plate strip (L = 1.0, W = 0.2, t = 0.001 => L/t = 1000).
        let n_el = 8_usize;
        let length = 1.0_f64;
        let width = 0.2_f64;
        let dx = length / (n_el as f64);
        let mat_nu0 = Material::new(
            MaterialId(3),
            "PlateNu0",
            MaterialKind::Isotropic {
                elastic_modulus_pa: e,
                poisson_ratio: 0.0,
                density_kg_m3: 7850.0,
                thermal_coeff_per_k: 0.0,
            },
        )?;
        let ke = shell4_global_stiffness(
            [
                [0.0, 0.0, 0.0],
                [dx, 0.0, 0.0],
                [dx, width, 0.0],
                [0.0, width, 0.0],
            ],
            &sec,
            &mat_nu0,
        )?;

        let n_nodes = 2 * (n_el + 1);
        let total_dofs = 6 * n_nodes;
        let mut k_glob = vec![vec![0.0_f64; total_dofs]; total_dofs];
        for el in 0..n_el {
            let nodes = [2 * el, 2 * (el + 1), 2 * (el + 1) + 1, 2 * el + 1];
            let mut map = [0_usize; 24];
            for (local_n, &gn) in nodes.iter().enumerate() {
                for d in 0..6 {
                    map[6 * local_n + d] = 6 * gn + d;
                }
            }
            for (i, &gi) in map.iter().enumerate() {
                for (j, &gj) in map.iter().enumerate() {
                    k_glob[gi][gj] += ke[i][j];
                }
            }
        }

        let free_n = total_dofs - 12;
        let mut a = vec![vec![0.0_f64; free_n]; free_n];
        for (i, row) in a.iter_mut().enumerate() {
            row.copy_from_slice(&k_glob[12 + i][12..total_dofs]);
        }
        let mut rhs = vec![0.0_f64; free_n];
        let p_tip = 1.0_f64;
        rhs[6 * (2 * n_el - 2) + 2] = 0.5 * p_tip;
        rhs[6 * (2 * n_el - 1) + 2] = 0.5 * p_tip;

        let u_free = solve_dense(&mut a, &mut rhs)?;
        let w_tip = u_free[6 * (2 * n_el - 2) + 2];
        let i_plate = width * t.powi(3) / 12.0;
        let w_kirchhoff = p_tip * length.powi(3) / (3.0 * e * i_plate);
        assert!((w_tip - w_kirchhoff).abs() / w_kirchhoff < 0.01);

        // Coplanar quad pinned only on translations remains invertible via drilling stabilization.
        let mut pinned_free = Vec::new();
        for dof in 0..24 {
            if !matches!(dof, 0 | 1 | 2 | 7 | 8 | 20) {
                pinned_free.push(dof);
            }
        }
        let nf = pinned_free.len();
        let mut a_pin = vec![vec![0.0_f64; nf]; nf];
        for (i, &fi) in pinned_free.iter().enumerate() {
            for (j, &fj) in pinned_free.iter().enumerate() {
                a_pin[i][j] = k[fi][fj];
            }
        }
        let mut b_pin = vec![0.0_f64; nf];
        b_pin[2] = 100.0;
        let u_pin = solve_dense(&mut a_pin, &mut b_pin)?;
        assert!(u_pin[2].is_finite() && u_pin[2] > 0.0);
        Ok(())
    }
}
