//! 3-node Mindlin-Reissner `MITC3+` triangular shell element formulation in SI units.
//!
//! Each node carries six DOFs in canonical order `[ux, uy, uz, rx, ry, rz]` (`18` DOFs total).
//! Combines a constant-strain triangle (CST) membrane, Hughes-Brezzi continuum-spin drilling
//! stabilization (`alpha = 1e-4`), Mindlin-Reissner bending, and the Lee-Bathe MITC3 covariant
//! assumed transverse shear tying scheme at the three edge midpoints to eliminate shear locking
//! on thin plates (`t / L = 1e-3`) while preserving all six rigid-body modes and exact rank (`12`).

use femr_core::{FemrError, Material, MaterialKind, ShellSection};

use crate::laminate::{LaminateAbd, LaminateSection, compute_abd_matrix};
use crate::math::{
    GEOM_LEN_TOL, GEOM_SIN_TOL, check_coords_finite, check_finite, check_non_negative, cross3,
    dot3, norm3, normalize3, rotate_block_diagonal, rotate_vec_blocks, sub3, symmetrize_from_upper,
};

const SHEAR_CORRECTION: f64 = 5.0 / 6.0;
const DRILL_ALPHA: f64 = 1e-4;
const DRILL_MASS_FACTOR: f64 = 1e-3;

/// Three-point edge-midpoint Gauss quadrature on the reference triangle `(r, s)`, exact for
/// polynomials of degree `<= 2` (each point has weight `1/6`, so `w * det_J = area / 3`).
const TRI_GP_3: [(f64, f64); 3] = [(0.5, 0.0), (0.0, 0.5), (0.5, 0.5)];

struct TriShellGeometry {
    frame: [[f64; 3]; 3],
    local_xy: [[f64; 2]; 3],
    area_m2: f64,
    inv_j: [[f64; 2]; 2],
    dn_dx: [f64; 3],
    dn_dy: [f64; 3],
}

/// Computes the orthonormal local tangent-plane frame `[e1, e2, e3]` and triangle area (`m^2`)
/// for a 3-node triangular shell element in counter-clockwise node order `[p0, p1, p2]`.
///
/// `e1` is aligned along edge `p0 -> p1`, `e3` is the unit normal `(p1 - p0) x (p2 - p0)`,
/// and `e2 = e3 x e1`.
pub fn mitc3_local_frame(coords: [[f64; 3]; 3]) -> Result<([[f64; 3]; 3], f64), FemrError> {
    let geom = tri_geometry(coords)?;
    Ok((geom.frame, geom.area_m2))
}

/// Computes the `18x18` global elastic stiffness matrix for a 3-node Mindlin-Reissner `MITC3+`
/// triangular shell element with homogeneous [`ShellSection`] and [`Material`].
pub fn mitc3_global_stiffness(
    coords: [[f64; 3]; 3],
    section: &ShellSection,
    material: &Material,
) -> Result<[[f64; 18]; 18], FemrError> {
    section.validate()?;
    material.validate()?;
    let (abd, k_drill) = homogeneous_abd_and_drill(section.thickness_m, material)?;
    mitc3_stiffness_from_abd(coords, &abd, k_drill)
}

/// Computes the `18x18` global elastic stiffness matrix for a 3-node `MITC3+` triangular shell
/// element with a multi-ply composite [`LaminateSection`] (`A`, `B`, `D`, and shear `H`).
pub fn mitc3_laminate_global_stiffness(
    coords: [[f64; 3]; 3],
    section: &LaminateSection,
) -> Result<[[f64; 18]; 18], FemrError> {
    let abd = compute_abd_matrix(section)?;
    let a_mean = 0.5 * (abd.a[0][0] + abd.a[1][1]);
    let nu_eff = if a_mean > 0.0 {
        (abd.a[0][1] / a_mean).clamp(-0.99, 0.99)
    } else {
        0.0
    };
    let k_drill = DRILL_ALPHA * a_mean * (1.0 - nu_eff * nu_eff);
    mitc3_stiffness_from_abd(coords, &abd, k_drill)
}

/// Computes the consistent `18`-DOF global nodal load vector for a uniform surface pressure
/// `normal_pressure_pa` (`Pa = N/m^2`) acting along the local element normal `+e3`.
pub fn mitc3_uniform_pressure_load_global(
    coords: [[f64; 3]; 3],
    normal_pressure_pa: f64,
) -> Result<[f64; 18], FemrError> {
    check_finite(normal_pressure_pa, "normal_pressure_pa")?;
    let geom = tri_geometry(coords)?;
    let nodal_fz = normal_pressure_pa * geom.area_m2 / 3.0;
    let mut f_local = [0.0_f64; 18];
    for a in 0..3 {
        f_local[6 * a + 2] = nodal_fz;
    }
    Ok(rotate_vec_blocks(&geom.frame, &f_local, true))
}

/// Computes the `18x18` global consistent mass matrix for a 3-node Mindlin-Reissner triangular
/// shell element using exact 3-point triangle quadrature.
pub fn mitc3_global_mass(
    coords: [[f64; 3]; 3],
    section: &ShellSection,
    density_kg_m3: f64,
) -> Result<[[f64; 18]; 18], FemrError> {
    section.validate()?;
    check_non_negative(density_kg_m3, "density_kg_m3")?;
    let geom = tri_geometry(coords)?;

    let t = section.thickness_m;
    let m_trans = density_kg_m3 * t;
    let m_rot = density_kg_m3 * t.powi(3) / 12.0;
    let m_drill = DRILL_MASS_FACTOR * m_rot;

    let gp_weight = geom.area_m2 / 3.0;
    let mut m_local = [[0.0_f64; 18]; 18];

    for &(r, s) in &TRI_GP_3 {
        let n = [1.0 - r - s, r, s];
        for a in 0..3 {
            for b in a..3 {
                let nn = n[a] * n[b] * gp_weight;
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

    symmetrize_from_upper(&mut m_local);
    Ok(rotate_block_diagonal(&geom.frame, &m_local))
}

fn mitc3_stiffness_from_abd(
    coords: [[f64; 3]; 3],
    abd: &LaminateAbd,
    k_drill: f64,
) -> Result<[[f64; 18]; 18], FemrError> {
    let geom = tri_geometry(coords)?;

    // Constant CST membrane strain-displacement matrix B_m and Mindlin bending matrix B_b.
    let mut bm = [[0.0_f64; 18]; 3];
    let mut bb = [[0.0_f64; 18]; 3];
    for a in 0..3 {
        let off = 6 * a;
        let dx = geom.dn_dx[a];
        let dy = geom.dn_dy[a];

        bm[0][off] = dx;
        bm[1][off + 1] = dy;
        bm[2][off] = dy;
        bm[2][off + 1] = dx;

        bb[0][off + 4] = dx;
        bb[1][off + 3] = -dy;
        bb[2][off + 4] = dy;
        bb[2][off + 3] = -dx;
    }

    let a_bm = mul_3x18(&abd.a, &bm);
    let b_bb = mul_3x18(&abd.b, &bb);
    let b_bm = mul_3x18(&abd.b, &bm);
    let d_bb = mul_3x18(&abd.d, &bb);

    let mut k_local = [[0.0_f64; 18]; 18];

    // Membrane, bending, and bending-extension coupling (exact over triangle via area).
    for i in 0..18 {
        for j in i..18 {
            let km = bm[0][i] * a_bm[0][j] + bm[1][i] * a_bm[1][j] + bm[2][i] * a_bm[2][j];
            let kb = bb[0][i] * d_bb[0][j] + bb[1][i] * d_bb[1][j] + bb[2][i] * d_bb[2][j];
            let kmb = bm[0][i] * b_bb[0][j]
                + bm[1][i] * b_bb[1][j]
                + bm[2][i] * b_bb[2][j]
                + bb[0][i] * b_bm[0][j]
                + bb[1][i] * b_bm[1][j]
                + bb[2][i] * b_bm[2][j];
            k_local[i][j] += (km + kb + kmb) * geom.area_m2;
        }
    }

    // MITC3 covariant assumed transverse shear tying on the three edges:
    //   g_rA on edge 0->1, g_sB on edge 0->2, g_dC on edge 1->2,
    //   c_s = g_sB - g_rA - g_dC,
    //   gamma_rt(r, s) = g_rA + c_s * s,  gamma_st(r, s) = g_sB - c_s * r.
    let g_ra = mitc3_edge_gamma(&geom.local_xy, 0, 1);
    let g_sb = mitc3_edge_gamma(&geom.local_xy, 0, 2);
    let g_dc = mitc3_edge_gamma(&geom.local_xy, 1, 2);
    let mut c_s = [0.0_f64; 18];
    for j in 0..18 {
        c_s[j] = g_sb[j] - g_ra[j] - g_dc[j];
    }

    let gp_weight = geom.area_m2 / 3.0;
    for &(r, s) in &TRI_GP_3 {
        let n = [1.0 - r - s, r, s];

        let mut bs = [[0.0_f64; 18]; 2];
        for j in 0..18 {
            let g_rt = g_ra[j] + c_s[j] * s;
            let g_st = g_sb[j] - c_s[j] * r;
            bs[0][j] = geom.inv_j[0][0] * g_rt + geom.inv_j[0][1] * g_st;
            bs[1][j] = geom.inv_j[1][0] * g_rt + geom.inv_j[1][1] * g_st;
        }

        let mut b_drill = [0.0_f64; 18];
        for a in 0..3 {
            let off = 6 * a;
            b_drill[off] = 0.5 * geom.dn_dy[a];
            b_drill[off + 1] = -0.5 * geom.dn_dx[a];
            b_drill[off + 5] = n[a];
        }

        for i in 0..18 {
            let hs_0 = abd.h[0][0] * bs[0][i] + abd.h[0][1] * bs[1][i];
            let hs_1 = abd.h[1][0] * bs[0][i] + abd.h[1][1] * bs[1][i];
            for j in i..18 {
                let ks = hs_0 * bs[0][j] + hs_1 * bs[1][j];
                let kd = k_drill * b_drill[i] * b_drill[j];
                k_local[i][j] += (ks + kd) * gp_weight;
            }
        }
    }

    symmetrize_from_upper(&mut k_local);
    Ok(rotate_block_diagonal(&geom.frame, &k_local))
}

fn tri_geometry(coords: [[f64; 3]; 3]) -> Result<TriShellGeometry, FemrError> {
    check_coords_finite(&coords, "mitc3 node coordinates")?;
    let [p0, p1, p2] = coords;

    let e01 = sub3(p1, p0);
    let e02 = sub3(p2, p0);
    let e12 = sub3(p2, p1);
    let l01 = norm3(e01);
    let l02 = norm3(e02);
    let l12 = norm3(e12);
    if l01 <= GEOM_LEN_TOL || l02 <= GEOM_LEN_TOL || l12 <= GEOM_LEN_TOL {
        return Err(FemrError::DegenerateGeometry(
            "MITC3 element has a zero-length edge".to_string(),
        ));
    }

    let n_raw = cross3(e01, e02);
    let two_area = norm3(n_raw);
    if two_area / (l01 * l02) <= GEOM_SIN_TOL {
        return Err(FemrError::DegenerateGeometry(
            "MITC3 element has degenerate or collinear vertices".to_string(),
        ));
    }

    let e3 = [
        n_raw[0] / two_area,
        n_raw[1] / two_area,
        n_raw[2] / two_area,
    ];
    let e1 = normalize3(e01, "MITC3 local e1")?;
    let e2 = normalize3(cross3(e3, e1), "MITC3 local e2")?;
    let frame = [e1, e2, e3];

    let centroid = [
        (p0[0] + p1[0] + p2[0]) / 3.0,
        (p0[1] + p1[1] + p2[1]) / 3.0,
        (p0[2] + p1[2] + p2[2]) / 3.0,
    ];
    let mut local_xy = [[0.0_f64; 2]; 3];
    for (pt, out) in coords.iter().zip(local_xy.iter_mut()) {
        let rel = sub3(*pt, centroid);
        *out = [dot3(rel, e1), dot3(rel, e2)];
    }

    let j00 = local_xy[1][0] - local_xy[0][0];
    let j01 = local_xy[1][1] - local_xy[0][1];
    let j10 = local_xy[2][0] - local_xy[0][0];
    let j11 = local_xy[2][1] - local_xy[0][1];
    let det_j = j00 * j11 - j01 * j10;
    if !(det_j.is_finite() && det_j > 1e-12 * l01 * l02) {
        return Err(FemrError::DegenerateGeometry(format!(
            "MITC3 element has non-positive 2D Jacobian determinant ({det_j})"
        )));
    }

    let inv_det = 1.0 / det_j;
    let inv_j = [
        [j11 * inv_det, -j01 * inv_det],
        [-j10 * inv_det, j00 * inv_det],
    ];

    let dn_dr = [-1.0, 1.0, 0.0];
    let dn_ds = [-1.0, 0.0, 1.0];
    let mut dn_dx = [0.0_f64; 3];
    let mut dn_dy = [0.0_f64; 3];
    for a in 0..3 {
        dn_dx[a] = inv_j[0][0] * dn_dr[a] + inv_j[0][1] * dn_ds[a];
        dn_dy[a] = inv_j[1][0] * dn_dr[a] + inv_j[1][1] * dn_ds[a];
    }

    Ok(TriShellGeometry {
        frame,
        local_xy,
        area_m2: 0.5 * det_j,
        inv_j,
        dn_dx,
        dn_dy,
    })
}

/// Evaluates the MITC3 covariant transverse shear strain along edge `start -> end` at its midpoint:
/// `(w_end - w_start) + 0.5 * (dx * (ry_start + ry_end) - dy * (rx_start + rx_end))`.
fn mitc3_edge_gamma(local_xy: &[[f64; 2]; 3], start: usize, end: usize) -> [f64; 18] {
    let dx = local_xy[end][0] - local_xy[start][0];
    let dy = local_xy[end][1] - local_xy[start][1];
    let mut row = [0.0_f64; 18];
    row[6 * start + 2] -= 1.0;
    row[6 * end + 2] += 1.0;
    row[6 * start + 4] += 0.5 * dx;
    row[6 * end + 4] += 0.5 * dx;
    row[6 * start + 3] -= 0.5 * dy;
    row[6 * end + 3] -= 0.5 * dy;
    row
}

fn homogeneous_abd_and_drill(
    thickness_m: f64,
    material: &Material,
) -> Result<(LaminateAbd, f64), FemrError> {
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

    let mut a = [[0.0_f64; 3]; 3];
    let mut d = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            a[r][c] = thickness_m * dm[r][c];
            d[r][c] = bend_scale * dm[r][c];
        }
    }
    let h = [
        [SHEAR_CORRECTION * g_xz * thickness_m, 0.0],
        [0.0, SHEAR_CORRECTION * g_yz * thickness_m],
    ];
    let k_drill = DRILL_ALPHA * e_drill * thickness_m;
    Ok((
        LaminateAbd {
            a,
            b: [[0.0; 3]; 3],
            d,
            h,
            total_thickness_m: thickness_m,
        },
        k_drill,
    ))
}

fn mul_3x18(d: &[[f64; 3]; 3], b: &[[f64; 18]; 3]) -> [[f64; 18]; 3] {
    let mut out = [[0.0_f64; 18]; 3];
    for (r, d_row) in d.iter().enumerate() {
        for j in 0..18 {
            out[r][j] = d_row[0] * b[0][j] + d_row[1] * b[1][j] + d_row[2] * b[2][j];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use femr_core::{FemrError, Material, MaterialId, ShellSection};

    use super::{
        mitc3_global_mass, mitc3_global_stiffness, mitc3_laminate_global_stiffness,
        mitc3_local_frame, mitc3_uniform_pressure_load_global,
    };
    use crate::laminate::{LaminatePly, LaminateSection};
    use crate::math::{cross3, dot3};

    fn max_abs_18(m: &[[f64; 18]; 18]) -> f64 {
        let mut max_v = 0.0_f64;
        for row in m {
            for &v in row {
                if v.abs() > max_v {
                    max_v = v.abs();
                }
            }
        }
        max_v
    }

    fn quad_form_18(m: &[[f64; 18]; 18], u: &[f64; 18]) -> f64 {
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

    fn jacobi_eigenvalues_18(mat: &[[f64; 18]; 18]) -> [f64; 18] {
        let mut a = *mat;
        let max_v = max_abs_18(&a);
        let tol = 1e-14 * max_v.max(1.0);

        for _ in 0..8_000 {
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

            for i in 0..18 {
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

        let mut eigs = [0.0_f64; 18];
        for (i, out) in eigs.iter_mut().enumerate() {
            *out = a[i][i];
        }
        eigs.sort_by(f64::total_cmp);
        eigs
    }

    fn solve_dense_6(a: &mut [[f64; 6]; 6], b: &mut [f64; 6]) -> Result<[f64; 6], FemrError> {
        for col in 0..6 {
            let mut piv = col;
            let mut max_v = a[col][col].abs();
            for (r, row) in a.iter().enumerate().skip(col + 1) {
                if row[col].abs() > max_v {
                    max_v = row[col].abs();
                    piv = r;
                }
            }
            if max_v <= 1e-18 {
                return Err(FemrError::DegenerateGeometry(
                    "singular 6x6 patch matrix".to_string(),
                ));
            }
            a.swap(col, piv);
            b.swap(col, piv);
            let diag = a[col][col];
            for r in (col + 1)..6 {
                let factor = a[r][col] / diag;
                for c in col..6 {
                    a[r][c] -= factor * a[col][c];
                }
                b[r] -= factor * b[col];
            }
        }
        let mut x = [0.0_f64; 6];
        for r in (0..6).rev() {
            let mut rhs = b[r];
            for c in (r + 1)..6 {
                rhs -= a[r][c] * x[c];
            }
            x[r] = rhs / a[r][r];
        }
        Ok(x)
    }

    #[test]
    fn mitc3_exact_six_zero_eigenvalues_and_3d_rbm() -> Result<(), FemrError> {
        let steel = Material::steel_s355(MaterialId(1));
        let coords_3d = [[1.0, 2.0, 0.5], [2.4, 2.3, 0.9], [1.6, 3.4, 1.25]];
        let sec = ShellSection::new(0.015)?;
        let (frame, area) = mitc3_local_frame(coords_3d)?;
        assert!(area > 0.0);
        assert!((dot3(cross3(frame[0], frame[1]), frame[2]) - 1.0).abs() < 1e-12);

        let k = mitc3_global_stiffness(coords_3d, &sec, &steel)?;
        let max_k = max_abs_18(&k);
        for (i, row) in k.iter().enumerate() {
            for (j, &k_ij) in row.iter().enumerate() {
                assert!((k_ij - k[j][i]).abs() <= 1e-14 * max_k);
            }
        }

        let eigs = jacobi_eigenvalues_18(&k);
        let lambda_max = eigs[17];
        assert!(lambda_max > 0.0);
        for &ev in &eigs[0..6] {
            assert!(
                ev.abs() < 1e-10 * lambda_max,
                "expected 0 RBM eig, got {ev}"
            );
        }
        for &ev in &eigs[6..18] {
            assert!(ev > 1e-12 * lambda_max, "spurious zero mode {ev}");
        }

        // Check mass conservation and uniform pressure load sum.
        let rho = 7850.0;
        let m = mitc3_global_mass(coords_3d, &sec, rho)?;
        let exact_mass = rho * sec.thickness_m * area;
        for axis in 0..3 {
            let mut u = [0.0_f64; 18];
            for a in 0..3 {
                u[6 * a + axis] = 1.0;
            }
            assert!((quad_form_18(&m, &u) - exact_mass).abs() < 1e-10 * exact_mass);
        }

        let pressure = -2_500.0;
        let f_glob = mitc3_uniform_pressure_load_global(coords_3d, pressure)?;
        let mut f_sum = [0.0_f64; 3];
        for a in 0..3 {
            f_sum[0] += f_glob[6 * a];
            f_sum[1] += f_glob[6 * a + 1];
            f_sum[2] += f_glob[6 * a + 2];
        }
        for axis in 0..3 {
            let expected = pressure * area * frame[2][axis];
            assert!((f_sum[axis] - expected).abs() < 1e-10 * (pressure.abs() * area));
        }

        // Laminate wrapper on single isotropic ply matches homogeneous stiffness.
        let lam_sec = LaminateSection::new(vec![LaminatePly::new(steel, sec.thickness_m, 0.0)?])?;
        let k_lam = mitc3_laminate_global_stiffness(coords_3d, &lam_sec)?;
        for i in 0..18 {
            for j in 0..18 {
                assert!((k[i][j] - k_lam[i][j]).abs() <= 1e-11 * max_k);
            }
        }
        Ok(())
    }

    #[test]
    fn mitc3_shell_patch_test_matches_exact_membrane_and_bending() -> Result<(), FemrError> {
        // 4-triangle irregular patch covering unit square [0, 1] x [0, 1] with an off-center
        // interior node (4) at (0.57, 0.43, 0.0). Thin plate (t = 0.001 => L / t = 1000).
        let nodes = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.57, 0.43, 0.0],
        ];
        let tris = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];

        let t = 0.001_f64;
        let sec = ShellSection::new(t)?;
        let mat = Material::steel_s355(MaterialId(1));
        let e = 210.0e9;
        let nu = 0.3;

        // Assemble full 30x30 stiffness matrix (5 nodes * 6 DOFs).
        let mut k_global = [[0.0_f64; 30]; 30];
        for tri in tris {
            let coords = [nodes[tri[0]], nodes[tri[1]], nodes[tri[2]]];
            let ke = mitc3_global_stiffness(coords, &sec, &mat)?;
            for a in 0..3 {
                for b in 0..3 {
                    let ga = 6 * tri[a];
                    let gb = 6 * tri[b];
                    for r in 0..6 {
                        for c in 0..6 {
                            k_global[ga + r][gb + c] += ke[6 * a + r][6 * b + c];
                        }
                    }
                }
            }
        }

        // Helper: prescribe boundary nodes 0..4, solve for interior node 4 (DOFs 24..30),
        // and verify interior node matches exact displacement + total energy matches exact.
        let run_patch = |u_exact: &[f64; 30]| -> Result<(f64, [f64; 6]), FemrError> {
            let mut k_ii = [[0.0_f64; 6]; 6];
            let mut rhs = [0.0_f64; 6];
            for r in 0..6 {
                for c in 0..6 {
                    k_ii[r][c] = k_global[24 + r][24 + c];
                }
                let mut f_bc = 0.0_f64;
                for b_dof in 0..24 {
                    f_bc -= k_global[24 + r][b_dof] * u_exact[b_dof];
                }
                rhs[r] = f_bc;
            }
            let u_int = solve_dense_6(&mut k_ii, &mut rhs)?;

            let mut u_full = *u_exact;
            u_full[24..30].copy_from_slice(&u_int);
            let mut energy = 0.0_f64;
            for i in 0..30 {
                let mut row_dot = 0.0_f64;
                for j in 0..30 {
                    row_dot += k_global[i][j] * u_full[j];
                }
                energy += 0.5 * u_full[i] * row_dot;
            }
            Ok((energy, u_int))
        };

        // 1. Constant-strain membrane patch test: eps_xx, eps_yy, gamma_xy all nonzero.
        let (eps_xx, eps_yy, gamma_xy) = (1.2e-3, -0.5e-3, 0.8e-3);
        let mut u_mem = [0.0_f64; 30];
        for (n_idx, &[x, y, _]) in nodes.iter().enumerate() {
            u_mem[6 * n_idx] = eps_xx * x + 0.5 * gamma_xy * y;
            u_mem[6 * n_idx + 1] = eps_yy * y + 0.5 * gamma_xy * x;
        }
        let (e_mem, u_int_mem) = run_patch(&u_mem)?;
        for d in 0..6 {
            assert!(
                (u_int_mem[d] - u_mem[24 + d]).abs() < 1e-11,
                "membrane patch interior DOF {d} mismatch: {} vs {}",
                u_int_mem[d],
                u_mem[24 + d]
            );
        }
        let c_m = e * t / (1.0 - nu * nu);
        let g_m = e * t / (2.0 * (1.0 + nu));
        let exact_mem_energy = 0.5
            * (c_m * (eps_xx * eps_xx + 2.0 * nu * eps_xx * eps_yy + eps_yy * eps_yy)
                + g_m * gamma_xy * gamma_xy);
        assert!(
            (e_mem - exact_mem_energy).abs() / exact_mem_energy < 1e-11,
            "membrane patch energy mismatch: {e_mem} vs {exact_mem_energy}"
        );

        // 2. Constant-curvature thin-plate bending patch test (L / t = 1000, zero shear locking):
        //    w = 0.5 * (k_xx * x^2 + 2 * k_xy * x * y + k_yy * y^2),
        //    rx = dw/dy = k_xy * x + k_yy * y,
        //    ry = -dw/dx = -(k_xx * x + k_xy * y).
        //    Mindlin curvatures: kappa_xx = d(ry)/dx = -k_xx, kappa_yy = -d(rx)/dy = -k_yy,
        //    kappa_xy = d(ry)/dy - d(rx)/dx = -2 * k_xy.
        let (k_xx, k_yy, k_xy) = (2.0e-3, -1.5e-3, 1.0e-3);
        let mut u_bend = [0.0_f64; 30];
        for (n_idx, &[x, y, _]) in nodes.iter().enumerate() {
            u_bend[6 * n_idx + 2] = 0.5 * (k_xx * x * x + 2.0 * k_xy * x * y + k_yy * y * y);
            u_bend[6 * n_idx + 3] = k_xy * x + k_yy * y;
            u_bend[6 * n_idx + 4] = -(k_xx * x + k_xy * y);
        }
        let (e_bend, u_int_bend) = run_patch(&u_bend)?;
        for d in 0..6 {
            assert!(
                (u_int_bend[d] - u_bend[24 + d]).abs() < 1e-10,
                "bending patch interior DOF {d} mismatch: {} vs {}",
                u_int_bend[d],
                u_bend[24 + d]
            );
        }
        let d_b = e * t.powi(3) / (12.0 * (1.0 - nu * nu));
        let kappa_xy = -2.0 * k_xy;
        let exact_bend_energy = 0.5
            * d_b
            * (k_xx * k_xx
                + 2.0 * nu * k_xx * k_yy
                + k_yy * k_yy
                + 0.5 * (1.0 - nu) * kappa_xy * kappa_xy);
        assert!(
            (e_bend - exact_bend_energy).abs() / exact_bend_energy < 1e-8,
            "bending patch energy mismatch: {e_bend} vs {exact_bend_energy}"
        );
        Ok(())
    }
}
