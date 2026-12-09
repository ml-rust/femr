//! 3-node flat triangular shell with Discrete Kirchhoff Triangle (DKT) plate bending in SI units.
//!
//! Each node carries six DOFs in canonical order `[ux, uy, uz, rx, ry, rz]` (`18` DOFs total).
//! The local stiffness superposes three uncoupled parts:
//!
//! - Membrane: constant-strain triangle (CST) on local `(u, v)`.
//! - Bending: Batoz DKT on local `(w, rx, ry)`. Kirchhoff constraints at the corners and edge
//!   midpoints map the 9 bending DOFs onto quadratic rotation fields `beta_x = dw/dx = -ry`,
//!   `beta_y = dw/dy = rx`, integrated with the 3-point Hammer rule. Transverse shear is
//!   neglected, so the element suits thin shells only.
//! - Drilling: a diagonal penalty `k = 1e-4 * E * t * A` on each local `rz`. The penalty is not
//!   coupled to the in-plane displacements, so a rigid rotation about the element normal stores
//!   `3 * k * theta^2` of energy while an in-plane rotation of `(u, v)` with `rz = 0` is a zero
//!   mode. The element stiffness keeps rank `12`.
//!
//! The local frame has `e1` along edge `p0 -> p1`, `e3` along `(p1 - p0) x (p2 - p0)`, and
//! `e2 = e3 x e1`, with node `p0` at the local origin. For orthotropic materials the principal
//! material axes are taken along `(e1, e2)`, as in the MITC3 and MITC4 shells.

use femr_core::{FemrError, Material, MaterialKind, ShellSection};

use crate::math::{
    GEOM_LEN_TOL, GEOM_SIN_TOL, check_coords_finite, check_finite, cross3, dot3, norm3,
    rotate_block_diagonal, sub3,
};
use crate::mitc3::mitc3_global_mass;

const DKT_DRILL_FACTOR: f64 = 1e-4;
const MEMBRANE_DOFS: [usize; 6] = [0, 1, 6, 7, 12, 13];
const BENDING_DOFS: [usize; 9] = [2, 3, 4, 8, 9, 10, 14, 15, 16];
const DRILL_DOFS: [usize; 3] = [5, 11, 17];

/// 3-point Hammer quadrature on the reference triangle `(xi, eta)`, exact for degree `<= 2`.
const HAMMER_3: [(f64, f64); 3] = [
    (1.0 / 6.0, 1.0 / 6.0),
    (2.0 / 3.0, 1.0 / 6.0),
    (1.0 / 6.0, 2.0 / 3.0),
];

struct DktGeometry {
    frame: [[f64; 3]; 3],
    xy: [[f64; 2]; 3],
    area_m2: f64,
}

struct PlaneStressRigidity {
    membrane: [[f64; 3]; 3],
    bending: [[f64; 3]; 3],
    drill_modulus_pa: f64,
}

/// Computes the orthonormal DKT shell frame `[e1, e2, e3]` and triangle area (`m^2`) for corner
/// coordinates `[p0, p1, p2]` in counter-clockwise order about the positive normal.
pub fn dkt_local_frame(coords: [[f64; 3]; 3]) -> Result<([[f64; 3]; 3], f64), FemrError> {
    let geom = dkt_geometry(coords)?;
    Ok((geom.frame, geom.area_m2))
}

/// Computes the `18x18` global elastic stiffness matrix of a 3-node flat shell combining a CST
/// membrane, DKT thin-plate bending, and a diagonal drilling penalty `1e-4 * E * t * A`.
pub fn dkt_shell_global_stiffness(
    coords: [[f64; 3]; 3],
    section: &ShellSection,
    material: &Material,
) -> Result<[[f64; 18]; 18], FemrError> {
    section.validate()?;
    material.validate()?;
    let geom = dkt_geometry(coords)?;
    let rigidity = plane_stress_rigidity(section.thickness_m, material);
    let k_local = dkt_shell_local_stiffness(&geom, &rigidity, section.thickness_m);
    Ok(rotate_block_diagonal(&geom.frame, &k_local))
}

/// Computes the `18`-DOF global nodal load vector for a uniform pressure `normal_pressure_pa`
/// (`Pa`) acting along the positive element normal, lumped as `p * A / 3` per corner.
pub fn dkt_shell_uniform_pressure_load_global(
    coords: [[f64; 3]; 3],
    normal_pressure_pa: f64,
) -> Result<[f64; 18], FemrError> {
    check_finite(normal_pressure_pa, "normal_pressure_pa")?;
    let geom = dkt_geometry(coords)?;
    let nodal_force = normal_pressure_pa * geom.area_m2 / 3.0;
    let normal = geom.frame[2];
    let mut f_global = [0.0_f64; 18];
    for a in 0..3 {
        for d in 0..3 {
            f_global[6 * a + d] = nodal_force * normal[d];
        }
    }
    Ok(f_global)
}

/// Computes the `18x18` global consistent mass matrix of a 3-node flat shell.
///
/// The mass does not depend on the bending theory: it is the MITC3 consistent mass
/// ([`crate::mitc3_global_mass`]) with translational density `rho * t`, rotary inertia
/// `rho * t^3 / 12` on `rx`, `ry`, and a small drilling inertia on `rz`.
pub fn dkt_shell_global_mass(
    coords: [[f64; 3]; 3],
    section: &ShellSection,
    density_kg_m3: f64,
) -> Result<[[f64; 18]; 18], FemrError> {
    mitc3_global_mass(coords, section, density_kg_m3)
}

fn dkt_geometry(coords: [[f64; 3]; 3]) -> Result<DktGeometry, FemrError> {
    check_coords_finite(&coords, "DKT node coordinates")?;
    let [p0, p1, p2] = coords;
    let v10 = sub3(p1, p0);
    let v20 = sub3(p2, p0);
    let l10 = norm3(v10);
    let l20 = norm3(v20);
    if l10 <= GEOM_LEN_TOL || l20 <= GEOM_LEN_TOL || norm3(sub3(p2, p1)) <= GEOM_LEN_TOL {
        return Err(FemrError::DegenerateGeometry(
            "DKT shell element has a zero-length edge".to_string(),
        ));
    }
    let n_raw = cross3(v10, v20);
    let two_a = norm3(n_raw);
    if !(two_a.is_finite() && two_a / (l10 * l20) > GEOM_SIN_TOL) {
        return Err(FemrError::DegenerateGeometry(
            "DKT shell element has degenerate or collinear vertices".to_string(),
        ));
    }
    let area_m2 = 0.5 * two_a;
    let e3 = scale3(n_raw, two_a.recip());
    let e1 = scale3(v10, l10.recip());
    let e2 = cross3(e3, e1);
    let xy = [
        [0.0, 0.0],
        [dot3(v10, e1), dot3(v10, e2)],
        [dot3(v20, e1), dot3(v20, e2)],
    ];
    Ok(DktGeometry {
        frame: [e1, e2, e3],
        xy,
        area_m2,
    })
}

#[inline]
fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

/// Plane-stress membrane (`N/m`) and bending (`N*m`) rigidities and the drilling modulus (`Pa`).
fn plane_stress_rigidity(thickness_m: f64, material: &Material) -> PlaneStressRigidity {
    let t = thickness_m;
    match material.kind {
        MaterialKind::Isotropic {
            elastic_modulus_pa: e,
            poisson_ratio: nu,
            ..
        } => {
            let dm_fac = e * t / (1.0 - nu * nu);
            let d_flex = e * t.powi(3) / (12.0 * (1.0 - nu * nu));
            PlaneStressRigidity {
                membrane: isotropic_rigidity(dm_fac, nu),
                bending: isotropic_rigidity(d_flex, nu),
                drill_modulus_pa: e,
            }
        }
        MaterialKind::Orthotropic {
            ex_pa,
            ey_pa,
            nu_xy,
            g_xy_pa,
            ..
        } => {
            let nu_yx = nu_xy * (ey_pa / ex_pa);
            let denom = 1.0 - nu_xy * nu_yx;
            let q = [
                [ex_pa / denom, nu_xy * ey_pa / denom, 0.0],
                [nu_xy * ey_pa / denom, ey_pa / denom, 0.0],
                [0.0, 0.0, g_xy_pa],
            ];
            let bend_scale = t.powi(3) / 12.0;
            let mut membrane = [[0.0_f64; 3]; 3];
            let mut bending = [[0.0_f64; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    membrane[r][c] = t * q[r][c];
                    bending[r][c] = bend_scale * q[r][c];
                }
            }
            PlaneStressRigidity {
                membrane,
                bending,
                drill_modulus_pa: 0.5 * (ex_pa + ey_pa),
            }
        }
    }
}

fn isotropic_rigidity(scale: f64, nu: f64) -> [[f64; 3]; 3] {
    [
        [scale, scale * nu, 0.0],
        [scale * nu, scale, 0.0],
        [0.0, 0.0, scale * 0.5 * (1.0 - nu)],
    ]
}

fn dkt_shell_local_stiffness(
    geom: &DktGeometry,
    rigidity: &PlaneStressRigidity,
    thickness_m: f64,
) -> [[f64; 18]; 18] {
    let mut kl = [[0.0_f64; 18]; 18];

    let km = cst_membrane_stiffness_local(geom.xy, geom.area_m2, &rigidity.membrane);
    for (i, &ri) in MEMBRANE_DOFS.iter().enumerate() {
        for (j, &cj) in MEMBRANE_DOFS.iter().enumerate() {
            kl[ri][cj] += km[i][j];
        }
    }

    let kb = dkt_bending_stiffness_local(geom.xy, &rigidity.bending);
    for (i, &ri) in BENDING_DOFS.iter().enumerate() {
        for (j, &cj) in BENDING_DOFS.iter().enumerate() {
            kl[ri][cj] += kb[i][j];
        }
    }

    let k_drill = DKT_DRILL_FACTOR * rigidity.drill_modulus_pa * thickness_m * geom.area_m2;
    for rz in DRILL_DOFS {
        kl[rz][rz] += k_drill;
    }
    kl
}

/// CST membrane stiffness on local `[u0, v0, u1, v1, u2, v2]` with rigidity `dm` (`N/m`).
fn cst_membrane_stiffness_local(xy: [[f64; 2]; 3], area: f64, dm: &[[f64; 3]; 3]) -> [[f64; 6]; 6] {
    let b_y = [
        xy[1][1] - xy[2][1],
        xy[2][1] - xy[0][1],
        xy[0][1] - xy[1][1],
    ];
    let c_x = [
        xy[2][0] - xy[1][0],
        xy[0][0] - xy[2][0],
        xy[1][0] - xy[0][0],
    ];
    let inv_2a = (2.0 * area).recip();
    let mut bm = [[0.0_f64; 6]; 3];
    for a in 0..3 {
        bm[0][2 * a] = b_y[a] * inv_2a;
        bm[1][2 * a + 1] = c_x[a] * inv_2a;
        bm[2][2 * a] = c_x[a] * inv_2a;
        bm[2][2 * a + 1] = b_y[a] * inv_2a;
    }
    let mut km = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut val = 0.0_f64;
            for r in 0..3 {
                let d_bm = dm[r][0] * bm[0][j] + dm[r][1] * bm[1][j] + dm[r][2] * bm[2][j];
                val += bm[r][i] * d_bm;
            }
            km[i][j] = area * val;
        }
    }
    km
}

/// Maps the 9 bending DOFs `[w0, rx0, ry0, w1, rx1, ry1, w2, rx2, ry2]` onto `(beta_x, beta_y)`
/// at the 6 nodes of a quadratic triangle (corners `0..3`, midsides `3` on edge `1-2`, `4` on
/// edge `2-0`, `5` on edge `0-1`) using the discrete Kirchhoff constraints.
fn dkt_beta_nodal_maps(xy: [[f64; 2]; 3]) -> ([[f64; 9]; 6], [[f64; 9]; 6]) {
    let mut bx = [[0.0_f64; 9]; 6];
    let mut by = [[0.0_f64; 9]; 6];
    for m in 0..3 {
        bx[m][3 * m + 2] = -1.0;
        by[m][3 * m + 1] = 1.0;
    }

    let edges = [(1_usize, 2_usize, 3_usize), (2, 0, 4), (0, 1, 5)];
    for (i, j, mid) in edges {
        let dx = xy[j][0] - xy[i][0];
        let dy = xy[j][1] - xy[i][1];
        let len = (dx * dx + dy * dy).sqrt();
        let c = dx / len;
        let s = dy / len;
        // beta_t(mid) = 1.5 / L * (w_j - w_i) - 0.25 * (beta_t(i) + beta_t(j)),
        // beta_n(mid) = 0.5 * (beta_n(i) + beta_n(j)).
        let mut bt = [0.0_f64; 9];
        let mut bn = [0.0_f64; 9];
        bt[3 * j] += 1.5 / len;
        bt[3 * i] -= 1.5 / len;
        for node in [i, j] {
            for col in 0..9 {
                let bt_n = c * bx[node][col] + s * by[node][col];
                let bn_n = -s * bx[node][col] + c * by[node][col];
                bt[col] -= 0.25 * bt_n;
                bn[col] += 0.5 * bn_n;
            }
        }
        for col in 0..9 {
            bx[mid][col] = c * bt[col] - s * bn[col];
            by[mid][col] = s * bt[col] + c * bn[col];
        }
    }
    (bx, by)
}

/// DKT bending stiffness on local `[w0, rx0, ry0, w1, rx1, ry1, w2, rx2, ry2]` with bending
/// rigidity `db` (`N*m`), integrated with the 3-point Hammer rule.
fn dkt_bending_stiffness_local(xy: [[f64; 2]; 3], db: &[[f64; 3]; 3]) -> [[f64; 9]; 9] {
    let x10 = xy[1][0] - xy[0][0];
    let y10 = xy[1][1] - xy[0][1];
    let x20 = xy[2][0] - xy[0][0];
    let y20 = xy[2][1] - xy[0][1];
    let det = x10 * y20 - x20 * y10;
    let area = 0.5 * det.abs();
    let inv_det = det.recip();

    let (bx_map, by_map) = dkt_beta_nodal_maps(xy);
    let w_gp = area / 3.0;
    let mut kb = [[0.0_f64; 9]; 9];

    for (xi, eta) in HAMMER_3 {
        let l1 = 1.0 - xi - eta;
        let l2 = xi;
        let l3 = eta;
        let dn_dxi = [
            -(4.0 * l1 - 1.0),
            4.0 * l2 - 1.0,
            0.0,
            4.0 * l3,
            -4.0 * l3,
            4.0 * (l1 - l2),
        ];
        let dn_deta = [
            -(4.0 * l1 - 1.0),
            0.0,
            4.0 * l3 - 1.0,
            4.0 * l2,
            4.0 * (l1 - l3),
            -4.0 * l2,
        ];

        let mut dn_dx = [0.0_f64; 6];
        let mut dn_dy = [0.0_f64; 6];
        for p in 0..6 {
            dn_dx[p] = (y20 * dn_dxi[p] - y10 * dn_deta[p]) * inv_det;
            dn_dy[p] = (-x20 * dn_dxi[p] + x10 * dn_deta[p]) * inv_det;
        }

        // B_b (3 x 9): [d(beta_x)/dx, d(beta_y)/dy, d(beta_x)/dy + d(beta_y)/dx].
        let mut bb = [[0.0_f64; 9]; 3];
        for col in 0..9 {
            let mut dbx_dx = 0.0_f64;
            let mut dbx_dy = 0.0_f64;
            let mut dby_dx = 0.0_f64;
            let mut dby_dy = 0.0_f64;
            for p in 0..6 {
                dbx_dx += dn_dx[p] * bx_map[p][col];
                dbx_dy += dn_dy[p] * bx_map[p][col];
                dby_dx += dn_dx[p] * by_map[p][col];
                dby_dy += dn_dy[p] * by_map[p][col];
            }
            bb[0][col] = dbx_dx;
            bb[1][col] = dby_dy;
            bb[2][col] = dbx_dy + dby_dx;
        }

        let mut dbb = [[0.0_f64; 9]; 3];
        for r in 0..3 {
            for col in 0..9 {
                dbb[r][col] = db[r][0] * bb[0][col] + db[r][1] * bb[1][col] + db[r][2] * bb[2][col];
            }
        }
        for i in 0..9 {
            for j in 0..9 {
                let val = bb[0][i] * dbb[0][j] + bb[1][i] * dbb[1][j] + bb[2][i] * dbb[2][j];
                kb[i][j] += w_gp * val;
            }
        }
    }
    kb
}

#[cfg(test)]
mod tests {
    use femr_core::{FemrError, Material, MaterialId, ShellSection};

    use super::{
        dkt_local_frame, dkt_shell_global_mass, dkt_shell_global_stiffness,
        dkt_shell_uniform_pressure_load_global,
    };
    use crate::math::{cross3, dot3, sub3};
    use crate::test_support::{
        PATCH_NODES, assemble_patch, jacobi_eigenvalues_18, max_abs_18, quad_form_18, solve_patch,
    };

    const COORDS_3D: [[f64; 3]; 3] = [[1.0, 2.0, 0.5], [2.4, 2.3, 0.9], [1.6, 3.4, 1.25]];
    const E_PA: f64 = 210.0e9;
    const NU: f64 = 0.3;

    #[test]
    fn dkt_shell_is_symmetric_with_rank_twelve() -> Result<(), FemrError> {
        let sec = ShellSection::new(0.015)?;
        let k = dkt_shell_global_stiffness(COORDS_3D, &sec, &Material::steel_s355(MaterialId(1)))?;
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
                "expected zero mode, got {ev}"
            );
        }
        for &ev in &eigs[6..18] {
            assert!(ev > 1e-12 * lambda_max, "spurious zero mode {ev}");
        }
        Ok(())
    }

    #[test]
    fn dkt_shell_rigid_body_motions_load_only_the_drilling_penalty() -> Result<(), FemrError> {
        let t = 0.015;
        let sec = ShellSection::new(t)?;
        let k = dkt_shell_global_stiffness(COORDS_3D, &sec, &Material::steel_s355(MaterialId(1)))?;
        let max_k = max_abs_18(&k);
        let (frame, area) = dkt_local_frame(COORDS_3D)?;
        let e3 = frame[2];
        let k_drill = 1e-4 * E_PA * t * area;
        let centroid = [
            (COORDS_3D[0][0] + COORDS_3D[1][0] + COORDS_3D[2][0]) / 3.0,
            (COORDS_3D[0][1] + COORDS_3D[1][1] + COORDS_3D[2][1]) / 3.0,
            (COORDS_3D[0][2] + COORDS_3D[1][2] + COORDS_3D[2][2]) / 3.0,
        ];
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for translation in axes {
            let mut u = [0.0_f64; 18];
            for a in 0..3 {
                u[6 * a..6 * a + 3].copy_from_slice(&translation);
            }
            for row in &k {
                let f: f64 = row.iter().zip(u.iter()).map(|(k_ij, u_j)| k_ij * u_j).sum();
                assert!(f.abs() < 1e-10 * max_k, "translation force {f}");
            }
        }
        // A rigid rotation `omega` is stress-free except for the drilling spring, which carries
        // the moment `k_drill * (omega . e3) * e3` at every node.
        for omega in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], e3] {
            let mut u = [0.0_f64; 18];
            for (a, &p) in COORDS_3D.iter().enumerate() {
                u[6 * a..6 * a + 3].copy_from_slice(&cross3(omega, sub3(p, centroid)));
                u[6 * a + 3..6 * a + 6].copy_from_slice(&omega);
            }
            let spin = k_drill * dot3(omega, e3);
            for (i, row) in k.iter().enumerate() {
                let f: f64 = row.iter().zip(u.iter()).map(|(k_ij, u_j)| k_ij * u_j).sum();
                let expected = if i % 6 >= 3 {
                    spin * e3[i % 6 - 3]
                } else {
                    0.0
                };
                assert!(
                    (f - expected).abs() < 1e-10 * max_k,
                    "rotation DOF {i}: {f} vs {expected}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn dkt_shell_patch_test_matches_exact_membrane_and_bending() -> Result<(), FemrError> {
        let t = 0.001_f64;
        let sec = ShellSection::new(t)?;
        let mat = Material::steel_s355(MaterialId(1));
        let k_global = assemble_patch(|coords| dkt_shell_global_stiffness(coords, &sec, &mat))?;

        // Constant membrane strain.
        let (eps_xx, eps_yy, gamma_xy) = (1.2e-3, -0.5e-3, 0.8e-3);
        let mut u_mem = [0.0_f64; 30];
        for (n_idx, &[x, y, _]) in PATCH_NODES.iter().enumerate() {
            u_mem[6 * n_idx] = eps_xx * x + 0.5 * gamma_xy * y;
            u_mem[6 * n_idx + 1] = eps_yy * y + 0.5 * gamma_xy * x;
        }
        let (e_mem, u_int_mem) = solve_patch(&k_global, &u_mem)?;
        for d in 0..6 {
            assert!((u_int_mem[d] - u_mem[24 + d]).abs() < 1e-11);
        }
        let c_m = E_PA * t / (1.0 - NU * NU);
        let g_m = E_PA * t / (2.0 * (1.0 + NU));
        let exact_mem = 0.5
            * (c_m * (eps_xx * eps_xx + 2.0 * NU * eps_xx * eps_yy + eps_yy * eps_yy)
                + g_m * gamma_xy * gamma_xy);
        assert!((e_mem - exact_mem).abs() / exact_mem < 1e-11);

        // Constant Kirchhoff curvature: w = 0.5 * (k_xx x^2 + 2 k_xy x y + k_yy y^2),
        // rx = dw/dy, ry = -dw/dx.
        let (k_xx, k_yy, k_xy) = (2.0e-3, -1.5e-3, 1.0e-3);
        let mut u_bend = [0.0_f64; 30];
        for (n_idx, &[x, y, _]) in PATCH_NODES.iter().enumerate() {
            u_bend[6 * n_idx + 2] = 0.5 * (k_xx * x * x + 2.0 * k_xy * x * y + k_yy * y * y);
            u_bend[6 * n_idx + 3] = k_xy * x + k_yy * y;
            u_bend[6 * n_idx + 4] = -(k_xx * x + k_xy * y);
        }
        let (e_bend, u_int_bend) = solve_patch(&k_global, &u_bend)?;
        for d in 0..6 {
            assert!(
                (u_int_bend[d] - u_bend[24 + d]).abs() < 1e-10,
                "bending patch interior DOF {d}: {} vs {}",
                u_int_bend[d],
                u_bend[24 + d]
            );
        }
        let d_b = E_PA * t.powi(3) / (12.0 * (1.0 - NU * NU));
        let exact_bend = 0.5
            * d_b
            * (k_xx * k_xx + 2.0 * NU * k_xx * k_yy + k_yy * k_yy + 2.0 * (1.0 - NU) * k_xy * k_xy);
        assert!(
            (e_bend - exact_bend).abs() / exact_bend < 1e-9,
            "bending patch energy {e_bend} vs {exact_bend}"
        );
        Ok(())
    }

    #[test]
    fn dkt_shell_pressure_mass_and_degeneracy() -> Result<(), FemrError> {
        let sec = ShellSection::new(0.015)?;
        let (frame, area) = dkt_local_frame(COORDS_3D)?;
        assert!((dot3(cross3(frame[0], frame[1]), frame[2]) - 1.0).abs() < 1e-12);

        let pressure = -2_500.0;
        let f = dkt_shell_uniform_pressure_load_global(COORDS_3D, pressure)?;
        for a in 0..3 {
            for d in 0..3 {
                let expected = pressure * area / 3.0 * frame[2][d];
                assert!((f[6 * a + d] - expected).abs() < 1e-12 * pressure.abs() * area);
                assert!(f[6 * a + 3 + d] == 0.0);
            }
        }

        let rho = 7850.0;
        let m = dkt_shell_global_mass(COORDS_3D, &sec, rho)?;
        let exact_mass = rho * sec.thickness_m * area;
        for axis in 0..3 {
            let mut u = [0.0_f64; 18];
            for a in 0..3 {
                u[6 * a + axis] = 1.0;
            }
            assert!((quad_form_18(&m, &u) - exact_mass).abs() < 1e-10 * exact_mass);
        }

        let collinear = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert!(matches!(
            dkt_shell_global_stiffness(collinear, &sec, &Material::steel_s355(MaterialId(1))),
            Err(FemrError::DegenerateGeometry(_))
        ));
        Ok(())
    }
}
