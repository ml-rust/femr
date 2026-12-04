//! 8-node trilinear isoparametric hexahedral (`Hex8`) 3D continuum solid element in SI units.
//!
//! Each node carries three translational DOFs in canonical order `[ux, uy, uz]`.
//! Stiffness and consistent mass matrices use `2x2x2` Gauss-Legendre integration with
//! strict positivity validation of the `3x3` Jacobian determinant at every quadrature point.

use femr_core::{FemrError, Material, MaterialKind};

use crate::math::{
    check_coords_finite, check_non_negative, det3, dot3, gauss_points_2, inv3, sub3,
    symmetrize_from_upper, GEOM_LEN_TOL,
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
pub fn hex8_elasticity_matrix(material: &Material) -> Result<[[f64; 6]; 6], FemrError> {
    material.validate()?;

    let mut d = [[0.0_f64; 6]; 6];
    match material.kind {
        MaterialKind::Isotropic {
            elastic_modulus_pa,
            poisson_ratio,
            ..
        } => {
            let c = elastic_modulus_pa / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio));
            let diag = c * (1.0 - poisson_ratio);
            let off = c * poisson_ratio;
            let shear = elastic_modulus_pa / (2.0 * (1.0 + poisson_ratio));

            d[0][0] = diag;
            d[1][1] = diag;
            d[2][2] = diag;
            d[0][1] = off;
            d[0][2] = off;
            d[1][0] = off;
            d[1][2] = off;
            d[2][0] = off;
            d[2][1] = off;
            d[3][3] = shear;
            d[4][4] = shear;
            d[5][5] = shear;
        }
        MaterialKind::Orthotropic {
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
        } => {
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
        }
    }
    Ok(d)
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
                let mut b = [[0.0_f64; 24]; 6];
                for (a, &[dx, dy, dz]) in grad.iter().enumerate() {
                    let c = 3 * a;
                    b[0][c] = dx;
                    b[1][c + 1] = dy;
                    b[2][c + 2] = dz;
                    b[3][c] = dy;
                    b[3][c + 1] = dx;
                    b[4][c + 1] = dz;
                    b[4][c + 2] = dy;
                    b[5][c] = dz;
                    b[5][c + 2] = dx;
                }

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
    let [xi, eta, zeta] = nat;
    let mut n = [0.0_f64; 8];
    let mut dn_nat = [[0.0_f64; 3]; 8];
    let mut j = [[0.0_f64; 3]; 3];

    for (a, &(na, nb, nc)) in NAT_HEX.iter().enumerate() {
        let px = 1.0 + na * xi;
        let py = 1.0 + nb * eta;
        let pz = 1.0 + nc * zeta;

        n[a] = 0.125 * px * py * pz;
        let dxi = 0.125 * na * py * pz;
        let deta = 0.125 * nb * px * pz;
        let dzeta = 0.125 * nc * px * py;
        dn_nat[a] = [dxi, deta, dzeta];

        let pt = coords[a];
        j[0][0] += dxi * pt[0];
        j[0][1] += dxi * pt[1];
        j[0][2] += dxi * pt[2];
        j[1][0] += deta * pt[0];
        j[1][1] += deta * pt[1];
        j[1][2] += deta * pt[2];
        j[2][0] += dzeta * pt[0];
        j[2][1] += dzeta * pt[1];
        j[2][2] += dzeta * pt[2];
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

    use super::{hex8_consistent_mass, hex8_elasticity_matrix, hex8_stiffness, hex8_volume};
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
}
