//! Consistent 3D beam-column geometric stiffness matrix (`K_G`) for P-Delta and Euler buckling
//! analysis in SI units.
//!
//! Uses the exact cubic Hermitian displacement interpolation in both local bending planes
//! (`x-y` and `x-z`) for axial force `N` (`N > 0` tension / stress stiffening, `N < 0`
//! compression / destabilizing softening).

use femr_core::FemrError;

use crate::beam::beam_local_frame;
use crate::math::{
    BEAM_XY_DOFS, BEAM_XZ_DOFS, add_beam_bending_submatrix, check_finite, rotate_block_diagonal,
    symmetrize,
};

/// Computes the exact `12x12` consistent geometric stiffness matrix `K_g` in local coordinates
/// for linearized P-Delta and Euler buckling analysis.
///
/// Sign convention: `axial_force_n > 0` indicates tension (stress stiffening), and
/// `axial_force_n < 0` indicates compression (destabilizing P-Delta softening).
/// Returns a zero matrix if `length_m <= 0` or any input is non-finite.
#[must_use]
pub fn beam_geometric_stiffness_local(length_m: f64, axial_force_n: f64) -> [[f64; 12]; 12] {
    if !(length_m.is_finite() && length_m > 0.0 && axial_force_n.is_finite()) {
        return [[0.0; 12]; 12];
    }

    let c = axial_force_n / length_m;
    let l2 = length_m * length_m;
    let sub = [
        [1.2 * c, 0.1 * length_m * c, -1.2 * c, 0.1 * length_m * c],
        [
            0.1 * length_m * c,
            (2.0 / 15.0) * l2 * c,
            -0.1 * length_m * c,
            -(1.0 / 30.0) * l2 * c,
        ],
        [-1.2 * c, -0.1 * length_m * c, 1.2 * c, -0.1 * length_m * c],
        [
            0.1 * length_m * c,
            -(1.0 / 30.0) * l2 * c,
            -0.1 * length_m * c,
            (2.0 / 15.0) * l2 * c,
        ],
    ];

    let mut kg = [[0.0_f64; 12]; 12];
    add_beam_bending_submatrix(&mut kg, BEAM_XY_DOFS, &sub, 1.0);
    add_beam_bending_submatrix(&mut kg, BEAM_XZ_DOFS, &sub, -1.0);
    symmetrize(&mut kg);
    kg
}

/// Computes the `12x12` geometric stiffness matrix in global coordinates via `T^T K_g_local T`.
pub fn beam_global_geometric_stiffness(
    p1: [f64; 3],
    p2: [f64; 3],
    ref_vec: Option<[f64; 3]>,
    axial_force_n: f64,
) -> Result<[[f64; 12]; 12], FemrError> {
    check_finite(axial_force_n, "axial_force_n")?;
    let (frame, length_m) = beam_local_frame(p1, p2, ref_vec)?;
    let kg_local = beam_geometric_stiffness_local(length_m, axial_force_n);
    Ok(rotate_block_diagonal(&frame, &kg_local))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use femr_core::{BeamSection, FemrError, Material, MaterialId};

    use super::{beam_geometric_stiffness_local, beam_global_geometric_stiffness};
    use crate::beam::beam_local_stiffness;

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

    #[test]
    fn geometric_stiffness_symmetry_and_sign_convention() -> Result<(), FemrError> {
        let p1 = [0.0, 0.0, 0.0];
        let p2 = [2.0, 1.5, 3.0];
        let kg_tens = beam_global_geometric_stiffness(p1, p2, None, 100_000.0)?;
        let kg_comp = beam_global_geometric_stiffness(p1, p2, None, -100_000.0)?;

        for i in 0..12 {
            for j in 0..12 {
                assert!((kg_tens[i][j] - kg_tens[j][i]).abs() < 1e-10);
                assert!((kg_tens[i][j] + kg_comp[i][j]).abs() < 1e-10);
            }
        }
        Ok(())
    }

    #[test]
    fn euler_buckling_load_via_geometric_stiffness() -> Result<(), FemrError> {
        let total_len = 6.0;
        let n_el = 8_usize;
        let el_len = total_len / (n_el as f64);
        let sec = BeamSection::rectangular(0.15, 0.30)?;
        let mat = Material::steel_s355(MaterialId(1));
        let e = 210.0e9;

        let ke_el = beam_local_stiffness(el_len, &sec, &mat, false)?;
        let kg_unit = beam_geometric_stiffness_local(el_len, 1.0);
        let kg_glob =
            beam_global_geometric_stiffness([0.0, 0.0, 0.0], [el_len, 0.0, 0.0], None, -1000.0)?;
        assert!((kg_glob[8][8] + 1000.0 * kg_unit[8][8]).abs() < 1e-10);

        let n_nodes = n_el + 1;
        let total_dofs = 2 * n_nodes;
        let mut ke = vec![vec![0.0; total_dofs]; total_dofs];
        let mut kg = vec![vec![0.0; total_dofs]; total_dofs];
        let local_idx = [2_usize, 4, 8, 10];
        for el in 0..n_el {
            let map = [2 * el, 2 * el + 1, 2 * el + 2, 2 * el + 3];
            for (a, &la) in local_idx.iter().enumerate() {
                for (b, &lb) in local_idx.iter().enumerate() {
                    ke[map[a]][map[b]] += ke_el[la][lb];
                    kg[map[a]][map[b]] += kg_unit[la][lb];
                }
            }
        }

        let free: Vec<usize> = (0..total_dofs)
            .filter(|&d| d != 0 && d != 2 * n_el)
            .collect();
        let nf = free.len();
        let mut ke_r = vec![vec![0.0; nf]; nf];
        let mut kg_r = vec![vec![0.0; nf]; nf];
        for (i, &fi) in free.iter().enumerate() {
            for (j, &fj) in free.iter().enumerate() {
                ke_r[i][j] = ke[fi][fj];
                kg_r[i][j] = kg[fi][fj];
            }
        }

        let mut v = vec![1.0_f64; nf];
        let mut p_est = 0.0_f64;
        for _ in 0..20 {
            let mut rhs = vec![0.0_f64; nf];
            for (i, row) in kg_r.iter().enumerate() {
                for (&g_ij, &vj) in row.iter().zip(v.iter()) {
                    rhs[i] += g_ij * vj;
                }
            }
            let mut a_copy = ke_r.clone();
            let mut w = solve_dense(&mut a_copy, &mut rhs)?;
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (i, &wi) in w.iter().enumerate() {
                let mut kw_i = 0.0_f64;
                let mut gw_i = 0.0_f64;
                for ((&k_ij, &g_ij), &wj) in ke_r[i].iter().zip(kg_r[i].iter()).zip(w.iter()) {
                    kw_i += k_ij * wj;
                    gw_i += g_ij * wj;
                }
                num += wi * kw_i;
                den += wi * gw_i;
            }
            p_est = num / den;
            let max_w = w.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
            for val in &mut w {
                *val /= max_w;
            }
            v = w;
        }

        let p_exact = PI * PI * e * sec.iy_m4 / (total_len * total_len);
        assert!((p_est - p_exact).abs() / p_exact < 1e-4);
        Ok(())
    }
}
