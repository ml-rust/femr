//! 4-node linear (`Tet4`) and 10-node quadratic (`Tet10`) isoparametric tetrahedral continuum
//! elements in SI units.
//!
//! Each node carries three translational DOFs `[ux, uy, uz]`. `Tet10` uses `C3D10` node ordering
//! `[n0, n1, n2, n3, (0,1), (1,2), (2,0), (0,3), (1,3), (2,3)]`. Stiffness, geometric stiffness,
//! conductance, and stress recovery use the 4-point degree-2 Gauss rule; `Tet10` consistent mass
//! uses a 36-point collapsed (Duffy) Gauss-Legendre rule with strictly positive weights that
//! integrates `N_i N_j det(J)` exactly on straight and curved elements up to degree 6.

use femr_core::FemrError;

use crate::math::{cross3, dot3, norm3, sub3};

/// Returns the von Mises equivalent stress of a Voigt stress `[sxx, syy, szz, sxy, syz, szx]`.
#[must_use]
pub fn von_mises_stress(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, sxy, syz, sxz] = s;
    let term = 0.5
        * ((sxx - syy) * (sxx - syy)
            + (syy - szz) * (syy - szz)
            + (szz - sxx) * (szz - sxx)
            + 6.0 * (sxy * sxy + syz * syz + sxz * sxz));
    term.max(0.0).sqrt()
}

/// Returns six times the signed volume of the tetrahedron `(p0, p1, p2, p3)`.
#[must_use]
pub fn tet_signed_volume6(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> f64 {
    let a = sub3(p1, p0);
    let b = sub3(p2, p0);
    let c = sub3(p3, p0);
    dot3(a, cross3(b, c))
}

/// 4-point symmetric degree-2 tetrahedral Gauss rule as `(barycentric [L0..L3], weight)` with
/// reference weights summing to `1/6`.
#[must_use]
pub fn tet_gauss4() -> [([f64; 4], f64); 4] {
    let s5 = 5.0_f64.sqrt();
    let a = (5.0 + 3.0 * s5) / 20.0;
    let b = (5.0 - s5) / 20.0;
    let w = 1.0 / 24.0;
    [
        ([a, b, b, b], w),
        ([b, a, b, b], w),
        ([b, b, a, b], w),
        ([b, b, b, a], w),
    ]
}

/// 36-point collapsed (Duffy) `4x3x3` Gauss-Legendre tetrahedral rule as
/// `(barycentric [L0..L3], weight)` with reference weights summing to `1/6`.
#[must_use]
pub fn tet_duffy36() -> [([f64; 4], f64); 36] {
    let xi4 = [
        -0.8611363115940526_f64,
        -0.3399810435848563,
        0.3399810435848563,
        0.8611363115940526,
    ];
    let wi4 = [
        0.34785484513745385_f64,
        0.6521451548625461,
        0.6521451548625461,
        0.34785484513745385,
    ];
    let s35 = (3.0_f64 / 5.0).sqrt();
    let x3 = [0.5 - 0.5 * s35, 0.5, 0.5 + 0.5 * s35];
    let w3 = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];

    let mut pts = [([0.0_f64; 4], 0.0_f64); 36];
    let mut idx = 0usize;
    for (&xq, &wq) in xi4.iter().zip(wi4.iter()) {
        let u = 0.5 * (1.0 + xq);
        let wu = 0.5 * wq;
        let r = 1.0 - u;
        for (&v, &wv) in x3.iter().zip(w3.iter()) {
            let s = u * (1.0 - v);
            for (&w, &ww) in x3.iter().zip(w3.iter()) {
                let t = u * v * w;
                let l0 = 1.0 - r - s - t;
                let weight = wu * wv * ww * u * u * v;
                pts[idx] = ([l0, r, s, t], weight);
                idx += 1;
            }
        }
    }
    pts
}

/// Returns `(volume, [dN_i/dx])` for a `Tet4`, rejecting inverted or degenerate elements.
pub fn tet4_shape_gradients(coords: &[[f64; 3]; 4]) -> Result<(f64, [[f64; 3]; 4]), FemrError> {
    let det6 = tet_signed_volume6(coords[0], coords[1], coords[2], coords[3]);
    let vol = det6 / 6.0;
    if !vol.is_finite() || vol <= 0.0 {
        return Err(FemrError::DegenerateGeometry(format!(
            "degenerate or inverted Tet4 element (volume = {vol})"
        )));
    }
    let e1 = sub3(coords[1], coords[0]);
    let e2 = sub3(coords[2], coords[0]);
    let e3 = sub3(coords[3], coords[0]);
    let inv_det = det6.recip();
    let g1 = scale3(cross3(e2, e3), inv_det);
    let g2 = scale3(cross3(e3, e1), inv_det);
    let g3 = scale3(cross3(e1, e2), inv_det);
    let g0 = [
        -(g1[0] + g2[0] + g3[0]),
        -(g1[1] + g2[1] + g3[1]),
        -(g1[2] + g2[2] + g3[2]),
    ];
    Ok((vol, [g0, g1, g2, g3]))
}

/// Evaluates `Tet10` shape functions and reference derivatives `[dN/dr, dN/ds, dN/dt]` at
/// barycentric point `l = [L0, L1, L2, L3]`.
#[must_use]
pub fn tet10_shape(l: [f64; 4]) -> ([f64; 10], [[f64; 3]; 10]) {
    let dl_dref = [
        [-1.0_f64, -1.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];

    let mut n = [0.0_f64; 10];
    let mut dn = [[0.0_f64; 3]; 10];
    for i in 0..4 {
        let li = l[i];
        n[i] = li * (2.0 * li - 1.0);
        let factor = 4.0 * li - 1.0;
        for k in 0..3 {
            dn[i][k] = factor * dl_dref[i][k];
        }
    }

    let edge_pairs = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];
    for (idx, &(a, b)) in edge_pairs.iter().enumerate() {
        let m = 4 + idx;
        n[m] = 4.0 * l[a] * l[b];
        for k in 0..3 {
            dn[m][k] = 4.0 * (l[b] * dl_dref[a][k] + l[a] * dl_dref[b][k]);
        }
    }

    (n, dn)
}

/// Evaluates `(det(J), N, [dN_i/dx])` for a `Tet10` at barycentric point `l`.
///
/// Gradients are zero when `|det(J)| <= 1e-30`; callers must check `det(J) > 0`.
#[must_use]
pub fn tet10_jacobian(coords: &[[f64; 3]; 10], l: [f64; 4]) -> (f64, [f64; 10], [[f64; 3]; 10]) {
    let (n, dn_ref) = tet10_shape(l);
    let mut jac = [[0.0_f64; 3]; 3];
    for (node, dnr) in coords.iter().zip(dn_ref.iter()) {
        for phys in 0..3 {
            for ref_k in 0..3 {
                jac[phys][ref_k] += node[phys] * dnr[ref_k];
            }
        }
    }

    let (det_j, inv_opt) = invert_jac_transpose(jac);
    let Some(inv_jac_t) = inv_opt else {
        return (det_j, n, [[0.0; 3]; 10]);
    };

    let mut grad = [[0.0_f64; 3]; 10];
    for (g_slot, dnr) in grad.iter_mut().zip(dn_ref.iter()) {
        for phys in 0..3 {
            g_slot[phys] = inv_jac_t[phys][0] * dnr[0]
                + inv_jac_t[phys][1] * dnr[1]
                + inv_jac_t[phys][2] * dnr[2];
        }
    }

    (det_j, n, grad)
}

/// Returns the minimum Gauss-point `det(J)` of a `Tet10` over the 4-point rule.
#[must_use]
pub fn tet10_min_gauss_det_j(coords: &[[f64; 3]; 10]) -> f64 {
    let mut min_d = f64::INFINITY;
    for (l, _) in tet_gauss4() {
        let (det_j, _, _) = tet10_jacobian(coords, l);
        min_d = min_d.min(det_j);
    }
    min_d
}

/// Returns the minimum corner scaled Jacobian of the corner tetrahedron (`<= 1`, `> 0` when valid).
#[must_use]
pub fn tet_min_scaled_jacobian(c: [[f64; 3]; 4]) -> f64 {
    let signed_det6 = tet_signed_volume6(c[0], c[1], c[2], c[3]);
    let corners = [(0, 1, 2, 3), (1, 2, 0, 3), (2, 0, 1, 3), (3, 0, 2, 1)];
    let mut min_j = f64::INFINITY;
    for (v0, v1, v2, v3) in corners {
        let e1 = sub3(c[v1], c[v0]);
        let e2 = sub3(c[v2], c[v0]);
        let e3 = sub3(c[v3], c[v0]);
        let denom = norm3(e1) * norm3(e2) * norm3(e3);
        if denom <= 0.0 || !denom.is_finite() {
            return -1.0;
        }
        let det_local = dot3(e1, cross3(e2, e3));
        let sj = if signed_det6 > 0.0 {
            det_local.abs() / denom
        } else {
            -det_local.abs() / denom
        };
        min_j = min_j.min(sj);
    }
    min_j
}

/// Computes the `12x12` `Tet4` stiffness matrix `V B^T D B` for constitutive matrix `d`.
pub fn tet4_stiffness(
    coords: &[[f64; 3]; 4],
    d: &[[f64; 6]; 6],
) -> Result<[[f64; 12]; 12], FemrError> {
    let (vol, grads) = tet4_shape_gradients(coords)?;
    let mut b = [0.0_f64; 6 * 12];
    let mut ke = [0.0_f64; 12 * 12];
    b_matrix_at_grads(&grads, &mut b);
    add_bt_d_b(&b, d, vol, 12, &mut ke);
    symmetrize_upper_to_lower(&mut ke, 12);
    Ok(unflatten::<12>(&ke))
}

/// Computes the `30x30` `Tet10` stiffness matrix by 4-point Gauss integration of `B^T D B det(J)`.
pub fn tet10_stiffness(
    coords: &[[f64; 3]; 10],
    d: &[[f64; 6]; 6],
) -> Result<[[f64; 30]; 30], FemrError> {
    let mut b = [0.0_f64; 6 * 30];
    let mut ke = [0.0_f64; 30 * 30];
    for (l, w_ref) in tet_gauss4() {
        let (det_j, _, grads) = tet10_jacobian(coords, l);
        check_det_j(det_j, "Tet10 stiffness")?;
        b_matrix_at_grads(&grads, &mut b);
        add_bt_d_b(&b, d, det_j * w_ref, 30, &mut ke);
    }
    symmetrize_upper_to_lower(&mut ke, 30);
    Ok(unflatten::<30>(&ke))
}

/// Integrates the `Tet10` volume (`m^3`) with the 4-point Gauss rule.
pub fn tet10_volume(coords: &[[f64; 3]; 10]) -> Result<f64, FemrError> {
    let mut vol = 0.0_f64;
    for (l, w_ref) in tet_gauss4() {
        let (det_j, _, _) = tet10_jacobian(coords, l);
        check_det_j(det_j, "Tet10 volume")?;
        vol += det_j * w_ref;
    }
    Ok(vol)
}

/// Computes the `4x4` scalar consistent mass `rho * int(N_i N_j) dV` of a `Tet4`.
///
/// The full `12x12` mass matrix is this block expanded by the `3x3` identity per node pair.
pub fn tet4_scalar_mass(
    coords: &[[f64; 3]; 4],
    density_kg_m3: f64,
) -> Result<[[f64; 4]; 4], FemrError> {
    let vol = tet_signed_volume6(coords[0], coords[1], coords[2], coords[3]) / 6.0;
    if !vol.is_finite() || vol <= 0.0 {
        return Err(FemrError::DegenerateGeometry(
            "non-positive Tet4 volume in mass integration".to_string(),
        ));
    }
    let m_tot = density_kg_m3 * vol;
    let diag = m_tot / 10.0;
    let off = m_tot / 20.0;
    let mut m = [[off; 4]; 4];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = diag;
    }
    Ok(m)
}

/// Computes the `10x10` scalar consistent mass `rho * int(N_i N_j) dV` of a `Tet10` with the
/// 36-point collapsed Gauss rule.
///
/// The full `30x30` mass matrix is this block expanded by the `3x3` identity per node pair.
pub fn tet10_scalar_mass(
    coords: &[[f64; 3]; 10],
    density_kg_m3: f64,
) -> Result<[[f64; 10]; 10], FemrError> {
    let mut m = [[0.0_f64; 10]; 10];
    for (l, w_ref) in tet_duffy36() {
        let (det_j, n, _) = tet10_jacobian(coords, l);
        check_det_j(det_j, "Tet10 mass")?;
        let dm = density_kg_m3 * det_j * w_ref;
        for i in 0..10 {
            let ni_dm = n[i] * dm;
            for j in i..10 {
                m[i][j] += ni_dm * n[j];
            }
        }
    }
    for i in 0..10 {
        for j in (i + 1)..10 {
            m[j][i] = m[i][j];
        }
    }
    Ok(m)
}

/// Computes the `4x4` scalar geometric (initial-stress) stiffness `int(G_i^T sigma G_j) dV` of a
/// `Tet4` under element displacements `u_e` (`[ux0, uy0, uz0, ux1, ...]`, meters).
///
/// The full `12x12` matrix is this block expanded by the `3x3` identity per node pair.
pub fn tet4_scalar_geometric_stiffness(
    coords: &[[f64; 3]; 4],
    d: &[[f64; 6]; 6],
    u_e: &[f64; 12],
) -> Result<[[f64; 4]; 4], FemrError> {
    let (vol, grads) = tet4_shape_gradients(coords)?;
    let mut b = [0.0_f64; 6 * 12];
    b_matrix_at_grads(&grads, &mut b);
    let sigma = stress_from_b(&b, d, u_e);
    let mut kg = [0.0_f64; 16];
    accumulate_geometric_gp(&grads, sigma, vol, &mut kg);
    Ok(unflatten::<4>(&kg))
}

/// Computes the `10x10` scalar geometric (initial-stress) stiffness of a `Tet10` under element
/// displacements `u_e` by 4-point Gauss integration.
///
/// The full `30x30` matrix is this block expanded by the `3x3` identity per node pair.
pub fn tet10_scalar_geometric_stiffness(
    coords: &[[f64; 3]; 10],
    d: &[[f64; 6]; 6],
    u_e: &[f64; 30],
) -> Result<[[f64; 10]; 10], FemrError> {
    let mut b = [0.0_f64; 6 * 30];
    let mut kg = [0.0_f64; 100];
    for (l, w_ref) in tet_gauss4() {
        let (det_j, _, grads) = tet10_jacobian(coords, l);
        check_det_j(det_j, "Tet10 geometric stiffness")?;
        b_matrix_at_grads(&grads, &mut b);
        let sigma = stress_from_b(&b, d, u_e);
        accumulate_geometric_gp(&grads, sigma, det_j * w_ref, &mut kg);
    }
    Ok(unflatten::<10>(&kg))
}

/// Computes the `4x4` `Tet4` thermal conductance `k V G_i . G_j` (`W/K`).
pub fn tet4_conductance(
    coords: &[[f64; 3]; 4],
    conductivity_w_mk: f64,
) -> Result<[[f64; 4]; 4], FemrError> {
    let (vol, grads) = tet4_shape_gradients(coords)?;
    let c = conductivity_w_mk * vol;
    let mut k = [[0.0_f64; 4]; 4];
    for (row, gi) in k.iter_mut().zip(grads.iter()) {
        for (cell, gj) in row.iter_mut().zip(grads.iter()) {
            *cell = c * dot3(*gi, *gj);
        }
    }
    Ok(k)
}

/// Computes the `10x10` `Tet10` thermal conductance (`W/K`) by 4-point Gauss integration.
pub fn tet10_conductance(
    coords: &[[f64; 3]; 10],
    conductivity_w_mk: f64,
) -> Result<[[f64; 10]; 10], FemrError> {
    let mut k = [[0.0_f64; 10]; 10];
    for (l, w_ref) in tet_gauss4() {
        let (det_j, _, grads) = tet10_jacobian(coords, l);
        check_det_j(det_j, "Tet10 thermal conductance")?;
        let c = conductivity_w_mk * det_j * w_ref;
        for (row, gi) in k.iter_mut().zip(grads.iter()) {
            for (cell, gj) in row.iter_mut().zip(grads.iter()) {
                *cell += c * dot3(*gi, *gj);
            }
        }
    }
    Ok(k)
}

/// Recovers the constant Cauchy stress `D B u_e` (`Pa`) of a `Tet4`.
pub fn tet4_stress(
    coords: &[[f64; 3]; 4],
    d: &[[f64; 6]; 6],
    u_e: &[f64; 12],
) -> Result<[f64; 6], FemrError> {
    let (_, grads) = tet4_shape_gradients(coords)?;
    let mut b = [0.0_f64; 6 * 12];
    b_matrix_at_grads(&grads, &mut b);
    Ok(stress_from_b(&b, d, u_e))
}

/// Recovers the Cauchy stress (`Pa`) at the 4 Gauss points of a `Tet10`, in [`tet_gauss4`] order.
#[must_use]
pub fn tet10_gauss_stresses(
    coords: &[[f64; 3]; 10],
    d: &[[f64; 6]; 6],
    u_e: &[f64; 30],
) -> [[f64; 6]; 4] {
    let mut b = [0.0_f64; 6 * 30];
    let mut out = [[0.0_f64; 6]; 4];
    for (slot, (l, _)) in out.iter_mut().zip(tet_gauss4()) {
        let (_, _, grads) = tet10_jacobian(coords, l);
        b_matrix_at_grads(&grads, &mut b);
        *slot = stress_from_b(&b, d, u_e);
    }
    out
}

/// Writes the row-major `6 x 3n` small-strain strain-displacement matrix `B` for the `n` nodal
/// shape-function gradients `grads` (`[dN_i/dx, dN_i/dy, dN_i/dz]`, as returned by
/// [`tet4_shape_gradients`] or [`tet10_jacobian`]), so that `eps = B u_e` in Voigt order
/// `[xx, yy, zz, xy, yz, xz]` with engineering shear strains.
///
/// Fails unless `b_out.len() == 18 * grads.len()`.
pub fn tet_strain_displacement_matrix(
    grads: &[[f64; 3]],
    b_out: &mut [f64],
) -> Result<(), FemrError> {
    if b_out.len() != 18 * grads.len() {
        return Err(FemrError::InvalidParameter(format!(
            "B-matrix buffer length {} must be 18 * node count ({})",
            b_out.len(),
            18 * grads.len()
        )));
    }
    b_matrix_at_grads(grads, b_out);
    Ok(())
}

/// Accumulates the upper triangle (`j >= i`) of `B^T (d dv) B` into the row-major
/// `edof x edof` matrix `ke`, for a row-major `6 x edof` matrix `b` from
/// [`tet_strain_displacement_matrix`]; entries below the diagonal are left untouched.
///
/// Fails unless `b.len() == 6 * edof` with `edof <= 30` and `ke.len() == edof * edof`.
pub fn tet_accumulate_bt_d_b_upper(
    b: &[f64],
    d: &[[f64; 6]; 6],
    dv: f64,
    ke: &mut [f64],
) -> Result<(), FemrError> {
    let edof = b.len() / 6;
    if b.len() != 6 * edof || edof == 0 || edof > 30 || ke.len() != edof * edof {
        return Err(FemrError::InvalidParameter(format!(
            "B^T D B accumulation needs b.len() = 6 * edof (edof <= 30) and ke.len() = edof^2, got b.len() = {}, ke.len() = {}",
            b.len(),
            ke.len()
        )));
    }
    add_bt_d_b(b, d, dv, edof, ke);
    Ok(())
}

/// Extrapolates `Tet10` Gauss-point stresses to the 4 corner nodes with the inverse of the
/// linear Gauss-point interpolation, then to the 6 midside nodes by edge averaging.
#[must_use]
pub fn tet10_extrapolate_nodal_stresses(gauss: &[[f64; 6]; 4]) -> [[f64; 6]; 10] {
    let s5 = 5.0_f64.sqrt();
    let extrap_diag = (1.0 + 3.0 * s5) / 4.0;
    let extrap_off = (1.0 - s5) / 4.0;
    let mut out = [[0.0_f64; 6]; 10];
    for (c, corner_row) in out.iter_mut().take(4).enumerate() {
        for (k, corner_k) in corner_row.iter_mut().enumerate() {
            let mut val = 0.0_f64;
            for (g, gp_row) in gauss.iter().enumerate() {
                let w = if g == c { extrap_diag } else { extrap_off };
                val += w * gp_row[k];
            }
            *corner_k = val;
        }
    }
    let edge_pairs = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];
    for (m_off, &(a, b)) in edge_pairs.iter().enumerate() {
        let ca = out[a];
        let cb = out[b];
        for (k, slot) in out[4 + m_off].iter_mut().enumerate() {
            *slot = 0.5 * (ca[k] + cb[k]);
        }
    }
    out
}

/// Returns the consistent nodal weights `int(N_a) dA` of a flat 3-node triangle (`area / 3` each).
#[must_use]
pub fn tri3_load_weights(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> [f64; 3] {
    let area = 0.5 * norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
    let w = area / 3.0;
    [w, w, w]
}

/// Returns per-quadrature-point consistent nodal weights `N_a dA` of a 6-node quadratic
/// triangle (corners, then midsides `(0,1)`, `(1,2)`, `(2,0)`) using a 9-point collapsed
/// Gauss-Legendre rule exact to degree 5.
#[must_use]
pub fn tri6_load_weights(x6: &[[f64; 3]; 6]) -> [[f64; 6]; 9] {
    tri6_quadrature(x6).map(|(phi, da)| phi.map(|p| da * p))
}

/// Returns the consistent surface mass `int(N_a N_b) dA` (`m^2`) of a flat 3-node triangle,
/// `area / 12 * [[2, 1, 1], [1, 2, 1], [1, 1, 2]]`.
#[must_use]
pub fn tri3_surface_mass(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> [[f64; 3]; 3] {
    let area = 0.5 * norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
    let diag = area / 6.0;
    let off = area / 12.0;
    [[diag, off, off], [off, diag, off], [off, off, diag]]
}

/// Returns the consistent surface mass `int(N_a N_b) dA` (`m^2`) of a 6-node quadratic triangle
/// (node order as [`tri6_load_weights`]) with the same 9-point rule, exact on flat triangles.
#[must_use]
pub fn tri6_surface_mass(x6: &[[f64; 3]; 6]) -> [[f64; 6]; 6] {
    let mut m = [[0.0_f64; 6]; 6];
    for (phi, da) in tri6_quadrature(x6) {
        for (row, &pa) in m.iter_mut().zip(phi.iter()) {
            for (cell, &pb) in row.iter_mut().zip(phi.iter()) {
                *cell += da * pa * pb;
            }
        }
    }
    m
}

/// Surface quadrature point on a 3-node (`N = 3`) or 6-node (`N = 6`) boundary triangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriSurfaceQuadPoint<const N: usize> {
    /// Shape function values `[N_0, ..., N_{N-1}]` at the quadrature point.
    pub shape: [f64; N],
    /// Global 3D coordinates `[x, y, z]` in meters.
    pub position: [f64; 3],
    /// Unit outward normal `[nx, ny, nz]` following `(p1 - p0) x (p2 - p0)`.
    pub normal: [f64; 3],
    /// Differential surface area weight `dA` in `m^2`.
    pub area_weight: f64,
}

fn gl3_collapsed_points() -> [([f64; 3], f64); 9] {
    let s35 = (3.0_f64 / 5.0).sqrt();
    let gl_x = [0.5 - 0.5 * s35, 0.5, 0.5 + 0.5 * s35];
    let gl_w = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];
    let mut out = [([0.0_f64; 3], 0.0_f64); 9];
    let mut q = 0usize;
    for (&u, &wu) in gl_x.iter().zip(gl_w.iter()) {
        let xi = 1.0 - u;
        for (&v, &wv) in gl_x.iter().zip(gl_w.iter()) {
            let eta = u * v;
            let zeta = u * (1.0 - v);
            out[q] = ([zeta, xi, eta], wu * wv * u);
            q += 1;
        }
    }
    out
}

/// 9-point collapsed Gauss-Legendre surface quadrature on a flat 3-node triangle (`Tri3`),
/// exact to degree 5.
pub fn tri3_surface_quadrature(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
) -> Result<[TriSurfaceQuadPoint<3>; 9], FemrError> {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let n_vec = cross3(e1, e2);
    let n_norm = norm3(n_vec);
    if !n_norm.is_finite() || n_norm <= 1e-30 {
        return Err(FemrError::DegenerateGeometry(
            "degenerate zero-area boundary triangle in Tri3 surface quadrature".to_string(),
        ));
    }
    let normal = scale3(n_vec, n_norm.recip());
    let mut out = [TriSurfaceQuadPoint {
        shape: [0.0; 3],
        position: [0.0; 3],
        normal,
        area_weight: 0.0,
    }; 9];
    for (q, (l, w)) in gl3_collapsed_points().into_iter().enumerate() {
        let position = [
            l[0] * p0[0] + l[1] * p1[0] + l[2] * p2[0],
            l[0] * p0[1] + l[1] * p1[1] + l[2] * p2[1],
            l[0] * p0[2] + l[1] * p1[2] + l[2] * p2[2],
        ];
        out[q] = TriSurfaceQuadPoint {
            shape: l,
            position,
            normal,
            area_weight: n_norm * w,
        };
    }
    Ok(out)
}

fn tri6_eval_at(x6: &[[f64; 3]; 6], l: [f64; 3]) -> ([f64; 6], [f64; 3], [f64; 3], [f64; 3]) {
    let phi = [
        l[0] * (2.0 * l[0] - 1.0),
        l[1] * (2.0 * l[1] - 1.0),
        l[2] * (2.0 * l[2] - 1.0),
        4.0 * l[0] * l[1],
        4.0 * l[1] * l[2],
        4.0 * l[2] * l[0],
    ];
    let dphi_dxi = [
        -(4.0 * l[0] - 1.0),
        4.0 * l[1] - 1.0,
        0.0,
        4.0 * (l[0] - l[1]),
        4.0 * l[2],
        -4.0 * l[2],
    ];
    let dphi_deta = [
        -(4.0 * l[0] - 1.0),
        0.0,
        4.0 * l[2] - 1.0,
        -4.0 * l[1],
        4.0 * l[1],
        4.0 * (l[0] - l[2]),
    ];

    let mut position = [0.0_f64; 3];
    let mut t_xi = [0.0_f64; 3];
    let mut t_eta = [0.0_f64; 3];
    for a in 0..6 {
        for dim in 0..3 {
            position[dim] += x6[a][dim] * phi[a];
            t_xi[dim] += x6[a][dim] * dphi_dxi[a];
            t_eta[dim] += x6[a][dim] * dphi_deta[a];
        }
    }
    (phi, position, t_xi, t_eta)
}

/// 9-point collapsed Gauss-Legendre surface quadrature on a quadratic 6-node triangle (`Tri6`:
/// corners, then midsides `(0,1)`, `(1,2)`, `(2,0)`), exact to degree 5 on flat triangles.
pub fn tri6_surface_quadrature(
    x6: &[[f64; 3]; 6],
) -> Result<[TriSurfaceQuadPoint<6>; 9], FemrError> {
    let mut out = [TriSurfaceQuadPoint {
        shape: [0.0; 6],
        position: [0.0; 3],
        normal: [0.0; 3],
        area_weight: 0.0,
    }; 9];
    for (q, (l, w)) in gl3_collapsed_points().into_iter().enumerate() {
        let (phi, position, t_xi, t_eta) = tri6_eval_at(x6, l);
        let n_vec = cross3(t_xi, t_eta);
        let n_norm = norm3(n_vec);
        if !n_norm.is_finite() || n_norm <= 1e-30 {
            return Err(FemrError::DegenerateGeometry(
                "degenerate zero-area boundary triangle in Tri6 surface quadrature".to_string(),
            ));
        }
        out[q] = TriSurfaceQuadPoint {
            shape: phi,
            position,
            normal: scale3(n_vec, n_norm.recip()),
            area_weight: n_norm * w,
        };
    }
    Ok(out)
}

/// 9-point collapsed Gauss-Legendre rule of a 6-node triangle: per point the shape values
/// `phi_a` and the area element `dA` (`m^2`), exact to degree 5 on flat triangles.
fn tri6_quadrature(x6: &[[f64; 3]; 6]) -> [([f64; 6], f64); 9] {
    let mut out = [([0.0_f64; 6], 0.0_f64); 9];
    for (q, (l, w)) in gl3_collapsed_points().into_iter().enumerate() {
        let (phi, _, t_xi, t_eta) = tri6_eval_at(x6, l);
        out[q] = (phi, norm3(cross3(t_xi, t_eta)) * w);
    }
    out
}

fn check_det_j(det_j: f64, context: &str) -> Result<(), FemrError> {
    if !det_j.is_finite() || det_j <= 0.0 {
        return Err(FemrError::DegenerateGeometry(format!(
            "non-positive Gauss Jacobian determinant {det_j} in {context}"
        )));
    }
    Ok(())
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn invert_jac_transpose(jac: [[f64; 3]; 3]) -> (f64, Option<[[f64; 3]; 3]>) {
    let c0 = [
        jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1],
        jac[1][2] * jac[2][0] - jac[1][0] * jac[2][2],
        jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0],
    ];
    let det = jac[0][0] * c0[0] + jac[0][1] * c0[1] + jac[0][2] * c0[2];
    if !det.is_finite() || det.abs() <= 1e-30 {
        return (det, None);
    }
    let inv_det = det.recip();
    let inv_jac_t = [
        [c0[0] * inv_det, c0[1] * inv_det, c0[2] * inv_det],
        [
            (jac[0][2] * jac[2][1] - jac[0][1] * jac[2][2]) * inv_det,
            (jac[0][0] * jac[2][2] - jac[0][2] * jac[2][0]) * inv_det,
            (jac[0][1] * jac[2][0] - jac[0][0] * jac[2][1]) * inv_det,
        ],
        [
            (jac[0][1] * jac[1][2] - jac[0][2] * jac[1][1]) * inv_det,
            (jac[0][2] * jac[1][0] - jac[0][0] * jac[1][2]) * inv_det,
            (jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]) * inv_det,
        ],
    ];
    (det, Some(inv_jac_t))
}

/// Writes the row-major `6 x (3 * n_nodes)` strain-displacement matrix for gradients `grads`.
fn b_matrix_at_grads(grads: &[[f64; 3]], b_out: &mut [f64]) {
    let edof = grads.len() * 3;
    b_out.fill(0.0);
    for (a, &[gx, gy, gz]) in grads.iter().enumerate() {
        let c = 3 * a;
        b_out[c] = gx;
        b_out[edof + c + 1] = gy;
        b_out[2 * edof + c + 2] = gz;
        b_out[3 * edof + c] = gy;
        b_out[3 * edof + c + 1] = gx;
        b_out[4 * edof + c + 1] = gz;
        b_out[4 * edof + c + 2] = gy;
        b_out[5 * edof + c] = gz;
        b_out[5 * edof + c + 2] = gx;
    }
}

/// Accumulates the upper triangle of `B^T (D dv) B` into row-major `ke`.
fn add_bt_d_b(b: &[f64], d_mat: &[[f64; 6]; 6], dv: f64, edof: usize, ke: &mut [f64]) {
    let mut db_buf = [0.0_f64; 6 * 30];
    let db = &mut db_buf[..6 * edof];
    for (r, d_row) in d_mat.iter().enumerate() {
        let db_off = r * edof;
        for (m, &d_rm) in d_row.iter().enumerate() {
            let drm = d_rm * dv;
            if drm == 0.0 {
                continue;
            }
            let b_off = m * edof;
            for c in 0..edof {
                db[db_off + c] += drm * b[b_off + c];
            }
        }
    }

    for i in 0..edof {
        let ke_off = i * edof;
        for m in 0..6 {
            let b_mi = b[m * edof + i];
            if b_mi == 0.0 {
                continue;
            }
            let db_off = m * edof;
            for j in i..edof {
                ke[ke_off + j] += b_mi * db[db_off + j];
            }
        }
    }
}

fn symmetrize_upper_to_lower(ke: &mut [f64], edof: usize) {
    for i in 0..edof {
        for j in (i + 1)..edof {
            ke[j * edof + i] = ke[i * edof + j];
        }
    }
}

fn stress_from_b(b: &[f64], d_mat: &[[f64; 6]; 6], u_e: &[f64]) -> [f64; 6] {
    let edof = u_e.len();
    let mut eps = [0.0_f64; 6];
    for (r, eps_slot) in eps.iter_mut().enumerate() {
        let off = r * edof;
        let mut s = 0.0_f64;
        for (c, &u_val) in u_e.iter().enumerate() {
            s += b[off + c] * u_val;
        }
        *eps_slot = s;
    }
    let mut sig = [0.0_f64; 6];
    for (d_row, sig_slot) in d_mat.iter().zip(sig.iter_mut()) {
        let mut s = 0.0_f64;
        for (&d_val, &e_val) in d_row.iter().zip(eps.iter()) {
            s += d_val * e_val;
        }
        *sig_slot = s;
    }
    sig
}

fn accumulate_geometric_gp(grads: &[[f64; 3]], sigma: [f64; 6], dv: f64, kg: &mut [f64]) {
    let nen = grads.len();
    let s = [
        [sigma[0], sigma[3], sigma[5]],
        [sigma[3], sigma[1], sigma[4]],
        [sigma[5], sigma[4], sigma[2]],
    ];
    for (i, gi) in grads.iter().enumerate() {
        let sgi = [
            s[0][0] * gi[0] + s[0][1] * gi[1] + s[0][2] * gi[2],
            s[1][0] * gi[0] + s[1][1] * gi[1] + s[1][2] * gi[2],
            s[2][0] * gi[0] + s[2][1] * gi[1] + s[2][2] * gi[2],
        ];
        for (j, gj) in grads.iter().enumerate() {
            kg[i * nen + j] += dot3(*gj, sgi) * dv;
        }
    }
}

fn unflatten<const N: usize>(flat: &[f64]) -> [[f64; N]; N] {
    let mut out = [[0.0_f64; N]; N];
    for (row, chunk) in out.iter_mut().zip(flat.as_chunks::<N>().0) {
        *row = *chunk;
    }
    out
}

#[cfg(test)]
mod tests {
    use femr_core::{FemrError, SolidMaterial};

    use super::{
        tet_duffy36, tet_gauss4, tet4_scalar_mass, tet4_stiffness,
        tet10_extrapolate_nodal_stresses, tet10_gauss_stresses, tet10_scalar_mass, tet10_stiffness,
        tet10_volume, tri3_surface_mass, tri6_load_weights, tri6_surface_mass,
    };

    fn unit_tet10() -> [[f64; 3]; 10] {
        let c = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mid = |a: usize, b: usize| {
            [
                0.5 * (c[a][0] + c[b][0]),
                0.5 * (c[a][1] + c[b][1]),
                0.5 * (c[a][2] + c[b][2]),
            ]
        };
        [
            c[0],
            c[1],
            c[2],
            c[3],
            mid(0, 1),
            mid(1, 2),
            mid(2, 0),
            mid(0, 3),
            mid(1, 3),
            mid(2, 3),
        ]
    }

    #[test]
    fn quadrature_rules_integrate_reference_volume() {
        let g: f64 = tet_gauss4().iter().map(|p| p.1).sum();
        let d: f64 = tet_duffy36().iter().map(|p| p.1).sum();
        assert!((g - 1.0 / 6.0).abs() < 1e-15);
        assert!((d - 1.0 / 6.0).abs() < 1e-14);
    }

    #[test]
    fn tet_stiffness_symmetric_with_rigid_body_null_space() -> Result<(), FemrError> {
        let d = SolidMaterial::steel().elasticity_matrix()?;
        let x = unit_tet10();
        let k10 = tet10_stiffness(&x, &d)?;
        let k4 = tet4_stiffness(&[x[0], x[1], x[2], x[3]], &d)?;
        let scale = k10[0][0].abs();
        for i in 0..30 {
            for j in 0..30 {
                assert!((k10[i][j] - k10[j][i]).abs() <= 1e-9 * scale);
            }
        }
        // Rigid translation and infinitesimal rotation about z produce zero nodal forces.
        for mode in 0..4 {
            let mut u = [0.0_f64; 30];
            for (a, p) in x.iter().enumerate() {
                let v = match mode {
                    0 => [1.0, 0.0, 0.0],
                    1 => [0.0, 1.0, 0.0],
                    2 => [0.0, 0.0, 1.0],
                    _ => [-p[1], p[0], 0.0],
                };
                u[3 * a..3 * a + 3].copy_from_slice(&v);
            }
            for row in &k10 {
                let f: f64 = row.iter().zip(u.iter()).map(|(k, v)| k * v).sum();
                assert!(f.abs() <= 1e-9 * scale);
            }
            for row in &k4 {
                let f: f64 = row.iter().zip(u.iter()).map(|(k, v)| k * v).sum();
                assert!(f.abs() <= 1e-9 * scale);
            }
        }
        Ok(())
    }

    #[test]
    fn tet_mass_sums_to_element_mass() -> Result<(), FemrError> {
        let rho = 7850.0;
        let x = unit_tet10();
        let vol = tet10_volume(&x)?;
        assert!((vol - 1.0 / 6.0).abs() < 1e-14);
        let m10 = tet10_scalar_mass(&x, rho)?;
        let m4 = tet4_scalar_mass(&[x[0], x[1], x[2], x[3]], rho)?;
        let s10: f64 = m10.iter().flatten().sum();
        let s4: f64 = m4.iter().flatten().sum();
        assert!((s10 - rho * vol).abs() < 1e-9 * rho);
        assert!((s4 - rho * vol).abs() < 1e-9 * rho);
        Ok(())
    }

    #[test]
    fn tet10_linear_field_gives_constant_stress_and_exact_extrapolation() -> Result<(), FemrError> {
        let d = SolidMaterial::steel().elasticity_matrix()?;
        let x = unit_tet10();
        let mut u = [0.0_f64; 30];
        for (a, p) in x.iter().enumerate() {
            u[3 * a] = 1e-3 * p[0] + 2e-4 * p[1];
            u[3 * a + 1] = -3e-4 * p[1];
            u[3 * a + 2] = 5e-4 * p[2] + 1e-4 * p[0];
        }
        let gp = tet10_gauss_stresses(&x, &d, &u);
        let nodal = tet10_extrapolate_nodal_stresses(&gp);
        for row in &nodal {
            for (v, g) in row.iter().zip(gp[0].iter()) {
                assert!((v - g).abs() <= 1e-6 * gp[0][0].abs());
            }
        }
        Ok(())
    }

    #[test]
    fn tri6_weights_sum_to_area() {
        let x6 = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.5, 0.0],
            [0.0, 0.5, 0.0],
        ];
        let total: f64 = tri6_load_weights(&x6).iter().flatten().sum();
        assert!((total - 1.0).abs() < 1e-12);
    }

    #[test]
    fn surface_mass_matches_closed_form() {
        // Flat right triangle with legs 2 and 1: area 1 m^2.
        let m3 = tri3_surface_mass([0.0; 3], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let total3: f64 = m3.iter().flatten().sum();
        assert!((total3 - 1.0).abs() < 1e-14);
        assert!((m3[0][0] - 1.0 / 6.0).abs() < 1e-14);
        assert!((m3[0][1] - 1.0 / 12.0).abs() < 1e-14);

        let x6 = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.5, 0.0],
            [0.0, 0.5, 0.0],
        ];
        let m6 = tri6_surface_mass(&x6);
        let total6: f64 = m6.iter().flatten().sum();
        assert!((total6 - 1.0).abs() < 1e-12);
        // Exact quadratic-triangle mass: corner diagonal A/30, midside diagonal 8A/45.
        assert!((m6[0][0] - 1.0 / 30.0).abs() < 1e-12);
        assert!((m6[3][3] - 8.0 / 45.0).abs() < 1e-12);
        // Row sums reproduce the consistent load weights.
        let weights = tri6_load_weights(&x6);
        for (a, row) in m6.iter().enumerate() {
            let w_a: f64 = weights.iter().map(|qp| qp[a]).sum();
            assert!((row.iter().sum::<f64>() - w_a).abs() < 1e-12);
        }
    }
}
