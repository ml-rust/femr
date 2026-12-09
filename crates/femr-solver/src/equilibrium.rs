//! Global force and moment equilibrium diagnostics for solved 3-DOF-per-node systems.

use femr_core::FemrError;

use crate::solid::vec3::{add3, cross3, norm3, sub3};
use crate::sparse::SparseCsrMatrix;

/// Global force, moment, and free-DOF residual equilibrium diagnostics of a static solution.
#[derive(Debug, Clone, PartialEq)]
pub struct ReactionEquilibriumReport {
    /// Nodal reaction forces `[Rx, Ry, Rz]` in N (`[0, 0, 0]` on unrestrained DOFs).
    pub reaction_forces_n: Vec<[f64; 3]>,
    /// Net applied force `[Fx, Fy, Fz]` in N.
    pub net_applied_force_n: [f64; 3],
    /// Net reaction force `[Rx, Ry, Rz]` in N.
    pub net_reaction_force_n: [f64; 3],
    /// Net applied moment about the moment origin in `N*m`.
    pub net_applied_moment_nm: [f64; 3],
    /// Net reaction moment about the moment origin in `N*m`.
    pub net_reaction_moment_nm: [f64; 3],
    /// `||net_applied_force_n + net_reaction_force_n||_2` in N.
    pub force_imbalance_n: f64,
    /// `||net_applied_moment_nm + net_reaction_moment_nm||_2` in `N*m`.
    pub moment_imbalance_nm: f64,
    /// Force imbalance divided by the larger of the nodal L1 applied and reaction force sums.
    pub relative_force_imbalance: f64,
    /// Moment imbalance divided by the larger of the nodal L1 applied and reaction moment sums.
    pub relative_moment_imbalance: f64,
    /// `||(K u - f)_free||_2` in N.
    pub free_dof_residual_norm_n: f64,
}

/// Evaluates reactions `r = (K u - f)` on restrained DOFs, global force and moment balance
/// about `moment_origin_m`, and the free-DOF residual for a 3-DOF-per-node system.
///
/// `fixed[i][d]` marks restrained translation `d` of node `i`; `stiffness`, `load_vector`, and
/// `displacements` use DOF index `3 * i + d`.
pub fn reaction_equilibrium_report(
    stiffness: &SparseCsrMatrix,
    node_coords_m: &[[f64; 3]],
    fixed: &[[bool; 3]],
    load_vector: &[f64],
    displacements: &[f64],
    moment_origin_m: [f64; 3],
) -> Result<ReactionEquilibriumReport, FemrError> {
    if !moment_origin_m.iter().all(|v| v.is_finite()) {
        return Err(FemrError::InvalidParameter(
            "moment origin must contain finite coordinates".to_string(),
        ));
    }
    let n_nodes = node_coords_m.len();
    let n_dof = n_nodes * 3;
    if stiffness.nrows != n_dof
        || stiffness.ncols != n_dof
        || load_vector.len() != n_dof
        || displacements.len() != n_dof
        || fixed.len() != n_nodes
    {
        return Err(FemrError::InvalidParameter(format!(
            "equilibrium dimension mismatch: expected {n_dof} DOFs (K={}x{}, f={}, u={}, fixed nodes={})",
            stiffness.nrows,
            stiffness.ncols,
            load_vector.len(),
            displacements.len(),
            fixed.len()
        )));
    }
    for (label, values) in [
        ("load vector", load_vector),
        ("displacements", displacements),
    ] {
        if let Some(idx) = values.iter().position(|v| !v.is_finite()) {
            return Err(FemrError::InvalidParameter(format!(
                "{label} contains a non-finite value at index {idx}"
            )));
        }
    }

    let ku = stiffness.spmv(displacements)?;

    let mut reaction_forces_n = vec![[0.0_f64; 3]; n_nodes];
    let mut net_reaction_force_n = [0.0_f64; 3];
    let mut free_res_sq = 0.0_f64;
    for (ni, flags) in fixed.iter().enumerate() {
        for (d, &is_fixed) in flags.iter().enumerate() {
            let g = 3 * ni + d;
            let r_val = ku[g] - load_vector[g];
            if is_fixed {
                reaction_forces_n[ni][d] = r_val;
                net_reaction_force_n[d] += r_val;
            } else {
                free_res_sq += r_val * r_val;
            }
        }
    }

    let mut net_applied_force_n = [0.0_f64; 3];
    let mut net_applied_moment_nm = [0.0_f64; 3];
    let mut net_reaction_moment_nm = [0.0_f64; 3];
    let mut force_l1 = 0.0_f64;
    let mut react_l1 = 0.0_f64;
    let mut moment_l1 = 0.0_f64;
    let mut react_moment_l1 = 0.0_f64;
    for (ni, (&pos, &r_node)) in node_coords_m
        .iter()
        .zip(reaction_forces_n.iter())
        .enumerate()
    {
        let arm = sub3(pos, moment_origin_m);
        let f_node = [
            load_vector[3 * ni],
            load_vector[3 * ni + 1],
            load_vector[3 * ni + 2],
        ];
        let m_app = cross3(arm, f_node);
        let m_react = cross3(arm, r_node);
        net_applied_force_n = add3(net_applied_force_n, f_node);
        net_applied_moment_nm = add3(net_applied_moment_nm, m_app);
        net_reaction_moment_nm = add3(net_reaction_moment_nm, m_react);
        force_l1 += norm3(f_node);
        react_l1 += norm3(r_node);
        moment_l1 += norm3(m_app);
        react_moment_l1 += norm3(m_react);
    }

    let force_imbalance_n = norm3(add3(net_applied_force_n, net_reaction_force_n));
    let moment_imbalance_nm = norm3(add3(net_applied_moment_nm, net_reaction_moment_nm));
    let force_scale = force_l1.max(react_l1);
    let moment_scale = moment_l1.max(react_moment_l1);
    let relative_force_imbalance = if force_scale > 0.0 {
        force_imbalance_n / force_scale
    } else {
        0.0
    };
    let relative_moment_imbalance = if moment_scale > 0.0 {
        moment_imbalance_nm / moment_scale
    } else {
        0.0
    };

    Ok(ReactionEquilibriumReport {
        reaction_forces_n,
        net_applied_force_n,
        net_reaction_force_n,
        net_applied_moment_nm,
        net_reaction_moment_nm,
        force_imbalance_n,
        moment_imbalance_nm,
        relative_force_imbalance,
        relative_moment_imbalance,
        free_dof_residual_norm_n: free_res_sq.sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use femr_core::FemrError;

    use super::reaction_equilibrium_report;
    use crate::sparse::SparseCsrMatrix;

    #[test]
    fn single_spring_reaction_balances_applied_load() -> Result<(), FemrError> {
        // Two nodes joined by an axial x-spring (k = 10); node 0 fixed, node 1 loaded by 5 N.
        let k = 10.0;
        let stiffness = SparseCsrMatrix {
            nrows: 6,
            ncols: 6,
            row_ptrs: vec![0, 2, 2, 2, 4, 4, 4],
            col_indices: vec![0, 3, 0, 3],
            values: vec![k, -k, -k, k],
        };
        let coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let fixed = [[true; 3], [false, true, true]];
        let f = [0.0, 0.0, 0.0, 5.0, 0.0, 0.0];
        let u = [0.0, 0.0, 0.0, 0.5, 0.0, 0.0];
        let rep = reaction_equilibrium_report(&stiffness, &coords, &fixed, &f, &u, [0.0; 3])?;
        assert!((rep.reaction_forces_n[0][0] + 5.0).abs() < 1e-12);
        assert!(rep.force_imbalance_n < 1e-12);
        assert!(rep.moment_imbalance_nm < 1e-12);
        assert!(rep.free_dof_residual_norm_n < 1e-12);
        assert!(
            reaction_equilibrium_report(&stiffness, &coords, &fixed, &f, &u, [f64::NAN; 3])
                .is_err()
        );
        Ok(())
    }
}
