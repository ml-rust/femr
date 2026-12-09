//! Triangular flat-shell (`ElementKind::Shell3`) verification: DKT and MITC3 plates against the
//! Navier series, and a mixed beam and DKT shell frame through static, modal, and P-Delta runs.
//!
//! Plate inputs are SI conversions of a millimetre/MPa reference: `a = 100 mm = 0.1 m`,
//! `t = 1 mm = 1e-3 m`, `E = 210 000 MPa = 210e9 Pa`, `q = 0.01 MPa = 1e4 Pa`.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use femr_core::{
    BeamSection, DofMask, Element, ElementId, ElementKind, FemrError, LoadCase, LoadCaseId,
    Material, MaterialId, NodalLoad, Node, NodeId, Section, SectionId, ShellPressureLoad,
    StructuralModel, TriShellFormulation,
};
use femr_elements::dkt_shell_uniform_pressure_load_global;
use femr_solver::{
    CpuDevice, CpuRuntime, GlobalDofMap, ModalConfig, PDeltaConfig, Runtime, SolverConfig,
    StaticSolution, assemble_load_vector, solve_modal_analysis, solve_pdelta, solve_static,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const SHELL_SECTION: SectionId = SectionId(1);
const STEEL: MaterialId = MaterialId(1);
const E_PA: f64 = 210.0e9;
const NU: f64 = 0.3;

fn plate_node(ix: usize, iy: usize, n: usize) -> NodeId {
    NodeId((iy * (n + 1) + ix + 1) as u32)
}

/// Adds an `n x n` square grid of side `side_m` at height `z_m`, split into `Shell3` triangles
/// with alternating diagonals. Edge nodes get `edge_mask`; interior nodes are free.
fn add_tri_plate(
    model: &mut StructuralModel,
    n: usize,
    side_m: f64,
    z_m: f64,
    edge_mask: DofMask,
    formulation: TriShellFormulation,
) -> Result<Vec<[NodeId; 3]>, FemrError> {
    for iy in 0..=n {
        for ix in 0..=n {
            let on_edge = ix == 0 || ix == n || iy == 0 || iy == n;
            let mask = if on_edge { edge_mask } else { DofMask::free() };
            let coords = [
                side_m * (ix as f64) / (n as f64),
                side_m * (iy as f64) / (n as f64),
                z_m,
            ];
            model.add_node(Node::with_restraint(plate_node(ix, iy, n), coords, mask))?;
        }
    }
    let mut tris = Vec::with_capacity(2 * n * n);
    for iy in 0..n {
        for ix in 0..n {
            let n00 = plate_node(ix, iy, n);
            let n10 = plate_node(ix + 1, iy, n);
            let n11 = plate_node(ix + 1, iy + 1, n);
            let n01 = plate_node(ix, iy + 1, n);
            if (ix + iy).is_multiple_of(2) {
                tris.extend_from_slice(&[[n00, n10, n11], [n00, n11, n01]]);
            } else {
                tris.extend_from_slice(&[[n00, n10, n01], [n10, n11, n01]]);
            }
        }
    }
    for (k, &nodes) in tris.iter().enumerate() {
        model.add_element(Element::new(
            ElementId((k + 1) as u32),
            ElementKind::Shell3 {
                nodes,
                section: SHELL_SECTION,
                material: STEEL,
                formulation,
            },
        ))?;
    }
    Ok(tris)
}

/// Equivalent nodal loads of a uniform normal pressure `pressure_pa` on every triangle.
fn pressure_nodal_loads(
    model: &StructuralModel,
    tris: &[[NodeId; 3]],
    pressure_pa: f64,
) -> Result<Vec<NodalLoad>, FemrError> {
    let mut acc: BTreeMap<NodeId, [f64; 6]> = BTreeMap::new();
    for tri in tris {
        let mut coords = [[0.0_f64; 3]; 3];
        for (c, nid) in coords.iter_mut().zip(tri) {
            *c = model
                .nodes
                .get(nid)
                .ok_or(FemrError::NodeNotFound(*nid))?
                .coords_m;
        }
        let f = dkt_shell_uniform_pressure_load_global(coords, pressure_pa)?;
        for (a, nid) in tri.iter().enumerate() {
            let entry = acc.entry(*nid).or_insert([0.0; 6]);
            for (d, e) in entry.iter_mut().enumerate() {
                *e += f[6 * a + d];
            }
        }
    }
    Ok(acc
        .into_iter()
        .map(|(node, forces_nm)| NodalLoad { node, forces_nm })
        .collect())
}

/// Navier double-sine series (25 x 25 odd terms) for the centre deflection of a simply
/// supported square Kirchhoff plate under uniform load `q`.
fn navier_center_deflection(a: f64, t: f64, q: f64) -> f64 {
    let d_flex = E_PA * t.powi(3) / (12.0 * (1.0 - NU * NU));
    let mut series = 0.0_f64;
    for m_k in 0..25_u32 {
        let m = f64::from(2 * m_k + 1);
        for n_k in 0..25_u32 {
            let nn = f64::from(2 * n_k + 1);
            let sign = if (m_k + n_k).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            series += sign / (m * nn * (m * m + nn * nn).powi(2));
        }
    }
    16.0 * q * a.powi(4) / (PI.powi(6) * d_flex) * series
}

/// Solves the 10 x 10 simply supported plate and returns `(w_fem, w_navier)` at the centre.
fn solve_navier_plate(
    formulation: TriShellFormulation,
) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let (a, t, q, n) = (0.1, 1.0e-3, 1.0e4, 10_usize);
    let mut model = StructuralModel::new();
    model.add_material(Material::steel_s355(STEEL))?;
    model.add_section(Section::shell(SHELL_SECTION, "Plate1mm", t)?)?;
    // Soft simple support: ux, uy, uz, rz fixed on the boundary; rx, ry free.
    let edge = DofMask {
        ux: true,
        uy: true,
        uz: true,
        rx: false,
        ry: false,
        rz: true,
    };
    let tris = add_tri_plate(&mut model, n, a, 0.0, edge, formulation)?;
    let mut lc = LoadCase::new(LoadCaseId(1), "UniformPressure");
    lc.nodal_loads = pressure_nodal_loads(&model, &tris, q)?;

    let client = CpuRuntime::default_client(&CpuDevice::new());
    let sol = solve_static::<CpuRuntime>(&client, &model, &lc, &SolverConfig::default())?;
    let total_load = q * a * a;
    assert!(
        sol.equilibrium_residual < 1e-6 * total_load,
        "equilibrium residual {}",
        sol.equilibrium_residual
    );
    assert!(sol.reaction_balance_residual < 1e-6 * total_load);

    let w_fem = sol.displacement(plate_node(n / 2, n / 2, n))?[2];
    Ok((w_fem, navier_center_deflection(a, t, q)))
}

#[test]
fn dkt_simply_supported_square_plate_matches_navier() -> TestResult {
    let (w_fem, w_exact) = solve_navier_plate(TriShellFormulation::Dkt)?;
    let rel_err = ((w_fem - w_exact) / w_exact).abs();
    assert!(
        rel_err < 0.02,
        "DKT Navier plate rel_err={rel_err:.4e} (got {w_fem:.6e}, exact {w_exact:.6e})"
    );
    Ok(())
}

/// Asserts that two static solutions carry bit-identical displacements and reactions.
fn assert_bitwise_equal_solutions(lhs: &StaticSolution, rhs: &StaticSolution) {
    assert_eq!(lhs.displacements.len(), rhs.displacements.len());
    for ((node_l, u_l), (node_r, u_r)) in lhs.displacements.iter().zip(&rhs.displacements) {
        assert_eq!(node_l, node_r);
        assert_eq!(
            u_l.map(f64::to_bits),
            u_r.map(f64::to_bits),
            "node {node_l}"
        );
    }
    for ((node_l, r_l), (node_r, r_r)) in lhs.reactions.iter().zip(&rhs.reactions) {
        assert_eq!(node_l, node_r);
        assert_eq!(
            r_l.map(f64::to_bits),
            r_r.map(f64::to_bits),
            "node {node_l}"
        );
    }
}

/// A simply supported DKT plate under load-case shell pressures assembles, solves, and runs
/// P-Delta bit for bit like the same pressure applied as summed nodal forces from
/// `dkt_shell_uniform_pressure_load_global`. The `6 x 6` mesh stays on the dense direct path.
#[test]
fn dkt_plate_shell_pressure_load_case_matches_manual_nodal_forces_bitwise() -> TestResult {
    let (a, t, q, n) = (0.1, 1.0e-3, 1.0e4, 6_usize);
    let mut model = StructuralModel::new();
    model.add_material(Material::steel_s355(STEEL))?;
    model.add_section(Section::shell(SHELL_SECTION, "Plate1mm", t)?)?;
    let edge = DofMask {
        ux: true,
        uy: true,
        uz: true,
        rx: false,
        ry: false,
        rz: true,
    };
    let tris = add_tri_plate(&mut model, n, a, 0.0, edge, TriShellFormulation::Dkt)?;

    let mut manual = LoadCase::new(LoadCaseId(1), "ManualNodal");
    manual.nodal_loads = pressure_nodal_loads(&model, &tris, q)?;
    let mut pressure = LoadCase::new(LoadCaseId(2), "ShellPressure");
    pressure.shell_pressure_loads = (1..=tris.len())
        .map(|k| ShellPressureLoad {
            element: ElementId(k as u32),
            pressure_pa: q,
        })
        .collect();
    model.add_load_case(manual.clone())?;
    model.add_load_case(pressure.clone())?;
    model.validate()?;

    let dof_map = GlobalDofMap::from_model(&model)?;
    let f_manual = assemble_load_vector(&model, &dof_map, &manual)?;
    let f_pressure = assemble_load_vector(&model, &dof_map, &pressure)?;
    assert_eq!(
        f_manual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        f_pressure.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let total_fz: f64 = f_pressure.iter().skip(2).step_by(6).sum();
    assert!((total_fz - q * a * a).abs() < 1e-12 * q * a * a);

    let client = CpuRuntime::default_client(&CpuDevice::new());
    let config = SolverConfig::default();
    let sol_manual = solve_static::<CpuRuntime>(&client, &model, &manual, &config)?;
    let sol_pressure = solve_static::<CpuRuntime>(&client, &model, &pressure, &config)?;
    assert_bitwise_equal_solutions(&sol_manual, &sol_pressure);
    assert!(sol_pressure.displacement(plate_node(n / 2, n / 2, n))?[2] > 0.0);

    let pd_config = PDeltaConfig::default();
    let pd_manual = solve_pdelta::<CpuRuntime>(&client, &model, &manual, &pd_config)?;
    let pd_pressure = solve_pdelta::<CpuRuntime>(&client, &model, &pressure, &pd_config)?;
    assert_bitwise_equal_solutions(&pd_manual.static_solution, &pd_pressure.static_solution);
    Ok(())
}

/// Records MITC3 behaviour on the same coarse mesh. MITC3 carries constant curvature per
/// element and is stiffer than DKT on coarse meshes: on this 10x10 mesh it lands about 4.4%
/// below Navier (DKT about 0.9%), so it gets a 5% bound instead of 2%.
#[test]
fn mitc3_simply_supported_square_plate_tracks_navier_on_coarse_mesh() -> TestResult {
    let (w_fem, w_exact) = solve_navier_plate(TriShellFormulation::Mitc3)?;
    let rel_err = ((w_fem - w_exact) / w_exact).abs();
    assert!(w_fem > 0.0);
    assert!(
        rel_err < 0.05,
        "MITC3 Navier plate rel_err={rel_err:.4e} (got {w_fem:.6e}, exact {w_exact:.6e})"
    );
    Ok(())
}

/// 2 m x 2 m DKT slab at `z = 3 m` on four fixed-base steel columns, under self-weight,
/// column-top point loads, and a lateral load at one corner.
fn slab_on_columns() -> Result<(StructuralModel, LoadCase, NodeId), FemrError> {
    let (side, height, n) = (2.0, 3.0, 4_usize);
    let mut model = StructuralModel::new();
    model.add_material(Material::steel_s355(STEEL))?;
    model.add_section(Section::shell(SHELL_SECTION, "Slab20mm", 0.02)?)?;
    model.add_section(Section::beam(
        SectionId(2),
        "Column200",
        BeamSection::rectangular(0.2, 0.2)?,
    )?)?;
    add_tri_plate(
        &mut model,
        n,
        side,
        height,
        DofMask::free(),
        TriShellFormulation::Dkt,
    )?;

    let corners = [(0, 0), (n, 0), (n, n), (0, n)];
    let mut lc = LoadCase::new(LoadCaseId(1), "GravityPlusLateral");
    lc.gravity_m_s2 = Some([0.0, 0.0, -9.80665]);
    for (k, &(ix, iy)) in corners.iter().enumerate() {
        let base = NodeId(101 + k as u32);
        let top = plate_node(ix, iy, n);
        let xy = [
            side * (ix as f64) / (n as f64),
            side * (iy as f64) / (n as f64),
        ];
        model.add_node(Node::with_restraint(
            base,
            [xy[0], xy[1], 0.0],
            DofMask::fixed(),
        ))?;
        model.add_element(Element::new(
            ElementId(1001 + k as u32),
            ElementKind::Beam2 {
                nodes: [base, top],
                section: SectionId(2),
                material: STEEL,
                ref_vector: None,
                timoshenko: false,
            },
        ))?;
        lc.nodal_loads.push(NodalLoad {
            node: top,
            forces_nm: [0.0, 0.0, -200.0e3, 0.0, 0.0, 0.0],
        });
    }
    let loaded_corner = plate_node(n, 0, n);
    lc.nodal_loads.push(NodalLoad {
        node: loaded_corner,
        forces_nm: [10.0e3, 0.0, 0.0, 0.0, 0.0, 0.0],
    });
    Ok((model, lc, loaded_corner))
}

#[test]
fn mixed_beam_and_dkt_shell_model_runs_static_modal_and_pdelta() -> TestResult {
    let (model, lc, corner) = slab_on_columns()?;
    let client = CpuRuntime::default_client(&CpuDevice::new());
    let total_vertical = 4.0 * 200.0e3;

    let sol = solve_static::<CpuRuntime>(&client, &model, &lc, &SolverConfig::default())?;
    assert!(
        sol.equilibrium_residual < 1e-8 * total_vertical,
        "equilibrium residual {}",
        sol.equilibrium_residual
    );
    assert!(
        sol.reaction_balance_residual < 1e-8 * total_vertical,
        "reaction balance residual {}",
        sol.reaction_balance_residual
    );
    let ux_linear = sol.displacement(corner)?[0];
    assert!(ux_linear > 0.0);

    let modal = solve_modal_analysis::<CpuRuntime>(
        &client,
        &model,
        &ModalConfig {
            num_modes: 4,
            ..ModalConfig::default()
        },
    )?;
    assert_eq!(modal.modes.len(), 4);
    let mut prev_hz = 0.0_f64;
    for mode in &modal.modes {
        assert!(mode.frequency_hz.is_finite() && mode.frequency_hz > 0.0);
        assert!(mode.frequency_hz >= prev_hz);
        prev_hz = mode.frequency_hz;
    }
    let slab_mass = 7850.0 * 0.02 * 2.0 * 2.0;
    assert!(modal.total_free_mass[2] >= slab_mass * (1.0 - 1e-9));

    // Shells add no geometric stiffness; the compressed columns amplify the lateral drift.
    let pdelta = solve_pdelta::<CpuRuntime>(&client, &model, &lc, &PDeltaConfig::default())?;
    let ux_pdelta = pdelta.static_solution.displacement(corner)?[0];
    assert!(
        ux_pdelta > ux_linear,
        "P-Delta drift {ux_pdelta} should exceed linear drift {ux_linear}"
    );
    Ok(())
}
