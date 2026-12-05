//! Analytical closed-form verification benchmarks for `femr-solver` across
//! Euler-Bernoulli/Timoshenko beams, 3D portal frames (static + P-Delta),
//! 8-element modal cantilever, MITC4 shells, and Hex8 solids.

use std::f64::consts::PI;

use femr_core::{
    BeamDistributedLoad, BeamSection, DofMask, Element, ElementId, ElementKind, FemrError,
    LoadCase, LoadCaseId, Material, MaterialId, NodalLoad, Node, NodeId, Section, SectionId,
    StructuralModel,
};
use femr_elements::{beam_equivalent_nodal_load_global, mitc4_uniform_pressure_load_global};
use femr_solver::{
    CpuDevice, CpuRuntime, DType, GlobalDofMap, MassFormulation, ModalConfig, PDeltaConfig,
    Runtime, SolverConfig, StaticSolution, assemble_mass, solve_modal, solve_modal_analysis,
    solve_pdelta, solve_static,
};

fn accumulate_wrench(sum_f: &mut [f64; 3], sum_m: &mut [f64; 3], pos: [f64; 3], wrench: [f64; 6]) {
    let [fx, fy, fz, mx, my, mz] = wrench;
    sum_f[0] += fx;
    sum_f[1] += fy;
    sum_f[2] += fz;
    sum_m[0] += mx + pos[1] * fz - pos[2] * fy;
    sum_m[1] += my + pos[2] * fx - pos[0] * fz;
    sum_m[2] += mz + pos[0] * fy - pos[1] * fx;
}

fn global_force_and_moment_sum(
    model: &StructuralModel,
    load_case: &LoadCase,
    sol: &StaticSolution,
) -> Result<([f64; 3], [f64; 3]), FemrError> {
    let mut sum_f = [0.0_f64; 3];
    let mut sum_m = [0.0_f64; 3];

    // Add nodal forces + moments from LoadCase.
    for nodal in &load_case.nodal_loads {
        let pos = model
            .nodes
            .get(&nodal.node)
            .ok_or(FemrError::NodeNotFound(nodal.node))?
            .coords_m;
        accumulate_wrench(&mut sum_f, &mut sum_m, pos, nodal.forces_nm);
    }

    // Add beam distributed load equivalents.
    for bl in &load_case.beam_loads {
        let elem = model
            .elements
            .get(&bl.element)
            .ok_or(FemrError::ElementNotFound(bl.element))?;
        let ElementKind::Beam2 {
            nodes: [n0, n1],
            ref_vector,
            ..
        } = elem.kind
        else {
            continue;
        };
        let p0 = model
            .nodes
            .get(&n0)
            .ok_or(FemrError::NodeNotFound(n0))?
            .coords_m;
        let p1 = model
            .nodes
            .get(&n1)
            .ok_or(FemrError::NodeNotFound(n1))?
            .coords_m;
        let feq = beam_equivalent_nodal_load_global(p0, p1, ref_vector, bl.local_force_n_per_m)?;
        accumulate_wrench(
            &mut sum_f,
            &mut sum_m,
            p0,
            [feq[0], feq[1], feq[2], feq[3], feq[4], feq[5]],
        );
        accumulate_wrench(
            &mut sum_f,
            &mut sum_m,
            p1,
            [feq[6], feq[7], feq[8], feq[9], feq[10], feq[11]],
        );
    }

    // Add gravity body forces via consistent mass * g.
    if let Some(g) = load_case.gravity_m_s2 {
        let dof_map = GlobalDofMap::from_model(model)?;
        let m_cons = assemble_mass(model, &dof_map, MassFormulation::Consistent)?;
        let n_dof = dof_map.n_dof();
        let mut g_vec = vec![0.0_f64; n_dof];
        for idx in 0..dof_map.n_nodes() {
            g_vec[6 * idx] = g[0];
            g_vec[6 * idx + 1] = g[1];
            g_vec[6 * idx + 2] = g[2];
        }
        for (idx, &nid) in dof_map.node_ids().iter().enumerate() {
            let pos = model
                .nodes
                .get(&nid)
                .ok_or(FemrError::NodeNotFound(nid))?
                .coords_m;
            let mut fg = [0.0_f64; 6];
            for (local_d, fg_d) in fg.iter_mut().enumerate() {
                let row = 6 * idx + local_d;
                let mut dot = 0.0;
                for (c, &gc) in g_vec.iter().enumerate() {
                    dot += m_cons[row * n_dof + c] * gc;
                }
                *fg_d = dot;
            }
            accumulate_wrench(&mut sum_f, &mut sum_m, pos, fg);
        }
    }

    // Add support reactions at every node.
    for (&nid, node) in &model.nodes {
        let r = sol.reaction(nid)?;
        accumulate_wrench(&mut sum_f, &mut sum_m, node.coords_m, r);
    }

    Ok((sum_f, sum_m))
}

#[test]
fn cantilever_tip_point_load_f64_and_f32() -> Result<(), FemrError> {
    let length = 3.0;
    let width = 0.20;
    let depth = 0.30;
    let tip_load = 12_000.0;

    let mat = Material::steel_s355(MaterialId(1));
    let e = 210.0e9;
    let g = mat.shear_modulus_pa()?;
    let sec = BeamSection::rectangular(width, depth)?;

    for timoshenko in [false, true] {
        let mut model = StructuralModel::new();
        model.add_material(mat.clone())?;
        model.add_section(Section::beam(SectionId(1), "Rect", sec)?)?;
        model.add_node(Node::with_restraint(
            NodeId(1),
            [0.0, 0.0, 0.0],
            DofMask::fixed(),
        ))?;
        model.add_node(Node::new(NodeId(2), [0.5 * length, 0.0, 0.0]))?;
        model.add_node(Node::new(NodeId(3), [length, 0.0, 0.0]))?;
        model.add_element(Element::new(
            ElementId(1),
            ElementKind::Beam2 {
                nodes: [NodeId(1), NodeId(2)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko,
            },
        ))?;
        model.add_element(Element::new(
            ElementId(2),
            ElementKind::Beam2 {
                nodes: [NodeId(2), NodeId(3)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko,
            },
        ))?;

        let mut lc = LoadCase::new(LoadCaseId(1), "TipLoad");
        lc.nodal_loads.push(NodalLoad {
            node: NodeId(3),
            forces_nm: [0.0, 0.0, -tip_load, 0.0, 0.0, 0.0],
        });

        let expected_uz = if timoshenko {
            -(tip_load * length.powi(3) / (3.0 * e * sec.iy_m4)
                + tip_load * length / (g * sec.kz_shear * sec.area_m2))
        } else {
            -tip_load * length.powi(3) / (3.0 * e * sec.iy_m4)
        };
        let expected_ry = tip_load * length.powi(2) / (2.0 * e * sec.iy_m4);
        let expected_rz1 = tip_load;
        let expected_my1 = -tip_load * length;

        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        for (dtype, rel_tol, res_tol) in [(DType::F64, 1e-11, 1e-8), (DType::F32, 1e-3, 1.0)] {
            let sol = solve_static::<CpuRuntime>(
                &client,
                &model,
                &lc,
                &SolverConfig {
                    dtype,
                    mass_formulation: MassFormulation::Consistent,
                },
            )?;
            let disp_tip = sol.displacement(NodeId(3))?;
            let react_base = sol.reaction(NodeId(1))?;

            assert!((disp_tip[2] - expected_uz).abs() / expected_uz.abs() < rel_tol);
            assert!((disp_tip[4] - expected_ry).abs() / expected_ry.abs() < rel_tol);
            assert!((react_base[2] - expected_rz1).abs() / expected_rz1.abs() < rel_tol);
            assert!((react_base[4] - expected_my1).abs() / expected_my1.abs() < rel_tol);
            assert!(sol.equilibrium_residual < res_tol);

            let end1 = sol.beam_end_force(ElementId(1))?;
            assert!((end1[2] - expected_rz1).abs() / expected_rz1.abs() < rel_tol);
            assert!((end1[4] - expected_my1).abs() / expected_my1.abs() < rel_tol);
        }
    }
    Ok(())
}

#[test]
fn simply_supported_beam_uniform_distributed_load_and_gravity() -> Result<(), FemrError> {
    let length = 8.0;
    let n_el = 4_usize;
    let dx = length / (n_el as f64);
    let w = 6_000.0;
    let e = 210.0e9;
    let sec = BeamSection::i_section(0.35, 0.17, 0.012, 0.008)?;
    let mat = Material::steel_s355(MaterialId(1));

    let mut model = StructuralModel::new();
    model.add_material(mat)?;
    model.add_section(Section::beam(SectionId(1), "IPE", sec)?)?;

    for i in 0..=n_el {
        let mask = if i == 0 {
            DofMask {
                ux: true,
                uy: true,
                uz: true,
                rx: true,
                ry: false,
                rz: false,
            }
        } else if i == n_el {
            DofMask {
                ux: false,
                uy: true,
                uz: true,
                rx: false,
                ry: false,
                rz: false,
            }
        } else {
            DofMask::free()
        };
        model.add_node(Node::with_restraint(
            NodeId((i + 1) as u32),
            [dx * (i as f64), 0.0, 0.0],
            mask,
        ))?;
    }

    let mut lc = LoadCase::new(LoadCaseId(1), "UDL");
    for el in 0..n_el {
        let elem_id = ElementId((el + 1) as u32);
        model.add_element(Element::new(
            elem_id,
            ElementKind::Beam2 {
                nodes: [NodeId((el + 1) as u32), NodeId((el + 2) as u32)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;
        lc.beam_loads.push(BeamDistributedLoad {
            element: elem_id,
            local_force_n_per_m: [0.0, 0.0, -w],
        });
    }

    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let sol = solve_static::<CpuRuntime>(&client, &model, &lc, &SolverConfig::default())?;

    let mid_node = NodeId(3);
    let expected_uz_mid = -5.0 * w * length.powi(4) / (384.0 * e * sec.iy_m4);
    let expected_r = 0.5 * w * length;
    let expected_m_mid = w * length.powi(2) / 8.0;

    let mid_disp = sol.displacement(mid_node)?;
    assert!((mid_disp[2] - expected_uz_mid).abs() / expected_uz_mid.abs() < 1e-11);
    assert!((sol.reaction(NodeId(1))?[2] - expected_r).abs() / expected_r < 1e-11);
    assert!((sol.reaction(NodeId(5))?[2] - expected_r).abs() / expected_r < 1e-11);

    let end_el2 = sol.beam_end_force(ElementId(2))?;
    assert!((end_el2[10].abs() - expected_m_mid).abs() / expected_m_mid < 1e-11);
    assert!(sol.equilibrium_residual < 1e-8);

    // Self-weight gravity case: w_g = rho * A * g matches identical analytical deflection formula.
    let mut lc_grav = LoadCase::new(LoadCaseId(2), "Gravity");
    let g_acc = 9.80665;
    lc_grav.gravity_m_s2 = Some([0.0, 0.0, -g_acc]);
    let w_grav = 7850.0 * sec.area_m2 * g_acc;
    let sol_grav = solve_static::<CpuRuntime>(&client, &model, &lc_grav, &SolverConfig::default())?;
    let expected_uz_grav = -5.0 * w_grav * length.powi(4) / (384.0 * e * sec.iy_m4);
    let expected_r_grav = 0.5 * w_grav * length;
    assert!(
        (sol_grav.displacement(mid_node)?[2] - expected_uz_grav).abs() / expected_uz_grav.abs()
            < 1e-11
    );
    assert!((sol_grav.reaction(NodeId(1))?[2] - expected_r_grav).abs() / expected_r_grav < 1e-11);
    assert!((sol_grav.reaction(NodeId(5))?[2] - expected_r_grav).abs() / expected_r_grav < 1e-11);
    Ok(())
}

#[test]
fn portal_frame_3d_equilibrium_and_pdelta_magnification() -> Result<(), FemrError> {
    // Part A: 3D 4-column portal frame under combined gravity, distributed slab beam loads, and lateral wind.
    let bx = 5.0;
    let by = 4.0;
    let h = 4.0;
    let col_sec = BeamSection::rectangular(0.30, 0.30)?;
    let beam_sec = BeamSection::rectangular(0.25, 0.45)?;

    let mut frame = StructuralModel::new();
    frame.add_material(Material::steel_s355(MaterialId(1)))?;
    frame.add_section(Section::beam(SectionId(1), "Column", col_sec)?)?;
    frame.add_section(Section::beam(SectionId(2), "Girder", beam_sec)?)?;

    let base_coords = [
        [0.0, 0.0, 0.0],
        [bx, 0.0, 0.0],
        [bx, by, 0.0],
        [0.0, by, 0.0],
    ];
    let top_coords = [[0.0, 0.0, h], [bx, 0.0, h], [bx, by, h], [0.0, by, h]];
    for (i, &c) in base_coords.iter().enumerate() {
        frame.add_node(Node::with_restraint(
            NodeId((i + 1) as u32),
            c,
            DofMask::fixed(),
        ))?;
    }
    for (i, &c) in top_coords.iter().enumerate() {
        frame.add_node(Node::new(NodeId((i + 5) as u32), c))?;
    }

    for i in 0..4 {
        frame.add_element(Element::new(
            ElementId((i + 1) as u32),
            ElementKind::Beam2 {
                nodes: [NodeId((i + 1) as u32), NodeId((i + 5) as u32)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: true,
            },
        ))?;
    }

    let roof_pairs = [(5, 6), (6, 7), (7, 8), (8, 5)];
    let mut lc = LoadCase::new(LoadCaseId(1), "GravityPlusLateral");
    lc.gravity_m_s2 = Some([0.0, 0.0, -9.80665]);
    for (idx, &(a, b)) in roof_pairs.iter().enumerate() {
        let eid = ElementId((5 + idx) as u32);
        frame.add_element(Element::new(
            eid,
            ElementKind::Beam2 {
                nodes: [NodeId(a), NodeId(b)],
                section: SectionId(2),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: true,
            },
        ))?;
        lc.beam_loads.push(BeamDistributedLoad {
            element: eid,
            local_force_n_per_m: [0.0, 0.0, -10_000.0],
        });
    }

    // Add moderate vertical column loads + lateral X wind force on roof nodes.
    for nid in [5_u32, 8] {
        lc.nodal_loads.push(NodalLoad {
            node: NodeId(nid),
            forces_nm: [10_000.0, 0.0, -100_000.0, 0.0, 0.0, 0.0],
        });
    }
    for nid in [6_u32, 7] {
        lc.nodal_loads.push(NodalLoad {
            node: NodeId(nid),
            forces_nm: [0.0, 0.0, -100_000.0, 0.0, 0.0, 0.0],
        });
    }

    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let static_sol = solve_static::<CpuRuntime>(&client, &frame, &lc, &SolverConfig::default())?;
    let (sum_f, sum_m) = global_force_and_moment_sum(&frame, &lc, &static_sol)?;
    let char_moment = 400_000.0 * bx;
    for i in 0..3 {
        assert!(sum_f[i].abs() < 1e-9, "static sum_f[{i}] = {}", sum_f[i]);
        assert!(
            sum_m[i].abs() < 1e-12 * char_moment,
            "static sum_m[{i}] = {}",
            sum_m[i]
        );
    }
    assert!(
        static_sol.equilibrium_residual < 1e-9,
        "static residual = {}",
        static_sol.equilibrium_residual
    );

    let pdelta_sol = solve_pdelta::<CpuRuntime>(&client, &frame, &lc, &PDeltaConfig::default())?;
    let (pd_sum_f, _) = global_force_and_moment_sum(&frame, &lc, &pdelta_sol.static_solution)?;
    for (i, &val) in pd_sum_f.iter().enumerate() {
        assert!(val.abs() < 1e-9, "pdelta sum_f[{i}] = {val}");
    }
    assert!(
        pdelta_sol.static_solution.equilibrium_residual < 1e-9,
        "pdelta residual = {}",
        pdelta_sol.static_solution.equilibrium_residual
    );

    let ux_static = static_sol.displacement(NodeId(5))?[0];
    let ux_pdelta = pdelta_sol.static_solution.displacement(NodeId(5))?[0];
    assert!(ux_pdelta > ux_static);

    // Part B: Exact stability magnification check on discretized cantilever column:
    // P_cr = pi^2 E I / (4 L^2), amplification ~= 1 / (1 - P / P_cr).
    let col_h = 6.0;
    let n_seg = 6_usize;
    let dz = col_h / (n_seg as f64);
    let e = 210.0e9;
    let sym_sec = BeamSection::rectangular(0.22, 0.22)?;
    let p_cr = PI * PI * e * sym_sec.iy_m4 / (4.0 * col_h * col_h);
    let p_applied = 0.35 * p_cr;
    let v_lat = 5_000.0;

    let mut col_model = StructuralModel::new();
    col_model.add_material(Material::steel_s355(MaterialId(1)))?;
    col_model.add_section(Section::beam(SectionId(1), "Square", sym_sec)?)?;
    for i in 0..=n_seg {
        let mask = if i == 0 {
            DofMask::fixed()
        } else {
            DofMask::free()
        };
        col_model.add_node(Node::with_restraint(
            NodeId((i + 1) as u32),
            [0.0, 0.0, dz * (i as f64)],
            mask,
        ))?;
    }
    for el in 0..n_seg {
        col_model.add_element(Element::new(
            ElementId((el + 1) as u32),
            ElementKind::Beam2 {
                nodes: [NodeId((el + 1) as u32), NodeId((el + 2) as u32)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;
    }
    let mut col_lc = LoadCase::new(LoadCaseId(1), "SwayBuckling");
    col_lc.nodal_loads.push(NodalLoad {
        node: NodeId((n_seg + 1) as u32),
        forces_nm: [v_lat, 0.0, -p_applied, 0.0, 0.0, 0.0],
    });

    let col_lin =
        solve_static::<CpuRuntime>(&client, &col_model, &col_lc, &SolverConfig::default())?;
    let col_pd =
        solve_pdelta::<CpuRuntime>(&client, &col_model, &col_lc, &PDeltaConfig::default())?;

    let top = NodeId((n_seg + 1) as u32);
    let amp_num = col_pd.static_solution.displacement(top)?[0] / col_lin.displacement(top)?[0];
    let amp_b1 = 1.0 / (1.0 - p_applied / p_cr);
    // Exact beam-column magnification: 3 (tan(kL) - kL) / (kL)^3 where kL = (pi/2)*sqrt(P/P_cr).
    let kl = 0.5 * PI * (p_applied / p_cr).sqrt();
    let amp_exact = 3.0 * (kl.tan() - kl) / kl.powi(3);
    assert!((amp_num - amp_b1).abs() / amp_b1 < 0.01);
    assert!((amp_num - amp_exact).abs() / amp_exact < 1e-3);
    Ok(())
}

#[test]
fn cantilever_beam_8_elements_modal_natural_frequencies() -> Result<(), FemrError> {
    let length = 5.0;
    let n_el = 8_usize;
    let dx = length / (n_el as f64);
    let sec = BeamSection::rectangular(0.15, 0.25)?;
    let mat = Material::steel_s355(MaterialId(1));
    let e = 210.0e9;
    let rho = 7850.0;

    let mut model = StructuralModel::new();
    model.add_material(mat)?;
    model.add_section(Section::beam(SectionId(1), "Rect", sec)?)?;
    for i in 0..=n_el {
        let mask = if i == 0 {
            DofMask::fixed()
        } else {
            DofMask::free()
        };
        model.add_node(Node::with_restraint(
            NodeId((i + 1) as u32),
            [dx * (i as f64), 0.0, 0.0],
            mask,
        ))?;
    }
    for el in 0..n_el {
        model.add_element(Element::new(
            ElementId((el + 1) as u32),
            ElementKind::Beam2 {
                nodes: [NodeId((el + 1) as u32), NodeId((el + 2) as u32)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;
    }

    let lambda_1 = 1.875_104_07_f64;
    let lambda_2 = 4.694_091_13_f64;
    let f1_weak_exact = (lambda_1.powi(2) / (2.0 * PI * length.powi(2)))
        * (e * sec.iz_m4 / (rho * sec.area_m2)).sqrt();
    let f1_strong_exact = (lambda_1.powi(2) / (2.0 * PI * length.powi(2)))
        * (e * sec.iy_m4 / (rho * sec.area_m2)).sqrt();
    let f2_weak_exact = (lambda_2.powi(2) / (2.0 * PI * length.powi(2)))
        * (e * sec.iz_m4 / (rho * sec.area_m2)).sqrt();

    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    // Check Consistent mass in F64 + mass-normalization phi^T M phi = 1.0 and orthogonality.
    let modal_cons = solve_modal::<CpuRuntime>(
        &client,
        &model,
        &ModalConfig {
            dtype: DType::F64,
            num_modes: 6,
            mass_formulation: MassFormulation::Consistent,
        },
    )?;
    assert_eq!(modal_cons.modes.len(), 6);
    assert!((modal_cons.modes[0].frequency_hz - f1_weak_exact).abs() / f1_weak_exact < 0.002);
    assert!((modal_cons.modes[1].frequency_hz - f1_strong_exact).abs() / f1_strong_exact < 0.002);
    assert!((modal_cons.modes[2].frequency_hz - f2_weak_exact).abs() / f2_weak_exact < 0.005);

    let dof_map = GlobalDofMap::from_model(&model)?;
    let m_global = assemble_mass(&model, &dof_map, MassFormulation::Consistent)?;
    let n_dof = dof_map.n_dof();
    let mut mode_vecs = Vec::with_capacity(modal_cons.modes.len());
    for mode in &modal_cons.modes {
        let mut v = vec![0.0_f64; n_dof];
        for (idx, &nid) in dof_map.node_ids().iter().enumerate() {
            if let Some(d) = mode.displacements.get(&nid) {
                v[6 * idx..6 * idx + 6].copy_from_slice(d);
            }
        }
        mode_vecs.push(v);
    }
    for (i, vi) in mode_vecs.iter().enumerate() {
        for (j, vj) in mode_vecs.iter().enumerate() {
            let mut dot = 0.0_f64;
            for (r, &vir) in vi.iter().enumerate() {
                let row_off = r * n_dof;
                let mut m_vj = 0.0_f64;
                for (c, &vjc) in vj.iter().enumerate() {
                    m_vj += m_global[row_off + c] * vjc;
                }
                dot += vir * m_vj;
            }
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((dot - target).abs() < 1e-8);
        }
    }

    // Check Lumped mass formulation within < 1%.
    let modal_lump = solve_modal::<CpuRuntime>(
        &client,
        &model,
        &ModalConfig {
            dtype: DType::F64,
            num_modes: 3,
            mass_formulation: MassFormulation::Lumped,
        },
    )?;
    assert!((modal_lump.modes[0].frequency_hz - f1_weak_exact).abs() / f1_weak_exact < 0.01);

    // Check F32 modal solve on a 4-element cantilever within < 1%.
    let mut model_f32 = StructuralModel::new();
    model_f32.add_material(Material::steel_s355(MaterialId(1)))?;
    model_f32.add_section(Section::beam(SectionId(1), "Rect", sec)?)?;
    let n_el_f32 = 4_usize;
    let dx_f32 = length / (n_el_f32 as f64);
    for i in 0..=n_el_f32 {
        let mask = if i == 0 {
            DofMask::fixed()
        } else {
            DofMask::free()
        };
        model_f32.add_node(Node::with_restraint(
            NodeId((i + 1) as u32),
            [dx_f32 * (i as f64), 0.0, 0.0],
            mask,
        ))?;
    }
    for el in 0..n_el_f32 {
        model_f32.add_element(Element::new(
            ElementId((el + 1) as u32),
            ElementKind::Beam2 {
                nodes: [NodeId((el + 1) as u32), NodeId((el + 2) as u32)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;
    }
    let modal_f32 = solve_modal::<CpuRuntime>(
        &client,
        &model_f32,
        &ModalConfig {
            dtype: DType::F32,
            num_modes: 2,
            mass_formulation: MassFormulation::Consistent,
        },
    )?;
    assert!((modal_f32.modes[0].frequency_hz - f1_weak_exact).abs() / f1_weak_exact < 0.01);
    Ok(())
}

#[test]
fn shell4_simply_supported_plate_and_hex8_axial_bar() -> Result<(), FemrError> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    // 1. Simply-supported square thin plate (4x4 MITC4 mesh) under center point load P.
    let side = 2.0;
    let t = 0.02;
    let n_div = 4_usize;
    let step = side / (n_div as f64);
    let e = 210.0e9;
    let nu = 0.3;
    let p_center = 1_000.0;

    let mut plate = StructuralModel::new();
    plate.add_material(Material::steel_s355(MaterialId(1)))?;
    plate.add_section(Section::shell(SectionId(1), "Plate20mm", t)?)?;

    let node_id = |ix: usize, iy: usize| -> NodeId { NodeId((iy * (n_div + 1) + ix + 1) as u32) };
    for iy in 0..=n_div {
        for ix in 0..=n_div {
            let on_edge = ix == 0 || ix == n_div || iy == 0 || iy == n_div;
            let mask = if ix == 0 && iy == 0 {
                DofMask {
                    ux: true,
                    uy: true,
                    uz: true,
                    rx: false,
                    ry: false,
                    rz: false,
                }
            } else if ix == n_div && iy == 0 {
                DofMask {
                    ux: false,
                    uy: true,
                    uz: true,
                    rx: false,
                    ry: false,
                    rz: false,
                }
            } else if on_edge {
                DofMask::roller_z()
            } else {
                DofMask::free()
            };
            plate.add_node(Node::with_restraint(
                node_id(ix, iy),
                [step * (ix as f64), step * (iy as f64), 0.0],
                mask,
            ))?;
        }
    }

    let mut eid = 1_u32;
    for iy in 0..n_div {
        for ix in 0..n_div {
            plate.add_element(Element::new(
                ElementId(eid),
                ElementKind::Shell4 {
                    nodes: [
                        node_id(ix, iy),
                        node_id(ix + 1, iy),
                        node_id(ix + 1, iy + 1),
                        node_id(ix, iy + 1),
                    ],
                    section: SectionId(1),
                    material: MaterialId(1),
                },
            ))?;
            eid += 1;
        }
    }

    let mut plate_lc = LoadCase::new(LoadCaseId(1), "CenterPoint");
    let center_nid = node_id(n_div / 2, n_div / 2);
    plate_lc.nodal_loads.push(NodalLoad {
        node: center_nid,
        forces_nm: [0.0, 0.0, -p_center, 0.0, 0.0, 0.0],
    });

    let plate_sol =
        solve_static::<CpuRuntime>(&client, &plate, &plate_lc, &SolverConfig::default())?;
    let d_rigidity = e * t.powi(3) / (12.0 * (1.0 - nu * nu));
    let w_navier = 0.011_600_8 * p_center * side.powi(2) / d_rigidity;
    let w_fem = -plate_sol.displacement(center_nid)?[2];
    assert!((w_fem - w_navier).abs() / w_navier < 0.05);
    assert!(plate_sol.equilibrium_residual < 1e-9);
    let (plate_f, plate_m) = global_force_and_moment_sum(&plate, &plate_lc, &plate_sol)?;
    let plate_char_moment = p_center * side;
    for i in 0..3 {
        assert!(plate_f[i].abs() < 1e-9, "plate_f[{i}] = {}", plate_f[i]);
        assert!(
            plate_m[i].abs() < 1e-11 * plate_char_moment,
            "plate_m[{i}] = {}",
            plate_m[i]
        );
    }

    // 2. Hex8 4-element solid axial bar under uniform tensile traction.
    let bar_len = 4.0;
    let n_hex = 4_usize;
    let dx_hex = bar_len / (n_hex as f64);
    let f_total = 400_000.0;

    let mut bar = StructuralModel::new();
    bar.add_material(Material::steel_s355(MaterialId(1)))?;
    let hex_nid =
        |ix: usize, iy: usize, iz: usize| -> NodeId { NodeId((ix * 4 + iz * 2 + iy + 1) as u32) };
    for ix in 0..=n_hex {
        for iz in 0..=1 {
            for iy in 0..=1 {
                let mut mask = DofMask::free();
                if ix == 0 {
                    mask.ux = true;
                    if iy == 0 && iz == 0 {
                        mask.uy = true;
                        mask.uz = true;
                    } else if iy == 0 && iz == 1 {
                        mask.uy = true;
                    } else if iy == 1 && iz == 0 {
                        mask.uz = true;
                    }
                }
                bar.add_node(Node::with_restraint(
                    hex_nid(ix, iy, iz),
                    [dx_hex * (ix as f64), iy as f64, iz as f64],
                    mask,
                ))?;
            }
        }
    }
    for ix in 0..n_hex {
        bar.add_element(Element::new(
            ElementId((ix + 1) as u32),
            ElementKind::Hex8 {
                nodes: [
                    hex_nid(ix, 0, 0),
                    hex_nid(ix + 1, 0, 0),
                    hex_nid(ix + 1, 1, 0),
                    hex_nid(ix, 1, 0),
                    hex_nid(ix, 0, 1),
                    hex_nid(ix + 1, 0, 1),
                    hex_nid(ix + 1, 1, 1),
                    hex_nid(ix, 1, 1),
                ],
                material: MaterialId(1),
            },
        ))?;
    }

    let mut bar_lc = LoadCase::new(LoadCaseId(1), "AxialTension");
    for iz in 0..=1 {
        for iy in 0..=1 {
            bar_lc.nodal_loads.push(NodalLoad {
                node: hex_nid(n_hex, iy, iz),
                forces_nm: [0.25 * f_total, 0.0, 0.0, 0.0, 0.0, 0.0],
            });
        }
    }

    let bar_sol = solve_static::<CpuRuntime>(&client, &bar, &bar_lc, &SolverConfig::default())?;
    let expected_ux = f_total * bar_len / (e * 1.0);
    let expected_uy = -nu * (f_total / e) * 1.0;
    for iz in 0..=1 {
        for iy in 0..=1 {
            let d = bar_sol.displacement(hex_nid(n_hex, iy, iz))?;
            assert!((d[0] - expected_ux).abs() / expected_ux < 1e-11);
            if iy == 1 {
                assert!((d[1] - expected_uy).abs() / expected_uy.abs() < 1e-11);
            }
        }
    }
    let (bar_f, bar_m) = global_force_and_moment_sum(&bar, &bar_lc, &bar_sol)?;
    for i in 0..3 {
        assert!(bar_f[i].abs() < 1e-9);
        assert!(bar_m[i].abs() < 1e-9);
    }
    assert!(bar_sol.equilibrium_residual < 1e-9);
    Ok(())
}

#[test]
fn mitc4_thin_simply_supported_plate_uniform_pressure_8x8() -> Result<(), FemrError> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    let side = 2.0_f64;
    let n_div = 8_usize;
    let step = side / (n_div as f64);
    let e = 210.0e9_f64;
    let nu = 0.3_f64;
    let q_pa = 1_000.0_f64;

    // Verify both t/L = 1/100 and t/L = 1/1000 against Kirchhoff Navier w_max = 0.004062 * q L^4 / D.
    for thickness in [side / 100.0, side / 1000.0] {
        let mut plate = StructuralModel::new();
        plate.add_material(Material::steel_s355(MaterialId(1)))?;
        plate.add_section(Section::shell(SectionId(1), "ThinPlate", thickness)?)?;

        let node_id =
            |ix: usize, iy: usize| -> NodeId { NodeId((iy * (n_div + 1) + ix + 1) as u32) };
        for iy in 0..=n_div {
            for ix in 0..=n_div {
                let on_edge = ix == 0 || ix == n_div || iy == 0 || iy == n_div;
                let mask = if ix == 0 && iy == 0 {
                    DofMask {
                        ux: true,
                        uy: true,
                        uz: true,
                        rx: false,
                        ry: false,
                        rz: false,
                    }
                } else if ix == n_div && iy == 0 {
                    DofMask {
                        ux: false,
                        uy: true,
                        uz: true,
                        rx: false,
                        ry: false,
                        rz: false,
                    }
                } else if on_edge {
                    DofMask::roller_z()
                } else {
                    DofMask::free()
                };
                plate.add_node(Node::with_restraint(
                    node_id(ix, iy),
                    [step * (ix as f64), step * (iy as f64), 0.0],
                    mask,
                ))?;
            }
        }

        let mut lc = LoadCase::new(LoadCaseId(1), "UniformPressure");
        let mut eid = 1_u32;
        for iy in 0..n_div {
            for ix in 0..n_div {
                let n0 = node_id(ix, iy);
                let n1 = node_id(ix + 1, iy);
                let n2 = node_id(ix + 1, iy + 1);
                let n3 = node_id(ix, iy + 1);
                let coords = [
                    [step * (ix as f64), step * (iy as f64), 0.0],
                    [step * ((ix + 1) as f64), step * (iy as f64), 0.0],
                    [step * ((ix + 1) as f64), step * ((iy + 1) as f64), 0.0],
                    [step * (ix as f64), step * ((iy + 1) as f64), 0.0],
                ];
                plate.add_element(Element::new(
                    ElementId(eid),
                    ElementKind::Shell4 {
                        nodes: [n0, n1, n2, n3],
                        section: SectionId(1),
                        material: MaterialId(1),
                    },
                ))?;
                let fe = mitc4_uniform_pressure_load_global(coords, -q_pa)?;
                for (a, nid) in [n0, n1, n2, n3].into_iter().enumerate() {
                    let off = 6 * a;
                    lc.nodal_loads.push(NodalLoad {
                        node: nid,
                        forces_nm: [
                            fe[off],
                            fe[off + 1],
                            fe[off + 2],
                            fe[off + 3],
                            fe[off + 4],
                            fe[off + 5],
                        ],
                    });
                }
                eid += 1;
            }
        }

        let sol = solve_static::<CpuRuntime>(&client, &plate, &lc, &SolverConfig::default())?;
        let d_rigidity = e * thickness.powi(3) / (12.0 * (1.0 - nu * nu));
        let w_navier = 0.004_062_35 * q_pa * side.powi(4) / d_rigidity;
        let center_nid = node_id(n_div / 2, n_div / 2);
        let w_fem = -sol.displacement(center_nid)?[2];
        let rel_err = (w_fem - w_navier).abs() / w_navier;
        assert!(
            rel_err < 0.02,
            "t/L = {}: w_fem = {w_fem:.6e}, w_navier = {w_navier:.6e}, rel_err = {rel_err:.4e}",
            thickness / side
        );
        let res_tol = if thickness / side >= 0.01 { 1e-8 } else { 1e-5 };
        assert!(
            sol.equilibrium_residual < res_tol,
            "t/L = {}: residual = {:.3e}",
            thickness / side,
            sol.equilibrium_residual
        );
    }
    Ok(())
}

#[test]
fn cantilever_beam_6_elements_modal_and_mass_participation() -> Result<(), FemrError> {
    let length = 5.0_f64;
    let n_el = 6_usize;
    let dx = length / (n_el as f64);
    let sec = BeamSection::rectangular(0.15, 0.25)?;
    let mat = Material::steel_s355(MaterialId(1));
    let e = 210.0e9_f64;
    let rho = 7850.0_f64;

    let mut model = StructuralModel::new();
    model.add_material(mat)?;
    model.add_section(Section::beam(SectionId(1), "Rect", sec)?)?;
    for i in 0..=n_el {
        let mask = if i == 0 {
            DofMask::fixed()
        } else {
            DofMask::free()
        };
        model.add_node(Node::with_restraint(
            NodeId((i + 1) as u32),
            [dx * (i as f64), 0.0, 0.0],
            mask,
        ))?;
    }
    for el in 0..n_el {
        model.add_element(Element::new(
            ElementId((el + 1) as u32),
            ElementKind::Beam2 {
                nodes: [NodeId((el + 1) as u32), NodeId((el + 2) as u32)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;
    }

    let lambda_1 = 1.875_104_f64;
    let f1_weak_exact = (lambda_1.powi(2) / (2.0 * PI * length.powi(2)))
        * (e * sec.iz_m4 / (rho * sec.area_m2)).sqrt();
    let f1_strong_exact = (lambda_1.powi(2) / (2.0 * PI * length.powi(2)))
        * (e * sec.iy_m4 / (rho * sec.area_m2)).sqrt();

    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let n_free = 6 * n_el;
    let modal = solve_modal_analysis::<CpuRuntime>(
        &client,
        &model,
        &ModalConfig {
            dtype: DType::F64,
            num_modes: n_free,
            mass_formulation: MassFormulation::Consistent,
        },
    )?;

    assert_eq!(modal.modes.len(), n_free);
    let err_weak = (modal.modes[0].frequency_hz - f1_weak_exact).abs() / f1_weak_exact;
    let err_strong = (modal.modes[1].frequency_hz - f1_strong_exact).abs() / f1_strong_exact;
    assert!(err_weak < 0.005, "6-el weak f1 rel err = {err_weak:.6e}");
    assert!(
        err_strong < 0.005,
        "6-el strong f1 rel err = {err_strong:.6e}"
    );

    // Mode 0 is fundamental Y-bending, mode 1 is fundamental Z-bending.
    // Analytical Euler-Bernoulli cantilever first-mode effective mass ratio is 0.6131 of total beam mass.
    let total_beam_mass = rho * sec.area_m2 * length;
    assert!((modal.modes[0].effective_mass[1] / total_beam_mass - 0.6131).abs() < 0.01);
    assert!((modal.modes[1].effective_mass[2] / total_beam_mass - 0.6131).abs() < 0.01);

    // Extracting all free modes recovers 100% of active free mass in all 3 translational axes.
    for (axis, &cum_ratio) in modal
        .cumulative_mass_participation
        .iter()
        .enumerate()
        .take(3)
    {
        assert!(
            (cum_ratio - 1.0).abs() < 1e-8,
            "axis {axis} cumulative mass participation = {cum_ratio}"
        );
    }
    Ok(())
}
