<div align="center">

# femr

<h3>A pure-Rust 3D structural finite element analysis kernel. Fast, accurate, and GPU-ready.</h3>

<p>
3D beam-column, MITC4 shell, and hexahedral solid elements, linear static, P-Delta geometric nonlinear, and modal solvers on <a href="https://github.com/ml-rust/numr">numr</a>, plus config-driven structural member design and rebar scheduling.
</p>

<p>
  <a href="#crates"><strong>Crates</strong></a>
  ·
  <a href="#backends"><strong>Backends</strong></a>
  ·
  <a href="#quick-start"><strong>Example</strong></a>
  ·
  <a href="#building-from-source"><strong>Build</strong></a>
</p>

<p>
  <a href="https://discord.gg/jBhFk9kHPg">
    <img src="https://img.shields.io/discord/1453357769720594543?label=Discord&logo=discord&logoColor=white&color=5865F2" alt="Join the Discord">
  </a>
</p>

<p>
  <a href="https://github.com/ml-rust/femr/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/ml-rust/femr/ci.yml?branch=main&label=ci" alt="CI status">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/github/license/ml-rust/femr" alt="License">
  </a>
  <a href="https://github.com/ml-rust/femr/stargazers">
    <img src="https://img.shields.io/github/stars/ml-rust/femr?style=social" alt="GitHub stars">
  </a>
</p>

</div>

`femr` is a pure-Rust 3D structural finite element analysis and code-checking library for building structural engineering, simulation, and AEC tools without C or Fortran solver dependencies.

- Canonical SI structural model for nodes, 6-DOF supports, isotropic and orthotropic materials, cross-sections, load cases, and combinations.
- Shear-locking-free MITC4 shell elements, Euler-Bernoulli and Timoshenko beam-columns with geometric stiffness, and 8-node hexahedral solid elements.
- Linear static, P-Delta geometric nonlinear, and modal eigenvalue solvers running on CPU, CUDA, or WebGPU via [numr](https://github.com/ml-rust/numr).
- Config-driven design packs (Eurocode, ACI, AISC, ISO) for concrete and steel member checks, plus parametric 3D rebar layouts and Bar Bending Schedules.

Not supported yet:

- Nonlinear inelastic material models (plastic hinges, concrete cracking, creep).
- Transient time-history dynamics and nonlinear contact.
- Tetrahedral and quadratic solid elements.

## Crates

| Crate | What it does |
| --- | --- |
| [`femr-core`](crates/femr-core) | Canonical SI structural model: nodes, 6-DOF boundary conditions, materials, sections, loads, and combinations |
| [`femr-elements`](crates/femr-elements) | 3D Euler-Bernoulli/Timoshenko beams (`K_e`, `K_g`), MITC4 shells, and 8-node hexahedral solids |
| [`femr-material`](crates/femr-material) | Material-point constitutive models: J2 elastoplasticity, Neo-Hookean/Mooney-Rivlin/Ogden hyperelasticity, orthotropic elasticity, Tsai-Wu failure, and Goodman fatigue |
| [`femr-solver`](crates/femr-solver) | Global stiffness and mass assembly, linear static, P-Delta, and modal eigenvalue solvers on `numr` |
| [`femr-design`](crates/femr-design) | Config-driven design packs (Eurocode, ACI, AISC, ISO), RC/steel checks, and 3D rebar/BBS generation |

## Backends

| Runtime | Feature | Precision | Notes |
| --- | --- | --- | --- |
| `CpuRuntime` | Default (`rayon`) or `--no-default-features` | `F64`, `F32` | Default backend; `F64` recommended for structural stiffness conditioning |
| `CudaRuntime` | `cuda` | `F64`, `F32` | NVIDIA GPUs via `numr/cuda` |
| `WgpuRuntime` | `wgpu` | `F32` | Vulkan, Metal, and DirectX 12 via `numr/wgpu` |

## Quick Start

Requires Rust 1.95 or newer.

Build a structural model, run a static solve, and check concrete or steel members with a JSON design pack:

```rust
use femr::core::{
    BeamSection, DofMask, Element, ElementId, ElementKind, LoadCase, LoadCaseId, Material,
    MaterialId, NodalLoad, Node, NodeId, Section, SectionId, StructuralModel,
};
use femr::solver::{SolverConfig, solve_static_cpu};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = StructuralModel::new();
    model.add_material(Material::steel_s355(MaterialId(1)))?;
    let sec = BeamSection::rectangular(0.25, 0.40)?;
    model.add_section(Section::beam(SectionId(1), "Rect250x400", sec)?)?;
    model.add_node(Node::with_restraint(NodeId(1), [0.0, 0.0, 0.0], DofMask::fixed()))?;
    model.add_node(Node::new(NodeId(2), [4.0, 0.0, 0.0]))?;
    model.add_element(Element::new(
        ElementId(1),
        ElementKind::Beam2 {
            nodes: [NodeId(1), NodeId(2)],
            section: SectionId(1),
            material: MaterialId(1),
            ref_vector: None,
            timoshenko: true,
        },
    ))?;

    let mut lc = LoadCase::new(LoadCaseId(1), "Dead");
    lc.nodal_loads.push(NodalLoad {
        node: NodeId(2),
        forces_nm: [0.0, 0.0, -10_000.0, 0.0, 0.0, 0.0],
    });

    let sol = solve_static_cpu(&model, &lc, &SolverConfig::default())?;
    println!("tip vertical displacement: {:.6} m", sol.displacement(NodeId(2))?[2]);
    Ok(())
}
```

## Building from Source

```bash
git clone https://github.com/ml-rust/femr.git
cd femr
cargo nextest run --workspace
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
