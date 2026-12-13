//! Canonical SI structural model: nodes, 6-DOF boundary conditions, isotropic and orthotropic
//! materials, beam and shell cross-sections, nodal/distributed loads, and load combinations.

pub mod error;
pub mod ids;
pub mod material;
pub mod model;
pub mod oracle;
pub mod section;
pub mod solid;

pub use error::FemrError;
pub use ids::{ElementId, LoadCaseId, MaterialId, NodeId, SectionId};
pub use material::{Material, MaterialKind};
pub use model::{
    BeamDistributedLoad, DofMap, DofMask, Element, ElementKind, LoadCase, LoadCombination,
    NodalLoad, Node, ShellPressureLoad, StructuralModel, TriShellFormulation,
};
pub use oracle::InsideOracle;
pub use section::{BeamSection, Section, SectionKind, ShellSection};
pub use solid::{
    FixedTemperature, LinearMpc, LocalFrame, LocalSupport, MpcDof, MpcTerm, PilotNode,
    SolidMaterial, SolidNodalLoad, SolidSupport, SurfaceConvection, SurfaceHeatFlux,
    SurfaceTraction, SurfaceTractionField, TetElements, TetMesh, TetOrder, TractionFieldKind,
    WinklerSupport, sorted_edge_key,
};
