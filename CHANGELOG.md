# Changelog

All notable changes to `femr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`femr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.2] - 2026-12-14

### Added

- `StaticSolidProblem`, `solve_static_solid`, and `check_tet_constraints` solve tetrahedral static models with rotated local supports, Winkler elastic foundations, linear MPCs, 6-DOF pilot nodes, and surface traction fields.
- `tri3_surface_quadrature` and `tri6_surface_quadrature` provide surface quadrature rules alongside consistent gravity, rotational body, torque, bearing, and RBE remote-force load builders.

## [0.6.1] - 2026-12-10

### Added

- `results`: Static solutions expose signed bending moment envelopes (max sagging and min hogging) and peak absolute shear forces along `Beam2` elements via `StaticSolution::beam_span_envelope` and `span_moment_extremes`. Use these when checks need separate positive and negative moment demands or peak shear.

## [0.6.0] - 2026-12-10

### Changed

- `errors`: Solves that fail at run time, such as non-convergence, a backend error, or no positive eigenvalues, now return `FemrError::SolverFailure` instead of `InvalidParameter`. Match the new variant where you handled these as `InvalidParameter`; exhaustive matches on `FemrError` also need a wildcard arm now.

### Added

- `design`: Detailed RC beams report sagging and hogging moment resistance, link shear resistance, and the strut crushing limit, and state whether the ductility cap or compression bars govern. Use these instead of recomputing beam capacities in your application.
- `results`: Static solutions give beam internal forces at any point along a member, the peak span moment in each bending plane, and member chord drift, with member loads and self-weight included. Read these instead of post-processing beam end forces yourself.
- `statics`: Tetrahedral static, thermoelastic, and orthotropic solves can pick an automatic linear solver that solves small models directly and falls back for hard ones, or an incomplete Cholesky (IC(0)) preconditioner for large models. Set the config's linear solver to automatic when accuracy matters more than tuning iterations, or pick IC(0) when Jacobi converges slowly.
- `shells`: Triangular shells now run in static, modal, and P-Delta analysis, with a choice of thin-plate (DKT) or shear-deformable (MITC3) bending. Use DKT for thin plates and MITC3 when transverse shear matters.
- `solid`: Tetrahedral meshes (4-node and 10-node) can be solved for static stress, natural frequencies, buckling loads, and steady-state temperatures, with mixed materials and cancellable solves. Describe the part as a tetrahedral mesh and call the tetrahedral solvers.
- `bolts`: Bolted tetrahedral joints can be pretensioned and then loaded in service, reporting each bolt's achieved force against its target, the pretension closure, joint clamping force, separation, and contact states of both steps. Describe each bolt by its split-section node pairs and call `solve_tet_bolt_preload`, passing joint contact pairs where the flanges touch.
- `contact`: Tetrahedral parts can now press against rigid planes or against each other with friction, reporting contact forces, pressures, gaps, slip and stick states, reactions, and iteration history. Describe the planes or slave-node to master-face pairs and call `solve_tet_plane_contact` or `solve_tet_pair_contact`.
- `equilibrium`: Static results can be checked for force and moment balance about any point. Run the equilibrium check after a solve to confirm the supports carry the applied loads.
- `fcm`: Solid parts can now be solved for static stress straight from a point-in-solid test of their shape on a regular grid of cells, with no fitted mesh, reporting displacements, cell-centre stresses, reactions, and which cells are solid, cut, or empty. Pass the point test and the part's bounding box to `solve_fcm_static` with grid supports and loads.
- `loads`: Spinning, twisting, and bearing loads on tetrahedral meshes convert into equivalent nodal forces. Build them from the rotation axis or bore and apply them as nodal loads.
- `loads`: Load cases can carry a uniform pressure on triangular and quadrilateral shells, acting along each element's normal. List each shell and its pressure under the load case's `shell_pressure_loads`; saved models without it still load.
- `materials`: structural and solid materials now give their full 3D stiffness directly. Ask the material for its stiffness instead of building it by hand.
- `materials`: plasticity, rubber-like, and orthotropic materials now work at the material-point level from any element, with composite failure and fatigue checks, and reject invalid parameters when created. Use the new `femr-material` crate and build each material through its constructor.
- `nonlinear`: Nonlinear static problems can be solved in load steps with Newton iterations, optional backtracking, contact-style active sets, and per-step convergence history. Implement `NonlinearProblem` for the model and call `solve_nonlinear_static`.
- `orthotropic`: Tetrahedral parts made of orthotropic or general anisotropic material can now be solved, with material axes set for the whole part or per element, reporting stresses in global and material axes plus optional Tsai-Wu failure and fatigue safety factors. Build the material from its nine elastic constants and call `solve_tet_orthotropic_static` with the element orientations, or pass the material to `solve_tet_static` when its axes match the global axes.
- `plasticity`: Tetrahedral parts can now yield and harden under load, reporting plastic strain and stress per element and per load step. Give each element a J2 plasticity material and call `solve_tet_elastoplastic`.
- `thermal`: Tetrahedral temperature solves now handle surfaces cooled or heated by a surrounding fluid, and report heat flux in each element, heat drawn at fixed temperatures, heat lost to the fluid, and the overall heat balance. Give each such surface its film coefficient and fluid temperature and pass them with the thermal problem.
- `thermoelastic`: Tetrahedral parts can now be loaded by a temperature field, reporting displacements, thermal strain, mechanical stress, and reactions. Give each element a thermoelastic material with its expansion coefficient and call `solve_tet_thermoelastic` with the nodal temperatures and the stress-free reference temperature.

### Fixed

- `statics`: `F32` static and P-Delta solves of frame and shell models up to 600 degrees of freedom now stay accurate when some members are far stiffer than others. Rerun `F32` results you set aside as inaccurate.

## [0.5.0] - 2026-12-09

### Added

- `femr-solver`: add EC8 Type 1/2 and ASCE 7-22 modal response-spectrum CQC/SRSS combination (`response_spectrum`) and displacement-controlled inelastic plastic-hinge pushover with event-to-event sub-stepping, step halving, and EC8 Annex B N2 performance point (`pushover`).
- `femr-design`: add Meyerhof/EC7 shallow footing bearing, right-hand-rule biaxial eccentricity, sliding/overturning, EC2/ACI 318 punching shear, and rigid-cap pile group design checks (`foundation`).

## [0.4.0] - 2026-12-08

### Added

- `femr-core`, `femr-solver`: add `FemrError::Cancelled`, `SolveOptions { cancel }`, `StaticSolution::reaction_balance_residual`, and `*_with_options` static, modal, P-Delta, and LDLT solvers. Pass `SolveOptions` to cancel long solves and check reaction equilibrium.

## [0.2.0] - 2026-12-05

### Added

- `femr-elements`: add 24-DOF Bathe-Dvorkin MITC4 Mindlin-Reissner shell element (`mitc4`), consistent Hermitian 3D beam geometric stiffness (`geometric`), and consistent/lumped 3D beam mass matrices (`mass`).
- `femr-solver`: add `solve_modal_analysis` with 6-DOF modal mass participation factors, effective mass, and cumulative mass participation ratios (`modal`), plus 8x8 thin-plate MITC4 and 6-element cantilever analytical benchmarks.

## [0.1.0] - 2026-12-04

### Added

- `workspace`: initial pure-Rust 3D structural FEA workspace (`femr-core`, `femr-elements`, `femr-solver`, `femr-design`, `femr`).

[Unreleased]: https://github.com/ml-rust/femr/compare/v0.6.2...HEAD
[0.6.2]: https://github.com/ml-rust/femr/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/ml-rust/femr/compare/v0.6.0...v0.6.1
[0.2.0]: https://github.com/ml-rust/femr/releases/tag/v0.2.0
