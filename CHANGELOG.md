# Changelog

All notable changes to `femr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`femr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/ml-rust/femr/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/ml-rust/femr/releases/tag/v0.2.0
