# Changelog

## 0.2.0

- `femr-elements`: add 24-DOF Bathe-Dvorkin MITC4 Mindlin-Reissner shell element (`mitc4`), consistent Hermitian 3D beam geometric stiffness (`geometric`), and consistent/lumped 3D beam mass matrices (`mass`).
- `femr-solver`: add `solve_modal_analysis` with 6-DOF modal mass participation factors, effective mass, and cumulative mass participation ratios (`modal`), plus 8x8 thin-plate MITC4 and 6-element cantilever analytical benchmarks.

## 0.1.0

- `workspace`: initial pure-Rust 3D structural FEA workspace (`femr-core`, `femr-elements`, `femr-solver`, `femr-design`, `femr`).
