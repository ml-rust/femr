# AGENTS.md

Workspace rules for `femr` — pure-Rust 3D structural finite element analysis kernel on `numr`.

## Architectural Invariants

- **Zero `unsafe`**: `unsafe_code = "forbid"` across the entire workspace.
- **Strict lint policy**: `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, and `unreachable` are `"deny"`; `missing_docs` is `"warn"`. Return typed errors everywhere.
- **Wiring-only module roots**: `lib.rs` and `mod.rs` files contain only module declarations and `pub use` re-exports — never implementations, structs, or tests.
- **Canonical SI units**: `femr-core` stores all geometry, forces, stiffnesses, masses, stresses, and temperatures in base SI units (m, N, Pa, kg, K, rad).
- **Multi-runtime & multi-DType (`numr`)**: Implement assembly and matrix solvers in `femr-solver` generic over `R: numr::Runtime` (CPU, CUDA, WGPU) and `F64`/`F32` (`F64` primary for structural conditioning; `F32` for GPU preview).
- **Config-driven design packs**: `femr-design` loads load factors, resistance factors, and code parameters from JSON config packs (Eurocode, ACI, AISC, ISO). Never hardcode country or jurisdiction defaults.
- **Analytical verification gates**: Gate every element formulation, geometric stiffness matrix `K_g`, static/P-Delta solver, and generalized eigenproblem (`K phi = omega^2 M phi`) on closed-form mechanics and NAFEMS benchmarks before large-model runs.

## Public Repo Hygiene

- Never put internal plans, research notes, strategic direction, or dev logs in `README.md`, `docs/`, code comments, or commits. Keep them in gitignored `research/`, `plans/`, or `devlog/`.
- Commit `Cargo.lock` only when resolved against published crates.io versions. Never commit a `Cargo.lock` generated with local `.cargo/config.toml` `[patch.crates-io]` overrides, `.cargo/config.toml`, machine-local paths, or downstream deployment details.

## Build & Test

- Copy `.cargo/config.toml.example` to `.cargo/config.toml` for local sibling `numr` paths.
- Check before committing:
  - `cargo fmt --all --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo doc --workspace --no-deps` (with `RUSTDOCFLAGS="-D warnings"`)
  - `cargo nextest run --workspace --all-targets`
  - `cargo test --workspace --doc`
