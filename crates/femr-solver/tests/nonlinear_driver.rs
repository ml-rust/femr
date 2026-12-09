//! Analytical gates for the generic nonlinear static Newton-Raphson driver on 1-DOF and
//! multi-DOF nonlinear spring systems.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use femr_core::FemrError;
use femr_solver::{
    CpuDevice, CpuRuntime, LineSearch, NewtonConfig, NewtonSolution, NonlinearProblem, Runtime,
    SolveOptions, SparseCsrMatrix, solve_nonlinear_static,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn cpu() -> <CpuRuntime as Runtime>::Client {
    CpuRuntime::default_client(&CpuDevice::new())
}

/// Axial force law `N(e)` of a spring with elongation `e`.
#[derive(Clone, Copy)]
enum Law {
    /// `N = k e + c e^3` (N, m).
    Cubic { k: f64, c: f64 },
    /// `N = s (atan(e - a) + atan(a))`, so `N(0) = 0`; full Newton diverges from `e = 0` for
    /// `a > 1.39`.
    Atan { s: f64, a: f64 },
}

impl Law {
    fn force_and_tangent(self, e: f64) -> (f64, f64) {
        match self {
            Self::Cubic { k, c } => (k * e + c * e * e * e, k + 3.0 * c * e * e),
            Self::Atan { s, a } => {
                let x = e - a;
                (s * (x.atan() + a.atan()), s / (1.0 + x * x))
            }
        }
    }
}

/// Spring from DOF `from` (or ground when `None`) to DOF `to`.
struct Spring {
    from: Option<usize>,
    to: usize,
    law: Law,
}

/// 1D spring network with prescribed DOFs, nodal loads, and test hooks.
struct SpringNetwork {
    ndof: usize,
    free: Vec<usize>,
    prescribed: Vec<(usize, f64)>,
    loads: Vec<(usize, f64)>,
    springs: Vec<Spring>,
    /// `update_active_set` reports a change for this many calls per load step.
    active_changes_per_step: usize,
    active_calls: usize,
    assemblies: usize,
    /// Sets the flag once this many assemblies have run.
    cancel_after: Option<(usize, Arc<AtomicBool>)>,
    commits: Vec<Vec<f64>>,
}

impl SpringNetwork {
    fn new(ndof: usize, free: Vec<usize>, springs: Vec<Spring>) -> Self {
        Self {
            ndof,
            free,
            prescribed: Vec::new(),
            loads: Vec::new(),
            springs,
            active_changes_per_step: 0,
            active_calls: 0,
            assemblies: 0,
            cancel_after: None,
            commits: Vec::new(),
        }
    }

    fn single(law: Law, load_n: f64) -> Self {
        let mut net = Self::new(
            1,
            vec![0],
            vec![Spring {
                from: None,
                to: 0,
                law,
            }],
        );
        net.loads.push((0, load_n));
        net
    }
}

fn dense_to_csr(n: usize, dense: &[f64]) -> SparseCsrMatrix {
    let mut row_ptrs = vec![0];
    let mut col_indices = Vec::new();
    let mut values = Vec::new();
    for r in 0..n {
        for c in 0..n {
            let v = dense[r * n + c];
            if v != 0.0 || r == c {
                col_indices.push(c);
                values.push(v);
            }
        }
        row_ptrs.push(col_indices.len());
    }
    SparseCsrMatrix {
        nrows: n,
        ncols: n,
        row_ptrs,
        col_indices,
        values,
    }
}

impl NonlinearProblem for SpringNetwork {
    fn ndof(&self) -> usize {
        self.ndof
    }

    fn free_dofs(&self) -> &[usize] {
        &self.free
    }

    fn apply_prescribed(&mut self, lambda: f64, u: &mut [f64]) {
        self.active_calls = 0;
        for &(g, val) in &self.prescribed {
            u[g] = lambda * val;
        }
    }

    fn external_force(&self, lambda: f64, out: &mut [f64]) {
        for &(g, f) in &self.loads {
            out[g] += lambda * f;
        }
    }

    fn assemble(&mut self, u: &[f64]) -> Result<(SparseCsrMatrix, Vec<f64>), FemrError> {
        self.assemblies += 1;
        if let Some((after, flag)) = &self.cancel_after
            && self.assemblies >= *after
        {
            flag.store(true, Ordering::Relaxed);
        }
        let n = self.ndof;
        let mut k = vec![0.0_f64; n * n];
        let mut f_int = vec![0.0_f64; n];
        for s in &self.springs {
            let u_from = s.from.map_or(0.0, |g| u[g]);
            let (force, kt) = s.law.force_and_tangent(u[s.to] - u_from);
            f_int[s.to] += force;
            k[s.to * n + s.to] += kt;
            if let Some(a) = s.from {
                f_int[a] -= force;
                k[a * n + a] += kt;
                k[a * n + s.to] -= kt;
                k[s.to * n + a] -= kt;
            }
        }
        Ok((dense_to_csr(n, &k), f_int))
    }

    fn commit(&mut self, u: &[f64]) {
        self.commits.push(u.to_vec());
    }

    fn update_active_set(&mut self, _u: &[f64]) -> bool {
        self.active_calls += 1;
        self.active_calls <= self.active_changes_per_step
    }
}

fn solve(net: &mut SpringNetwork, config: &NewtonConfig) -> Result<NewtonSolution, FemrError> {
    solve_nonlinear_static::<CpuRuntime, _>(&cpu(), net, config, &SolveOptions::new())
}

/// Checks `r_{i+1} <= c_max r_i^2` on every residual pair inside the asymptotic window
/// `r_i <= window` and `r_{i+1} > floor`, and returns how many pairs were checked.
fn assert_quadratic(history: &[f64], window: f64, floor: f64, c_max: f64) -> usize {
    let mut checked = 0;
    for pair in history.windows(2) {
        let (r0, r1) = (pair[0], pair[1]);
        if r0 <= window && r1 > floor {
            assert!(
                r1 <= c_max * r0 * r0,
                "residual pair ({r0:e}, {r1:e}) is not quadratic: history {history:?}"
            );
            checked += 1;
        }
    }
    checked
}

/// Bisection root of the monotone law `N(e) = target` on `[0, hi]`.
fn invert_law(law: Law, target: f64, mut hi: f64) -> f64 {
    let mut lo = 0.0_f64;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if law.force_and_tangent(mid).0 < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn default_config_reproduces_plain_newton() {
    let cfg = NewtonConfig::default();
    assert_eq!(cfg.line_search, LineSearch::None);
    assert_eq!(cfg.load_steps, 10);
    assert_eq!(cfg.max_iterations, 25);
    assert_eq!(cfg.tolerance, 1e-8);
}

#[test]
fn cubic_spring_converges_quadratically() -> TestResult {
    // k u + c u^3 = 1100 N has root u = 0.1 m.
    let law = Law::Cubic { k: 1_000.0, c: 1e6 };
    let mut net = SpringNetwork::single(law, 1_100.0);
    let cfg = NewtonConfig {
        load_steps: 1,
        max_iterations: 50,
        tolerance: 1e-12,
        ..NewtonConfig::default()
    };
    let sol = solve(&mut net, &cfg)?;
    assert!(sol.converged);
    assert!((sol.displacement[0] - 0.1).abs() < 1e-12);
    let step = &sol.load_steps[0];
    assert!(step.converged);
    assert_eq!(step.residual_history.len(), step.iterations + 1);
    assert_eq!(sol.total_iterations, step.iterations);
    assert_eq!(sol.load_step_residuals, vec![step.residual_norm]);
    // Asymptotic constant f''/(2 f'^2) ~ 3e-4 at the root; allow a 30x margin.
    let checked = assert_quadratic(&step.residual_history, 10.0, 1e-8, 1e-2);
    assert!(
        checked >= 1,
        "no asymptotic pair in {:?}",
        step.residual_history
    );
    assert_eq!(net.commits.len(), 1);
    Ok(())
}

#[test]
fn multi_dof_load_path_matches_analytical() -> TestResult {
    // ground(dof 2, prescribed d) --cubic-- dof 0 --linear-- dof 1 <- F
    let cubic = Law::Cubic { k: 2_000.0, c: 5e6 };
    let k2 = 500.0;
    let (d, f) = (0.02, 300.0);
    let mut net = SpringNetwork::new(
        3,
        vec![0, 1],
        vec![
            Spring {
                from: Some(2),
                to: 0,
                law: cubic,
            },
            Spring {
                from: Some(0),
                to: 1,
                law: Law::Cubic { k: k2, c: 0.0 },
            },
        ],
    );
    net.prescribed.push((2, d));
    net.loads.push((1, f));
    let cfg = NewtonConfig {
        load_steps: 4,
        max_iterations: 30,
        tolerance: 1e-12,
        ..NewtonConfig::default()
    };
    let sol = solve(&mut net, &cfg)?;
    assert!(sol.converged);
    assert_eq!(sol.load_steps.len(), 4);
    assert_eq!(net.commits.len(), 4);
    for (i, (summary, u)) in sol.load_steps.iter().zip(net.commits.iter()).enumerate() {
        let lambda = (i + 1) as f64 / 4.0;
        assert!((summary.load_factor - lambda).abs() < 1e-15);
        assert!(summary.converged);
        let e1 = invert_law(cubic, lambda * f, 1.0);
        let u0 = lambda * d + e1;
        let u1 = u0 + lambda * f / k2;
        assert!((u[2] - lambda * d).abs() < 1e-15);
        assert!((u[0] - u0).abs() < 1e-10, "step {i}: u0 {} vs {u0}", u[0]);
        assert!((u[1] - u1).abs() < 1e-10, "step {i}: u1 {} vs {u1}", u[1]);
        assert_quadratic(&summary.residual_history, 10.0, 1e-8, 1e-1);
    }
    assert_eq!(sol.displacement, net.commits[3]);
    let iters: usize = sol.load_steps.iter().map(|s| s.iterations).sum();
    assert_eq!(sol.total_iterations, iters);
    Ok(())
}

#[test]
fn iteration_cap_reports_unconverged_steps_and_continues() -> TestResult {
    let mut net = SpringNetwork::single(Law::Cubic { k: 1_000.0, c: 1e6 }, 1_100.0);
    let cfg = NewtonConfig {
        load_steps: 2,
        max_iterations: 2,
        tolerance: 1e-12,
        ..NewtonConfig::default()
    };
    let sol = solve(&mut net, &cfg)?;
    assert!(!sol.converged);
    assert_eq!(sol.load_steps.len(), 2);
    assert_eq!(sol.load_step_residuals.len(), 2);
    for step in &sol.load_steps {
        assert!(!step.converged);
        assert_eq!(step.iterations, 2);
        assert_eq!(step.residual_history.len(), 2);
        assert!(step.residual_norm > 0.0);
    }
    assert_eq!(net.commits.len(), 2);
    Ok(())
}

#[test]
fn invalid_config_and_problem_are_rejected() {
    let bad = [
        NewtonConfig {
            load_steps: 0,
            ..NewtonConfig::default()
        },
        NewtonConfig {
            max_iterations: 0,
            ..NewtonConfig::default()
        },
        NewtonConfig {
            tolerance: 0.0,
            ..NewtonConfig::default()
        },
        NewtonConfig {
            tolerance: f64::NAN,
            ..NewtonConfig::default()
        },
    ];
    for cfg in bad {
        let mut net = SpringNetwork::single(Law::Cubic { k: 1.0, c: 0.0 }, 1.0);
        assert!(matches!(
            solve(&mut net, &cfg),
            Err(FemrError::InvalidParameter(_))
        ));
    }
    let mut dup = SpringNetwork::single(Law::Cubic { k: 1.0, c: 0.0 }, 1.0);
    dup.free = vec![0, 0];
    assert!(matches!(
        solve(&mut dup, &NewtonConfig::default()),
        Err(FemrError::InvalidParameter(_))
    ));
    let mut out_of_range = SpringNetwork::single(Law::Cubic { k: 1.0, c: 0.0 }, 1.0);
    out_of_range.free = vec![1];
    assert!(matches!(
        solve(&mut out_of_range, &NewtonConfig::default()),
        Err(FemrError::InvalidParameter(_))
    ));
}

#[test]
fn cancellation_stops_before_and_during_iterations() {
    let flag = Arc::new(AtomicBool::new(true));
    let mut net = SpringNetwork::single(Law::Cubic { k: 1_000.0, c: 1e6 }, 1_100.0);
    let opts = SolveOptions::with_cancel(Arc::clone(&flag));
    let res =
        solve_nonlinear_static::<CpuRuntime, _>(&cpu(), &mut net, &NewtonConfig::default(), &opts);
    assert!(matches!(res, Err(FemrError::Cancelled)));
    assert_eq!(net.assemblies, 0);

    flag.store(false, Ordering::Relaxed);
    let mut net = SpringNetwork::single(Law::Cubic { k: 1_000.0, c: 1e6 }, 1_100.0);
    net.cancel_after = Some((3, Arc::clone(&flag)));
    let cfg = NewtonConfig {
        load_steps: 1,
        max_iterations: 50,
        tolerance: 1e-12,
        ..NewtonConfig::default()
    };
    let res = solve_nonlinear_static::<CpuRuntime, _>(&cpu(), &mut net, &cfg, &opts);
    assert!(matches!(res, Err(FemrError::Cancelled)));
    assert_eq!(net.assemblies, 3);
    assert!(net.commits.is_empty());
}

#[test]
fn backtracking_converges_where_full_newton_diverges() -> TestResult {
    // atan law with a = 3: equilibrium at e = 3 m, full Newton from e = 0 overshoots and diverges.
    let a = 3.0_f64;
    let law = Law::Atan { s: 1.0, a };
    let load = a.atan();

    let mut plain = SpringNetwork::single(law, load);
    let cfg = NewtonConfig {
        load_steps: 1,
        max_iterations: 4,
        tolerance: 1e-10,
        ..NewtonConfig::default()
    };
    let sol = solve(&mut plain, &cfg)?;
    assert!(!sol.converged);
    let history = &sol.load_steps[0].residual_history;
    assert!(history.windows(2).all(|w| w[1] > w[0]), "{history:?}");

    let mut damped = SpringNetwork::single(law, load);
    let cfg = NewtonConfig {
        load_steps: 1,
        max_iterations: 30,
        tolerance: 1e-10,
        line_search: LineSearch::Backtracking,
        ..NewtonConfig::default()
    };
    let sol = solve(&mut damped, &cfg)?;
    assert!(sol.converged);
    assert!((sol.displacement[0] - a).abs() < 1e-9);
    let history = &sol.load_steps[0].residual_history;
    assert!(history.windows(2).all(|w| w[1] < w[0]), "{history:?}");
    Ok(())
}

#[test]
fn backtracking_takes_full_steps_on_well_behaved_problems() -> TestResult {
    let mut plain = SpringNetwork::single(Law::Cubic { k: 1_000.0, c: 1e5 }, 200.0);
    let mut damped = SpringNetwork::single(Law::Cubic { k: 1_000.0, c: 1e5 }, 200.0);
    let cfg = NewtonConfig {
        load_steps: 4,
        tolerance: 1e-12,
        ..NewtonConfig::default()
    };
    let a = solve(&mut plain, &cfg)?;
    let b = solve(
        &mut damped,
        &NewtonConfig {
            line_search: LineSearch::Backtracking,
            ..cfg
        },
    )?;
    assert!(a.converged && b.converged);
    assert_eq!(a.total_iterations, b.total_iterations);
    assert!((a.displacement[0] - b.displacement[0]).abs() < 1e-14);
    Ok(())
}

#[test]
fn active_set_changes_block_convergence_until_stable() -> TestResult {
    let mut net = SpringNetwork::single(Law::Cubic { k: 1_000.0, c: 0.0 }, 50.0);
    net.active_changes_per_step = 3;
    let cfg = NewtonConfig {
        load_steps: 2,
        max_iterations: 10,
        tolerance: 1e-10,
        ..NewtonConfig::default()
    };
    let sol = solve(&mut net, &cfg)?;
    assert!(sol.converged);
    for step in &sol.load_steps {
        assert!(step.converged);
        assert_eq!(step.iterations, 3);
        assert_eq!(step.residual_history.len(), 4);
    }
    assert!((sol.displacement[0] - 0.05).abs() < 1e-12);

    let mut always = SpringNetwork::single(Law::Cubic { k: 1_000.0, c: 0.0 }, 50.0);
    always.active_changes_per_step = usize::MAX;
    let cfg = NewtonConfig {
        load_steps: 1,
        max_iterations: 5,
        tolerance: 1e-10,
        ..NewtonConfig::default()
    };
    let sol = solve(&mut always, &cfg)?;
    assert!(!sol.converged);
    assert_eq!(sol.load_steps[0].iterations, 5);
    Ok(())
}
