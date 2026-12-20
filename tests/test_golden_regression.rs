#![cfg(feature = "nlopt-compare")]

//! Golden-file regression test suite.
//!
//! Runs NLOPT C direct_optimize() for each standard test function × algorithm variant,
//! saves the results as JSON golden files in tests/golden/, and verifies that the Rust
//! implementation produces identical results.
//!
//! Golden files are generated on first run (or when missing) and used for subsequent
//! regression testing. This provides ongoing regression protection as Rust code is
//! refactored.

mod nlopt_ffi;

use std::os::raw::{c_double, c_int, c_uint, c_void};
use std::path::PathBuf;

use nlopt_ffi::{
    DirectAlgorithmC, NloptCDirectRunner, NloptDirectRunner,
    DIRECT_UNKNOWN_FGLOBAL, DIRECT_UNKNOWN_FGLOBAL_RELTOL,
};

use direct_nlopt::cdirect::CDirect;
use direct_nlopt::direct::Direct;
use direct_nlopt::types::{DirectAlgorithm, DirectOptions, Engine};

use serde::{Deserialize, Serialize};

// ─────────────────────────────────────────────────────────────────────────────
// Golden file data structure
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GoldenResult {
    /// Test function name
    function: String,
    /// Algorithm variant name
    algorithm: String,
    /// Dimension of the problem
    dimension: usize,
    /// Lower bounds
    lower_bounds: Vec<f64>,
    /// Upper bounds
    upper_bounds: Vec<f64>,
    /// Max function evaluations used
    max_feval: usize,
    /// Magic epsilon used
    magic_eps: f64,
    /// Best point found
    x: Vec<f64>,
    /// Best function value
    fun: f64,
    /// Number of function evaluations
    nfev: usize,
    /// Number of iterations
    nit: usize,
    /// Return code as integer
    return_code: i32,
}

// ─────────────────────────────────────────────────────────────────────────────
// C objective functions (Gablonsky direct_optimize signature)
// ─────────────────────────────────────────────────────────────────────────────

extern "C" fn sphere_c(
    n: c_int, x: *const c_double, _flag: *mut c_int, _data: *mut c_void,
) -> c_double {
    let n = n as usize;
    let mut sum = 0.0;
    for i in 0..n { let xi = unsafe { *x.add(i) }; sum += xi * xi; }
    sum
}

extern "C" fn rosenbrock_c(
    n: c_int, x: *const c_double, _flag: *mut c_int, _data: *mut c_void,
) -> c_double {
    let n = n as usize;
    let mut sum = 0.0;
    for i in 0..n - 1 {
        let xi = unsafe { *x.add(i) };
        let xi1 = unsafe { *x.add(i + 1) };
        sum += 100.0 * (xi1 - xi * xi).powi(2) + (1.0 - xi).powi(2);
    }
    sum
}

extern "C" fn rastrigin_c(
    n: c_int, x: *const c_double, _flag: *mut c_int, _data: *mut c_void,
) -> c_double {
    let n_usize = n as usize;
    let mut sum = 10.0 * n as f64;
    for i in 0..n_usize {
        let xi = unsafe { *x.add(i) };
        sum += xi * xi - 10.0 * (2.0 * std::f64::consts::PI * xi).cos();
    }
    sum
}

extern "C" fn ackley_c(
    n: c_int, x: *const c_double, _flag: *mut c_int, _data: *mut c_void,
) -> c_double {
    let n_usize = n as usize;
    let mut sum_sq = 0.0;
    let mut sum_cos = 0.0;
    for i in 0..n_usize {
        let xi = unsafe { *x.add(i) };
        sum_sq += xi * xi;
        sum_cos += (2.0 * std::f64::consts::PI * xi).cos();
    }
    let nd = n as f64;
    -20.0 * (-0.2 * (sum_sq / nd).sqrt()).exp() - (sum_cos / nd).exp() + 20.0 + std::f64::consts::E
}

extern "C" fn styblinski_tang_c(
    n: c_int, x: *const c_double, _flag: *mut c_int, _data: *mut c_void,
) -> c_double {
    let n_usize = n as usize;
    let mut sum = 0.0;
    for i in 0..n_usize {
        let xi = unsafe { *x.add(i) };
        sum += xi.powi(4) - 16.0 * xi.powi(2) + 5.0 * xi;
    }
    sum / 2.0
}

// ─────────────────────────────────────────────────────────────────────────────
// C objective functions (cdirect nlopt_func signature)
// ─────────────────────────────────────────────────────────────────────────────

extern "C" fn sphere_nlopt(
    n: c_uint, x: *const c_double, _grad: *mut c_double, _data: *mut c_void,
) -> c_double {
    let n = n as usize;
    let mut sum = 0.0;
    for i in 0..n { let xi = unsafe { *x.add(i) }; sum += xi * xi; }
    sum
}

extern "C" fn rosenbrock_nlopt(
    n: c_uint, x: *const c_double, _grad: *mut c_double, _data: *mut c_void,
) -> c_double {
    let n = n as usize;
    let mut sum = 0.0;
    for i in 0..n - 1 {
        let xi = unsafe { *x.add(i) };
        let xi1 = unsafe { *x.add(i + 1) };
        sum += 100.0 * (xi1 - xi * xi).powi(2) + (1.0 - xi).powi(2);
    }
    sum
}

extern "C" fn rastrigin_nlopt(
    n: c_uint, x: *const c_double, _grad: *mut c_double, _data: *mut c_void,
) -> c_double {
    let n_usize = n as usize;
    let mut sum = 10.0 * n_usize as f64;
    for i in 0..n_usize {
        let xi = unsafe { *x.add(i) };
        sum += xi * xi - 10.0 * (2.0 * std::f64::consts::PI * xi).cos();
    }
    sum
}

extern "C" fn ackley_nlopt(
    n: c_uint, x: *const c_double, _grad: *mut c_double, _data: *mut c_void,
) -> c_double {
    let n_usize = n as usize;
    let mut sum_sq = 0.0;
    let mut sum_cos = 0.0;
    for i in 0..n_usize {
        let xi = unsafe { *x.add(i) };
        sum_sq += xi * xi;
        sum_cos += (2.0 * std::f64::consts::PI * xi).cos();
    }
    let nd = n_usize as f64;
    -20.0 * (-0.2 * (sum_sq / nd).sqrt()).exp() - (sum_cos / nd).exp() + 20.0 + std::f64::consts::E
}

extern "C" fn styblinski_tang_nlopt(
    n: c_uint, x: *const c_double, _grad: *mut c_double, _data: *mut c_void,
) -> c_double {
    let n_usize = n as usize;
    let mut sum = 0.0;
    for i in 0..n_usize {
        let xi = unsafe { *x.add(i) };
        sum += xi.powi(4) - 16.0 * xi.powi(2) + 5.0 * xi;
    }
    sum / 2.0
}

// ─────────────────────────────────────────────────────────────────────────────
// Rust objective functions
// ─────────────────────────────────────────────────────────────────────────────

// NOTE: these perform exactly the same floating-point operations in the same order as the
// extern "C" twins above (sequential accumulation). Iterator `.sum()` / `10n + sum(...)` would
// associate differently and break bitwise C-vs-Rust comparison.
fn sphere_rust(x: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &xi in x {
        sum += xi * xi;
    }
    sum
}

fn rosenbrock_rust(x: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..x.len() - 1 {
        sum += 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2);
    }
    sum
}

fn rastrigin_rust(x: &[f64]) -> f64 {
    let mut sum = 10.0 * x.len() as f64;
    for &xi in x {
        sum += xi * xi - 10.0 * (2.0 * std::f64::consts::PI * xi).cos();
    }
    sum
}

fn ackley_rust(x: &[f64]) -> f64 {
    let mut sum_sq = 0.0;
    let mut sum_cos = 0.0;
    for &xi in x {
        sum_sq += xi * xi;
        sum_cos += (2.0 * std::f64::consts::PI * xi).cos();
    }
    let nd = x.len() as f64;
    -20.0 * (-0.2 * (sum_sq / nd).sqrt()).exp() - (sum_cos / nd).exp() + 20.0 + std::f64::consts::E
}

fn styblinski_tang_rust(x: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &xi in x {
        sum += xi.powi(4) - 16.0 * xi.powi(2) + 5.0 * xi;
    }
    sum / 2.0
}

// ─────────────────────────────────────────────────────────────────────────────
// Test configuration
// ─────────────────────────────────────────────────────────────────────────────

type DirectObjFunc = extern "C" fn(c_int, *const c_double, *mut c_int, *mut c_void) -> c_double;
type NloptObjFunc = extern "C" fn(c_uint, *const c_double, *mut c_double, *mut c_void) -> c_double;

struct TestConfig {
    name: &'static str,
    dims: &'static [usize],
    lower: f64,
    upper: f64,
    max_feval: usize,
    magic_eps: f64,
    direct_func: DirectObjFunc,
    nlopt_func: NloptObjFunc,
    rust_func: fn(&[f64]) -> f64,
}

const TEST_CONFIGS: &[TestConfig] = &[
    TestConfig {
        name: "sphere",
        dims: &[2, 3, 5],
        lower: -5.0,
        upper: 5.0,
        max_feval: 500,
        magic_eps: 1e-4,
        direct_func: sphere_c,
        nlopt_func: sphere_nlopt,
        rust_func: sphere_rust,
    },
    TestConfig {
        name: "rosenbrock",
        dims: &[2, 3],
        lower: -5.0,
        upper: 5.0,
        max_feval: 2000,
        magic_eps: 1e-4,
        direct_func: rosenbrock_c,
        nlopt_func: rosenbrock_nlopt,
        rust_func: rosenbrock_rust,
    },
    TestConfig {
        name: "rastrigin",
        dims: &[2, 3],
        lower: -5.12,
        upper: 5.12,
        max_feval: 2000,
        magic_eps: 1e-4,
        direct_func: rastrigin_c,
        nlopt_func: rastrigin_nlopt,
        rust_func: rastrigin_rust,
    },
    TestConfig {
        name: "ackley",
        dims: &[2, 3],
        lower: -5.0,
        upper: 5.0,
        max_feval: 1000,
        magic_eps: 1e-4,
        direct_func: ackley_c,
        nlopt_func: ackley_nlopt,
        rust_func: ackley_rust,
    },
    TestConfig {
        name: "styblinski_tang",
        dims: &[2, 3],
        lower: -5.0,
        upper: 5.0,
        max_feval: 1000,
        magic_eps: 1e-4,
        direct_func: styblinski_tang_c,
        nlopt_func: styblinski_tang_nlopt,
        rust_func: styblinski_tang_rust,
    },
];

/// Algorithm variants to test with Gablonsky translation (direct_optimize)
const GABLONSKY_ALGOS: &[(&str, DirectAlgorithmC, DirectAlgorithm)] = &[
    ("gablonsky_original", DirectAlgorithmC::DIRECT_ORIGINAL, DirectAlgorithm::GablonskyOriginal),
    ("gablonsky_locally_biased", DirectAlgorithmC::DIRECT_GABLONSKY, DirectAlgorithm::GablonskyLocallyBiased),
];

/// Algorithm variants to test with cdirect (cdirect/cdirect_unscaled)
const CDIRECT_ALGOS: &[(&str, i32, DirectAlgorithm)] = &[
    ("cdirect_original", 0, DirectAlgorithm::Original),
    ("cdirect_locally_biased", 13, DirectAlgorithm::LocallyBiased),
];

// ─────────────────────────────────────────────────────────────────────────────
// Helper: golden file path
// ─────────────────────────────────────────────────────────────────────────────

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("golden")
}

fn golden_path(function: &str, algorithm: &str, dim: usize) -> PathBuf {
    golden_dir().join(format!("{}_{}_{dim}d.json", function, algorithm))
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: run NLOPT C via Gablonsky translation and save/load golden file
// ─────────────────────────────────────────────────────────────────────────────

/// Context of [`counting_objective`]: forwards to the plain C objective and counts calls.
struct CallCounter {
    func: DirectObjFunc,
    calls: usize,
}

extern "C" fn counting_objective(
    n: c_int,
    x: *const c_double,
    undef: *mut c_int,
    data: *mut c_void,
) -> c_double {
    let c = unsafe { &mut *(data as *mut CallCounter) };
    c.calls += 1;
    (c.func)(n, x, undef, std::ptr::null_mut())
}

fn run_gablonsky_c(
    config: &TestConfig,
    dim: usize,
    c_algo: DirectAlgorithmC,
    algo_name: &str,
) -> GoldenResult {
    let lb = vec![config.lower; dim];
    let ub = vec![config.upper; dim];

    let runner = NloptDirectRunner {
        dimension: dim,
        lower_bounds: lb.clone(),
        upper_bounds: ub.clone(),
        max_feval: config.max_feval as i32,
        max_iter: -1,
        magic_eps: config.magic_eps,
        magic_eps_abs: 0.0,
        volume_reltol: 0.0,
        sigma_reltol: 0.0,
        fglobal: DIRECT_UNKNOWN_FGLOBAL,
        fglobal_reltol: DIRECT_UNKNOWN_FGLOBAL_RELTOL,
        algorithm: c_algo,
    };

    // `direct_optimize()` does not export `numfunc`; the number of objective calls is the same
    // number for runs that no stop request interrupts (as here).
    let mut counter = CallCounter { func: config.direct_func, calls: 0 };
    let result = unsafe { runner.run(counting_objective, &mut counter as *mut CallCounter as *mut c_void) };

    GoldenResult {
        function: config.name.to_string(),
        algorithm: algo_name.to_string(),
        dimension: dim,
        lower_bounds: lb,
        upper_bounds: ub,
        max_feval: config.max_feval,
        magic_eps: config.magic_eps,
        x: result.x,
        fun: result.minf,
        nfev: counter.calls,
        nit: 0,   // direct_optimize() does not export the iteration count
        return_code: result.return_code as i32,
    }
}

fn run_cdirect_c(
    config: &TestConfig,
    dim: usize,
    which_alg: i32,
    algo_name: &str,
) -> GoldenResult {
    let lb = vec![config.lower; dim];
    let ub = vec![config.upper; dim];

    let mut runner = NloptCDirectRunner::new(dim, lb.clone(), ub.clone());
    runner.max_feval = config.max_feval as i32;
    runner.magic_eps = config.magic_eps;
    runner.which_alg = which_alg;

    let result = unsafe { runner.run(config.nlopt_func, std::ptr::null_mut()) };

    GoldenResult {
        function: config.name.to_string(),
        algorithm: algo_name.to_string(),
        dimension: dim,
        lower_bounds: lb,
        upper_bounds: ub,
        max_feval: config.max_feval,
        magic_eps: config.magic_eps,
        x: result.x,
        fun: result.minf,
        nfev: result.nfev,
        nit: 0,  // cdirect doesn't expose iteration count
        return_code: result.return_code as i32,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper: ensure golden file exists (generate if missing)
// ─────────────────────────────────────────────────────────────────────────────

fn ensure_golden_gablonsky(
    config: &TestConfig,
    dim: usize,
    c_algo: DirectAlgorithmC,
    algo_name: &str,
) -> GoldenResult {
    let path = golden_path(config.name, algo_name, dim);
    if path.exists() {
        let content = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("Failed to read golden file {:?}: {}", path, e));
        serde_json::from_str(&content)
            .unwrap_or_else(|e| panic!("Failed to parse golden file {:?}: {}", path, e))
    } else {
        let golden = run_gablonsky_c(config, dim, c_algo, algo_name);
        let json = serde_json::to_string_pretty(&golden).unwrap();
        std::fs::write(&path, &json)
            .unwrap_or_else(|e| panic!("Failed to write golden file {:?}: {}", path, e));
        println!("Generated golden file: {:?}", path);
        golden
    }
}

fn ensure_golden_cdirect(
    config: &TestConfig,
    dim: usize,
    which_alg: i32,
    algo_name: &str,
) -> GoldenResult {
    let path = golden_path(config.name, algo_name, dim);
    if path.exists() {
        let content = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("Failed to read golden file {:?}: {}", path, e));
        serde_json::from_str(&content)
            .unwrap_or_else(|e| panic!("Failed to parse golden file {:?}: {}", path, e))
    } else {
        let golden = run_cdirect_c(config, dim, which_alg, algo_name);
        let json = serde_json::to_string_pretty(&golden).unwrap();
        std::fs::write(&path, &json)
            .unwrap_or_else(|e| panic!("Failed to write golden file {:?}: {}", path, e));
        println!("Generated golden file: {:?}", path);
        golden
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Comparison helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Both engines must reproduce the golden (C) result bit for bit.
fn compare_gablonsky(golden: &GoldenResult, config: &TestConfig, rust_algo: DirectAlgorithm) {
    for engine in [Engine::Reference, Engine::Fast] {
        compare_gablonsky_engine(golden, config, rust_algo, engine);
    }
}

fn compare_gablonsky_engine(golden: &GoldenResult, config: &TestConfig, rust_algo: DirectAlgorithm, engine: Engine) {
    let dim = golden.dimension;
    let bounds: Vec<(f64, f64)> = golden.lower_bounds.iter()
        .zip(golden.upper_bounds.iter())
        .map(|(&l, &u)| (l, u))
        .collect();

    let opts = DirectOptions {
        max_feval: golden.max_feval,
        max_iter: 0,
        magic_eps: golden.magic_eps,
        magic_eps_abs: 0.0,
        volume_reltol: 0.0,
        sigma_reltol: 0.0,
        fglobal: f64::NEG_INFINITY,
        fglobal_reltol: 0.0,
        algorithm: rust_algo,
        parallel: false,
        engine,
        ..Default::default()
    };

    let mut solver = Direct::new(config.rust_func, &bounds, opts).unwrap();
    let result = solver.minimize(None).unwrap();

    println!(
        "  {}_{dim}d {} ({engine:?}): golden x={:?} fun={:.15e}, rust x={:?} fun={:.15e}",
        config.name, golden.algorithm, golden.x, golden.fun, result.x, result.fun
    );

    // Bitwise comparison of x, fun, return code and nfev (the number of objective calls the C
    // reference made; `nit` is not exported by C and not compared). The evaluation-trace hash
    // is covered by tests/test_differential_gablonsky.rs. The golden floats are re-parsed with
    // `str::parse::<f64>` (correctly rounded): serde_json's default float parser is not
    // guaranteed to round-trip bit-exactly.
    assert_eq!(
        result.nfev, golden.nfev,
        "{} {}d {} nfev mismatch: golden={} rust={}",
        config.name, dim, golden.algorithm, golden.nfev, result.nfev
    );
    let (gx, gfun) = golden_exact_floats(&golden_path(config.name, &golden.algorithm, dim));
    assert_eq!(
        result.fun.to_bits(),
        gfun.to_bits(),
        "{} {}d {} fun mismatch: golden={:.17e} rust={:.17e}",
        config.name, dim, golden.algorithm, gfun, result.fun
    );
    assert_eq!(gx.len(), result.x.len());
    for (i, (r, g)) in result.x.iter().zip(gx.iter()).enumerate() {
        assert_eq!(
            r.to_bits(),
            g.to_bits(),
            "{} {}d {} x[{}] mismatch: golden={:.17e} rust={:.17e}",
            config.name, dim, golden.algorithm, i, g, r
        );
    }
    assert_eq!(
        result.return_code as i32, golden.return_code,
        "{} {}d {} return code mismatch: golden={} rust={}",
        config.name, dim, golden.algorithm, golden.return_code, result.return_code as i32
    );
}

/// Read `x` and `fun` of a golden file with correctly-rounded float parsing.
fn golden_exact_floats(path: &std::path::Path) -> (Vec<f64>, f64) {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("Failed to read golden file {:?}: {}", path, e));
    let xs = text
        .split("\"x\": [")
        .nth(1)
        .and_then(|t| t.split(']').next())
        .unwrap_or_else(|| panic!("no \"x\" array in {:?}", path));
    let x: Vec<f64> = xs
        .split(',')
        .map(|t| t.trim().parse::<f64>().unwrap_or_else(|e| panic!("bad x entry {:?} in {:?}: {}", t, path, e)))
        .collect();
    let fun = text
        .split("\"fun\":")
        .nth(1)
        .and_then(|t| t.split(',').next())
        .map(|t| t.trim().parse::<f64>().unwrap_or_else(|e| panic!("bad fun {:?} in {:?}: {}", t, path, e)))
        .unwrap_or_else(|| panic!("no \"fun\" in {:?}", path));
    (x, fun)
}

fn compare_cdirect(golden: &GoldenResult, config: &TestConfig, rust_algo: DirectAlgorithm) {
    let dim = golden.dimension;
    let bounds: Vec<(f64, f64)> = golden.lower_bounds.iter()
        .zip(golden.upper_bounds.iter())
        .map(|(&l, &u)| (l, u))
        .collect();

    let opts = DirectOptions {
        max_feval: golden.max_feval,
        max_iter: 0,
        magic_eps: golden.magic_eps,
        magic_eps_abs: 0.0,
        volume_reltol: 0.0,
        sigma_reltol: 0.0,
        fglobal: f64::NEG_INFINITY,
        fglobal_reltol: 0.0,
        algorithm: rust_algo,
        parallel: false,
        ..Default::default()
    };

    let solver = CDirect::new(config.rust_func, bounds, opts);
    let result = solver.minimize().unwrap();

    println!(
        "  {}_{dim}d {}: golden x={:?} fun={:.15e} nfev={}, rust x={:?} fun={:.15e} nfev={}",
        config.name, golden.algorithm, golden.x, golden.fun, golden.nfev,
        result.x, result.fun, result.nfev
    );

    // The serial CDirect path is a literal port of cdirect.c: x, f and nfev are bit-identical.
    assert_eq!(
        result.nfev, golden.nfev,
        "{} {}d {} nfev mismatch: golden={} rust={}",
        config.name, dim, golden.algorithm, golden.nfev, result.nfev
    );
    // The golden floats are re-parsed with `str::parse::<f64>` (see `golden_exact_floats`):
    // serde_json's default float parser is not guaranteed to round-trip bit-exactly.
    let (gx, gfun) = golden_exact_floats(&golden_path(config.name, &golden.algorithm, dim));
    assert_eq!(
        result.fun.to_bits(), gfun.to_bits(),
        "{} {}d {} fun mismatch: golden={:.17e} rust={:.17e}",
        config.name, dim, golden.algorithm, gfun, result.fun
    );
    let xb = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
    assert_eq!(
        xb(&result.x), xb(&gx),
        "{} {}d {} x mismatch: golden={:?} rust={:?}",
        config.name, dim, golden.algorithm, gx, result.x
    );
}

/// Regenerate every `tests/golden/*_gablonsky_*.json` from the C reference (`direct_optimize()`
/// linked by `--features nlopt-compare`), overwriting existing files:
///
///   cargo test --release --features nlopt-compare --test test_golden_regression \
///       regenerate_gablonsky_golden_files -- --ignored
///
/// `nfev` is the number of objective calls made by C. Review the resulting
/// `git diff tests/golden`: it must be empty unless the C reference or the configs in
/// `TEST_CONFIGS` changed.
#[test]
#[ignore = "rewrites tests/golden/*gablonsky*.json from the C reference; see the doc comment"]
fn regenerate_gablonsky_golden_files() {
    std::fs::create_dir_all(golden_dir()).unwrap();
    let mut count = 0;
    for config in TEST_CONFIGS {
        for &dim in config.dims {
            for &(algo_name, c_algo, _) in GABLONSKY_ALGOS {
                let golden = run_gablonsky_c(config, dim, c_algo, algo_name);
                let json = serde_json::to_string_pretty(&golden).unwrap();
                let path = golden_path(config.name, algo_name, dim);
                std::fs::write(&path, &json)
                    .unwrap_or_else(|e| panic!("Failed to write golden file {:?}: {}", path, e));
                count += 1;
            }
        }
    }
    println!("Regenerated {} gablonsky golden files from the C reference", count);
}

/// Regenerate every `tests/golden/*_cdirect_*.json` from the C reference (`cdirect()` linked by
/// `--features nlopt-compare`), overwriting existing files:
///
///   cargo test --release --features nlopt-compare --test test_golden_regression \
///       regenerate_cdirect_golden_files -- --ignored
///
/// Review the resulting `git diff tests/golden`: it must be empty unless the C reference or
/// the configs in `TEST_CONFIGS` changed.
#[test]
#[ignore = "rewrites tests/golden/*cdirect*.json from the C reference; see the doc comment"]
fn regenerate_cdirect_golden_files() {
    std::fs::create_dir_all(golden_dir()).unwrap();
    let mut count = 0;
    for config in TEST_CONFIGS {
        for &dim in config.dims {
            for &(algo_name, which_alg, _) in CDIRECT_ALGOS {
                let golden = run_cdirect_c(config, dim, which_alg, algo_name);
                let json = serde_json::to_string_pretty(&golden).unwrap();
                let path = golden_path(config.name, algo_name, dim);
                std::fs::write(&path, &json)
                    .unwrap_or_else(|e| panic!("Failed to write golden file {:?}: {}", path, e));
                count += 1;
            }
        }
    }
    println!("Regenerated {} cdirect golden files from the C reference", count);
}

// ─────────────────────────────────────────────────────────────────────────────
// Generate all golden files
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn test_generate_golden_files() {
    std::fs::create_dir_all(golden_dir()).unwrap();
    let mut count = 0;

    for config in TEST_CONFIGS {
        for &dim in config.dims {
            for &(algo_name, c_algo, _) in GABLONSKY_ALGOS {
                ensure_golden_gablonsky(config, dim, c_algo, algo_name);
                count += 1;
            }
            for &(algo_name, which_alg, _) in CDIRECT_ALGOS {
                ensure_golden_cdirect(config, dim, which_alg, algo_name);
                count += 1;
            }
        }
    }
    println!("Ensured {} golden files exist", count);
}

// ─────────────────────────────────────────────────────────────────────────────
// Gablonsky translation regression tests
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn test_golden_sphere_2d_gablonsky_original() {
    let config = &TEST_CONFIGS[0]; // sphere
    let golden = ensure_golden_gablonsky(config, 2, DirectAlgorithmC::DIRECT_ORIGINAL, "gablonsky_original");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyOriginal);
}

#[test]
fn test_golden_sphere_2d_gablonsky_locally_biased() {
    let config = &TEST_CONFIGS[0];
    let golden = ensure_golden_gablonsky(config, 2, DirectAlgorithmC::DIRECT_GABLONSKY, "gablonsky_locally_biased");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyLocallyBiased);
}

#[test]
fn test_golden_sphere_3d_gablonsky_original() {
    let config = &TEST_CONFIGS[0];
    let golden = ensure_golden_gablonsky(config, 3, DirectAlgorithmC::DIRECT_ORIGINAL, "gablonsky_original");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyOriginal);
}

#[test]
fn test_golden_sphere_3d_gablonsky_locally_biased() {
    let config = &TEST_CONFIGS[0];
    let golden = ensure_golden_gablonsky(config, 3, DirectAlgorithmC::DIRECT_GABLONSKY, "gablonsky_locally_biased");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyLocallyBiased);
}

#[test]
fn test_golden_sphere_5d_gablonsky_original() {
    let config = &TEST_CONFIGS[0];
    let golden = ensure_golden_gablonsky(config, 5, DirectAlgorithmC::DIRECT_ORIGINAL, "gablonsky_original");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyOriginal);
}

#[test]
fn test_golden_sphere_5d_gablonsky_locally_biased() {
    let config = &TEST_CONFIGS[0];
    let golden = ensure_golden_gablonsky(config, 5, DirectAlgorithmC::DIRECT_GABLONSKY, "gablonsky_locally_biased");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyLocallyBiased);
}

#[test]
fn test_golden_rosenbrock_2d_gablonsky_original() {
    let config = &TEST_CONFIGS[1]; // rosenbrock
    let golden = ensure_golden_gablonsky(config, 2, DirectAlgorithmC::DIRECT_ORIGINAL, "gablonsky_original");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyOriginal);
}

#[test]
fn test_golden_rosenbrock_2d_gablonsky_locally_biased() {
    let config = &TEST_CONFIGS[1];
    let golden = ensure_golden_gablonsky(config, 2, DirectAlgorithmC::DIRECT_GABLONSKY, "gablonsky_locally_biased");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyLocallyBiased);
}

#[test]
fn test_golden_rosenbrock_3d_gablonsky_original() {
    let config = &TEST_CONFIGS[1];
    let golden = ensure_golden_gablonsky(config, 3, DirectAlgorithmC::DIRECT_ORIGINAL, "gablonsky_original");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyOriginal);
}

#[test]
fn test_golden_rosenbrock_3d_gablonsky_locally_biased() {
    let config = &TEST_CONFIGS[1];
    let golden = ensure_golden_gablonsky(config, 3, DirectAlgorithmC::DIRECT_GABLONSKY, "gablonsky_locally_biased");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyLocallyBiased);
}

#[test]
fn test_golden_rastrigin_2d_gablonsky_original() {
    let config = &TEST_CONFIGS[2]; // rastrigin
    let golden = ensure_golden_gablonsky(config, 2, DirectAlgorithmC::DIRECT_ORIGINAL, "gablonsky_original");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyOriginal);
}

#[test]
fn test_golden_rastrigin_2d_gablonsky_locally_biased() {
    let config = &TEST_CONFIGS[2];
    let golden = ensure_golden_gablonsky(config, 2, DirectAlgorithmC::DIRECT_GABLONSKY, "gablonsky_locally_biased");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyLocallyBiased);
}

#[test]
fn test_golden_rastrigin_3d_gablonsky_original() {
    let config = &TEST_CONFIGS[2];
    let golden = ensure_golden_gablonsky(config, 3, DirectAlgorithmC::DIRECT_ORIGINAL, "gablonsky_original");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyOriginal);
}

#[test]
fn test_golden_rastrigin_3d_gablonsky_locally_biased() {
    let config = &TEST_CONFIGS[2];
    let golden = ensure_golden_gablonsky(config, 3, DirectAlgorithmC::DIRECT_GABLONSKY, "gablonsky_locally_biased");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyLocallyBiased);
}

#[test]
fn test_golden_ackley_2d_gablonsky_original() {
    let config = &TEST_CONFIGS[3]; // ackley
    let golden = ensure_golden_gablonsky(config, 2, DirectAlgorithmC::DIRECT_ORIGINAL, "gablonsky_original");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyOriginal);
}

#[test]
fn test_golden_ackley_2d_gablonsky_locally_biased() {
    let config = &TEST_CONFIGS[3];
    let golden = ensure_golden_gablonsky(config, 2, DirectAlgorithmC::DIRECT_GABLONSKY, "gablonsky_locally_biased");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyLocallyBiased);
}

#[test]
fn test_golden_ackley_3d_gablonsky_original() {
    let config = &TEST_CONFIGS[3];
    let golden = ensure_golden_gablonsky(config, 3, DirectAlgorithmC::DIRECT_ORIGINAL, "gablonsky_original");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyOriginal);
}

#[test]
fn test_golden_ackley_3d_gablonsky_locally_biased() {
    let config = &TEST_CONFIGS[3];
    let golden = ensure_golden_gablonsky(config, 3, DirectAlgorithmC::DIRECT_GABLONSKY, "gablonsky_locally_biased");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyLocallyBiased);
}

#[test]
fn test_golden_styblinski_tang_2d_gablonsky_original() {
    let config = &TEST_CONFIGS[4]; // styblinski_tang
    let golden = ensure_golden_gablonsky(config, 2, DirectAlgorithmC::DIRECT_ORIGINAL, "gablonsky_original");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyOriginal);
}

#[test]
fn test_golden_styblinski_tang_2d_gablonsky_locally_biased() {
    let config = &TEST_CONFIGS[4];
    let golden = ensure_golden_gablonsky(config, 2, DirectAlgorithmC::DIRECT_GABLONSKY, "gablonsky_locally_biased");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyLocallyBiased);
}

#[test]
fn test_golden_styblinski_tang_3d_gablonsky_original() {
    let config = &TEST_CONFIGS[4];
    let golden = ensure_golden_gablonsky(config, 3, DirectAlgorithmC::DIRECT_ORIGINAL, "gablonsky_original");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyOriginal);
}

#[test]
fn test_golden_styblinski_tang_3d_gablonsky_locally_biased() {
    let config = &TEST_CONFIGS[4];
    let golden = ensure_golden_gablonsky(config, 3, DirectAlgorithmC::DIRECT_GABLONSKY, "gablonsky_locally_biased");
    compare_gablonsky(&golden, config, DirectAlgorithm::GablonskyLocallyBiased);
}

// ─────────────────────────────────────────────────────────────────────────────
// CDirect regression tests
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn test_golden_sphere_2d_cdirect_original() {
    let config = &TEST_CONFIGS[0];
    let golden = ensure_golden_cdirect(config, 2, 0, "cdirect_original");
    compare_cdirect(&golden, config, DirectAlgorithm::Original);
}

#[test]
fn test_golden_sphere_2d_cdirect_locally_biased() {
    let config = &TEST_CONFIGS[0];
    let golden = ensure_golden_cdirect(config, 2, 13, "cdirect_locally_biased");
    compare_cdirect(&golden, config, DirectAlgorithm::LocallyBiased);
}

#[test]
fn test_golden_sphere_3d_cdirect_original() {
    let config = &TEST_CONFIGS[0];
    let golden = ensure_golden_cdirect(config, 3, 0, "cdirect_original");
    compare_cdirect(&golden, config, DirectAlgorithm::Original);
}

#[test]
fn test_golden_sphere_3d_cdirect_locally_biased() {
    let config = &TEST_CONFIGS[0];
    let golden = ensure_golden_cdirect(config, 3, 13, "cdirect_locally_biased");
    compare_cdirect(&golden, config, DirectAlgorithm::LocallyBiased);
}

#[test]
fn test_golden_sphere_5d_cdirect_original() {
    let config = &TEST_CONFIGS[0];
    let golden = ensure_golden_cdirect(config, 5, 0, "cdirect_original");
    compare_cdirect(&golden, config, DirectAlgorithm::Original);
}

#[test]
fn test_golden_sphere_5d_cdirect_locally_biased() {
    let config = &TEST_CONFIGS[0];
    let golden = ensure_golden_cdirect(config, 5, 13, "cdirect_locally_biased");
    compare_cdirect(&golden, config, DirectAlgorithm::LocallyBiased);
}

#[test]
fn test_golden_rosenbrock_2d_cdirect_original() {
    let config = &TEST_CONFIGS[1];
    let golden = ensure_golden_cdirect(config, 2, 0, "cdirect_original");
    compare_cdirect(&golden, config, DirectAlgorithm::Original);
}

#[test]
fn test_golden_rosenbrock_2d_cdirect_locally_biased() {
    let config = &TEST_CONFIGS[1];
    let golden = ensure_golden_cdirect(config, 2, 13, "cdirect_locally_biased");
    compare_cdirect(&golden, config, DirectAlgorithm::LocallyBiased);
}

#[test]
fn test_golden_rosenbrock_3d_cdirect_original() {
    let config = &TEST_CONFIGS[1];
    let golden = ensure_golden_cdirect(config, 3, 0, "cdirect_original");
    compare_cdirect(&golden, config, DirectAlgorithm::Original);
}

#[test]
fn test_golden_rosenbrock_3d_cdirect_locally_biased() {
    let config = &TEST_CONFIGS[1];
    let golden = ensure_golden_cdirect(config, 3, 13, "cdirect_locally_biased");
    compare_cdirect(&golden, config, DirectAlgorithm::LocallyBiased);
}

#[test]
fn test_golden_rastrigin_2d_cdirect_original() {
    let config = &TEST_CONFIGS[2];
    let golden = ensure_golden_cdirect(config, 2, 0, "cdirect_original");
    compare_cdirect(&golden, config, DirectAlgorithm::Original);
}

#[test]
fn test_golden_rastrigin_2d_cdirect_locally_biased() {
    let config = &TEST_CONFIGS[2];
    let golden = ensure_golden_cdirect(config, 2, 13, "cdirect_locally_biased");
    compare_cdirect(&golden, config, DirectAlgorithm::LocallyBiased);
}

#[test]
fn test_golden_rastrigin_3d_cdirect_original() {
    let config = &TEST_CONFIGS[2];
    let golden = ensure_golden_cdirect(config, 3, 0, "cdirect_original");
    compare_cdirect(&golden, config, DirectAlgorithm::Original);
}

#[test]
fn test_golden_rastrigin_3d_cdirect_locally_biased() {
    let config = &TEST_CONFIGS[2];
    let golden = ensure_golden_cdirect(config, 3, 13, "cdirect_locally_biased");
    compare_cdirect(&golden, config, DirectAlgorithm::LocallyBiased);
}

#[test]
fn test_golden_ackley_2d_cdirect_original() {
    let config = &TEST_CONFIGS[3];
    let golden = ensure_golden_cdirect(config, 2, 0, "cdirect_original");
    compare_cdirect(&golden, config, DirectAlgorithm::Original);
}

#[test]
fn test_golden_ackley_2d_cdirect_locally_biased() {
    let config = &TEST_CONFIGS[3];
    let golden = ensure_golden_cdirect(config, 2, 13, "cdirect_locally_biased");
    compare_cdirect(&golden, config, DirectAlgorithm::LocallyBiased);
}

#[test]
fn test_golden_ackley_3d_cdirect_original() {
    let config = &TEST_CONFIGS[3];
    let golden = ensure_golden_cdirect(config, 3, 0, "cdirect_original");
    compare_cdirect(&golden, config, DirectAlgorithm::Original);
}

#[test]
fn test_golden_ackley_3d_cdirect_locally_biased() {
    let config = &TEST_CONFIGS[3];
    let golden = ensure_golden_cdirect(config, 3, 13, "cdirect_locally_biased");
    compare_cdirect(&golden, config, DirectAlgorithm::LocallyBiased);
}

#[test]
fn test_golden_styblinski_tang_2d_cdirect_original() {
    let config = &TEST_CONFIGS[4];
    let golden = ensure_golden_cdirect(config, 2, 0, "cdirect_original");
    compare_cdirect(&golden, config, DirectAlgorithm::Original);
}

#[test]
fn test_golden_styblinski_tang_2d_cdirect_locally_biased() {
    let config = &TEST_CONFIGS[4];
    let golden = ensure_golden_cdirect(config, 2, 13, "cdirect_locally_biased");
    compare_cdirect(&golden, config, DirectAlgorithm::LocallyBiased);
}

#[test]
fn test_golden_styblinski_tang_3d_cdirect_original() {
    let config = &TEST_CONFIGS[4];
    let golden = ensure_golden_cdirect(config, 3, 0, "cdirect_original");
    compare_cdirect(&golden, config, DirectAlgorithm::Original);
}

#[test]
fn test_golden_styblinski_tang_3d_cdirect_locally_biased() {
    let config = &TEST_CONFIGS[4];
    let golden = ensure_golden_cdirect(config, 3, 13, "cdirect_locally_biased");
    compare_cdirect(&golden, config, DirectAlgorithm::LocallyBiased);
}
