//! Comprehensive performance benchmark that writes results to $CARGO_TARGET_DIR/performance_report.md (default target/)
//!
//! Tests all algorithm variants across multiple:
//! - Dimensionalities (2D, 5D, 10D, 20D)
//! - Objective functions (Sphere, Rosenbrock, Rastrigin, Ackley, Styblinski-Tang)
//! - Parallel modes (serial vs parallel, for both Gablonsky and CDirect backends)
//!
//! Run with:
//!   cargo run --example performance_report --release
//!
//! Or via the shell wrapper:
//!   ./run_performance_report.sh

use direct_nlopt::{DirectBuilder, types::{DirectAlgorithm, Engine}};
use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

type Objective = fn(&[f64]) -> f64;

// ──────────────────────────────────────────────────────────────────────────────
// Objective Functions
// ──────────────────────────────────────────────────────────────────────────────

fn sphere(x: &[f64]) -> f64 {
    x.iter().map(|xi| xi * xi).sum()
}

fn rosenbrock(x: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..x.len() - 1 {
        let t1 = x[i + 1] - x[i] * x[i];
        let t2 = 1.0 - x[i];
        sum += 100.0 * t1 * t1 + t2 * t2;
    }
    sum
}

fn rastrigin(x: &[f64]) -> f64 {
    let a = 10.0;
    let n = x.len() as f64;
    a * n + x.iter()
        .map(|&xi| xi * xi - a * (2.0 * std::f64::consts::PI * xi).cos())
        .sum::<f64>()
}

fn ackley(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let sum_sq: f64 = x.iter().map(|xi| xi * xi).sum::<f64>() / n;
    let sum_cos: f64 = x.iter().map(|xi| (2.0 * std::f64::consts::PI * xi).cos()).sum::<f64>() / n;
    -20.0 * (-0.2 * sum_sq.sqrt()).exp() - sum_cos.exp() + 20.0 + std::f64::consts::E
}

fn styblinski_tang(x: &[f64]) -> f64 {
    0.5 * x.iter()
        .map(|&xi| xi.powi(4) - 16.0 * xi * xi + 5.0 * xi)
        .sum::<f64>()
}

/// Rosenbrock plus 10,000 sin/cos iterations per coordinate per evaluation.
fn expensive_rosenbrock(x: &[f64]) -> f64 {
    let mut extra = 0.0f64;
    for _ in 0..10_000 {
        for xi in x.iter() {
            extra += (xi.sin() * xi.cos()).abs();
        }
    }
    rosenbrock(x) + extra * 1e-20
}

// ──────────────────────────────────────────────────────────────────────────────
// Benchmark Infrastructure
// ──────────────────────────────────────────────────────────────────────────────

struct BenchResult {
    fun: f64,
    x: Vec<f64>,
    nfev: usize,
    time_us: u128,
    success: bool,
}

/// Serial and parallel runs are identical when they agree in success, nfev, fun and x (bitwise).
fn identical(a: &BenchResult, b: &BenchResult) -> bool {
    a.success
        && b.success
        && a.nfev == b.nfev
        && a.fun.to_bits() == b.fun.to_bits()
        && a.x.len() == b.x.len()
        && a.x.iter().zip(&b.x).all(|(p, q)| p.to_bits() == q.to_bits())
}

fn run_single(
    func: Objective,
    bounds: &[(f64, f64)],
    algo: DirectAlgorithm,
    max_feval: usize,
    parallel: bool,
    repeats: usize,
) -> BenchResult {
    let mut times = Vec::with_capacity(repeats);
    let mut last_fun = f64::NAN;
    let mut last_x = Vec::new();
    let mut last_nfev = 0;
    let mut success = true;

    for _ in 0..repeats {
        let start = Instant::now();
        match DirectBuilder::new(func, bounds.to_vec())
            .algorithm(algo)
            .max_feval(max_feval)
            .parallel(parallel)
            .engine(Engine::default())
            .minimize()
        {
            Ok(result) => {
                times.push(start.elapsed().as_micros());
                last_fun = result.fun;
                last_x = result.x;
                last_nfev = result.nfev;
            }
            Err(_) => {
                times.push(start.elapsed().as_micros());
                success = false;
            }
        }
    }

    times.sort();
    let median = times[times.len() / 2];

    BenchResult {
        fun: last_fun,
        x: last_x,
        nfev: last_nfev,
        time_us: median,
        success,
    }
}

fn format_time(us: u128) -> String {
    if us < 1_000 {
        format!("{} µs", us)
    } else if us < 1_000_000 {
        format!("{:.1} ms", us as f64 / 1_000.0)
    } else {
        format!("{:.2} s", us as f64 / 1_000_000.0)
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Main
// ──────────────────────────────────────────────────────────────────────────────

fn main() {
    let num_cpus = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);

    let now = chrono_free_timestamp();

    let mut md = String::new();
    writeln!(md, "# DIRECT-NLOPT-RS Performance Report").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "Generated: {now}").unwrap();
    writeln!(md, "CPU threads: {num_cpus}").unwrap();
    writeln!(md, "Engine: {:?} (used by every run below)", Engine::default()).unwrap();
    writeln!(md).unwrap();

    // ── Section 1: Algorithm Variants on Standard Functions ──────────────

    writeln!(md, "## 1. Algorithm Variants — Standard Functions").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "Median of 3 runs per configuration. All serial mode.").unwrap();
    writeln!(md).unwrap();

    let algos: Vec<(DirectAlgorithm, &str)> = vec![
        (DirectAlgorithm::Original, "Original"),
        (DirectAlgorithm::LocallyBiased, "LocallyBiased"),
        (DirectAlgorithm::Randomized, "Randomized"),
        (DirectAlgorithm::GablonskyOriginal, "GablonskyOrig"),
        (DirectAlgorithm::GablonskyLocallyBiased, "GablonskyLB"),
    ];

    let funcs: Vec<(Objective, &str, (f64, f64))> = vec![
        (sphere, "Sphere", (-5.0, 5.0)),
        (rosenbrock, "Rosenbrock", (-5.0, 10.0)),
        (rastrigin, "Rastrigin", (-5.12, 5.12)),
        (ackley, "Ackley", (-5.0, 5.0)),
        (styblinski_tang, "Styblinski-Tang", (-5.0, 5.0)),
    ];

    let dims_list = [2usize, 5, 10];
    let max_fevals = [500usize, 2000, 5000];

    writeln!(md, "| Algorithm | Function | Dims | MaxFEval | Time | NFEval | f(x*) |").unwrap();
    writeln!(md, "|---|---|---:|---:|---:|---:|---:|").unwrap();

    let total_configs = algos.len() * funcs.len() * dims_list.len();
    let mut done = 0;

    for (algo, algo_name) in &algos {
        for (func, func_name, base_bounds) in &funcs {
            for (di, &dims) in dims_list.iter().enumerate() {
                let bounds: Vec<(f64, f64)> = vec![*base_bounds; dims];
                let max_feval = max_fevals[di];

                done += 1;
                eprint!("\r  [{done}/{total_configs}] {algo_name} / {func_name} / {dims}D ...        ");

                let r = run_single(*func, &bounds, *algo, max_feval, false, 3);

                writeln!(
                    md,
                    "| {} | {} | {} | {} | {} | {} | {:.4e} |",
                    algo_name,
                    func_name,
                    dims,
                    max_feval,
                    format_time(r.time_us),
                    r.nfev,
                    r.fun
                )
                .unwrap();
            }
        }
    }
    eprintln!();
    writeln!(md).unwrap();

    // ── Section 2: Scaling with Dimensionality ──────────────────────────

    writeln!(md, "## 2. Scaling with Dimensionality").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "GablonskyLocallyBiased on Sphere, serial. MaxFEval scales with dimension.").unwrap();
    writeln!(md).unwrap();

    let scale_dims = [2, 5, 10, 15, 20];
    let scale_fevals = [500, 2000, 5000, 10000, 20000];

    writeln!(md, "| Dims | MaxFEval | Time | NFEval | f(x*) |").unwrap();
    writeln!(md, "|---:|---:|---:|---:|---:|").unwrap();

    for (&dims, &maxf) in scale_dims.iter().zip(scale_fevals.iter()) {
        eprint!("\r  Scaling: {dims}D ...        ");
        let bounds: Vec<(f64, f64)> = vec![(-5.0, 5.0); dims];
        let r = run_single(sphere, &bounds, DirectAlgorithm::GablonskyLocallyBiased, maxf, false, 3);
        writeln!(
            md,
            "| {} | {} | {} | {} | {:.4e} |",
            dims,
            maxf,
            format_time(r.time_us),
            r.nfev,
            r.fun
        )
        .unwrap();
    }
    eprintln!();
    writeln!(md).unwrap();

    // ── Section 3: Serial vs Parallel ───────────────────────────────────

    writeln!(md, "## 3. Serial vs Parallel (Gablonsky Backend)").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "Comparison using **expensive** Rosenbrock (10,000 sin/cos iterations per coordinate per eval).").unwrap();
    writeln!(md, "CPU threads: {num_cpus}").unwrap();
    writeln!(md).unwrap();

    let par_dims = [2, 5, 8, 10];
    let par_fevals = [200, 500, 500, 500];

    writeln!(md, "| Dims | MaxFEval | Serial | Parallel | Speedup | f(serial) | Identical |").unwrap();
    writeln!(md, "|---:|---:|---:|---:|---:|---:|:---:|").unwrap();

    for (&dims, &maxf) in par_dims.iter().zip(par_fevals.iter()) {
        eprint!("\r  Parallel: {dims}D ...        ");
        let bounds: Vec<(f64, f64)> = vec![(-5.0, 10.0); dims];

        let serial = run_single(expensive_rosenbrock, &bounds,
            DirectAlgorithm::GablonskyLocallyBiased, maxf, false, 1);
        let parallel = run_single(expensive_rosenbrock, &bounds,
            DirectAlgorithm::GablonskyLocallyBiased, maxf, true, 1);

        let speedup = if parallel.time_us > 0 {
            serial.time_us as f64 / parallel.time_us as f64
        } else {
            0.0
        };

        writeln!(
            md,
            "| {} | {} | {} | {} | {:.2}x | {:.4e} | {} |",
            dims,
            maxf,
            format_time(serial.time_us),
            format_time(parallel.time_us),
            speedup,
            serial.fun,
            if identical(&serial, &parallel) { "yes" } else { "NO" }
        )
        .unwrap();
    }
    eprintln!();
    writeln!(md).unwrap();

    // ── Section 3b: Serial vs Parallel (CDirect Backend) ────────────────

    writeln!(md, "## 3b. Serial vs Parallel (CDirect Backend)").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "Comparison using **expensive** Rosenbrock (10,000 sin/cos iterations per coordinate per eval).").unwrap();
    writeln!(md, "CPU threads: {num_cpus}").unwrap();
    writeln!(md).unwrap();

    let cdirect_par_algos: Vec<(DirectAlgorithm, &str)> = vec![
        (DirectAlgorithm::Original, "Original"),
        (DirectAlgorithm::LocallyBiased, "LocallyBiased"),
        (DirectAlgorithm::Randomized, "Randomized"),
    ];

    writeln!(md, "| Algorithm | Dims | MaxFEval | Serial | Parallel | Speedup | f(serial) | Identical |").unwrap();
    writeln!(md, "|---|---:|---:|---:|---:|---:|---:|:---:|").unwrap();

    for (algo, algo_name) in &cdirect_par_algos {
        for (&dims, &maxf) in par_dims.iter().zip(par_fevals.iter()) {
            eprint!("\r  CDirect Parallel: {algo_name} / {dims}D ...        ");
            let bounds: Vec<(f64, f64)> = vec![(-5.0, 10.0); dims];

            let serial = run_single(expensive_rosenbrock, &bounds,
                *algo, maxf, false, 1);
            let parallel = run_single(expensive_rosenbrock, &bounds,
                *algo, maxf, true, 1);

            let speedup = if parallel.time_us > 0 {
                serial.time_us as f64 / parallel.time_us as f64
            } else {
                0.0
            };

            writeln!(
                md,
                "| {} | {} | {} | {} | {} | {:.2}x | {:.4e} | {} |",
                algo_name,
                dims,
                maxf,
                format_time(serial.time_us),
                format_time(parallel.time_us),
                speedup,
                serial.fun,
                if identical(&serial, &parallel) { "yes" } else { "NO" }
            )
            .unwrap();
        }
    }
    eprintln!();
    writeln!(md).unwrap();

    // ── Section 4: Cheap-Objective Overhead ─────────────────────────────

    writeln!(md, "## 4. Cheap-Objective Performance (Serial)").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "Sphere function, showing raw algorithm overhead without expensive objectives.").unwrap();
    writeln!(md).unwrap();

    writeln!(md, "| Algorithm | Dims | MaxFEval | Median Time |").unwrap();
    writeln!(md, "|---|---:|---:|---:|").unwrap();

    let cheap_algos: Vec<(DirectAlgorithm, &str)> = vec![
        (DirectAlgorithm::LocallyBiased, "LocallyBiased"),
        (DirectAlgorithm::GablonskyLocallyBiased, "GablonskyLB"),
        (DirectAlgorithm::Original, "Original"),
        (DirectAlgorithm::GablonskyOriginal, "GablonskyOrig"),
    ];

    for (algo, name) in &cheap_algos {
        for &dims in &[2, 5, 10] {
            let maxf = dims * 1000;
            eprint!("\r  Cheap: {name} / {dims}D ...        ");
            let bounds: Vec<(f64, f64)> = vec![(-5.0, 5.0); dims];
            let r = run_single(sphere, &bounds, *algo, maxf, false, 5);
            writeln!(
                md,
                "| {} | {} | {} | {} |",
                name,
                dims,
                maxf,
                format_time(r.time_us),
            )
            .unwrap();
        }
    }
    eprintln!();
    writeln!(md).unwrap();

    // ── Section 5: Summary ──────────────────────────────────────────────

    writeln!(md, "## 5. Summary").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "### Key Findings").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "- **Parallel results equal serial results** (\"Identical\" columns, Sections 3 and 3b)").unwrap();
    writeln!(md, "- **Bit-identity with the NLOPT C reference** is not checked by this report; see `benchmarks/compare_rust_c.sh`").unwrap();
    writeln!(md, "- **Parallel speedup** depends on objective cost and dimension for both backends").unwrap();
    writeln!(md, "- **CDirect parallel** evaluates speculatively and replays results in serial order; discarded calls are not counted in nfev").unwrap();
    writeln!(md, "- **Gablonsky parallel** evaluates the points of one rectangle concurrently (`parallel`); `parallel_batch` also batches across rectangles").unwrap();
    writeln!(md, "- **Locally-biased variants** converge faster on unimodal/low-multimodal problems").unwrap();
    writeln!(md, "- **Original variants** provide better global exploration on highly multimodal problems").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "### When to Use Parallel Mode").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "| Objective Cost | Recommendation |").unwrap();
    writeln!(md, "|---|---|").unwrap();
    writeln!(md, "| < 10 µs | Serial — rayon overhead dominates |").unwrap();
    writeln!(md, "| 100 µs – 1 ms | Parallel with dims ≥ 5 |").unwrap();
    writeln!(md, "| > 1 ms | Always parallel |").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "---").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "*Generated by `cargo run --example performance_report --release`*").unwrap();

    // Written under CARGO_TARGET_DIR (default target/) so that a committed PERFORMANCE.md is not overwritten
    let target = std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| PathBuf::from("target"), PathBuf::from);
    fs::create_dir_all(&target).expect("Failed to create target directory");
    let path = target.join("performance_report.md");
    fs::write(&path, &md).expect("Failed to write performance report");
    println!("\nResults written to {}", path.display());
}

/// Simple timestamp without external chrono dependency
fn chrono_free_timestamp() -> String {
    use std::process::Command;
    Command::new("date")
        .arg("+%Y-%m-%d %H:%M:%S %Z")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}
