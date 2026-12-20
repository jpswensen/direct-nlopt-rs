//! Profiling driver: runs one DIRECT algorithm serially on a cheap objective so
//! that algorithm overhead dominates the profile.
//!
//! Usage:
//!   cargo run --release --example profile_workloads -- <algorithm> <dim> <maxfeval> <reps> [sphere|rosenbrock|rastrigin|sphere_shift]
//!
//! Algorithms: Original, LocallyBiased, Randomized, OriginalUnscaled, LocallyBiasedUnscaled,
//!   LocallyBiasedRandomizedUnscaled, GablonskyOriginal, GablonskyLocallyBiased
//!
//! The Unscaled variants have no pinned C reference driver in benchmarks/c_reference/ and are
//! not part of the parity grid in benchmarks/compare_rust_c.sh.
//!
//! Bounds: [-5.12, 5.12]^dim for rastrigin, [-5, 5]^dim otherwise (matching benchmarks/c_reference/).
//! sphere_shift is sum((x_i - 0.3)^2). max_iter and max_time are left at their "unlimited"
//! defaults so `maxfeval` is the binding limit.
//!
//! Environment:
//!   PW_MAGIC_EPS  magic_eps passed to the builder (default 0.0)
//!   PW_ENGINE     engine for the builder: reference or fast (default: DirectOptions::default().engine)

use std::env;
use std::f64::consts::PI;
use std::process::exit;
use std::time::Instant;

use direct_nlopt::{types::DirectAlgorithm, DirectBuilder, DirectOptions, Engine};

type Objective = fn(&[f64]) -> f64;

fn sphere(x: &[f64]) -> f64 {
    let mut s = 0.0;
    for &xi in x {
        s += xi * xi;
    }
    s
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
    let mut s = 10.0 * x.len() as f64;
    for &xi in x {
        s += xi * xi - 10.0 * (2.0 * PI * xi).cos();
    }
    s
}

fn sphere_shift(x: &[f64]) -> f64 {
    let mut s = 0.0;
    for &xi in x {
        let d = xi - 0.3;
        s += d * d;
    }
    s
}

fn usage() -> ! {
    eprintln!(
        "usage: profile_workloads <Original|LocallyBiased|Randomized|OriginalUnscaled|LocallyBiasedUnscaled|LocallyBiasedRandomizedUnscaled|GablonskyOriginal|GablonskyLocallyBiased> <dim> <maxfeval> <reps> [sphere|rosenbrock|rastrigin|sphere_shift]"
    );
    exit(2);
}

fn parse_algorithm(s: &str) -> DirectAlgorithm {
    match s {
        "Original" => DirectAlgorithm::Original,
        "LocallyBiased" => DirectAlgorithm::LocallyBiased,
        "Randomized" => DirectAlgorithm::Randomized,
        "OriginalUnscaled" => DirectAlgorithm::OriginalUnscaled,
        "LocallyBiasedUnscaled" => DirectAlgorithm::LocallyBiasedUnscaled,
        "LocallyBiasedRandomizedUnscaled" => DirectAlgorithm::LocallyBiasedRandomizedUnscaled,
        "GablonskyOriginal" => DirectAlgorithm::GablonskyOriginal,
        "GablonskyLocallyBiased" => DirectAlgorithm::GablonskyLocallyBiased,
        _ => usage(),
    }
}

fn run(
    f: fn(&[f64]) -> f64,
    bounds: (f64, f64),
    dim: usize,
    algo: DirectAlgorithm,
    maxfeval: usize,
    magic_eps: f64,
    engine: Engine,
) -> direct_nlopt::Result<direct_nlopt::types::DirectResult> {
    DirectBuilder::new(f, vec![bounds; dim])
        .algorithm(algo)
        .max_feval(maxfeval)
        .magic_eps(magic_eps)
        .engine(engine)
        .parallel(false)
        .minimize()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 {
        usage();
    }
    let algo = parse_algorithm(&args[1]);
    let dim: usize = args[2].parse().unwrap_or_else(|_| usage());
    let maxfeval: usize = args[3].parse().unwrap_or_else(|_| usage());
    let reps: usize = match args[4].parse() {
        Ok(n) if n >= 1 => n,
        _ => usage(),
    };
    let (func_name, func, bounds): (&str, Objective, (f64, f64)) =
        match args.get(5).map(String::as_str) {
            None | Some("sphere") => ("sphere", sphere, (-5.0, 5.0)),
            Some("rosenbrock") => ("rosenbrock", rosenbrock, (-5.0, 5.0)),
            Some("rastrigin") => ("rastrigin", rastrigin, (-5.12, 5.12)),
            Some("sphere_shift") => ("sphere_shift", sphere_shift, (-5.0, 5.0)),
            Some(_) => usage(),
        };
    let magic_eps: f64 = match env::var("PW_MAGIC_EPS") {
        Ok(s) => s.parse().unwrap_or_else(|_| usage()),
        Err(_) => 0.0,
    };

    let engine: Engine = match env::var("PW_ENGINE") {
        Ok(s) => match s.as_str() {
            "reference" => Engine::Reference,
            "fast" => Engine::Fast,
            _ => {
                eprintln!("profile_workloads: PW_ENGINE must be reference or fast, got {s:?}");
                exit(2);
            }
        },
        Err(_) => DirectOptions::default().engine,
    };

    let start = Instant::now();
    let mut rep_ms = Vec::with_capacity(reps);
    let mut last = None;
    for _ in 0..reps {
        let t = Instant::now();
        match run(func, bounds, dim, algo, maxfeval, magic_eps, engine) {
            Ok(r) => last = Some(r),
            Err(e) => {
                eprintln!("profile_workloads: {algo} {func_name} dim={dim} maxfeval={maxfeval}: {e}");
                exit(1);
            }
        }
        rep_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let total = start.elapsed();
    let r = last.expect("reps >= 1 is enforced during argument parsing");

    let rep_list: Vec<String> = rep_ms.iter().map(|m| format!("{:.3}", m)).collect();
    let x_list: Vec<String> = r.x.iter().map(|v| format!("{:.17e}", v)).collect();
    println!(
        "algo={} func={} dim={} maxfeval={} reps={} magic_eps={:e} engine={} total_ms={:.3} per_run_ms={:.3} rep_ms={} nfev={} nit={} fun={:.17e} x={}",
        algo,
        func_name,
        dim,
        maxfeval,
        reps,
        magic_eps,
        format!("{engine:?}").to_lowercase(),
        total.as_secs_f64() * 1e3,
        total.as_secs_f64() * 1e3 / reps as f64,
        rep_list.join(","),
        r.nfev,
        r.nit,
        r.fun,
        x_list.join(",")
    );
}
