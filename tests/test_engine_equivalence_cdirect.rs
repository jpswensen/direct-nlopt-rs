//! G2: the `Fast` CDirect engine must be indistinguishable from the `Reference` engine —
//! identical evaluation sequence (every x and f, in order, as an FNV digest), returned x / fun /
//! nfev and return code, bit for bit. No C compiler needed (`Reference` is itself checked against
//! the C code by `test_differential_cdirect.rs`, gate G1).
//!
//! Run the default set also with `--features cross-check`: the Fast engine then computes the hull
//! both ways on every call and panics with a diagnostic on the first difference.
//!
//! Slow sets (budgets up to 3e5): `cargo test --release --test test_engine_equivalence_cdirect -- --ignored`.
//!
//! Parallel mode (`parallel: true`) must return exactly what the serial run returns, for both
//! engines: x, fun, nfev, nit, return code and the per-iteration callback sequence bit for bit,
//! and every evaluation the serial run counts must also be among the (concurrently made, so
//! unordered) calls of the parallel run; the extra calls are the discarded speculation.

mod eval_trace;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use direct_nlopt::{CDirect, DirectAlgorithm, DirectOptions, Engine};
use eval_trace::{compare, objectives, record, snapshot, Outcome};

#[derive(Clone, Copy, Debug)]
struct Cfg {
    obj: &'static str,
    n: usize,
    /// which_alg: 0 DIRECT, 13 DIRECT-L, 16 DIRECT-L-RAND.
    alg: i32,
    scaled: bool,
    /// 0 = [-1,1]^n, 1 = fixed asymmetric box, otherwise random box from this seed.
    bounds: u64,
    maxeval: usize,
    eps: f64,
    seed: u64,
    stopval: f64,
}

impl Cfg {
    fn new(obj: &'static str, n: usize, alg: i32, scaled: bool, bounds: u64, maxeval: usize) -> Cfg {
        Cfg { obj, n, alg, scaled, bounds, maxeval, eps: 0.0, seed: 7, stopval: f64::NEG_INFINITY }
    }
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

fn box_of(cfg: &Cfg) -> Vec<(f64, f64)> {
    let n = cfg.n;
    match cfg.bounds {
        0 => vec![(-1.0, 1.0); n],
        1 => (0..n).map(|i| (-3.0 + 0.1 * i as f64, 5.0 + 0.3 * i as f64)).collect(),
        seed => {
            let mut rng = Lcg(seed);
            (0..n)
                .map(|_| {
                    let u1 = (rng.next() % 1_000_000) as f64 / 1e6;
                    let u2 = (rng.next() % 1_000_000) as f64 / 1e6;
                    let lo = -50.0 * u2 - 0.05;
                    (lo, lo + 0.01 * 1e4f64.powf(u1))
                })
                .collect()
        }
    }
}

fn algorithm(cfg: &Cfg) -> DirectAlgorithm {
    match (cfg.alg, cfg.scaled) {
        (0, true) => DirectAlgorithm::Original,
        (0, false) => DirectAlgorithm::OriginalUnscaled,
        (13, true) => DirectAlgorithm::LocallyBiased,
        (13, false) => DirectAlgorithm::LocallyBiasedUnscaled,
        (16, true) => DirectAlgorithm::Randomized,
        (16, false) => DirectAlgorithm::LocallyBiasedRandomizedUnscaled,
        (a, _) => panic!("which_alg {a}"),
    }
}

fn run(cfg: &Cfg, engine: Engine) -> Outcome {
    let f = objectives::by_name(cfg.obj);
    let (rec, trace) = record(move |x: &[f64]| f(x));
    let opts = DirectOptions {
        max_feval: cfg.maxeval,
        algorithm: algorithm(cfg),
        magic_eps: cfg.eps,
        fglobal: cfg.stopval,
        seed: cfg.seed,
        engine,
        ..Default::default()
    };
    let r = CDirect::new(rec, box_of(cfg), opts).minimize().expect("minimize");
    Outcome::new(&r.x, r.fun, r.nfev as i64, r.return_code as i32, snapshot(&trace))
}

/// Run every config on both engines; return a description of each difference.
fn check(cfgs: &[Cfg]) -> Vec<String> {
    let mut bad = Vec::new();
    for cfg in cfgs {
        let r = run(cfg, Engine::Reference);
        let f = run(cfg, Engine::Fast);
        if let Some(d) = compare(&r, &f) {
            bad.push(format!("{cfg:?}: {d}"));
        }
    }
    bad
}

fn assert_equivalent(name: &str, cfgs: Vec<Cfg>) {
    let t0 = std::time::Instant::now();
    let bad = check(&cfgs);
    println!("[{name}] {} configs, Fast == Reference bitwise for {}, {:.1}s", cfgs.len(), cfgs.len() - bad.len(), t0.elapsed().as_secs_f64());
    for b in bad.iter().take(10) {
        println!("  MISMATCH {b}");
    }
    assert!(bad.is_empty(), "[{name}] {} of {} configs differ between engines", bad.len(), cfgs.len());
}

// ─────────────────────────────────────────────────────────────────────────────
// Matrices
// ─────────────────────────────────────────────────────────────────────────────

fn all_objectives() -> Vec<&'static str> {
    // + the objectives with both infinities / an inf band (NaN hull slopes)
    objectives::ALL.iter().chain(objectives::HANG_PRONE.iter()).chain(&["mixed_inf", "pos_inf_band"]).cloned().collect()
}

fn matrix(dims: &[usize], budgets: &[usize], algs: &[i32]) -> Vec<Cfg> {
    let mut v = Vec::new();
    for obj in all_objectives() {
        for &n in dims {
            for &alg in algs {
                for &scaled in &[true, false] {
                    for &bounds in &[0u64, 1] {
                        for &maxeval in budgets {
                            for &eps in &[0.0, 1e-4] {
                                v.push(Cfg { eps, ..Cfg::new(obj, n, alg, scaled, bounds, maxeval) });
                            }
                        }
                    }
                }
            }
        }
    }
    v
}

fn fuzz(count: usize, seed: u64, max_budget: f64) -> Vec<Cfg> {
    let mut rng = Lcg(seed);
    let objs = all_objectives();
    (0..count)
        .map(|_| {
            let alg = [0, 13, 16][(rng.next() % 3) as usize];
            Cfg {
                obj: objs[(rng.next() as usize) % objs.len()],
                n: 1 + (rng.next() % 12) as usize,
                alg,
                scaled: rng.next() & 1 == 0,
                bounds: 2 + rng.next() % 1_000_000_000,
                maxeval: (max_budget.powf((rng.next() % 1000) as f64 / 1000.0)) as usize + 1,
                eps: [0.0, 1e-4, 1e-2][(rng.next() % 3) as usize],
                seed: rng.next() % 100_000,
                stopval: f64::NEG_INFINITY,
            }
        })
        .collect()
}

// ─────────────────────────────────────────────────────────────────────────────
// Default set (a few seconds)
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn engines_agree_on_the_matrix() {
    // all objectives incl. +-inf / NaN regions and the all-NaN / all-inf objectives
    assert_equivalent("matrix", matrix(&[1, 2, 3, 5, 8], &[1, 2, 7, 50, 500], &[0, 13, 16]));
}

#[test]
fn engines_agree_on_random_boxes() {
    let count = std::env::var("ENGINE_FUZZ_N").ok().and_then(|v| v.parse().ok()).unwrap_or(1500);
    assert_equivalent("fuzz", fuzz(count, 0xdecafbad, 6000.0));
}

/// Configs whose `stopval` is the exact running minimum after a few improvements, one ulp above
/// it, and the first value (so the run stops in the middle of an iteration / a division).
fn stopval_cfgs() -> Vec<Cfg> {
    let mut cfgs = Vec::new();
    for &obj in &["sphere_shift", "rosenbrock", "rastrigin"] {
        for &n in &[2usize, 3, 5, 8] {
            for &alg in &[0, 13, 16] {
                for &scaled in &[true, false] {
                    let base = Cfg::new(obj, n, alg, scaled, 0, 2000);
                    let f = objectives::by_name(obj);
                    // running minima of a run
                    let seen = Arc::new(Mutex::new(Vec::<f64>::new()));
                    let s2 = Arc::clone(&seen);
                    let opts = DirectOptions { max_feval: base.maxeval, algorithm: algorithm(&base), seed: base.seed, ..Default::default() };
                    CDirect::new(move |x: &[f64]| { let v = f(x); s2.lock().unwrap().push(v); v }, box_of(&base), opts).minimize().unwrap();
                    let mut m = f64::INFINITY;
                    let mut imps = Vec::new();
                    for &v in seen.lock().unwrap().iter() {
                        if v < m {
                            m = v;
                            imps.push(v);
                        }
                    }
                    for pick in [imps.len().min(6) - 1, imps.len() / 2, imps.len() - 1] {
                        let at = imps[pick];
                        for sv in [at, f64::from_bits(at.to_bits() + 1), imps[0]] {
                            cfgs.push(Cfg { stopval: sv, ..base });
                            cfgs.push(Cfg { stopval: sv, maxeval: 20, ..base });
                        }
                    }
                }
            }
        }
    }
    cfgs
}

#[test]
fn engines_agree_on_stopval() {
    assert_equivalent("stopval", stopval_cfgs());
}

// ─────────────────────────────────────────────────────────────────────────────
// Parallel == serial
// ─────────────────────────────────────────────────────────────────────────────

/// Everything observable from outside about one run.
struct Observed {
    x: Vec<u64>,
    fun: u64,
    nfev: usize,
    nit: usize,
    rc: i32,
    /// (best x, best f, nfev, nit) at each iteration callback, as raw bits.
    log: Vec<(Vec<u64>, u64, usize, usize)>,
    /// How many times the objective was called at each point.
    calls: HashMap<Vec<u64>, u32>,
    ncalls: usize,
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn observe(cfg: &Cfg, engine: Engine, parallel: bool, threads: Option<usize>) -> Observed {
    let f = objectives::by_name(cfg.obj);
    let calls = Arc::new(Mutex::new(HashMap::<Vec<u64>, u32>::new()));
    let c2 = Arc::clone(&calls);
    let log = Arc::new(Mutex::new(Vec::new()));
    let l2 = Arc::clone(&log);
    let opts = DirectOptions {
        max_feval: cfg.maxeval,
        algorithm: algorithm(cfg),
        magic_eps: cfg.eps,
        fglobal: cfg.stopval,
        seed: cfg.seed,
        engine,
        parallel,
        min_parallel_evals: 1,
        ..Default::default()
    };
    let opt = CDirect::new(
        move |x: &[f64]| {
            *c2.lock().unwrap().entry(bits(x)).or_insert(0) += 1;
            f(x)
        },
        box_of(cfg),
        opts,
    )
    .with_callback(move |x: &[f64], f: f64, nfev: usize, nit: usize| {
        l2.lock().unwrap().push((bits(x), f.to_bits(), nfev, nit));
        false
    });
    let r = match threads {
        Some(t) => rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap().install(|| opt.minimize()),
        None => opt.minimize(),
    }
    .expect("minimize");
    let calls = std::mem::take(&mut *calls.lock().unwrap());
    let log = std::mem::take(&mut *log.lock().unwrap());
    let ncalls = calls.values().map(|&c| c as usize).sum();
    Observed { x: bits(&r.x), fun: r.fun.to_bits(), nfev: r.nfev, nit: r.nit, rc: r.return_code as i32, log, calls, ncalls }
}

/// `None` if the parallel run is the serial run (plus discarded speculation), else why not.
fn parallel_diff(serial: &Observed, par: &Observed) -> Option<String> {
    if (&serial.x, serial.fun, serial.nfev, serial.nit, serial.rc) != (&par.x, par.fun, par.nfev, par.nit, par.rc) {
        return Some(format!(
            "result: serial (fun {:e}, nfev {}, nit {}, rc {}) vs parallel (fun {:e}, nfev {}, nit {}, rc {})",
            f64::from_bits(serial.fun), serial.nfev, serial.nit, serial.rc,
            f64::from_bits(par.fun), par.nfev, par.nit, par.rc,
        ));
    }
    if serial.x != par.x {
        return Some("returned x differs".into());
    }
    if serial.log != par.log {
        let at = serial.log.iter().zip(&par.log).position(|(a, b)| a != b).unwrap_or(serial.log.len().min(par.log.len()));
        return Some(format!("callback sequence differs at iteration {at} ({} vs {} callbacks)", serial.log.len(), par.log.len()));
    }
    for (pt, &n) in &serial.calls {
        if par.calls.get(pt).copied().unwrap_or(0) < n {
            return Some("a point the serial run evaluated was not evaluated by the parallel run".into());
        }
    }
    if par.ncalls < serial.ncalls {
        return Some("parallel run made fewer objective calls than the serial run".into());
    }
    None
}

/// Parallel == serial for both engines (and the parallel runs of both engines agree, being equal
/// to the same serial run). Returns (objective calls, counted evaluations) of the parallel runs.
fn check_parallel(cfgs: &[Cfg], threads: Option<usize>) -> (Vec<String>, usize, usize) {
    let mut bad = Vec::new();
    let (mut calls, mut counted) = (0, 0);
    for cfg in cfgs {
        for engine in [Engine::Reference, Engine::Fast] {
            let s = observe(cfg, engine, false, None);
            let p = observe(cfg, engine, true, threads);
            if let Some(d) = parallel_diff(&s, &p) {
                bad.push(format!("{engine:?} {cfg:?}: {d}"));
            }
            calls += p.ncalls;
            counted += p.nfev;
        }
    }
    (bad, calls, counted)
}

fn assert_parallel_equals_serial(name: &str, cfgs: Vec<Cfg>) {
    let t0 = std::time::Instant::now();
    let (bad, calls, counted) = check_parallel(&cfgs, None);
    println!(
        "[{name}] {} configs x 2 engines, parallel == serial for {}; {} objective calls for {} counted evaluations ({:.1}% wasted), {:.1}s",
        cfgs.len(),
        2 * cfgs.len() - bad.len(),
        calls,
        counted,
        100.0 * (calls - counted) as f64 / calls.max(1) as f64,
        t0.elapsed().as_secs_f64()
    );
    for b in bad.iter().take(10) {
        println!("  MISMATCH {b}");
    }
    assert!(bad.is_empty(), "[{name}] {} runs differ between parallel and serial", bad.len());
}

#[test]
fn parallel_equals_serial_on_the_matrix() {
    // all objectives incl. +-inf / NaN regions; budgets 1, 2, 7 stop inside the first divisions
    assert_parallel_equals_serial("par-matrix", matrix(&[1, 2, 3, 5, 8], &[1, 2, 7, 50, 500], &[0, 13, 16]));
}

#[test]
fn parallel_equals_serial_on_random_boxes() {
    assert_parallel_equals_serial("par-fuzz", fuzz(1200, 0xbeef, 6000.0));
}

#[test]
fn parallel_equals_serial_with_stop_values() {
    assert_parallel_equals_serial("par-stopval", stopval_cfgs());
}

#[test]
fn parallel_equals_serial_on_long_runs() {
    let mut cfgs = Vec::new();
    for &(obj, n, alg) in &[("sphere_shift", 6usize, 13), ("rosenbrock", 3, 0), ("abs_shift", 3, 13), ("plateau", 4, 0), ("constant", 3, 16), ("rastrigin", 5, 16)] {
        for &scaled in &[true, false] {
            cfgs.push(Cfg::new(obj, n, alg, scaled, 1, 20_000));
        }
    }
    cfgs.push(Cfg::new("sphere_shift", 1, 13, true, 0, 20_000)); // zero-diameter columns
    assert_parallel_equals_serial("par-long", cfgs);
}

/// Long runs on tie-heavy and smooth objectives (the search reaches float resolution and big
/// groups of rectangles share the same (d, f)). Reference is O(N) per iteration, so keep the
/// default set modest; the exhaustive version is `#[ignore]`.
#[test]
fn engines_agree_on_long_runs() {
    let mut cfgs = Vec::new();
    for &(obj, n, alg) in &[
        ("sphere0", 2usize, 13),
        ("sphere0", 3, 0),
        ("sphere_shift", 6, 13),
        ("abs_shift", 3, 13),
        ("abs_shift", 2, 0),
        ("plateau", 3, 13),
        ("plateau", 6, 0),
        ("constant", 3, 13),
        ("constant", 5, 0),
        ("rosenbrock", 2, 13),
        ("rastrigin", 10, 13),
        ("sphere_shift", 10, 0),
    ] {
        for &scaled in &[true, false] {
            cfgs.push(Cfg::new(obj, n, alg, scaled, 0, 50_000));
        }
    }
    // n = 1 locally biased searches underflow the f32 diameters to exactly 0 (a zero-diameter
    // column on the left of the order, where C's hull walk starts on the node it just added)
    for &obj in &["sphere0", "sphere_shift", "abs_shift", "rastrigin"] {
        for &alg in &[13, 16] {
            for &scaled in &[true, false] {
                for &bounds in &[0u64, 1] {
                    cfgs.push(Cfg::new(obj, 1, alg, scaled, bounds, 20_000));
                }
            }
        }
    }
    assert_equivalent("long", cfgs);
}

// ─────────────────────────────────────────────────────────────────────────────
// Slow sets
// ─────────────────────────────────────────────────────────────────────────────

#[test]
#[ignore = "budgets 5e4 and 3e5; run with --ignored"]
fn engines_agree_on_long_runs_exhaustive() {
    let mut cfgs = Vec::new();
    for &obj in &["sphere0", "sphere_shift", "abs_shift", "plateau", "constant", "rosenbrock", "rastrigin", "ackley"] {
        for &n in &[2usize, 3, 6, 10] {
            for &alg in &[0, 13, 16] {
                for &scaled in &[true, false] {
                    for &maxeval in &[50_000usize, 300_000] {
                        // the 3e5 rows only for the cheapest dimensions, to bound the runtime
                        if maxeval == 300_000 && !(n == 2 || n == 3) {
                            continue;
                        }
                        cfgs.push(Cfg::new(obj, n, alg, scaled, 0, maxeval));
                    }
                }
            }
        }
    }
    for &obj in &["sphere_shift", "abs_shift", "rastrigin"] {
        for &alg in &[13, 16] {
            for &scaled in &[true, false] {
                cfgs.push(Cfg::new(obj, 2, alg, scaled, 1, 300_000));
            }
        }
    }
    assert_equivalent("long-exhaustive", cfgs);
}

#[test]
#[ignore = "full matrix + large fuzz in parallel mode; run with --ignored"]
fn parallel_equals_serial_exhaustive() {
    assert_parallel_equals_serial("par-matrix-full", matrix(&[1, 2, 3, 4, 5, 6, 7, 8, 10], &[1, 2, 7, 50, 500, 3000], &[0, 13, 16]));
    assert_parallel_equals_serial("par-fuzz-large", fuzz(10_000, 0x7a57, 20_000.0));
}

#[test]
#[ignore = "full matrix + large fuzz; run with --ignored"]
fn engines_agree_exhaustive() {
    assert_equivalent("matrix-full", matrix(&[1, 2, 3, 4, 5, 6, 7, 8, 10], &[1, 2, 7, 50, 500, 3000], &[0, 13, 16]));
    assert_equivalent("fuzz-large", fuzz(30_000, 0x5eed, 20_000.0));
}

/// Wall-clock speedup of parallel mode with an objective that takes about 50 us, on 1, 4, 8 and
/// 16 rayon threads (explicit pools; equivalent to `RAYON_NUM_THREADS`). Prints a table (use
/// `--nocapture`) and, of course, checks that every parallel run equals the serial one.
#[test]
#[ignore = "timing measurement (about a minute); run with --ignored --nocapture"]
fn parallel_speedup_report() {
    use std::time::{Duration, Instant};
    fn slow_sphere(x: &[f64]) -> f64 {
        let t = Instant::now();
        let v: f64 = x.iter().map(|&v| (v - 0.3) * (v - 0.3)).sum();
        while t.elapsed() < Duration::from_micros(50) {
            std::hint::spin_loop();
        }
        v
    }
    println!("{} logical cpus; objective ~50 us", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0));
    println!("{:<14} {:>3} {:>6} | {:>9} | threads: parallel ms (speedup), wasted calls", "algorithm", "d", "evals", "serial ms");
    for &(alg, name) in &[(DirectAlgorithm::LocallyBiased, "LocallyBiased"), (DirectAlgorithm::Original, "Original"), (DirectAlgorithm::Randomized, "Randomized")] {
        for &n in &[5usize, 10] {
            for &evals in &[2000usize, 5000] {
                let make = |parallel: bool| {
                    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                    let c2 = Arc::clone(&calls);
                    let opts = DirectOptions { max_feval: evals, algorithm: alg, parallel, min_parallel_evals: 1, ..Default::default() };
                    let opt = CDirect::new(
                        move |x: &[f64]| {
                            c2.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            slow_sphere(x)
                        },
                        vec![(-1.0, 1.0); n],
                        opts,
                    );
                    (opt, calls)
                };
                let (opt, _) = make(false);
                let t0 = Instant::now();
                let serial = opt.minimize().unwrap();
                let ts = t0.elapsed().as_secs_f64();
                let mut line = format!("{:<14} {:>3} {:>6} | {:>9.0} |", name, n, evals, ts * 1e3);
                for &threads in &[1usize, 4, 8, 16] {
                    let (opt, calls) = make(true);
                    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                    let t0 = Instant::now();
                    let par = pool.install(|| opt.minimize()).unwrap();
                    let tp = t0.elapsed().as_secs_f64();
                    assert_eq!((&par.x, par.fun.to_bits(), par.nfev, par.nit, par.return_code), (&serial.x, serial.fun.to_bits(), serial.nfev, serial.nit, serial.return_code));
                    let wasted = calls.load(std::sync::atomic::Ordering::Relaxed) - par.nfev;
                    line += &format!("  {threads}: {:.0} ms ({:.2}x), {:.1}%", tp * 1e3, ts / tp, 100.0 * wasted as f64 / (par.nfev + wasted) as f64);
                }
                println!("{line}");
            }
        }
    }
}

/// Share of objective calls that parallel mode discards, on the benchmark workloads of
/// `benchmarks/compare_rust_c.sh` (cheap objectives, so this is the pure speculation overhead).
#[test]
#[ignore = "measurement (about 20 s); run with --ignored --nocapture"]
fn parallel_wasted_rate_on_timing_workloads() {
    fn sphere(x: &[f64]) -> f64 {
        x.iter().map(|v| v * v).sum()
    }
    fn rosenbrock(x: &[f64]) -> f64 {
        x.windows(2).map(|w| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2)).sum()
    }
    fn sphere_shift(x: &[f64]) -> f64 {
        x.iter().map(|v| (v - 0.3) * (v - 0.3)).sum()
    }
    println!("{:<14} {:<12} {:>3} {:>6} | {:>7} {:>7}  wasted", "algorithm", "func", "d", "mf", "nfev", "calls");
    let (mut tot_calls, mut tot_nfev) = (0usize, 0usize);
    for &(alg, name) in &[(DirectAlgorithm::Original, "Original"), (DirectAlgorithm::LocallyBiased, "LocallyBiased"), (DirectAlgorithm::Randomized, "Randomized")] {
        for &(fname, f) in &[("sphere", sphere as fn(&[f64]) -> f64), ("rosenbrock", rosenbrock), ("sphere_shift", sphere_shift)] {
            for &n in &[2usize, 10] {
                for &mf in &[5000usize, 50_000] {
                    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                    let run = |parallel: bool| {
                        let c2 = Arc::clone(&calls);
                        let opts = DirectOptions { max_feval: mf, algorithm: alg, parallel, min_parallel_evals: 1, ..Default::default() };
                        CDirect::new(
                            move |x: &[f64]| {
                                c2.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                f(x)
                            },
                            vec![(-5.0, 5.0); n],
                            opts,
                        )
                        .minimize()
                        .unwrap()
                    };
                    let serial = run(false);
                    calls.store(0, std::sync::atomic::Ordering::Relaxed);
                    let par = run(true);
                    let ncalls = calls.load(std::sync::atomic::Ordering::Relaxed);
                    assert_eq!((&par.x, par.fun.to_bits(), par.nfev, par.nit, par.return_code), (&serial.x, serial.fun.to_bits(), serial.nfev, serial.nit, serial.return_code));
                    println!("{:<14} {:<12} {:>3} {:>6} | {:>7} {:>7}  {:.2}%", name, fname, n, mf, par.nfev, ncalls, 100.0 * (ncalls - par.nfev) as f64 / ncalls as f64);
                    tot_calls += ncalls;
                    tot_nfev += par.nfev;
                }
            }
        }
    }
    println!("total: {tot_calls} calls for {tot_nfev} counted evaluations ({:.2}% wasted)", 100.0 * (tot_calls - tot_nfev) as f64 / tot_calls as f64);
}
