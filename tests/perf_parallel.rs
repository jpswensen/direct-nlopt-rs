//! Parallel-mode timing tables for both backends (`#[ignore]`d: run on a quiet machine, and run
//! one test at a time; the two tests share a lock so that a filter matching both cannot overlap
//! them).
//!
//!   cargo test --release --features nlopt-compare --test perf_parallel -- --ignored --nocapture perf_parallel_cdirect
//!   cargo test --release --features nlopt-compare --test perf_parallel -- --ignored --nocapture perf_parallel_gablonsky
//!
//! Without `--features nlopt-compare` there is no C column (and no ratio against C).
//!
//! Columns of every row: NLopt C serial, Rust `Reference` serial, Rust `Fast` serial and Rust
//! `Fast` with `parallel: true` on rayon pools of 1, 4, 8 and 16 threads (one pool per thread
//! count, built once; the run is `pool.install(|| direct_optimize(..))`, which the library's
//! `par_chunks` calls follow). Gablonsky has two parallel modes, `parallel` (the points of one
//! rectangle) and `parallel_batch` (all rectangles of an iteration). NLopt's C DIRECT is serial
//! only. All columns call the same Rust objective `objective` below: the Rust runs through
//! `direct_optimize`, C through an `extern "C"` callback (as `perf_gablonsky`'s `time_c` and
//! `test_differential_cdirect` do).
//!
//! The objective is a shifted sphere plus a deterministic spin (a fixed number of iterations of a
//! floating-point loop whose result is discarded), so its value is a pure function of `x` and all
//! bit-identity checks hold. The iteration count is calibrated once per run for every cost
//! level, and the measured cost per call, also with 4, 8 and 16 threads busy (SMT: the 16-thread
//! pool runs two threads per physical core), is printed before the tables.
//!
//! Every repetition runs all columns of a row in a rotating (and alternately reversed) order, so
//! they see the same machine state; the first repetition is a warm-up and is dropped, and the
//! median of the rest is reported. After every repetition all columns are checked against
//! `Fast` serial: equal `x`, `fun` and `nfev` bit for bit (and equal `nit` among the Rust runs).
//! CDirect parallel runs may call the objective more often than `nfev` says (discarded
//! speculation); that share is measured in a separate counted run.
//!
//! Environment:
//!   PERF_REPS=<n>        timed repetitions per row, median reported (default 5, minimum 1)
//!   PERF_ONLY=<text>     only rows whose label contains the text
//!                        (labels: `LocallyBiased d=5 mf=2000 c=10us`, `... c=1us mpe=1`)
//!   PERF_COSTS=<list>    objective costs in microseconds, comma-separated (default `1,10,50`);
//!                        the `min_parallel_evals = 1` row group runs only if the list has 1
//!   PERF_REFERENCE=0     skip the `Reference` column

#[cfg(feature = "nlopt-compare")]
mod nlopt_ffi;

use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use direct_nlopt::{direct_optimize, DirectAlgorithm, DirectOptions, DirectResult, DirectReturnCode, Engine};
use rayon::ThreadPool;

/// Rayon pool sizes of the parallel columns.
const THREADS: [usize; 4] = [1, 4, 8, 16];
const BOUND: f64 = 5.0;
const MAGIC_EPS: f64 = 1e-4;
/// Seed of the randomized CDirect variant: the Rust default, and what the C side is seeded with.
const SEED: u64 = 5489;

// ──────────────────────────────────────────────────────────────────────────────────────────
// The objective: shifted sphere + deterministic spin
// ──────────────────────────────────────────────────────────────────────────────────────────

/// Number of `spin` iterations per objective call (set per cost level).
static SPIN_ITERS: AtomicU64 = AtomicU64::new(0);

/// A fixed amount of floating-point work: `CHAINS` independent multiply-add chains (no FMA: the
/// compiler never contracts them) with constants that keep the values finite and normal. With 24
/// chains one thread keeps the FP ports of a core about three quarters busy, so a second thread
/// on the same core (SMT) slows it down, as it would for a typical numeric objective. The result
/// is only passed to `black_box`; it never reaches the objective value.
#[inline(never)]
fn spin(iters: u64) {
    const CHAINS: usize = 24;
    const M: [f64; CHAINS] = {
        let mut m = [0.0; CHAINS];
        let mut k = 0;
        while k < CHAINS {
            m[k] = 0.999_999 - 1e-7 * k as f64;
            k += 1;
        }
        m
    };
    const C: [f64; CHAINS] = {
        let mut c = [0.0; CHAINS];
        let mut k = 0;
        while k < CHAINS {
            c[k] = 1e-3 * (k + 1) as f64;
            k += 1;
        }
        c
    };
    let mut a = [1.0f64; CHAINS];
    for _ in 0..iters {
        for ((v, m), c) in a.iter_mut().zip(M).zip(C) {
            *v = *v * m + c;
        }
    }
    black_box(a);
}

/// Pure function of `x` (a shifted sphere); the spin does not feed into the value.
fn objective(x: &[f64]) -> f64 {
    let mut s = 0.0;
    for &xi in x {
        let t = xi - 0.3;
        s += t * t;
    }
    spin(SPIN_ITERS.load(Ordering::Relaxed));
    s
}

/// Nanoseconds per call of `objective` over `calls` calls on this thread.
fn time_calls(x: &[f64], calls: u64) -> f64 {
    let t0 = Instant::now();
    let mut acc = 0.0;
    for _ in 0..calls {
        acc += objective(black_box(x));
    }
    black_box(acc);
    t0.elapsed().as_secs_f64() * 1e9 / calls as f64
}

/// Median over 5 chunks of `calls / 5` calls each, ns per call.
fn median_call_ns(x: &[f64], calls: u64) -> f64 {
    median((0..5).map(|_| time_calls(x, calls / 5)).collect())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn geomean(v: &[f64]) -> f64 {
    (v.iter().map(|x| x.ln()).sum::<f64>() / v.len() as f64).exp()
}

// ──────────────────────────────────────────────────────────────────────────────────────────
// Calibration (once per run)
// ──────────────────────────────────────────────────────────────────────────────────────────

struct Level {
    target_us: f64,
    iters: u64,
    /// Measured cost per call on one thread, d = 5 and d = 10.
    us5: f64,
    us10: f64,
    /// Mean cost per call with 4, 8 and 16 threads running the objective at the same time.
    busy_us: [f64; 3],
}

struct Calib {
    levels: Vec<Level>,
    /// C callback overhead (`extern "C"` entry + call counter) per call, ns: (Gablonsky, CDirect).
    callback_ns: Option<(f64, f64)>,
}

static CALIB: OnceLock<Calib> = OnceLock::new();

/// Mean ns per call when every thread of `pool` runs the objective at the same time.
fn busy_call_ns(pool: &ThreadPool, x: &[f64], calls: u64) -> f64 {
    let barrier = Barrier::new(pool.current_num_threads());
    let per_thread: Vec<f64> = pool.broadcast(|_| {
        barrier.wait();
        time_calls(x, calls)
    });
    per_thread.iter().sum::<f64>() / per_thread.len() as f64
}

fn calibrate(costs: &[f64], pools: &[ThreadPool]) -> Calib {
    // frequency ramp-up, then the cost of one spin iteration
    spin(20_000_000);
    SPIN_ITERS.store(0, Ordering::Relaxed);
    let (x5, x10) = ([0.1f64; 5], [0.1f64; 10]);
    let base_ns = median_call_ns(&x5, 2_000_000);
    let ns_per_iter = median((0..7).map(|_| {
        let t0 = Instant::now();
        spin(200_000);
        t0.elapsed().as_secs_f64() * 1e9 / 200_000.0
    }).collect());
    let callback_ns = callback_overhead_ns();
    let levels = costs
        .iter()
        .map(|&target_us| {
            let target_ns = target_us * 1e3;
            let calls = ((50_000.0 / target_us) as u64).max(500) * 5;
            let mut iters = ((target_ns - base_ns) / ns_per_iter).max(0.0).round() as u64;
            for _ in 0..2 {
                SPIN_ITERS.store(iters, Ordering::Relaxed);
                let actual_ns = median_call_ns(&x5, calls);
                if actual_ns > base_ns {
                    iters = (iters as f64 * (target_ns - base_ns) / (actual_ns - base_ns)).round() as u64;
                }
            }
            SPIN_ITERS.store(iters, Ordering::Relaxed);
            let us5 = median_call_ns(&x5, calls) / 1e3;
            let us10 = median_call_ns(&x10, calls) / 1e3;
            let mut busy_us = [0.0; 3];
            for (b, pool) in busy_us.iter_mut().zip(&pools[1..]) {
                *b = busy_call_ns(pool, &x5, calls / 5) / 1e3;
            }
            Level { target_us, iters, us5, us10, busy_us }
        })
        .collect();
    SPIN_ITERS.store(0, Ordering::Relaxed);
    Calib { levels, callback_ns }
}

fn print_calibration(c: &Calib) {
    println!(
        "{} logical cpus, rayon pools of {:?} threads; objective = shifted sphere + spin; PERF_REPS={}",
        std::thread::available_parallelism().map_or(0, |n| n.get()),
        THREADS,
        reps()
    );
    println!("\nCalibration of the objective cost (once per run; the spin count is fixed per level):\n");
    println!("| target µs | spin iterations | µs/call, 1 thread (d=5) | d=10 | µs/call, 4 threads busy | 8 busy | 16 busy |");
    println!("|---|---|---|---|---|---|---|");
    for l in &c.levels {
        println!(
            "| {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |",
            l.target_us, l.iters, l.us5, l.us10, l.busy_us[0], l.busy_us[1], l.busy_us[2]
        );
    }
    match c.callback_ns {
        Some((g, cd)) => println!(
            "\nC callback overhead (extern \"C\" entry + call counter, minus a direct call, zero-cost objective; noise about ±3 ns): {g:.1} ns/call for Gablonsky, {cd:.1} ns/call for CDirect, i.e. at most {:.2}% of a 1 µs call.",
            g.abs().max(cd.abs()) / 10.0
        ),
        None => println!("\nNo C column (build without `--features nlopt-compare`)."),
    }
}

// ──────────────────────────────────────────────────────────────────────────────────────────
// Configuration
// ──────────────────────────────────────────────────────────────────────────────────────────

fn reps() -> usize {
    std::env::var("PERF_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(5).max(1)
}

fn with_reference() -> bool {
    std::env::var("PERF_REFERENCE").map_or(true, |v| v != "0")
}

fn costs() -> Vec<f64> {
    match std::env::var("PERF_COSTS") {
        Ok(v) => v.split(',').map(|s| s.trim().parse().unwrap_or_else(|_| panic!("PERF_COSTS: bad cost {s:?}"))).collect(),
        Err(_) => vec![1.0, 10.0, 50.0],
    }
}

fn row_selected(label: &str) -> bool {
    std::env::var("PERF_ONLY").map_or(true, |only| label.contains(&only))
}

/// The timing tests share the machine; hold this for the whole test.
static BENCH_LOCK: Mutex<()> = Mutex::new(());

fn bench_lock() -> MutexGuard<'static, ()> {
    BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn make_pools() -> Vec<ThreadPool> {
    let pools: Vec<ThreadPool> = THREADS.iter().map(|&t| rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap()).collect();
    for p in &pools {
        p.broadcast(|_| spin(1_000_000));
    }
    pools
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    CDirect,
    Gablonsky,
}

/// `family` and `which` are only read by the C column.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "nlopt-compare"), allow(dead_code))]
struct Case {
    family: Family,
    alg: DirectAlgorithm,
    name: &'static str,
    /// CDirect `which_alg` (0, 13, 16); unused for Gablonsky.
    which: i32,
    d: usize,
    mf: usize,
}

fn cases(family: Family) -> Vec<Case> {
    let algs: &[(DirectAlgorithm, &'static str, i32)] = match family {
        Family::CDirect => &[
            (DirectAlgorithm::LocallyBiased, "LocallyBiased", 13),
            (DirectAlgorithm::Original, "Original", 0),
            (DirectAlgorithm::Randomized, "Randomized", 16),
        ],
        Family::Gablonsky => &[
            (DirectAlgorithm::GablonskyLocallyBiased, "GablonskyLocallyBiased", 0),
            (DirectAlgorithm::GablonskyOriginal, "GablonskyOriginal", 0),
        ],
    };
    let mut out = Vec::new();
    for &(alg, name, which) in algs {
        for d in [5, 10] {
            for mf in [2000, 5000] {
                out.push(Case { family, alg, name, which, d, mf });
            }
        }
    }
    out
}

/// What a column runs. The parallel variants hold an index into `THREADS`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Col {
    C,
    Reference,
    Fast,
    Par(usize),
    Batch(usize),
}

fn columns(family: Family) -> Vec<Col> {
    let mut cols = Vec::new();
    if cfg!(feature = "nlopt-compare") {
        cols.push(Col::C);
    }
    if with_reference() {
        cols.push(Col::Reference);
    }
    cols.push(Col::Fast);
    cols.extend((0..THREADS.len()).map(Col::Par));
    if family == Family::Gablonsky {
        cols.extend((0..THREADS.len()).map(Col::Batch));
    }
    cols
}

// ──────────────────────────────────────────────────────────────────────────────────────────
// Runs
// ──────────────────────────────────────────────────────────────────────────────────────────

/// What every column must agree on, bit for bit. `nit` is not available from C.
#[derive(Clone, Debug)]
struct Sig {
    x: Vec<u64>,
    f: u64,
    nfev: usize,
    nit: Option<usize>,
}

fn agree(a: &Sig, b: &Sig) -> bool {
    a.x == b.x && a.f == b.f && a.nfev == b.nfev && a.nit.zip(b.nit).is_none_or(|(p, q)| p == q)
}

fn sig_of(r: &DirectResult) -> Sig {
    assert_eq!(r.return_code, DirectReturnCode::MaxFevalExceeded, "the run must end at max_feval");
    Sig { x: r.x.iter().map(|v| v.to_bits()).collect(), f: r.fun.to_bits(), nfev: r.nfev, nit: Some(r.nit) }
}

fn rust_options(c: &Case, engine: Engine, parallel: bool, batch: bool, mpe: usize) -> DirectOptions {
    DirectOptions {
        max_feval: c.mf,
        magic_eps: MAGIC_EPS,
        algorithm: c.alg,
        engine,
        parallel,
        parallel_batch: batch,
        min_parallel_evals: mpe,
        seed: SEED,
        ..Default::default()
    }
}

/// One timed Rust run, serial or on `pool`.
fn run_rust(c: &Case, opts: DirectOptions, pool: Option<&ThreadPool>) -> (f64, Sig) {
    let bounds = vec![(-BOUND, BOUND); c.d];
    let t0 = Instant::now();
    let r = match pool {
        None => direct_optimize(objective, &bounds, opts),
        Some(p) => p.install(|| direct_optimize(objective, &bounds, opts)),
    }
    .unwrap();
    let secs = t0.elapsed().as_secs_f64();
    (secs, sig_of(&r))
}

#[cfg(feature = "nlopt-compare")]
mod c_side {
    use super::{objective, Case, Family, Sig, BOUND, MAGIC_EPS, SEED};
    use crate::nlopt_ffi::{self, DirectAlgorithmC, NloptResultC, NloptStopping};
    use std::cell::Cell;
    use std::hint::black_box;
    use std::os::raw::{c_double, c_int, c_uint, c_ulong, c_void};
    use std::time::Instant;

    extern "C" {
        #[allow(clashing_extern_declarations)]
        #[link_name = "direct_optimize"]
        fn direct_optimize_raw(
            f: nlopt_ffi::DirectObjectiveFuncC,
            f_data: *mut c_void,
            dimension: c_int,
            lower_bounds: *const c_double,
            upper_bounds: *const c_double,
            x: *mut c_double,
            minf: *mut c_double,
            max_feval: c_int,
            max_iter: c_int,
            start: c_double,
            maxtime: c_double,
            magic_eps: c_double,
            magic_eps_abs: c_double,
            volume_reltol: c_double,
            sigma_reltol: c_double,
            force_stop: *mut c_int,
            fglobal: c_double,
            fglobal_reltol: c_double,
            logfile: *mut c_void,
            algorithm: DirectAlgorithmC,
        ) -> c_int;

        /// MT19937 seeding (`mt19937ar.c`); the generator state is thread-local, so seed on the
        /// thread that runs `cdirect`.
        fn nlopt_init_genrand(seed: c_ulong);
    }

    /// The Gablonsky callback: counts the calls (C does not report `nfev`) and calls the
    /// same Rust `objective` as the Rust columns.
    extern "C" fn gablonsky_callback(n: c_int, x: *const c_double, _undef: *mut c_int, data: *mut c_void) -> c_double {
        let calls = unsafe { &*(data as *const Cell<u64>) };
        let xs = unsafe { std::slice::from_raw_parts(x, n as usize) };
        calls.set(calls.get() + 1);
        objective(xs)
    }

    extern "C" fn cdirect_callback(n: c_uint, x: *const c_double, _grad: *mut c_double, _data: *mut c_void) -> c_double {
        let xs = unsafe { std::slice::from_raw_parts(x, n as usize) };
        objective(xs)
    }

    /// One timed run of C `direct_optimize` (Gablonsky) with the arguments `perf_gablonsky` uses.
    fn gablonsky(c: &Case) -> (f64, Sig) {
        let (lb, ub) = (vec![-BOUND; c.d], vec![BOUND; c.d]);
        let mut x = vec![0.0f64; c.d];
        let mut minf = 0.0f64;
        let mut force_stop: c_int = 0;
        let calls = Cell::new(0u64);
        let orig = c.alg == direct_nlopt::DirectAlgorithm::GablonskyOriginal;
        let t0 = Instant::now();
        let rc = unsafe {
            direct_optimize_raw(
                gablonsky_callback,
                &calls as *const Cell<u64> as *mut c_void,
                c.d as c_int,
                lb.as_ptr(),
                ub.as_ptr(),
                x.as_mut_ptr(),
                &mut minf,
                c.mf as c_int,
                -1,
                0.0,
                0.0,
                MAGIC_EPS,
                0.0,
                0.0,
                -1.0,
                &mut force_stop,
                f64::NEG_INFINITY,
                0.0,
                std::ptr::null_mut(),
                if orig { DirectAlgorithmC::DIRECT_ORIGINAL } else { DirectAlgorithmC::DIRECT_GABLONSKY },
            )
        };
        let secs = t0.elapsed().as_secs_f64();
        assert_eq!(rc, 1, "C DIRECT_MAXFEVAL_EXCEEDED expected");
        (secs, Sig { x: x.iter().map(|v| v.to_bits()).collect(), f: minf.to_bits(), nfev: calls.get() as usize, nit: None })
    }

    /// One timed run of C `cdirect` (scaled), the way `test_differential_cdirect` calls it.
    fn cdirect(c: &Case) -> (f64, Sig) {
        let (lb, ub) = (vec![-BOUND; c.d], vec![BOUND; c.d]);
        let mut x: Vec<f64> = vec![0.0; c.d];
        let mut minf = f64::INFINITY;
        let mut nev: c_int = 0;
        let mut force_stop: c_int = 0;
        let mut msg: *mut std::os::raw::c_char = std::ptr::null_mut();
        let mut stop = NloptStopping {
            n: c.d as c_uint,
            minf_max: f64::NEG_INFINITY,
            ftol_rel: 0.0,
            ftol_abs: 0.0,
            xtol_rel: 0.0,
            xtol_abs: std::ptr::null(),
            x_weights: std::ptr::null(),
            nevals_p: &mut nev,
            maxeval: c.mf as c_int,
            maxtime: 0.0,
            start: 0.0,
            force_stop: &mut force_stop,
            stop_msg: &mut msg,
        };
        let t0 = Instant::now();
        let rc = unsafe {
            if c.which == 16 {
                nlopt_init_genrand(SEED as c_ulong);
            }
            nlopt_ffi::cdirect(
                c.d as c_int,
                cdirect_callback,
                std::ptr::null_mut(),
                lb.as_ptr(),
                ub.as_ptr(),
                x.as_mut_ptr(),
                &mut minf,
                &mut stop,
                MAGIC_EPS,
                c.which,
            )
        };
        let secs = t0.elapsed().as_secs_f64();
        assert_eq!(rc, NloptResultC::NLOPT_MAXEVAL_REACHED);
        (secs, Sig { x: x.iter().map(|v| v.to_bits()).collect(), f: minf.to_bits(), nfev: nev as usize, nit: None })
    }

    pub fn run(c: &Case) -> (f64, Sig) {
        match c.family {
            Family::Gablonsky => gablonsky(c),
            Family::CDirect => cdirect(c),
        }
    }

    /// ns per call that the C entry adds to `objective` (zero-cost objective, `SPIN_ITERS` = 0):
    /// (Gablonsky callback, CDirect callback), each the best of 7 trials of 2e6 calls.
    pub fn callback_overhead_ns() -> (f64, f64) {
        const CALLS: u64 = 2_000_000;
        let x = [0.1f64; 5];
        let best = |f: &dyn Fn()| -> f64 {
            (0..7)
                .map(|_| {
                    let t0 = Instant::now();
                    for _ in 0..CALLS {
                        f();
                    }
                    t0.elapsed().as_secs_f64() * 1e9 / CALLS as f64
                })
                .fold(f64::INFINITY, f64::min)
        };
        let direct = best(&|| {
            black_box(objective(black_box(&x)));
        });
        let counter = Cell::new(0u64);
        let g = best(&|| {
            black_box(gablonsky_callback(5, black_box(x.as_ptr()), std::ptr::null_mut(), &counter as *const Cell<u64> as *mut c_void));
        });
        let cd = best(&|| {
            black_box(cdirect_callback(5, black_box(x.as_ptr()), std::ptr::null_mut(), std::ptr::null_mut()));
        });
        (g - direct, cd - direct)
    }
}

#[cfg(feature = "nlopt-compare")]
fn callback_overhead_ns() -> Option<(f64, f64)> {
    Some(c_side::callback_overhead_ns())
}

#[cfg(not(feature = "nlopt-compare"))]
fn callback_overhead_ns() -> Option<(f64, f64)> {
    None
}

#[cfg(feature = "nlopt-compare")]
fn run_c(c: &Case) -> (f64, Sig) {
    c_side::run(c)
}

#[cfg(not(feature = "nlopt-compare"))]
fn run_c(_: &Case) -> (f64, Sig) {
    unreachable!("the C column needs --features nlopt-compare")
}

fn run_col(c: &Case, mpe: usize, col: Col, pools: &[ThreadPool]) -> (f64, Sig) {
    match col {
        Col::C => run_c(c),
        Col::Reference => run_rust(c, rust_options(c, Engine::Reference, false, false, mpe), None),
        Col::Fast => run_rust(c, rust_options(c, Engine::Fast, false, false, mpe), None),
        Col::Par(i) => run_rust(c, rust_options(c, Engine::Fast, true, false, mpe), Some(&pools[i])),
        Col::Batch(i) => run_rust(c, rust_options(c, Engine::Fast, true, true, mpe), Some(&pools[i])),
    }
}

/// Median seconds of every column of one row, and its `nfev`. The first repetition is a warm-up.
fn measure_row(c: &Case, mpe: usize, cols: &[Col], reps: usize, pools: &[ThreadPool], label: &str) -> (Vec<f64>, usize) {
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); cols.len()];
    let fast = cols.iter().position(|&k| k == Col::Fast).unwrap();
    let mut nfev = 0;
    for rep in 0..=reps {
        let mut order: Vec<usize> = (0..cols.len()).collect();
        order.rotate_left(rep % cols.len());
        if rep % 2 == 1 {
            order.reverse();
        }
        let mut sigs: Vec<Option<Sig>> = vec![None; cols.len()];
        for &i in &order {
            let (secs, s) = run_col(c, mpe, cols[i], pools);
            if rep > 0 {
                times[i].push(secs);
            }
            sigs[i] = Some(s);
        }
        let base = sigs[fast].clone().unwrap();
        for (i, s) in sigs.iter().enumerate() {
            assert!(agree(s.as_ref().unwrap(), &base), "{label}: {:?} differs from Fast serial: {:?} vs {:?}", cols[i], s, base);
        }
        nfev = base.nfev;
    }
    (times.into_iter().map(median).collect(), nfev)
}

/// Share (%) of the objective calls of a parallel CDirect run that are not counted in `nfev`
/// (discarded speculation), from a counted run on the 16-thread pool with a zero-cost objective:
/// the speculation does not depend on timing or on the thread count.
fn wasted_share(c: &Case, mpe: usize, pool: &ThreadPool, expect: usize) -> f64 {
    let saved = SPIN_ITERS.swap(0, Ordering::Relaxed);
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let bounds = vec![(-BOUND, BOUND); c.d];
    let opts = rust_options(c, Engine::Fast, true, false, mpe);
    let r = pool
        .install(|| {
            direct_optimize(
                move |x: &[f64]| {
                    counter.fetch_add(1, Ordering::Relaxed);
                    objective(x)
                },
                &bounds,
                opts,
            )
        })
        .unwrap();
    SPIN_ITERS.store(saved, Ordering::Relaxed);
    assert_eq!(r.nfev, expect, "counted parallel run: nfev differs");
    let total = calls.load(Ordering::Relaxed);
    assert!(total >= r.nfev);
    100.0 * (total - r.nfev) as f64 / total as f64
}

// ──────────────────────────────────────────────────────────────────────────────────────────
// Tables
// ──────────────────────────────────────────────────────────────────────────────────────────

struct Row {
    case: Case,
    nfev: usize,
    times: Vec<(Col, f64)>,
    /// CDirect only: percent of objective calls beyond `nfev`.
    wasted: Option<f64>,
}

impl Row {
    fn t(&self, col: Col) -> Option<f64> {
        self.times.iter().find(|(k, _)| *k == col).map(|&(_, t)| t)
    }
}

/// Column-major markdown table.
struct Table {
    headers: Vec<String>,
    cols: Vec<Vec<String>>,
}

impl Table {
    fn new() -> Table {
        Table { headers: Vec::new(), cols: Vec::new() }
    }

    fn add(&mut self, header: impl Into<String>, cells: Vec<String>) {
        self.headers.push(header.into());
        self.cols.push(cells);
    }

    fn print(&self) {
        println!("| {} |", self.headers.join(" | "));
        println!("|{}|", vec!["---"; self.headers.len()].join("|"));
        for r in 0..self.cols.first().map_or(0, Vec::len) {
            let cells: Vec<&str> = self.cols.iter().map(|c| c[r].as_str()).collect();
            println!("| {} |", cells.join(" | "));
        }
    }
}

fn ms(secs: Option<f64>) -> String {
    secs.map_or("-".into(), |s| {
        let m = s * 1e3;
        if m >= 100.0 {
            format!("{m:.0}")
        } else if m >= 10.0 {
            format!("{m:.1}")
        } else {
            format!("{m:.2}")
        }
    })
}

fn ratio(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    a.zip(b).map(|(a, b)| a / b)
}

fn fmt_ratio(r: Option<f64>) -> String {
    r.map_or("-".into(), |r| format!("{r:.2}"))
}

fn mode_name(col: Col) -> &'static str {
    match col {
        Col::Batch(_) => "parallel_batch",
        _ => "parallel",
    }
}

/// `Fast` parallel time of a row, `parallel` or `parallel_batch`, at `THREADS[i]`.
fn par_col(batch: bool, i: usize) -> Col {
    if batch {
        Col::Batch(i)
    } else {
        Col::Par(i)
    }
}

fn print_group(family: Family, level: &Level, mpe: usize, rows: &[Row]) {
    println!(
        "\n### Objective ~{} µs (measured {:.2} µs/call at d=5, {:.2} at d=10), min_parallel_evals = {mpe}\n",
        level.target_us, level.us5, level.us10
    );
    let have_c = rows[0].t(Col::C).is_some();
    let have_ref = rows[0].t(Col::Reference).is_some();
    let col = |f: &dyn Fn(&Row) -> String| rows.iter().map(f).collect::<Vec<_>>();
    let batch_modes: &[bool] = if family == Family::Gablonsky { &[false, true] } else { &[false] };

    // times (ms), serial ratios
    let mut t = Table::new();
    t.add("algorithm", col(&|r| r.case.name.to_string()));
    t.add("d", col(&|r| r.case.d.to_string()));
    t.add("evals", col(&|r| r.case.mf.to_string()));
    t.add("nfev", col(&|r| r.nfev.to_string()));
    if have_c {
        t.add("C ms", col(&|r| ms(r.t(Col::C))));
    }
    if have_ref {
        t.add("Reference ms", col(&|r| ms(r.t(Col::Reference))));
    }
    t.add("Fast ms", col(&|r| ms(r.t(Col::Fast))));
    for &batch in batch_modes {
        for (i, th) in THREADS.iter().enumerate() {
            let name = if batch { format!("batch {th}t ms") } else { format!("par {th}t ms") };
            t.add(name, col(&|r| ms(r.t(par_col(batch, i)))));
        }
    }
    if have_c {
        if have_ref {
            t.add("Reference/C", col(&|r| fmt_ratio(ratio(r.t(Col::Reference), r.t(Col::C)))));
        }
        t.add("Fast/C", col(&|r| fmt_ratio(ratio(r.t(Col::Fast), r.t(Col::C)))));
    }
    if family == Family::CDirect {
        t.add("wasted calls", col(&|r| r.wasted.map_or("-".into(), |w| format!("{w:.1}%"))));
    }
    t.print();

    // parallel ratios: one row per case and mode
    println!();
    let mut idx: Vec<(usize, bool)> = Vec::new();
    for k in 0..rows.len() {
        for &b in batch_modes {
            idx.push((k, b));
        }
    }
    let pcol = |f: &dyn Fn(&Row, bool) -> String| idx.iter().map(|&(k, b)| f(&rows[k], b)).collect::<Vec<_>>();
    let mut p = Table::new();
    p.add("algorithm", pcol(&|r, _| r.case.name.to_string()));
    p.add("d", pcol(&|r, _| r.case.d.to_string()));
    p.add("evals", pcol(&|r, _| r.case.mf.to_string()));
    if family == Family::Gablonsky {
        p.add("mode", pcol(&|_, b| mode_name(par_col(b, 0)).to_string()));
    }
    if have_c {
        for (i, th) in THREADS.iter().enumerate() {
            p.add(format!("par {th}t / C"), pcol(&|r, b| fmt_ratio(ratio(r.t(par_col(b, i)), r.t(Col::C)))));
        }
    }
    for (i, th) in THREADS.iter().enumerate() {
        p.add(format!("par {th}t / Fast"), pcol(&|r, b| fmt_ratio(ratio(r.t(par_col(b, i)), r.t(Col::Fast)))));
    }
    p.print();
}

/// Geometric means over the rows of every group: `Reference/C`, `Fast/C`, parallel/C and
/// parallel/Fast per thread count, the thread count with the smallest parallel/Fast mean, and
/// how many rows still have parallel slower than `Fast` serial at that thread count.
fn print_summary(family: Family, groups: &[(usize, usize, Vec<Row>)], levels: &[Level]) {
    println!("\n### Summary: geometric means over the rows of each group (ratios of times, below 1 = faster)\n");
    let have_c = groups.iter().any(|g| g.2[0].t(Col::C).is_some());
    let have_ref = groups.iter().any(|g| g.2[0].t(Col::Reference).is_some());
    let batch_modes: &[bool] = if family == Family::Gablonsky { &[false, true] } else { &[false] };
    let mut tbl = Table::new();
    let mut cells: Vec<Vec<String>> = vec![Vec::new(); 7 + 2 * THREADS.len()];
    for (li, mpe, rows) in groups {
        for &batch in batch_modes {
            let g = |num: Col, den: Col| -> Option<f64> {
                let v: Vec<f64> = rows.iter().filter_map(|r| ratio(r.t(num), r.t(den))).collect();
                (!v.is_empty()).then(|| geomean(&v))
            };
            let par_fast: Vec<f64> = (0..THREADS.len()).map(|i| g(par_col(batch, i), Col::Fast).unwrap()).collect();
            let best = (0..THREADS.len()).min_by(|&a, &b| par_fast[a].partial_cmp(&par_fast[b]).unwrap()).unwrap();
            let slower = rows.iter().filter(|r| r.t(par_col(batch, best)).unwrap() > r.t(Col::Fast).unwrap()).count();
            let mut k = 0;
            let mut put = |s: String| {
                cells[k].push(s);
                k += 1;
            };
            put(format!("{}", levels[*li].target_us));
            put(mpe.to_string());
            put(mode_name(par_col(batch, 0)).to_string());
            put(fmt_ratio(g(Col::Reference, Col::C)));
            put(fmt_ratio(g(Col::Fast, Col::C)));
            for i in 0..THREADS.len() {
                put(fmt_ratio(g(par_col(batch, i), Col::C)));
            }
            for v in &par_fast {
                put(format!("{v:.2}"));
            }
            put(THREADS[best].to_string());
            put(format!("{slower}/{}", rows.len()));
        }
    }
    let mut names: Vec<String> = vec!["cost µs".into(), "min_parallel_evals".into(), "mode".into(), "Reference/C".into(), "Fast/C".into()];
    names.extend(THREADS.iter().map(|t| format!("par {t}t / C")));
    names.extend(THREADS.iter().map(|t| format!("par {t}t / Fast")));
    names.push("best threads".into());
    names.push("rows slower than Fast serial at best".into());
    for (name, c) in names.into_iter().zip(cells) {
        let skip = (!have_c && (name.ends_with("/ C") || name == "Reference/C" || name == "Fast/C")) || (!have_ref && name == "Reference/C");
        if !skip {
            tbl.add(name, c);
        }
    }
    tbl.print();
}

// ──────────────────────────────────────────────────────────────────────────────────────────
// Drivers
// ──────────────────────────────────────────────────────────────────────────────────────────

fn run_family(family: Family) {
    let _guard = bench_lock();
    let pools = make_pools();
    let costs = costs();
    let calib = CALIB.get_or_init(|| calibrate(&costs, &pools));
    print_calibration(calib);
    println!(
        "\nEvery row: C / Reference / Fast serial, Fast parallel on {THREADS:?} threads{}; times are medians of {} repetitions in ms; ratios are time ratios (below 1 = faster). All columns have equal nfev, fun and x (checked bit for bit in every repetition).",
        if family == Family::Gablonsky { ", for `parallel` and `parallel_batch`" } else { "" },
        reps()
    );

    let default_mpe = DirectOptions::default().min_parallel_evals;
    let mut groups: Vec<(usize, usize)> = (0..costs.len()).map(|li| (li, default_mpe)).collect();
    if let Some(li) = costs.iter().position(|&c| c == 1.0) {
        groups.push((li, 1));
    }
    let cols = columns(family);
    let mut done: Vec<(usize, usize, Vec<Row>)> = Vec::new();
    for (li, mpe) in groups {
        let level = &calib.levels[li];
        SPIN_ITERS.store(level.iters, Ordering::Relaxed);
        let mut rows = Vec::new();
        for case in cases(family) {
            let label = format!(
                "{} d={} mf={} c={}us{}",
                case.name,
                case.d,
                case.mf,
                level.target_us,
                if mpe == default_mpe { String::new() } else { format!(" mpe={mpe}") }
            );
            if !row_selected(&label) {
                continue;
            }
            let (secs, nfev) = measure_row(&case, mpe, &cols, reps(), &pools, &label);
            let wasted = (family == Family::CDirect).then(|| wasted_share(&case, mpe, &pools[THREADS.len() - 1], nfev));
            rows.push(Row { case, nfev, times: cols.iter().copied().zip(secs).collect(), wasted });
        }
        SPIN_ITERS.store(0, Ordering::Relaxed);
        if !rows.is_empty() {
            print_group(family, level, mpe, &rows);
            done.push((li, mpe, rows));
        }
    }
    if !done.is_empty() {
        print_summary(family, &done, &calib.levels);
    }
}

/// CDirect (`LocallyBiased`, `Original`, `Randomized`): d in {5, 10}, 2000 and 5000 evaluations.
#[test]
#[ignore = "timing table (several minutes); run with --ignored --nocapture on a quiet machine"]
fn perf_parallel_cdirect() {
    run_family(Family::CDirect);
}

/// Gablonsky (`GablonskyLocallyBiased`, `GablonskyOriginal`): d in {5, 10}, 2000 and 5000
/// evaluations, `parallel` and `parallel_batch`.
#[test]
#[ignore = "timing table (several minutes); run with --ignored --nocapture on a quiet machine"]
fn perf_parallel_gablonsky() {
    run_family(Family::Gablonsky);
}
