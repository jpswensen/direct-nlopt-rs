#![cfg(feature = "nlopt-compare")]
#![allow(dead_code)]

//! Differential tests: Rust `CDirect` (serial) vs the real NLopt `cdirect.c` compiled by
//! `build.rs` (feature `nlopt-compare`).
//!
//! Every config is run on both sides with the *same* objective fn pointer; the comparison is
//! bitwise on the returned x / f / nfev / return code **and** on the full evaluation trace
//! (every evaluated point and value, in order — see `eval_trace.rs`). Every matrix runs each
//! config once per Rust engine (`Engine::Reference`, `Engine::Fast`) against the same C
//! result, so the totals printed in the reports are twice the per-engine sizes listed here.
//!
//! Matrices (sizes per engine; `which_alg` 0 = DIRECT, 13 = DIRECT-L, 16 = DIRECT-L-RAND)
//! --------
//! * finite matrix: 8 finite objectives x n in {1,2,3,4,5,6,7,8,10} x alg {0, 13} x {scaled,
//!   unscaled} x {symmetric, asymmetric bounds} x maxeval {1,2,7,50,500,3000} x magic_eps
//!   {0, 1e-4} = 6912 configs. Default test: the quick subset (maxeval in {1,2,7,50,500}) =
//!   5760 configs. The full matrix is `#[ignore]`:
//!   `cargo test --release --features nlopt-compare --test test_differential_cdirect -- --ignored`.
//! * +-inf matrix: `pos_inf_region`, `neg_inf_region`, `constant`, `all_pos_inf` x n in
//!   {1,2,3,5,8} x alg {0, 13} x scaled x bounds x maxeval {1,2,7,50,500} x eps = 1600 configs.
//!   Must be 100% identical to C (NLopt stores +-inf raw; `-inf` can become the minimum;
//!   `all_pos_inf` never lowers the minimum, so the result is the box centre).
//! * NaN-slope matrix: `pos_inf_region`, `neg_inf_region`, `mixed_inf`, `pos_inf_band` x n in
//!   {1,2,3,4,5,8} x alg {0, 13, 16 (seed 3)} x scaled x bounds x maxeval {7,50,500,3000} x
//!   eps = 2304 configs. Equal infinite values make hull slopes `inf - inf` = NaN, the case
//!   where C's `MAX`/`MIN` macros and `f64::max`/`min` differ. Must be 100% identical to C.
//! * NaN matrix: `nan_region`, `all_nan` x n in {1,2,3,5} x alg {0, 13} x scaled x bounds x
//!   maxeval {2,7,50,500} = 256 configs. NaN is a documented extension (hidden constraints;
//!   C's tree comparator is not a strict weak order on NaN), so only termination is required
//!   and the match count (189 per engine) is ratcheted at its measured value.
//! * stopval matrix (288 configs): `fglobal` (reltol 0) vs NLopt's `stopval`, at the exact
//!   running minimum after the 6th improvement (C must not stop on equality), one ulp above
//!   it (strict `<`), and at the first value, with maxeval 20 and 2000.
//! * randomized variant (alg 16): 2 objectives x 6 n x 2 maxeval x 3 seeds x 2 scalings = 144
//!   configs. The same seed goes to C (`nlopt_init_genrand`, what `nlopt_srand` does) and to
//!   Rust (`DirectOptions::seed`).
//! * random-bounds fuzz: 1200 seeded configs (`DIFF_FUZZ_N=<n>` changes the count): random
//!   boxes (see `cfg_bounds`), n in 1..=12, alg {0, 13, 16}, scaled/unscaled, magic_eps
//!   {0, 1e-4, 1e-2}, log-uniform maxeval up to 6000, finite and +-inf objectives.
//! * zero-diameter columns: n = 1, 20000 evaluations, alg {13, 16} x 4 objectives x scaled x
//!   bounds = 32 configs; the f32 diameters underflow to exactly 0. `#[ignore]`d deep variant:
//!   n = 2, 300000 evaluations, 8 configs.
//! * large budgets (`#[ignore]`d): 30000 evaluations, 6 tie-heavy/smooth objectives x n in
//!   {2,3,6,10} x alg {0, 13} x scaled = 96 configs.
//! * ports checked against the C originals through FFI: `qsort_r_fallback` (exact permutation
//!   on tie-heavy arrays) and `nlopt_iurand` (MT19937).
//! * non-termination probes (`#[ignore]`d; child processes with a watchdog): 4 inputs x 2
//!   engines, each must return after exactly maxeval evaluations, as C does.
//!
//! Every matrix asserts `matches == total` (bit-identical to C), except the NaN matrix.
//! Every matrix report also prints an FNV-1a digest over all outcomes on the C side and on the
//! Rust side; `benchmarks/check_native_parity.sh` compares those digests between a native and a
//! baseline-CPU build.
//!
//! Run with `-- --nocapture` for per-group counts and the first mismatches; `DIFF_NMIS=<n>`
//! shows more of them and `DIFF_REPORT=<path>` dumps every mismatching config id to
//! `<path>.<matrix>.txt`. `DIFF_MINME=<budget>` and `DIFF_EPS0=1` narrow the full matrix (the
//! ratchet is then skipped); `DIFF_RUST_TIMEOUT=<secs>` is the per-run watchdog for the Rust
//! side (default 60).

mod eval_trace;

use eval_trace::{compare, objectives, record, record_raw, snapshot, Outcome, SharedTrace, Trace};

use direct_nlopt::{CDirect, DirectAlgorithm, DirectOptions, DirectReturnCode, Engine};
use std::collections::BTreeMap;
use std::os::raw::{c_double, c_int, c_uint, c_void};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

// ─────────────────────────────────────────────────────────────────────────────
// Expected sizes and ratchets
// ─────────────────────────────────────────────────────────────────────────────

/// Quick subset: all n, maxeval in {1,2,7,50,500}, everything else full. Must match C 100%.
const QUICK_TOTAL: usize = 5760;
/// Full finite matrix. Must match C 100%.
const FULL_TOTAL: usize = 6912;
/// +-inf matrix: 4 objectives x 5 n x 2 algs x 2 scalings x 2 bounds x 5 budgets x 2 eps.
/// Must match C 100%.
const INF_TOTAL: usize = 1600;
/// NaN matrix (documented divergence from C, see module docs): all runs must terminate; the
/// number that happen to match C is ratcheted at the measured value.
const NAN_TOTAL: usize = 256;
const BASELINE_NAN_MATCHES: usize = 189; // measured: NaN is a documented divergence from C
/// Randomized variant (which_alg 16): 2 objectives x 6 n x 2 maxeval x 3 seeds x 2 scalings.
const RAND_TOTAL: usize = 144;
/// Stopval matrix (see `stopval_matrix`).
const STOPVAL_TOTAL: usize = 288;

// ─────────────────────────────────────────────────────────────────────────────
// FFI to the real cdirect.c (compiled by build.rs)
// ─────────────────────────────────────────────────────────────────────────────

#[repr(C)]
struct NloptStopping {
    n: c_uint,
    minf_max: c_double,
    ftol_rel: c_double,
    ftol_abs: c_double,
    xtol_rel: c_double,
    xtol_abs: *const c_double,
    x_weights: *const c_double,
    nevals_p: *mut c_int,
    maxeval: c_int,
    maxtime: c_double,
    start: c_double,
    force_stop: *mut c_int,
    stop_msg: *mut *mut std::os::raw::c_char,
}

type NloptFuncC = extern "C" fn(c_uint, *const c_double, *mut c_double, *mut c_void) -> c_double;

extern "C" {
    /// MT19937 seeding (mt19937ar.c); `nlopt_srand(seed)` is exactly this plus a flag. The
    /// generator state is thread-local, so seed on the thread that runs `cdirect`.
    fn nlopt_init_genrand(seed: std::os::raw::c_ulong);

    fn cdirect(
        n: c_int,
        f: NloptFuncC,
        f_data: *mut c_void,
        lb: *const c_double,
        ub: *const c_double,
        x: *mut c_double,
        minf: *mut c_double,
        stop: *mut NloptStopping,
        magic_eps: c_double,
        which_alg: c_int,
    ) -> c_int;

    fn cdirect_unscaled(
        n: c_int,
        f: NloptFuncC,
        f_data: *mut c_void,
        lb: *const c_double,
        ub: *const c_double,
        x: *mut c_double,
        minf: *mut c_double,
        stop: *mut NloptStopping,
        magic_eps: c_double,
        which_alg: c_int,
    ) -> c_int;
}

/// The C code shares a global sentinel rb-tree node, so all C runs are serialised.
static C_LOCK: Mutex<()> = Mutex::new(());

fn c_guard() -> MutexGuard<'static, ()> {
    C_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

struct CbData {
    f: fn(&[f64]) -> f64,
    trace: SharedTrace,
    full: Option<Arc<Mutex<Vec<f64>>>>,
}

extern "C" fn c_objective(n: c_uint, x: *const c_double, _grad: *mut c_double, data: *mut c_void) -> c_double {
    let d = unsafe { &*(data as *const CbData) };
    let xs = unsafe { std::slice::from_raw_parts(x, n as usize) };
    let v = (d.f)(xs);
    record_raw(&d.trace, xs, v);
    if let Some(full) = &d.full {
        full.lock().unwrap().extend_from_slice(xs);
    }
    v
}

// ─────────────────────────────────────────────────────────────────────────────
// Config + runners
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug)]
struct Cfg {
    obj: &'static str,
    n: usize,
    /// cdirect which_alg: 0 = DIRECT, 13 = DIRECT-L.
    alg: i32,
    scaled: bool,
    asym: bool,
    maxeval: i32,
    eps: f64,
    /// RNG seed for the randomized variant (C: `nlopt_init_genrand`, Rust: `DirectOptions::seed`).
    seed: Option<u64>,
    /// NLopt `stopval` (`minf_max`); Rust `fglobal` with `fglobal_reltol == 0`.
    stopval: f64,
    /// Non-zero: random per-dimension bounds generated from this seed (overrides `asym`).
    rb: u64,
    /// Rust engine under test (the matrices are run for both; C is the oracle for both).
    engine: Engine,
}

impl Cfg {
    fn id(&self) -> String {
        let seed = self.seed.map(|s| format!(" seed={s}")).unwrap_or_default();
        let eng = match self.engine {
            Engine::Reference => "ref",
            Engine::Fast => "fast",
        };
        let rbs = if self.rb != 0 { format!(" rbounds={}", self.rb) } else { String::new() };
        let sv = if self.stopval == f64::NEG_INFINITY { String::new() } else { format!(" stopval={:e}", self.stopval) };
        format!(
            "[{}] {} n={} alg={} {} {} me={} eps={:e}{}{}{}",
            eng,
            self.obj,
            self.n,
            self.alg,
            if self.scaled { "scaled" } else { "unscaled" },
            if self.asym { "asym" } else { "sym" },
            self.maxeval,
            self.eps,
            seed,
            sv,
            rbs
        )
    }
}

fn bounds(n: usize, asym: bool) -> (Vec<f64>, Vec<f64>) {
    if asym {
        (
            (0..n).map(|i| -3.0 + 0.1 * i as f64).collect(),
            (0..n).map(|i| 5.0 + 0.3 * i as f64).collect(),
        )
    } else {
        (vec![-1.0; n], vec![1.0; n])
    }
}

/// Bounds of a config: random per-dimension boxes (log-uniform widths 0.01..100, so the side
/// length ratios hit every branch of the longest-side logic) when `rb != 0`.
fn cfg_bounds(cfg: &Cfg) -> (Vec<f64>, Vec<f64>) {
    if cfg.rb == 0 {
        return bounds(cfg.n, cfg.asym);
    }
    let mut rng = Lcg(cfg.rb);
    let mut lb = Vec::new();
    let mut ub = Vec::new();
    for _ in 0..cfg.n {
        let u1 = (rng.next() % 1_000_000) as f64 / 1e6;
        let u2 = (rng.next() % 1_000_000) as f64 / 1e6;
        let width = 0.01 * 1e4f64.powf(u1);
        let lo = -50.0 * u2 - 0.05;
        lb.push(lo);
        ub.push(lo + width);
    }
    (lb, ub)
}

const RC_HANG: i32 = i32::MIN + 1;
const RC_PANIC: i32 = i32::MIN + 2;

/// Normalise the Rust return code into the C `nlopt_result` space.
fn norm_rust_rc(c: DirectReturnCode) -> i32 {
    match c {
        DirectReturnCode::MaxFevalExceeded => 5,
        DirectReturnCode::GlobalFound => 2,
        DirectReturnCode::VolTol => 4,
        DirectReturnCode::MaxTimeExceeded => 6,
        DirectReturnCode::ForcedStop => -5,
        DirectReturnCode::MaxIterExceeded => -100, // no C counterpart
        _ => -1,
    }
}

fn run_c(cfg: &Cfg, full: Option<Arc<Mutex<Vec<f64>>>>) -> Outcome {
    let f = objectives::by_name(cfg.obj);
    let (lb, ub) = cfg_bounds(cfg);
    let n = cfg.n;
    let trace: SharedTrace = Arc::new(Mutex::new(Trace::new()));
    let mut data = CbData { f, trace: Arc::clone(&trace), full };
    let mut x: Vec<f64> = (0..n).map(|i| 0.5 * (lb[i] + ub[i])).collect();
    let mut minf = f64::INFINITY;
    let mut nev: c_int = 0;
    let mut force_stop: c_int = 0;
    let mut msg: *mut std::os::raw::c_char = std::ptr::null_mut();
    let mut stop = NloptStopping {
        n: n as c_uint,
        minf_max: cfg.stopval,
        ftol_rel: 0.0,
        ftol_abs: 0.0,
        xtol_rel: 0.0,
        xtol_abs: std::ptr::null(),
        x_weights: std::ptr::null(),
        nevals_p: &mut nev,
        maxeval: cfg.maxeval,
        maxtime: 0.0,
        start: 0.0,
        force_stop: &mut force_stop,
        stop_msg: &mut msg,
    };
    let rc = unsafe {
        if let Some(seed) = cfg.seed {
            nlopt_init_genrand(seed as std::os::raw::c_ulong);
        }
        let d = &mut data as *mut CbData as *mut c_void;
        if cfg.scaled {
            cdirect(n as c_int, c_objective, d, lb.as_ptr(), ub.as_ptr(), x.as_mut_ptr(), &mut minf, &mut stop, cfg.eps, cfg.alg)
        } else {
            cdirect_unscaled(n as c_int, c_objective, d, lb.as_ptr(), ub.as_ptr(), x.as_mut_ptr(), &mut minf, &mut stop, cfg.eps, cfg.alg)
        }
    };
    // NLopt reports a stopval hit as NLOPT_MINF_MAX_REACHED (2) from the per-evaluation check and
    // as NLOPT_FTOL_REACHED (3, via nlopt_stop_f) from the end-of-iteration check; Rust has a
    // single `GlobalFound` for both (the evaluation count shows where it stopped).
    let rc = if rc == 3 { 2 } else { rc };
    Outcome::new(&x, minf, nev as i64, rc, snapshot(&trace))
}

fn rust_algorithm(cfg: &Cfg) -> DirectAlgorithm {
    match (cfg.alg, cfg.scaled) {
        (0, true) => DirectAlgorithm::Original,
        (0, false) => DirectAlgorithm::OriginalUnscaled,
        (13, true) => DirectAlgorithm::LocallyBiased,
        (13, false) => DirectAlgorithm::LocallyBiasedUnscaled,
        (16, true) => DirectAlgorithm::Randomized,
        (16, false) => DirectAlgorithm::LocallyBiasedRandomizedUnscaled,
        (a, _) => panic!("unsupported which_alg {a}"),
    }
}

fn run_rust(cfg: &Cfg, full: Option<Arc<Mutex<Vec<f64>>>>) -> Outcome {
    let f = objectives::by_name(cfg.obj);
    let (lb, ub) = cfg_bounds(cfg);
    let bnds: Vec<(f64, f64)> = lb.iter().cloned().zip(ub.iter().cloned()).collect();
    let (rec, trace) = record(move |x: &[f64]| {
        if let Some(fl) = &full {
            fl.lock().unwrap().extend_from_slice(x);
        }
        f(x)
    });
    let opts = DirectOptions {
        max_feval: cfg.maxeval as usize,
        algorithm: rust_algorithm(cfg),
        magic_eps: cfg.eps,
        fglobal: cfg.stopval,
        seed: cfg.seed.unwrap_or(5489),
        engine: cfg.engine,
        ..Default::default()
    };
    let r = CDirect::new(rec, bnds, opts).minimize().expect("CDirect::minimize returned Err");
    Outcome::new(&r.x, r.fun, r.nfev as i64, norm_rust_rc(r.return_code), snapshot(&trace))
}

/// Run the Rust side on a watchdog thread so a hang is reported instead of wedging the suite.
fn run_rust_guarded(cfg: &Cfg, secs: u64) -> Outcome {
    let (tx, rx) = mpsc::channel();
    let c = *cfg;
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || {
            let _ = tx.send(run_rust(&c, None));
        })
        .expect("spawn rust runner");
    let dead = |rc| Outcome { x_bits: vec![], f_bits: 0, nfev: -1, rc, calls: 0, hash: 0 };
    match rx.recv_timeout(Duration::from_secs(secs)) {
        Ok(o) => o,
        Err(mpsc::RecvTimeoutError::Timeout) => dead(RC_HANG),
        Err(mpsc::RecvTimeoutError::Disconnected) => dead(RC_PANIC),
    }
}

fn rust_timeout() -> u64 {
    std::env::var("DIFF_RUST_TIMEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(60)
}

/// Re-run one config on both sides with full point capture and describe the first
/// diverging evaluation.
fn first_divergence(cfg: &Cfg) -> String {
    let fc = Arc::new(Mutex::new(Vec::<f64>::new()));
    let fr = Arc::new(Mutex::new(Vec::<f64>::new()));
    let _c = run_c(cfg, Some(Arc::clone(&fc)));
    let _r = run_rust(cfg, Some(Arc::clone(&fr)));
    let (c, r) = (fc.lock().unwrap(), fr.lock().unwrap());
    let n = cfg.n;
    let m = c.len().min(r.len());
    for i in 0..m {
        if c[i].to_bits() != r[i].to_bits() {
            return format!("first diverging eval #{} coord {}: C={:e} Rust={:e}", i / n + 1, i % n, c[i], r[i]);
        }
    }
    if c.len() != r.len() {
        format!("eval prefix identical; C made {} evals, Rust {}", c.len() / n, r.len() / n)
    } else {
        "evaluation points identical (difference is in returned values / return code)".to_string()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Matrix definitions
// ─────────────────────────────────────────────────────────────────────────────

fn finite_matrix(dims: &[usize], budgets: &[i32]) -> Vec<Cfg> {
    let mut v = Vec::new();
    for &obj in objectives::FINITE {
        for &n in dims {
            for &alg in &[0, 13] {
                for &scaled in &[true, false] {
                    for &asym in &[false, true] {
                        for &maxeval in budgets {
                            for &eps in &[0.0, 1e-4] {
                                v.push(Cfg { obj, n, alg, scaled, asym, maxeval, eps, seed: None, stopval: f64::NEG_INFINITY, rb: 0, engine: Engine::Reference });
                            }
                        }
                    }
                }
            }
        }
    }
    v
}

fn quick_matrix() -> Vec<Cfg> {
    finite_matrix(&[1, 2, 3, 4, 5, 6, 7, 8, 10], &[1, 2, 7, 50, 500])
}

fn full_matrix() -> Vec<Cfg> {
    finite_matrix(&[1, 2, 3, 4, 5, 6, 7, 8, 10], &[1, 2, 7, 50, 500, 3000])
}

/// +-inf objectives: must be bit-identical to C. (`all_pos_inf` never lowers the minimum, so the
/// returned x is the starting point: the harness passes the box centre to C, which is what
/// Rust reports.)
fn inf_matrix() -> Vec<Cfg> {
    let mut v = Vec::new();
    for &obj in &["pos_inf_region", "neg_inf_region", "constant", "all_pos_inf"] {
        for &n in &[1usize, 2, 3, 5, 8] {
            for &alg in &[0, 13] {
                for &scaled in &[true, false] {
                    for &asym in &[false, true] {
                        for &maxeval in &[1, 2, 7, 50, 500] {
                            for &eps in &[0.0, 1e-4] {
                                v.push(Cfg { obj, n, alg, scaled, asym, maxeval, eps, seed: None, stopval: f64::NEG_INFINITY, rb: 0, engine: Engine::Reference });
                            }
                        }
                    }
                }
            }
        }
    }
    v
}

/// Infinite objective values that make slopes of the hull NaN (`inf - inf`): C's `K = MAX(K1, K2)`
/// then picks `K2` whenever `K1 > K2` is false, which differs from `f64::max` (which ignores a NaN).
/// Both infinities, a +inf band between finite regions, with all algorithms.
fn nan_slope_matrix() -> Vec<Cfg> {
    let mut v = Vec::new();
    for &obj in objectives::NAN_SLOPE {
        for &n in &[1usize, 2, 3, 4, 5, 8] {
            for &alg in &[0, 13, 16] {
                for &scaled in &[true, false] {
                    for &asym in &[false, true] {
                        for &maxeval in &[7, 50, 500, 3000] {
                            for &eps in &[0.0, 1e-4] {
                                let seed = if alg == 16 { Some(3) } else { None };
                                v.push(Cfg { obj, n, alg, scaled, asym, maxeval, eps, seed, stopval: f64::NEG_INFINITY, rb: 0, engine: Engine::Reference });
                            }
                        }
                    }
                }
            }
        }
    }
    v
}

/// NaN objectives (documented extension): NaN region (the centre is NaN for the asymmetric
/// boxes) and NaN everywhere.
fn nan_matrix() -> Vec<Cfg> {
    let mut v = Vec::new();
    for &obj in &["nan_region", "all_nan"] {
        for &n in &[1usize, 2, 3, 5] {
            for &alg in &[0, 13] {
                for &scaled in &[true, false] {
                    for &asym in &[false, true] {
                        for &maxeval in &[2, 7, 50, 500] {
                            v.push(Cfg { obj, n, alg, scaled, asym, maxeval, eps: 0.0, seed: None, stopval: f64::NEG_INFINITY, rb: 0, engine: Engine::Reference });
                        }
                    }
                }
            }
        }
    }
    v
}

/// `stopval` vs `fglobal`: for each base run (found with no stopval) use the running minimum
/// of the C evaluation sequence: the value reached at the 6th improvement exactly (C must not
/// stop on equality, only at the end of the iteration), one ulp above it (strict `<` stops at
/// that very evaluation), and the value of the first evaluation (never stops there).
fn stopval_matrix() -> Vec<Cfg> {
    let mut v = Vec::new();
    let _g = c_guard();
    for &obj in &["sphere_shift", "rosenbrock", "rastrigin"] {
        for &n in &[2usize, 3, 5, 8] {
            for &alg in &[0, 13] {
                for &scaled in &[true, false] {
                    let base = Cfg { obj, n, alg, scaled, asym: false, maxeval: 2000, eps: 0.0, seed: None, stopval: f64::NEG_INFINITY, rb: 0, engine: Engine::Reference };
                    let pts = Arc::new(Mutex::new(Vec::<f64>::new()));
                    run_c(&base, Some(Arc::clone(&pts)));
                    let pts = pts.lock().unwrap();
                    let f = objectives::by_name(obj);
                    let mut improvements: Vec<f64> = Vec::new();
                    let mut m = f64::INFINITY;
                    for x in pts.chunks(n) {
                        let fx = f(x);
                        if fx < m {
                            m = fx;
                            improvements.push(fx);
                        }
                    }
                    let sixth = improvements[improvements.len().min(6) - 1];
                    let first = improvements[0];
                    let above = f64::from_bits(sixth.to_bits() + 1); // sixth > 0 for these objectives
                    for sv in [sixth, above, first] {
                        for &maxeval in &[2000, 20] {
                            v.push(Cfg { maxeval, stopval: sv, ..base });
                        }
                    }
                }
            }
        }
    }
    v
}

/// Randomized DIRECT-L (which_alg 16): the same seed goes to C (`nlopt_init_genrand`) and to
/// Rust (`DirectOptions::seed`).
fn rand_matrix() -> Vec<Cfg> {
    let mut v = Vec::new();
    for &obj in &["sphere_shift", "rosenbrock"] {
        for &n in &[2usize, 3, 4, 5, 6, 8] {
            for &scaled in &[true, false] {
                for &maxeval in &[300, 3000] {
                    for &seed in &[1u64, 7, 12345] {
                        v.push(Cfg { obj, n, alg: 16, scaled, asym: false, maxeval, eps: 0.0, seed: Some(seed), stopval: f64::NEG_INFINITY, rb: 0, engine: Engine::Reference });
                    }
                }
            }
        }
    }
    v
}

/// Seeded random configs: random boxes (see `cfg_bounds`), dimension 1..=12, all three
/// cdirect variants (0, 13, 16 with a random seed), scaled/unscaled, random `magic_eps`,
/// log-uniform budgets up to 6000, and objectives including +-inf regions.
fn fuzz_matrix(count: usize) -> Vec<Cfg> {
    let mut rng = Lcg(0xdecafbad);
    let objs: Vec<&'static str> =
        objectives::FINITE.iter().cloned().chain(["constant", "pos_inf_region", "neg_inf_region"]).collect();
    (0..count)
        .map(|_| {
            let alg = [0, 13, 16][(rng.next() % 3) as usize];
            Cfg {
                obj: objs[(rng.next() as usize) % objs.len()],
                n: 1 + (rng.next() % 12) as usize,
                alg,
                scaled: rng.next().is_multiple_of(2),
                asym: false,
                maxeval: (6000f64.powf((rng.next() % 1000) as f64 / 1000.0)) as i32 + 1,
                eps: [0.0, 1e-4, 1e-2][(rng.next() % 3) as usize],
                seed: if alg == 16 { Some(rng.next() % 100_000) } else { None },
                stopval: f64::NEG_INFINITY,
                rb: 1 + rng.next() % 1_000_000_000,
                engine: Engine::Reference,
            }
        })
        .collect()
}

/// Long runs (30000 evaluations) on tie-heavy and smooth objectives: the search reaches float
/// resolution, where huge groups of rectangles share the same (d, f).
fn large_budget_matrix() -> Vec<Cfg> {
    let mut v = Vec::new();
    for &obj in &["sphere0", "sphere_shift", "abs_shift", "plateau", "rosenbrock", "rastrigin"] {
        for &n in &[2usize, 3, 6, 10] {
            for &alg in &[0, 13] {
                for &scaled in &[true, false] {
                    v.push(Cfg { obj, n, alg, scaled, asym: false, maxeval: 30000, eps: 0.0, seed: None, stopval: f64::NEG_INFINITY, rb: 0, engine: Engine::Reference });
                }
            }
        }
    }
    v
}

/// Searches deep enough that rectangle diameters underflow `f32` and become exactly 0 (n = 1:
/// ~8000 evaluations with the locally biased variants; n = 2: ~2e5). C's hull walk then starts on
/// the first node of the `d == 0` column (`find_gt(0 * (1 + 1e-13), -inf)` is that node itself).
fn zero_diameter_matrix(n: usize, maxeval: i32, algs: &[i32], objs: &[&'static str]) -> Vec<Cfg> {
    let mut v = Vec::new();
    for &obj in objs {
        for &alg in algs {
            for &scaled in &[true, false] {
                for &asym in &[false, true] {
                    let seed = if alg == 16 { Some(11) } else { None };
                    v.push(Cfg { obj, n, alg, scaled, asym, maxeval, eps: 0.0, seed, stopval: f64::NEG_INFINITY, rb: 0, engine: Engine::Reference });
                }
            }
        }
    }
    v
}

/// Diagnostic narrowing via env (`DIFF_MINME=<budget>`, `DIFF_EPS0=1`). When any filter is
/// active the ratchet assertion is skipped and only the report is printed.
fn apply_filters(cfgs: Vec<Cfg>) -> (Vec<Cfg>, bool) {
    let minme: Option<i32> = std::env::var("DIFF_MINME").ok().and_then(|v| v.parse().ok());
    let eps0 = std::env::var("DIFF_EPS0").is_ok();
    if minme.is_none() && !eps0 {
        return (cfgs, false);
    }
    let v = cfgs
        .into_iter()
        .filter(|c| minme.is_none_or(|m| c.maxeval >= m) && (!eps0 || c.eps == 0.0))
        .collect();
    (v, true)
}

/// Every config once per Rust engine (both are compared with the same C oracle).
fn both_engines(cfgs: Vec<Cfg>) -> Vec<Cfg> {
    let mut v = Vec::with_capacity(2 * cfgs.len());
    for e in [Engine::Reference, Engine::Fast] {
        v.extend(cfgs.iter().map(|c| Cfg { engine: e, ..*c }));
    }
    v
}

// ─────────────────────────────────────────────────────────────────────────────
// Matrix runner + report
// ─────────────────────────────────────────────────────────────────────────────

struct Report {
    name: &'static str,
    total: usize,
    matches: usize,
    elapsed: Duration,
    groups: BTreeMap<String, BTreeMap<String, (usize, usize)>>,
    /// (config index, id, description) of every mismatch, in matrix order.
    mismatches: Vec<(usize, String, String)>,
    /// FNV-1a digests over every outcome of the matrix (C side / Rust side). Identical digests
    /// across two builds (e.g. native vs generic target-cpu) prove bitwise-identical behaviour.
    c_digest: u64,
    rust_digest: u64,
}

fn fold_outcome(h: &mut u64, o: &Outcome) {
    let mut feed = |v: u64| {
        for b in v.to_le_bytes() {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for &b in &o.x_bits {
        feed(b);
    }
    feed(o.f_bits);
    feed(o.nfev as u64);
    feed(o.rc as i64 as u64);
    feed(o.calls);
    feed(o.hash);
}

fn run_matrix(name: &'static str, cfgs: &[Cfg]) -> Report {
    let _g = c_guard();
    let t0 = Instant::now();
    let timeout = rust_timeout();
    let mut rep = Report { name, total: cfgs.len(), matches: 0, elapsed: Duration::ZERO, groups: BTreeMap::new(), mismatches: vec![], c_digest: 0xcbf2_9ce4_8422_2325, rust_digest: 0xcbf2_9ce4_8422_2325 };
    for (idx, cfg) in cfgs.iter().enumerate() {
        let c = run_c(cfg, None);
        let r = run_rust_guarded(cfg, timeout);
        fold_outcome(&mut rep.c_digest, &c);
        fold_outcome(&mut rep.rust_digest, &r);
        let diff = compare(&c, &r);
        let ok = diff.is_none();
        if ok {
            rep.matches += 1;
        } else {
            let d = match r.rc {
                RC_HANG => format!("Rust HANG (> {timeout}s)"),
                RC_PANIC => "Rust PANIC".to_string(),
                _ => diff.unwrap(),
            };
            rep.mismatches.push((idx, cfg.id(), d));
        }
        let mut keys: Vec<(&str, String)> = vec![
            ("alg", cfg.alg.to_string()),
            ("n", format!("{:02}", cfg.n)),
            ("obj", cfg.obj.to_string()),
            ("maxeval", format!("{:04}", cfg.maxeval)),
            ("eps", format!("{:e}", cfg.eps)),
            ("scaling", (if cfg.scaled { "scaled" } else { "unscaled" }).to_string()),
            ("bounds", (if cfg.asym { "asym" } else { "sym" }).to_string()),
            ("engine", (if cfg.engine == Engine::Fast { "fast" } else { "ref" }).to_string()),
        ];
        if let Some(sd) = cfg.seed {
            keys.push(("seed", sd.to_string()));
        }
        for (g, k) in keys {
            let e = rep.groups.entry(g.to_string()).or_default().entry(k).or_insert((0, 0));
            e.0 += 1;
            e.1 += ok as usize;
        }
    }
    rep.elapsed = t0.elapsed();
    rep
}

fn print_report(rep: &Report, cfgs: &[Cfg]) {
    let nmis: usize = std::env::var("DIFF_NMIS").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
    println!(
        "\n=== cdirect differential [{}]: {}/{} configs bit-identical to C ({:.1}%) in {:.1}s ===",
        rep.name,
        rep.matches,
        rep.total,
        100.0 * rep.matches as f64 / rep.total.max(1) as f64,
        rep.elapsed.as_secs_f64()
    );
    println!("  digest   C={:016x} Rust={:016x}", rep.c_digest, rep.rust_digest);
    for (g, m) in &rep.groups {
        let items: Vec<String> = m.iter().map(|(k, (t, ok))| format!("{k}:{ok}/{t}")).collect();
        println!("  {:8} {}", g, items.join("  "));
    }
    if !rep.mismatches.is_empty() {
        println!("  first {} of {} mismatches:", nmis.min(rep.mismatches.len()), rep.mismatches.len());
        let _g = c_guard();
        for (idx, id, desc) in rep.mismatches.iter().take(nmis) {
            let mut d = desc.clone();
            if d.len() > 260 {
                d.truncate(260);
                d.push('…');
            }
            println!("    #{idx} [{id}]\n        {d}");
            if !desc.contains("HANG") && !desc.contains("PANIC") {
                println!("        {}", first_divergence(&cfgs[*idx]));
            }
        }
    }
    if let Ok(path) = std::env::var("DIFF_REPORT") {
        let p = format!("{}.{}.txt", path, rep.name);
        let body: Vec<String> = rep.mismatches.iter().map(|(i, id, d)| format!("#{i}\t{id}\t{d}")).collect();
        let _ = std::fs::write(&p, body.join("\n"));
        println!("  full mismatch list written to {p}");
    }
}

fn ratchet(rep: &Report, expected_total: usize, baseline: usize) {
    assert_eq!(rep.total, expected_total, "[{}] matrix size changed; update the ratchet constants", rep.name);
    assert!(
        rep.matches >= baseline,
        "[{}] REGRESSION: {} configs match C, ratchet is {} (run with --nocapture for the worklist)",
        rep.name,
        rep.matches,
        baseline
    );
    if rep.matches > baseline {
        println!("[{}] ratchet can be raised: {} > baseline {}", rep.name, rep.matches, baseline);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

/// The trace digest is FNV-1a 64 over LE bytes of x bits then f bits, per call.
#[test]
fn trace_digest_is_fnv1a_over_le_bits() {
    let (rec, trace) = record(|x: &[f64]| x[0] + x[1]);
    rec(&[1.5, -0.0]);
    rec(&[f64::INFINITY, 2.0]);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |bits: u64| {
        for b in bits.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (x, f) in [([1.5f64, -0.0f64], 1.5 + -0.0f64), ([f64::INFINITY, 2.0], f64::INFINITY + 2.0)] {
        feed(x[0].to_bits());
        feed(x[1].to_bits());
        feed(f.to_bits());
    }
    let t = snapshot(&trace);
    assert_eq!(t.calls, 2);
    assert_eq!(t.hash, h);
    // -0.0 and +0.0 must hash differently (bitwise comparison is the point of the harness)
    let (rec2, trace2) = record(|x: &[f64]| x[0] + x[1]);
    rec2(&[1.5, 0.0]);
    rec2(&[f64::INFINITY, 2.0]);
    assert_ne!(snapshot(&trace2).hash, t.hash);
}

#[test]
fn cdirect_matrix_quick_ratchet() {
    let (cfgs, filtered) = apply_filters(both_engines(quick_matrix()));
    let rep = run_matrix("quick", &cfgs);
    print_report(&rep, &cfgs);
    if !filtered {
        ratchet(&rep, 2 * QUICK_TOTAL, 2 * QUICK_TOTAL);
    }
}

#[test]
fn cdirect_matrix_inf_exact() {
    let cfgs = both_engines(inf_matrix());
    let rep = run_matrix("inf", &cfgs);
    print_report(&rep, &cfgs);
    ratchet(&rep, 2 * INF_TOTAL, 2 * INF_TOTAL);
}

/// NaN is the one documented divergence from C (decision 2): every run must terminate with
/// the full budget; how many happen to coincide with C is ratcheted.
#[test]
fn cdirect_matrix_nan_ratchet() {
    let cfgs = both_engines(nan_matrix());
    let rep = run_matrix("nan", &cfgs);
    print_report(&rep, &cfgs);
    let dead: Vec<&String> = rep.mismatches.iter().filter(|m| m.2.contains("HANG") || m.2.contains("PANIC")).map(|m| &m.1).collect();
    assert!(dead.is_empty(), "NaN objective must always terminate: {dead:?}");
    ratchet(&rep, 2 * NAN_TOTAL, 2 * BASELINE_NAN_MATCHES);
}

#[test]
fn cdirect_stopval_matches_c() {
    let cfgs = both_engines(stopval_matrix());
    let rep = run_matrix("stopval", &cfgs);
    print_report(&rep, &cfgs);
    ratchet(&rep, 2 * STOPVAL_TOTAL, 2 * STOPVAL_TOTAL);
}

#[test]
#[ignore = "full 6912-config matrix; run with --ignored"]
fn cdirect_matrix_full_ratchet() {
    let (cfgs, filtered) = apply_filters(both_engines(full_matrix()));
    let rep = run_matrix("full", &cfgs);
    print_report(&rep, &cfgs);
    if !filtered {
        ratchet(&rep, 2 * FULL_TOTAL, 2 * FULL_TOTAL);
    }
}

#[test]
fn cdirect_random_bounds_fuzz_exact() {
    let count: usize = std::env::var("DIFF_FUZZ_N").ok().and_then(|v| v.parse().ok()).unwrap_or(1200);
    let cfgs = both_engines(fuzz_matrix(count));
    let rep = run_matrix("fuzz", &cfgs);
    print_report(&rep, &cfgs);
    ratchet(&rep, 2 * count, 2 * count);
}

#[test]
#[ignore = "30000-evaluation runs; run with --ignored"]
fn cdirect_large_budget_exact() {
    let cfgs = both_engines(large_budget_matrix());
    let rep = run_matrix("large", &cfgs);
    print_report(&rep, &cfgs);
    ratchet(&rep, 192, 192);
}

#[test]
fn cdirect_zero_diameter_columns_exact() {
    let cfgs = both_engines(zero_diameter_matrix(1, 20000, &[13, 16], &["sphere_shift", "sphere0", "abs_shift", "rastrigin"]));
    let rep = run_matrix("zero_d", &cfgs);
    print_report(&rep, &cfgs);
    ratchet(&rep, 64, 64);
}

#[test]
#[ignore = "3e5-evaluation runs (C takes ~3 s each); run with --ignored"]
fn cdirect_zero_diameter_columns_deep_exact() {
    let cfgs = both_engines(zero_diameter_matrix(2, 300000, &[13], &["sphere_shift", "abs_shift"]));
    let rep = run_matrix("zero_d_deep", &cfgs);
    print_report(&rep, &cfgs);
    ratchet(&rep, 16, 16);
}

const NAN_SLOPE_TOTAL: usize = 4 * 6 * 3 * 2 * 2 * 4 * 2;

#[test]
fn cdirect_nan_slope_matrix_exact() {
    let cfgs = both_engines(nan_slope_matrix());
    let rep = run_matrix("nan_slope", &cfgs);
    print_report(&rep, &cfgs);
    ratchet(&rep, 2 * NAN_SLOPE_TOTAL, 2 * NAN_SLOPE_TOTAL);
}

#[test]
fn cdirect_randomized_seeded_ratchet() {
    let cfgs = both_engines(rand_matrix());
    let rep = run_matrix("randomized", &cfgs);
    print_report(&rep, &cfgs);
    ratchet(&rep, 2 * RAND_TOTAL, 2 * RAND_TOTAL);
}

/// Sanity check of the C-side seeding used by the randomized comparison: same seed -> same
/// run, and the seed actually influences the run.
#[test]
fn c_randomized_run_is_reproducible_per_seed() {
    let _g = c_guard();
    let base = Cfg { obj: "sphere_shift", n: 5, alg: 16, scaled: true, asym: false, maxeval: 800, eps: 0.0, seed: Some(1), stopval: f64::NEG_INFINITY, rb: 0, engine: Engine::Reference };
    let a = run_c(&base, None);
    let b = run_c(&base, None);
    assert_eq!(a, b, "same seed must reproduce the identical C run");
    let hashes: Vec<u64> = [2u64, 3, 4, 5, 6].iter().map(|&s| run_c(&Cfg { seed: Some(s), ..base }, None).hash).collect();
    assert!(hashes.iter().any(|&h| h != a.hash), "the seed has no influence on the C run");
}

// ── ports checked against the C originals ────────────────────────────────────

extern "C" {
    /// util/qsort_r.c (compiled by build.rs; `nlopt_qsort_r` is this function when
    /// HAVE_QSORT_R is undefined).
    fn qsort_r_fallback(
        a: *mut c_void,
        n: usize,
        es: usize,
        thunk: *mut c_void,
        cmp: extern "C" fn(*mut c_void, *const c_void, *const c_void) -> c_int,
    );
    fn nlopt_iurand(n: c_int) -> c_int;
}

extern "C" fn cmp_by_key(thunk: *mut c_void, a: *const c_void, b: *const c_void) -> c_int {
    let keys = unsafe { &*(thunk as *const Vec<i32>) };
    let (a, b) = unsafe { (*(a as *const i32) as usize, *(b as *const i32) as usize) };
    (keys[a] > keys[b]) as c_int - (keys[a] < keys[b]) as c_int
}

/// Tiny deterministic generator for the test inputs.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// The Rust `qsort_r_fallback` must produce exactly the C permutation (instability included)
/// on tie-heavy inputs of every size class (insertion sort, median-of-3, ninther, recursion).
#[test]
fn qsort_r_fallback_matches_c_permutation() {
    let mut rng = Lcg(12345);
    let mut sizes: Vec<usize> = (0..=64).collect();
    sizes.extend([99, 100, 127, 128, 129, 255, 256, 257, 500, 1000]);
    let mut checked = 0;
    let mut unstable = 0;
    for &n in sizes.iter().cycle().take(sizes.len() * 40) {
        let range = [1u64, 2, 3, 5, 11, 50, 1000][(rng.next() % 7) as usize];
        let keys: Vec<i32> = (0..n).map(|_| (rng.next() % range) as i32).collect();
        let mut c: Vec<i32> = (0..n as i32).collect();
        let mut r = c.clone();
        let mut thunk = keys.clone();
        unsafe {
            qsort_r_fallback(c.as_mut_ptr() as *mut c_void, n, 4, &mut thunk as *mut Vec<i32> as *mut c_void, cmp_by_key);
        }
        direct_nlopt::cdirect::port::qsort_r_fallback(&mut r, &mut |&a, &b| {
            (keys[a as usize] > keys[b as usize]) as i32 - (keys[a as usize] < keys[b as usize]) as i32
        });
        assert_eq!(c, r, "permutation differs for n={n}, key range {range}, keys={keys:?}");
        // count how often the C sort is not the stable order (the interesting cases)
        let mut stable: Vec<i32> = (0..n as i32).collect();
        stable.sort_by_key(|&i| keys[i as usize]);
        unstable += (stable != c) as usize;
        checked += 1;
    }
    println!("qsort_r_fallback: {checked} arrays identical to C; {unstable} of them differ from a stable sort");
    assert!(unstable > 100, "test inputs are not tie-heavy enough to exercise the instability");
}

/// `nlopt_init_genrand` + `nlopt_iurand` vs the Rust MT19937 port.
#[test]
fn mt19937_matches_nlopt_iurand() {
    let _g = c_guard();
    for &seed in &[0u64, 1, 7, 5489, 12345, 0xffff_ffff, 0x1_0000_0003] {
        let mut mt = direct_nlopt::cdirect::port::Mt19937::new(seed);
        unsafe { nlopt_init_genrand(seed as std::os::raw::c_ulong) };
        for i in 0..5000 {
            let n = [1usize, 2, 3, 7, 10, 31, 1000][i % 7];
            let c = unsafe { nlopt_iurand(n as c_int) } as usize;
            assert_eq!(mt.iurand(n), c, "seed {seed} draw {i} n={n}");
        }
    }
}

// ── non-termination probes (child-process watchdog) ────────────────────────────

/// (objective, n, which_alg, scaled, asymmetric bounds, maxeval, bound override)
type HangCase = (&'static str, usize, i32, bool, bool, i32, Option<(f64, f64)>);
const HANG_CASES: [HangCase; 4] = [
    ("all_nan", 3, 13, true, false, 50, None),
    ("all_pos_inf", 2, 0, false, false, 20, None),
    ("pos_inf_region", 5, 13, false, true, 2, None),
    ("sphere0", 2, 13, true, false, 200, Some((-1e308, 1e308))),
];

/// Child half of `known_hang_probes_ratchet`: runs one case if `DIFF_HANG_CASE` is set.
#[test]
#[ignore = "helper process for known_hang_probes_ratchet"]
fn hang_probe_child() {
    let Ok(i) = std::env::var("DIFF_HANG_CASE") else { return };
    let engine = if std::env::var("DIFF_HANG_ENGINE").as_deref() == Ok("fast") { Engine::Fast } else { Engine::Reference };
    let (obj, n, alg, scaled, asym, me, bo) = HANG_CASES[i.parse::<usize>().unwrap()];
    let f = objectives::by_name(obj);
    let (mut lb, mut ub) = bounds(n, asym);
    if let Some((lo, hi)) = bo {
        lb = vec![lo; n];
        ub = vec![hi; n];
    }
    let bnds: Vec<(f64, f64)> = lb.iter().cloned().zip(ub.iter().cloned()).collect();
    let cfg = Cfg { obj, n, alg, scaled, asym, maxeval: me, eps: 0.0, seed: None, stopval: f64::NEG_INFINITY, rb: 0, engine };
    let opts = DirectOptions { max_feval: me as usize, algorithm: rust_algorithm(&cfg), engine, ..Default::default() };
    let r = CDirect::new(f, bnds, opts).minimize().unwrap();
    println!("HANGPROBE_DONE nfev={} rc={:?}", r.nfev, r.return_code);
    // C returns after exactly `maxeval` evaluations on all of these
    assert_eq!(r.nfev, me as usize);
    assert_eq!(r.return_code, DirectReturnCode::MaxFevalExceeded);
}

/// Counts the inputs for which the Rust backend never returns or does not stop after exactly
/// `maxeval` evaluations (C returns after exactly `maxeval` evaluations on all of them). The
/// count must stay 0.
#[test]
#[ignore = "spawns child processes with a watchdog; run with --ignored"]
fn known_hang_probes_ratchet() {
    let secs: u64 = std::env::var("DIFF_HANG_TIMEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let exe = std::env::current_exe().unwrap();
    // every case under both engines: job j = (case j % 4, engine j / 4)
    let mut kids: Vec<(usize, std::process::Child)> = (0..2 * HANG_CASES.len())
        .map(|j| {
            let i = j % HANG_CASES.len();
            let child = std::process::Command::new(&exe)
                .args(["hang_probe_child", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
                .env("DIFF_HANG_CASE", i.to_string())
                .env("DIFF_HANG_ENGINE", if j >= HANG_CASES.len() { "fast" } else { "reference" })
                .env("DIFF_JOB", j.to_string())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .expect("spawn hang probe child");
            (j, child)
        })
        .collect();
    let t0 = Instant::now();
    let mut finished = vec![None::<bool>; kids.len()];
    while t0.elapsed() < Duration::from_secs(secs) && finished.iter().any(|f| f.is_none()) {
        for (slot, (_, k)) in kids.iter_mut().enumerate() {
            if finished[slot].is_none() {
                if let Ok(Some(st)) = k.try_wait() {
                    finished[slot] = Some(st.success());
                }
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let mut hangs = 0;
    println!("\n=== known hang probes (watchdog {secs}s; C returns after maxeval evals on all of these) ===");
    for (slot, (j, k)) in kids.iter_mut().enumerate() {
        let i = *j % HANG_CASES.len();
        let engine = if *j >= HANG_CASES.len() { "fast" } else { "reference" };
        let (obj, n, alg, scaled, asym, me, bo) = HANG_CASES[i];
        let state = match finished[slot] {
            Some(true) => "terminates",
            Some(false) => {
                hangs += 1;
                "CRASHED"
            }
            None => {
                let _ = k.kill();
                let _ = k.wait();
                hangs += 1;
                "HANGS"
            }
        };
        println!("  case {i} [{engine}]: {obj} n={n} alg={alg} scaled={scaled} asym={asym} maxeval={me} bounds_override={bo:?} -> {state}");
    }
    println!("  {hangs}/{} runs hang or misbehave (must be 0: C returns after maxeval evaluations on all of them)", 2 * HANG_CASES.len());
    assert_eq!(hangs, 0, "{hangs} of {} runs do not terminate / return the wrong count", 2 * HANG_CASES.len());
}
