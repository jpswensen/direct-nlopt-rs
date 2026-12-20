#![cfg(feature = "nlopt-compare")]
#![allow(dead_code, clippy::too_many_arguments)]

//! Differential tests of the C FFI layer: `direct_nlopt::ffi::direct_nlopt_optimize` against
//! NLopt's C `direct_optimize()`, called with the *same* `extern "C"` objective and a fresh
//! context per side.
//!
//! These cover what the pure-objective sweep (`test_differential_gablonsky`) cannot:
//!  * `force_stop` raised by the objective at call `k` (`int *` polled like C),
//!  * `start` / `maxtime` (expired deadline; deadline crossed by a sleeping objective),
//!  * the exact return code and output-writing rules of every error path
//!    (`-1`, `-101`, `-4` at initialisation, `-6` from `dirdoubleinsert_`),
//!  * C's `numfunc` semantics of `nfev` after a stop (not exported by C; checked on a 1-D
//!    problem where every division costs exactly two evaluations).
//!
//! Compared bitwise: return code, `x`, `minf` (including "left untouched" sentinels), the number
//! of objective calls, and the order-sensitive digest of every `(x, f)` the objective saw.
//!
//! Every scenario is also run through the `Direct` API with each `Engine` (the FFI is a thin
//! wrapper over it: same options, `stop_probe` on the caller's `int *force_stop`, `start`/`maxtime`
//! on the `direct_nlopt_seconds()` clock), and compared with C. The FFI functions themselves use
//! the library's default engine.
//!
//! Stop at call 1 is excluded: C then reads an uninitialised `minpos` (undefined behaviour).
//!
//! Run: cargo test --release --features nlopt-compare --test test_differential_gablonsky_ffi

mod eval_trace;
mod nlopt_ffi;

use std::cell::Cell;
use std::os::raw::{c_double, c_int, c_void};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use direct_nlopt::direct::Direct;
use direct_nlopt::ffi::{direct_nlopt_optimize_full, direct_nlopt_seconds, DirectResultC};
use direct_nlopt::types::{DirectAlgorithm, DirectOptions, Engine};
use direct_nlopt::DirectError;
use eval_trace::{compare, objectives, record_raw, snapshot, Outcome, SharedTrace, Trace};
use nlopt_ffi::{nlopt_seconds, DirectAlgorithmC, DirectObjectiveFuncC};

extern "C" {
    #[allow(clashing_extern_declarations)]
    #[link_name = "direct_optimize"]
    fn direct_optimize_raw(
        f: DirectObjectiveFuncC,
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
        algorithm: c_int,
    ) -> c_int;
}

/// Objective context shared by both sides (one fresh instance per run).
struct Ctx {
    f: fn(&[f64]) -> f64,
    trace: SharedTrace,
    calls: Cell<usize>,
    stop_flag: *mut c_int,
    /// Raise `*stop_flag` during this call (1-based, 0 = never).
    stop_at: usize,
    /// Sleep during this call (1-based, 0 = never).
    sleep_at: usize,
    sleep: Duration,
}

extern "C" fn cb(n: c_int, x: *const c_double, _undef: *mut c_int, data: *mut c_void) -> c_double {
    let c = unsafe { &*(data as *const Ctx) };
    let xs = unsafe { std::slice::from_raw_parts(x, n as usize) };
    let k = c.calls.get() + 1;
    c.calls.set(k);
    let v = (c.f)(xs);
    record_raw(&c.trace, xs, v);
    if k == c.stop_at {
        unsafe { *c.stop_flag = 1 };
    }
    if k == c.sleep_at {
        std::thread::sleep(c.sleep);
    }
    v
}

#[derive(Clone)]
struct Sc {
    name: String,
    n: usize,
    lb: Vec<f64>,
    ub: Vec<f64>,
    f: fn(&[f64]) -> f64,
    orig: bool,
    maxf: i32,
    maxt: i32,
    eps: f64,
    stop_at: usize,
    sleep_at: usize,
    sleep_ms: u64,
    maxtime: f64,
    /// `start = seconds() - start_ago`.
    start_ago: f64,
    /// Dimension passed to the optimiser (differs from `n` only for the `-101` scenario).
    dimension: c_int,
}

impl Sc {
    fn new(name: &str, n: usize, f: fn(&[f64]) -> f64) -> Sc {
        Sc {
            name: name.to_string(),
            n,
            lb: vec![-5.0; n],
            ub: vec![5.0; n],
            f,
            orig: false,
            maxf: 3000,
            maxt: -1,
            eps: 1e-4,
            stop_at: 0,
            sleep_at: 0,
            sleep_ms: 0,
            maxtime: 0.0,
            start_ago: 0.0,
            dimension: n as c_int,
        }
    }
    fn label(&self) -> String {
        format!(
            "{} n={} {} maxf={} maxt={} stop_at={} sleep_at={} maxtime={} ago={}",
            self.name,
            self.n,
            if self.orig { "ORIG" } else { "L" },
            self.maxf,
            self.maxt,
            self.stop_at,
            self.sleep_at,
            self.maxtime,
            self.start_ago
        )
    }
}

const X0: f64 = 7.0;
const MINF0: f64 = 9.0;

struct Run {
    outcome: Outcome,
    /// `nfev` reported by the Rust side (None for C, which does not export `numfunc`).
    nfev: Option<c_int>,
}

/// Which implementation a scenario runs on.
#[derive(Clone, Copy, Debug)]
enum Side {
    /// NLopt's C `direct_optimize`.
    C,
    /// `direct_nlopt_optimize_full` (library default engine).
    Ffi,
    /// The `Direct` API with an explicit engine, mapping results like the FFI does.
    Direct(Engine),
}

fn run(sc: &Sc, side: Side) -> Run {
    let trace: SharedTrace = Arc::new(Mutex::new(Trace::new()));
    let mut force_stop: c_int = 0;
    let ctx = Ctx {
        f: sc.f,
        trace: Arc::clone(&trace),
        calls: Cell::new(0),
        stop_flag: &mut force_stop,
        stop_at: sc.stop_at,
        sleep_at: sc.sleep_at,
        sleep: Duration::from_millis(sc.sleep_ms),
    };
    let mut x = vec![X0; sc.n.max(1)];
    let mut minf = MINF0;
    let algorithm = (if sc.orig { DirectAlgorithmC::DIRECT_ORIGINAL } else { DirectAlgorithmC::DIRECT_GABLONSKY }) as c_int;
    let data = &ctx as *const Ctx as *mut c_void;
    let (rc, nfev) = unsafe {
        if let Side::Direct(engine) = side {
            let rc = run_direct(sc, engine, data, &mut force_stop, &mut x, &mut minf);
            (rc, None)
        } else if matches!(side, Side::Ffi) {
            let start = direct_nlopt_seconds() - sc.start_ago;
            let r: DirectResultC = direct_nlopt_optimize_full(
                Some(cb),
                data,
                sc.dimension,
                sc.lb.as_ptr(),
                sc.ub.as_ptr(),
                x.as_mut_ptr(),
                &mut minf,
                sc.maxf,
                sc.maxt,
                start,
                sc.maxtime,
                sc.eps,
                0.0,
                0.0,
                -1.0,
                &mut force_stop,
                f64::NEG_INFINITY,
                0.0,
                algorithm,
            );
            (r.return_code, Some(r.nfev))
        } else {
            let start = nlopt_seconds() - sc.start_ago;
            let rc = direct_optimize_raw(
                cb,
                data,
                sc.dimension,
                sc.lb.as_ptr(),
                sc.ub.as_ptr(),
                x.as_mut_ptr(),
                &mut minf,
                sc.maxf,
                sc.maxt,
                start,
                sc.maxtime,
                sc.eps,
                0.0,
                0.0,
                -1.0,
                &mut force_stop,
                f64::NEG_INFINITY,
                0.0,
                std::ptr::null_mut(),
                algorithm,
            );
            (rc, None)
        }
    };
    let t = snapshot(&trace);
    // nfev compared bitwise only through `calls` (C exports no numfunc): use calls for both.
    Run { outcome: Outcome::new(&x, minf, t.calls as i64, rc, t), nfev }
}

/// The FFI's `run()` expressed on the `Direct` API with an explicit engine: same option mapping,
/// `stop_probe` on the caller's flag, `start`/`maxtime` on the `direct_nlopt_seconds()` clock;
/// outputs are written exactly when the FFI writes them. Returns the return code.
unsafe fn run_direct(
    sc: &Sc,
    engine: Engine,
    data: *mut c_void,
    force_stop: *mut c_int,
    x: &mut [f64],
    minf: &mut f64,
) -> c_int {
    if sc.dimension < 1 {
        return -101;
    }
    let bounds: Vec<(f64, f64)> = sc.lb.iter().zip(sc.ub.iter()).map(|(&l, &u)| (l, u)).collect();
    let options = DirectOptions {
        max_feval: if sc.maxf > 0 { sc.maxf as usize } else { 0 },
        max_iter: if sc.maxt > 0 { sc.maxt as usize } else { 0 },
        max_time: if sc.maxtime > 0.0 { sc.maxtime } else { 0.0 },
        magic_eps: sc.eps,
        magic_eps_abs: 0.0,
        volume_reltol: 0.0,
        sigma_reltol: -1.0,
        fglobal: f64::NEG_INFINITY,
        fglobal_reltol: 0.0,
        algorithm: if sc.orig { DirectAlgorithm::GablonskyOriginal } else { DirectAlgorithm::GablonskyLocallyBiased },
        parallel: false,
        parallel_batch: false,
        engine,
        ..Default::default()
    };
    let data_addr = data as usize;
    let objective = move |xs: &[f64]| -> f64 {
        let mut undef: c_int = 0;
        let v = cb(xs.len() as c_int, xs.as_ptr(), &mut undef, data_addr as *mut c_void);
        if undef != 0 {
            f64::NAN
        } else {
            v
        }
    };
    let mut solver = match Direct::new(objective, &bounds, options) {
        Ok(s) => s,
        Err(DirectError::InvalidBounds { .. }) => return -1,
        Err(DirectError::MaxFevalTooBig(_)) => return -2,
        Err(DirectError::OutOfMemory) => return -100,
        Err(e) => panic!("unexpected construction error {e}"),
    };
    let fs = force_stop as usize;
    solver.stop_probe = Some(Arc::new(move || std::ptr::read_volatile(fs as *const c_int) != 0));
    solver.start_seconds = Some(direct_nlopt_seconds() - sc.start_ago);
    match solver.minimize(None) {
        Ok(r) => {
            x.copy_from_slice(&r.x);
            *minf = r.fun;
            r.return_code as c_int
        }
        Err(DirectError::InvalidBounds { .. }) => -1,
        Err(DirectError::MaxFevalTooBig(_)) => -2,
        Err(DirectError::OutOfMemory) => -100,
        Err(e) => panic!("unexpected error {e}"),
    }
}

/// Run C, the FFI and both `Direct` engines; panic with a full description on any difference
/// from C. Returns (C, FFI).
fn check(sc: &Sc) -> (Run, Run) {
    let c = run(sc, Side::C);
    let r = run(sc, Side::Ffi);
    if let Some(msg) = compare(&c.outcome, &r.outcome) {
        panic!("FFI differs from C for [{}]: {}", sc.label(), msg);
    }
    for engine in [Engine::Reference, Engine::Fast] {
        let d = run(sc, Side::Direct(engine));
        if let Some(msg) = compare(&c.outcome, &d.outcome) {
            panic!("Direct({engine:?}) differs from C for [{}]: {}", sc.label(), msg);
        }
    }
    (c, r)
}

fn sphere_shift(x: &[f64]) -> f64 {
    objectives::sphere_shift(x)
}

// ─────────────────────────────────────────────────────────────────────────────
// force_stop raised by the objective at call k
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn ffi_force_stop_at_call_k_matches_c() {
    let mut checked = 0;
    for &orig in &[false, true] {
        for &n in &[1usize, 2, 3, 6] {
            for &fname in &["sphere_shift", "rosenbrock", "plateau"] {
                let mut ks: Vec<usize> = (2..=40).collect();
                ks.extend([53, 77, 101, 150, 301, 555]);
                for k in ks {
                    let mut sc = Sc::new(fname, n, objectives::by_name(fname));
                    sc.orig = orig;
                    sc.stop_at = k;
                    let (c, r) = check(&sc);
                    // The run stops at once: no objective call after the flag was raised
                    // (unless the run ended earlier for another reason).
                    if c.outcome.rc == -102 {
                        assert_eq!(c.outcome.calls as usize, k, "[{}] calls after the stop", sc.label());
                        assert_eq!(r.outcome.calls as usize, k);
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 1000);
}

/// `nfev` after a force stop is C's `numfunc`: the evaluations of completed divisions only.
/// 1-D: initialisation costs 3 calls, every division 2.
#[test]
fn ffi_nfev_after_force_stop_is_numfunc() {
    for &orig in &[false, true] {
        for k in 2..=60usize {
            let mut sc = Sc::new("sphere_shift", 1, sphere_shift);
            sc.orig = orig;
            sc.stop_at = k;
            let (_c, r) = check(&sc);
            let expected = if k <= 3 { k } else { 3 + 2 * ((k - 4) / 2) };
            assert_eq!(r.nfev, Some(expected as c_int), "nfev after stop at call {} ({})", k, sc.label());
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// start / maxtime
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn ffi_expired_deadline_matches_c() {
    for &orig in &[false, true] {
        for &n in &[1usize, 2, 5, 12] {
            let mut sc = Sc::new("sphere_shift", n, sphere_shift);
            sc.orig = orig;
            sc.maxtime = 1.0;
            sc.start_ago = 10.0; // the budget ran out before the call
            let (c, _r) = check(&sc);
            assert_eq!(c.outcome.rc, 6, "[{}]", sc.label());
            assert_eq!(c.outcome.calls, 1, "C checks the clock right after the centre evaluation");
        }
    }
}

#[test]
fn ffi_deadline_crossed_by_sleeping_objective_matches_c() {
    for &orig in &[false, true] {
        for &n in &[1usize, 3] {
            for &sleep_at in &[1usize, 2, 3, 5, 9] {
                let mut sc = Sc::new("sphere_shift", n, sphere_shift);
                sc.orig = orig;
                sc.sleep_at = sleep_at;
                sc.sleep_ms = 100;
                sc.maxtime = 0.06;
                let (c, _r) = check(&sc);
                assert_eq!(c.outcome.rc, 6, "[{}] must stop on maxtime", sc.label());
            }
        }
    }
}

#[test]
fn ffi_unreached_deadline_is_ignored() {
    for &orig in &[false, true] {
        let mut sc = Sc::new("rosenbrock", 3, objectives::by_name("rosenbrock"));
        sc.orig = orig;
        sc.maxtime = 1.0e6;
        let (c, _r) = check(&sc);
        assert_ne!(c.outcome.rc, 6);
        let mut unlimited = sc.clone();
        unlimited.maxtime = 0.0;
        let (u, _) = check(&unlimited);
        assert_eq!(c.outcome.hash, u.outcome.hash);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Error codes and output-writing rules
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn ffi_invalid_bounds_and_arguments_match_c() {
    // -1: some ub[i] <= lb[i]; neither x nor minf is written
    for &(l, u) in &[(1.0, 1.0), (2.0, -2.0), (0.0, -1e-300)] {
        let mut sc = Sc::new("sphere_shift", 2, sphere_shift);
        sc.lb = vec![-1.0, l];
        sc.ub = vec![1.0, u];
        let (c, r) = check(&sc);
        assert_eq!(c.outcome.rc, -1);
        assert_eq!(c.outcome.calls, 0);
        assert_eq!(r.outcome.x_bits, vec![X0.to_bits(); 2]);
        assert_eq!(r.outcome.f_bits, MINF0.to_bits());
    }
    // -101: dimension < 1
    for &d in &[0, -3] {
        let mut sc = Sc::new("sphere_shift", 1, sphere_shift);
        sc.dimension = d;
        let (c, _r) = check(&sc);
        assert_eq!(c.outcome.rc, -101);
    }
}

fn expect_rc(mut sc: Sc, rc: i32) {
    let label = sc.label();
    let (c, _r) = check(&sc);
    assert_eq!(c.outcome.rc, rc, "scenario [{}] no longer exercises rc {}", label, rc);
    sc.name.clear();
}

/// `-4` at initialisation: `2n + 1` slots do not fit into `MAXFUNC = maxf + 1000 + maxf/2`.
/// C returns the scratch `x` (the last point handed to the objective) and does not write `minf`
/// via the normal path; both sides must agree bit for bit.
#[test]
fn ffi_init_sample_points_failure_matches_c() {
    for &orig in &[false, true] {
        let mut sc = Sc::new("sphere_shift", 600, sphere_shift);
        sc.orig = orig;
        sc.maxf = 100;
        expect_rc(sc, -4);
    }
}

/// `-4` exits inside the main loop (rectangle storage exhausted), found by tiny budgets.
#[test]
fn ffi_capacity_exits_in_main_loop_match_c() {
    let mut seen = std::collections::BTreeMap::new();
    for &orig in &[false, true] {
        for &n in &[1usize, 2, 3, 4] {
            for &fname in &["sphere_shift", "sphere0", "plateau", "constant", "rosenbrock"] {
                for &maxf in &[1, 3, 5, 7, 9, 20, 50, 200, 1000, 3000] {
                    for &maxt in &[-1i32, 3, 40] {
                        let mut sc = Sc::new(fname, n, objectives::by_name(fname));
                        sc.orig = orig;
                        sc.maxf = maxf;
                        sc.maxt = maxt;
                        let (c, _r) = check(&sc);
                        *seen.entry(c.outcome.rc).or_insert(0usize) += 1;
                    }
                }
            }
        }
    }
    println!("return codes exercised: {:?}", seen);
    assert!(seen.get(&-4).copied().unwrap_or(0) > 0, "no scenario reached rc -4: {:?}", seen);
}

/// `dirdoubleinsert_` overflowing `MAXDIV` (DIRECT_ORIGINAL on a 2-D sphere) is `-6` with C's
/// scratch `x`, not an error.
#[test]
fn ffi_double_insert_overflow_matches_c() {
    let mut hit = 0;
    for &fname in &["sphere0", "sphere_shift"] {
        for &maxf in &[5000, 20_000, 50_000, 100_000] {
            let mut sc = Sc::new(fname, 2, objectives::by_name(fname));
            sc.orig = true;
            sc.maxf = maxf;
            let (c, r) = check(&sc);
            if c.outcome.rc == -6 {
                hit += 1;
                assert_eq!(r.outcome.rc, -6);
            }
        }
    }
    assert!(hit > 0, "no DIRECT_ORIGINAL 2-D sphere configuration reached the MAXDIV exit");
}
