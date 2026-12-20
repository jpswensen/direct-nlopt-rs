#![cfg(feature = "nlopt-compare")]
#![allow(dead_code, clippy::too_many_arguments)]

//! Differential tests: NLopt C `direct_optimize()` (Gablonsky translation) vs the Rust
//! `Direct` backend (serial reference path).
//!
//! Every configuration is run on both sides with the *same* objective code. The comparison is
//! bitwise and covers: returned x, returned minf, evaluation count, return code, the number of
//! objective calls, and an order-sensitive FNV-1a digest of every (x, f) the objective saw
//! (`eval_trace`). Two runs are a "match" iff `eval_trace::compare` reports no difference.
//!
//! Return-code space: both sides use NLopt's raw `direct_return_code` values (1 = maxfeval,
//! 2 = maxiter, 3 = fglobal, 4 = vol, 5 = sigma, 6 = maxtime, -1..-6 = errors, -102 = forced
//! stop). The C evaluation count is the number of objective calls (`direct_optimize` does not
//! export `numfunc`); Rust reports `DirectResult::nfev`.
//!
//! ## Ratchets
//!
//! The serial Gablonsky path is bit-identical to C on every configuration of every suite, so
//! each ratchet sits at its suite total (`BASELINE_* == *_COUNT`): any mismatch fails the test
//! and prints a compact worklist (first differing field plus the defect tag below).
//!
//! History: Phase 0 recorded 1364/1500, 5406/6000 and 950/960 matches; Phase 1 fixed the
//! defects below and raised the ratchets to the totals.
//!
//! Defect tags used to classify a mismatch (all fixed in Phase 1; kept for triage):
//!  * F1  fglobal known + reltol 0: C stops when `minf <= fglobal`
//!  * F2  `max_iter` unset: C caps iterations at `MAXFUNC/5`
//!  * F3  `max_feval <= 0`: C uses a 100000-evaluation budget
//!  * F4  storage capacity: all `MAXFUNC` slots are usable
//!  * F5  C error exits (-4/-6) are results with scratch x, not `Err`
//!  * F6  nfev after force stop / maxtime is C's `numfunc`
//!  * F9  unflagged NaN/Inf objective values (not exercised here: the C callback flags them
//!        the way NLopt's `f_direct` does; the FFI/API treat non-finite as infeasible, which
//!        raw `direct_optimize` does not)
//!  * F10 `maxdeep` sizing when `max_iter` is set (`maxt + 1000`)
//!  * ?   untriaged: investigate
//!
//! Run:
//!   cargo test --release --features nlopt-compare --test test_differential_gablonsky
//!   cargo test --release --features nlopt-compare --test test_differential_gablonsky -- --ignored --nocapture

mod eval_trace;
mod gablonsky_fuzz;
mod nlopt_ffi;

use std::collections::BTreeMap;
use std::os::raw::{c_double, c_int, c_void};
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex};

use direct_nlopt::direct::Direct;
use direct_nlopt::error::DirectError;
use direct_nlopt::types::{DirectAlgorithm, DirectOptions, Engine};
use eval_trace::{compare, objectives, record, record_raw, snapshot, Outcome, SharedTrace, Trace};
use gablonsky_fuzz::{gen_configs, Cfg, ObjFn};
use nlopt_ffi::{DirectAlgorithmC, DirectObjectiveFuncC};

// ─────────────────────────────────────────────────────────────────────────────
// Ratchets (= suite totals: every configuration must match C bitwise)
// ─────────────────────────────────────────────────────────────────────────────

/// Quick suite: number of configs and today's matching count.
const QUICK_COUNT: usize = 1500;
const BASELINE_QUICK: usize = 1500;
/// Full suite (`--ignored`).
const FULL_COUNT: usize = 6000;
const BASELINE_FULL: usize = 6000;
/// Shared-objective sweep (eval_trace::objectives::ALL).
const BASELINE_SHARED: usize = 960; // 12 objectives x 5 dims x 2 variants x 4 budgets x 2 eps

const _: () = assert!(BASELINE_QUICK == QUICK_COUNT && BASELINE_FULL == FULL_COUNT);

// ─────────────────────────────────────────────────────────────────────────────
// C binding with a plain int return (rc may be -6, which is not a direct_return_code name)
// ─────────────────────────────────────────────────────────────────────────────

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
        algorithm: DirectAlgorithmC,
    ) -> c_int;
}

// ─────────────────────────────────────────────────────────────────────────────
// Runners
// ─────────────────────────────────────────────────────────────────────────────

struct CData {
    f: ObjFn,
    trace: SharedTrace,
}

extern "C" fn c_objective(n: c_int, x: *const c_double, undef: *mut c_int, data: *mut c_void) -> c_double {
    let d = unsafe { &*(data as *const CData) };
    let xs = unsafe { std::slice::from_raw_parts(x, n as usize) };
    let (f, flag) = (d.f)(xs);
    let bad = flag || !f.is_finite();
    if bad {
        unsafe { *undef = 1 };
    }
    record_raw(&d.trace, xs, if flag { f64::NAN } else { f });
    f
}

fn run_c(cfg: &Cfg) -> Outcome {
    let trace: SharedTrace = Arc::new(Mutex::new(Trace::new()));
    let data = CData { f: cfg.f, trace: Arc::clone(&trace) };
    let mut x = vec![0.0f64; cfg.n];
    let mut minf = 0.0f64;
    let mut force_stop: c_int = 0;
    let rc = unsafe {
        direct_optimize_raw(
            c_objective,
            &data as *const CData as *mut c_void,
            cfg.n as c_int,
            cfg.lb.as_ptr(),
            cfg.ub.as_ptr(),
            x.as_mut_ptr(),
            &mut minf,
            cfg.maxf,
            cfg.maxt,
            0.0,
            0.0,
            cfg.eps,
            cfg.epsabs,
            cfg.vol,
            cfg.sig,
            &mut force_stop,
            cfg.fglobal,
            cfg.fgrel,
            std::ptr::null_mut(),
            if cfg.orig { DirectAlgorithmC::DIRECT_ORIGINAL } else { DirectAlgorithmC::DIRECT_GABLONSKY },
        )
    };
    let t = snapshot(&trace);
    Outcome::new(&x, minf, t.calls as i64, rc, t)
}

const RC_PANIC: i32 = i32::MIN;

fn run_rust(cfg: &Cfg, engine: Engine) -> (Outcome, bool) {
    let fp = cfg.f;
    let (closure, trace) = record(move |x: &[f64]| {
        let (f, flag) = fp(x);
        if flag {
            f64::NAN
        } else {
            f
        }
    });
    let opts = DirectOptions {
        max_feval: if cfg.maxf > 0 { cfg.maxf as usize } else { 0 },
        max_iter: if cfg.maxt > 0 { cfg.maxt as usize } else { 0 },
        magic_eps: cfg.eps,
        magic_eps_abs: cfg.epsabs,
        volume_reltol: cfg.vol,
        sigma_reltol: cfg.sig,
        fglobal: cfg.fglobal,
        fglobal_reltol: cfg.fgrel,
        algorithm: if cfg.orig { DirectAlgorithm::GablonskyOriginal } else { DirectAlgorithm::GablonskyLocallyBiased },
        parallel: false,
        engine,
        ..Default::default()
    };
    let bounds: Vec<(f64, f64)> = cfg.lb.iter().cloned().zip(cfg.ub.iter().cloned()).collect();
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let mut s = Direct::new(closure, &bounds, opts)?;
        s.minimize(None)
    }));
    let zeros = vec![0.0f64; cfg.n];
    match res {
        Ok(Ok(r)) => {
            let t = snapshot(&trace);
            (Outcome::new(&r.x, r.fun, r.nfev as i64, r.return_code as i32, t), false)
        }
        Ok(Err(e)) => {
            let rc = match &e {
                DirectError::InvalidBounds { .. } => -1,
                DirectError::MaxFevalTooBig(_) => -2,
                DirectError::InitFailed(_) => -3,
                DirectError::SamplePointsFailed(_) => -4,
                DirectError::SampleFailed(_) => -5,
                DirectError::DirectCode(c, _) => *c,
                DirectError::OutOfMemory => -100,
                DirectError::InvalidArgs(_) => -101,
                DirectError::ForcedStop => -102,
            };
            let t = snapshot(&trace);
            // `Err` writes neither x nor minf: the caller's initial values stay.
            (Outcome::new(&zeros, 0.0, t.calls as i64, rc, t), true)
        }
        Err(_) => {
            let t = snapshot(&trace);
            (Outcome::new(&zeros, 0.0, -1, RC_PANIC, t), true)
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Classification
// ─────────────────────────────────────────────────────────────────────────────

fn first_diff(c: &Outcome, r: &Outcome) -> &'static str {
    if c.rc != r.rc {
        "rc"
    } else if c.calls != r.calls {
        "calls"
    } else if c.nfev != r.nfev {
        "nfev"
    } else if c.hash != r.hash {
        "trace"
    } else if c.f_bits != r.f_bits {
        "minf"
    } else if c.x_bits != r.x_bits {
        "x"
    } else {
        "-"
    }
}

fn tags(cfg: &Cfg, c: &Outcome, r: &Outcome, rust_err: bool) -> String {
    let mut t: Vec<&str> = Vec::new();
    if r.rc == RC_PANIC {
        return "PANIC".to_string();
    }
    let known_fglobal = cfg.fglobal.is_finite();
    if known_fglobal && cfg.fgrel == 0.0 && c.rc == 3 && r.rc != 3 {
        t.push("F1");
    }
    if cfg.maxf <= 0 {
        t.push("F3");
    }
    if rust_err && c.rc < 0 && c.rc != -1 {
        t.push("F5");
        if c.rc == -4 && r.rc == -4 && c.calls != r.calls {
            t.push("F4");
        }
    }
    if c.rc == 2 && r.rc != 2 && cfg.maxt <= 0 {
        t.push("F2");
    }
    if t.is_empty() && cfg.maxt > 0 && c.rc != r.rc {
        t.push("F10?");
    }
    if t.is_empty() {
        "?".to_string()
    } else {
        t.join("+")
    }
}

/// FNV-1a digest over every outcome field of every config (C and Rust separately). Used to
/// confirm bit-identical results across build configurations (e.g. with/without
/// `-C target-cpu=native`).
fn fnv_u64(h: &mut u64, v: u64) {
    for b in v.to_le_bytes() {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn digest_outcome(h: &mut u64, o: &Outcome) {
    for &b in &o.x_bits {
        fnv_u64(h, b);
    }
    fnv_u64(h, o.f_bits);
    fnv_u64(h, o.nfev as u64);
    fnv_u64(h, o.rc as u32 as u64);
    fnv_u64(h, o.calls);
    fnv_u64(h, o.hash);
}

struct Report {
    total: usize,
    matches: usize,
    c_digest: u64,
    rust_digest: u64,
    /// Slowest configs: (seconds C, seconds Rust, description).
    slowest: Vec<(f64, f64, String)>,
    by_tag: BTreeMap<String, usize>,
    worklist: Vec<String>,
}

/// Both Rust engines are compared against the same C outcome of every configuration.
const ENGINES: [Engine; 2] = [Engine::Reference, Engine::Fast];

fn run_suite(cfgs: &[Cfg]) -> Vec<(Engine, Report)> {
    let fresh = || Report { total: cfgs.len(), matches: 0, c_digest: 0xcbf2_9ce4_8422_2325, rust_digest: 0xcbf2_9ce4_8422_2325, slowest: Vec::new(), by_tag: BTreeMap::new(), worklist: Vec::new() };
    let mut reps: Vec<Report> = ENGINES.iter().map(|_| fresh()).collect();
    for cfg in cfgs {
        let t0 = std::time::Instant::now();
        let c = run_c(cfg);
        let tc = t0.elapsed().as_secs_f64();
        for (rep, &engine) in reps.iter_mut().zip(ENGINES.iter()) {
            let t1 = std::time::Instant::now();
            let (r, rust_err) = run_rust(cfg, engine);
            let tr = t1.elapsed().as_secs_f64();
            digest_outcome(&mut rep.c_digest, &c);
            digest_outcome(&mut rep.rust_digest, &r);
            rep.slowest.push((tc, tr, cfg.short()));
            rep.slowest.sort_by(|a, b| (b.0 + b.1).partial_cmp(&(a.0 + a.1)).unwrap());
            rep.slowest.truncate(3);
            match compare(&c, &r) {
                None => rep.matches += 1,
                Some(msg) => {
                    let tag = tags(cfg, &c, &r, rust_err);
                    *rep.by_tag.entry(tag.clone()).or_insert(0) += 1;
                    rep.worklist.push(format!(
                        "  {}  first={} tag={}  [{}]",
                        cfg.short(),
                        first_diff(&c, &r),
                        tag,
                        msg
                    ));
                }
            }
        }
    }
    ENGINES.iter().copied().zip(reps).collect()
}

fn print_report(name: &str, rep: &Report, baseline: usize, max_lines: usize) {
    println!(
        "[{}] total={} matches={} mismatches={} baseline={}",
        name,
        rep.total,
        rep.matches,
        rep.total - rep.matches,
        baseline
    );
    println!("[{}] digest C={:016x} Rust={:016x}", name, rep.c_digest, rep.rust_digest);
    for (tc, tr, d) in &rep.slowest {
        println!("[{}] slow: C {:.2}s Rust {:.2}s  {}", name, tc, tr, d);
    }
    let tags: Vec<String> = rep.by_tag.iter().map(|(k, v)| format!("{}={}", k, v)).collect();
    println!("[{}] mismatches by tag: {}", name, tags.join(" "));
    for l in rep.worklist.iter().take(max_lines) {
        let l = if l.len() > 420 { format!("{}…", &l[..420]) } else { l.clone() };
        println!("{}", l);
    }
    if rep.worklist.len() > max_lines {
        println!("  … {} more (run with --nocapture for the first {})", rep.worklist.len() - max_lines, max_lines);
    }
}

/// Print every engine's report and require 100% (the ratchet) for each; the two Rust engines must
/// also have identical digests (they match the same C outcomes).
fn check_reports(name: &str, reps: &[(Engine, Report)], baseline: usize, max_lines: usize, t0: std::time::Instant) {
    for (engine, rep) in reps {
        assert_eq!(rep.total, baseline, "suite size changed: update the ratchet");
        print_report(&format!("{name}/{engine:?}"), rep, baseline, max_lines);
    }
    println!("[{name}] {:.2}s", t0.elapsed().as_secs_f64());
    for (engine, rep) in reps {
        assert!(
            rep.matches >= baseline,
            "REGRESSION: {name} suite, engine {engine:?}: matches {} < baseline {} (every configuration must match C)",
            rep.matches,
            baseline
        );
    }
    let digests: Vec<u64> = reps.iter().map(|(_, r)| r.rust_digest).collect();
    assert!(digests.windows(2).all(|w| w[0] == w[1]), "engine digests differ: {digests:x?}");
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn differential_gablonsky_quick() {
    let cfgs = gen_configs(0x9E37_79B9_7F4A_7C15, QUICK_COUNT, false);
    let t0 = std::time::Instant::now();
    let reps = run_suite(&cfgs);
    check_reports("quick", &reps, BASELINE_QUICK, 60, t0);
}

#[test]
#[ignore = "full differential suite (minutes); run with --ignored"]
fn differential_gablonsky_full() {
    let cfgs = gen_configs(0xD1B5_4A32_D192_ED03, FULL_COUNT, true);
    let t0 = std::time::Instant::now();
    let reps = run_suite(&cfgs);
    check_reports("full", &reps, BASELINE_FULL, 200, t0);
}

/// Every shared objective (`eval_trace::objectives::ALL`) on symmetric boxes, both variants.
#[test]
fn differential_gablonsky_shared_objectives() {
    // Adapt the shared plain objectives to the (value, flag) shape through fn pointers kept in a
    // static table (fn items cannot capture, so one thin wrapper per name).
    fn w<const I: usize>(x: &[f64]) -> (f64, bool) {
        (objectives::by_name(objectives::ALL[I])(x), false)
    }
    let table: [ObjFn; 12] = [w::<0>, w::<1>, w::<2>, w::<3>, w::<4>, w::<5>, w::<6>, w::<7>, w::<8>, w::<9>, w::<10>, w::<11>];
    assert_eq!(objectives::ALL.len(), table.len(), "update the wrapper table");
    let mut cfgs = Vec::new();
    let mut id = 0;
    for (oi, name) in objectives::ALL.iter().enumerate() {
        for &n in &[1usize, 2, 3, 5, 8] {
            for &orig in &[false, true] {
                for &maxf in &[7i32, 20, 300, 1000] {
                    for &eps in &[0.0, 1e-4] {
                        cfgs.push(Cfg {
                            id,
                            n,
                            orig,
                            f: table[oi],
                            name: name.to_string(),
                            lb: vec![-5.0; n],
                            ub: vec![5.0; n],
                            maxf,
                            maxt: -1,
                            eps,
                            epsabs: 0.0,
                            vol: 0.0,
                            sig: -1.0,
                            fglobal: f64::NEG_INFINITY,
                            fgrel: 0.0,
                        });
                        id += 1;
                    }
                }
            }
        }
    }
    assert_eq!(BASELINE_SHARED, cfgs.len(), "suite size changed: update the ratchet");
    let t0 = std::time::Instant::now();
    let reps = run_suite(&cfgs);
    check_reports("shared", &reps, BASELINE_SHARED, 60, t0);
}

/// Signed zeros and negative values feeding `fmax` (`MAX(f, fmax)` in `dirsamplef_`), the MIN fold
/// of `dirreplaceinf_`, `MAX(fmax + 1, f)`, the `dirdivide_` weights and Jones' epsilon update
/// (`MAX(fabs(minf) * 1e-4, epsfix)`), next to a hidden constraint so that flagged points are
/// re-valued. C's `MIN`/`MAX` are `a < b ? a : b` / `a > b ? a : b`: with `+0.0` / `-0.0` or a NaN
/// operand they return `b`, which `f64::min` / `f64::max` need not.
#[test]
fn differential_gablonsky_signed_zeros_and_hidden_constraints() {
    fn hole(x: &[f64]) -> bool {
        x.iter().sum::<f64>() > 0.9 * x.len() as f64 * 0.5 + 0.4
    }
    // exactly +0.0 / -0.0, plus a few positive values
    fn zeros(x: &[f64]) -> (f64, bool) {
        if hole(x) {
            return (f64::NAN, true);
        }
        let cell: i64 = x.iter().map(|v| (v * 6.0).floor() as i64).sum();
        match cell.rem_euclid(5) {
            0 | 2 => (0.0, false),
            1 | 3 => (-0.0, false),
            _ => (1.0 + (cell.rem_euclid(3) as f64), false),
        }
    }
    // negative values and zeros of both signs: fmax moves from -1 over -0.0 to +0.0
    fn negatives(x: &[f64]) -> (f64, bool) {
        if hole(x) {
            return (f64::INFINITY, true);
        }
        let cell: i64 = x.iter().map(|v| (v * 5.0).floor() as i64).sum();
        match cell.rem_euclid(6) {
            0 => (-1.0, false),
            1 | 4 => (-0.0, false),
            2 | 5 => (0.0, false),
            _ => (-3.0, false),
        }
    }
    // one constant negative value: fmax + 1 is +0.0
    fn minus_one(x: &[f64]) -> (f64, bool) {
        if hole(x) {
            (f64::NAN, true)
        } else {
            (-1.0, false)
        }
    }
    let objs: [(&str, ObjFn); 3] = [("zeros_hole", zeros), ("negatives_hole", negatives), ("minus_one_hole", minus_one)];
    let mut cfgs = Vec::new();
    for (name, f) in objs {
        for &orig in &[false, true] {
            for &n in &[2usize, 3, 4] {
                for &maxf in &[300i32, 1500] {
                    // eps < 0 selects Jones' formula
                    for &eps in &[0.0, 1e-4, -1e-4] {
                        cfgs.push(Cfg {
                            id: cfgs.len(),
                            n,
                            orig,
                            f,
                            name: name.to_string(),
                            lb: vec![0.0; n],
                            ub: vec![1.0; n],
                            maxf,
                            maxt: -1,
                            eps,
                            epsabs: 0.0,
                            vol: 0.0,
                            sig: -1.0,
                            fglobal: f64::NEG_INFINITY,
                            fgrel: 0.0,
                        });
                    }
                }
            }
        }
    }
    let t0 = std::time::Instant::now();
    let reps = run_suite(&cfgs);
    check_reports("signed_zeros", &reps, cfgs.len(), 60, t0);
}
