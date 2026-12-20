//! Gate G2 for the Gablonsky backend: `Engine::Fast` must be indistinguishable from
//! `Engine::Reference` — same objective-call sequence (order-sensitive digest of every `(x, f)`),
//! same return code, `nfev`, `nit`, `x` and `minf` bits. No C compiler needed.
//!
//! * fuzz: the differential suite's configuration generator (`gablonsky_fuzz`), serial path;
//! * large budgets (5e4 … 3e5 evaluations) on tie-heavy and smooth objectives, both algorithms;
//! * infeasible objectives, which retire the Fast mirror (sticky fallback to the C walk) and must
//!   stay identical across the switch;
//! * `parallel` and `parallel_batch` for both engines: x, f, nfev, nit, return code and the set of
//!   objective calls equal the serial run, capacity exits (-4/-6) included;
//! * re-running one `Direct` across engines.
//!
//! The slow 3e5-evaluation cases are `#[ignore]`d:
//!   cargo test --release --test test_engine_equivalence_gablonsky -- --ignored
//!
//! The lockstep `cross-check` feature verifies every list operation of the Fast engine against
//! the Reference walk (O(MAXFUNC) per operation, so the large budgets are skipped under it):
//!   cargo test --release --features cross-check --test test_engine_equivalence_gablonsky

mod eval_trace;
mod gablonsky_fuzz;

use std::panic::AssertUnwindSafe;

use direct_nlopt::direct::Direct;
use direct_nlopt::types::{DirectAlgorithm, DirectOptions, DirectResult, Engine};
use direct_nlopt::{DirectBuilder, DirectReturnCode};
use eval_trace::{compare, record, snapshot, Outcome};
use gablonsky_fuzz::{gen_configs, has_infeasible, Cfg, ObjFn, OBJS};

/// One run of `cfg`: the outcome (`Err` carries the error text) and the Fast-engine state at the end.
struct Run {
    res: Result<Outcome, String>,
    /// Number of per-depth lists retired from the Fast mirror by the end of the run (`None` for
    /// Reference). `Some(0)`: every list stayed on the mirror.
    retired: Option<usize>,
    /// A flagged (infeasible) point was sampled during the run.
    saw_infeasible: bool,
    nit: Option<usize>,
    secs: f64,
}

fn options(cfg: &Cfg, engine: Engine, parallel: bool, parallel_batch: bool) -> DirectOptions {
    DirectOptions {
        max_feval: if cfg.maxf > 0 { cfg.maxf as usize } else { 0 },
        max_iter: if cfg.maxt > 0 { cfg.maxt as usize } else { 0 },
        magic_eps: cfg.eps,
        magic_eps_abs: cfg.epsabs,
        volume_reltol: cfg.vol,
        sigma_reltol: cfg.sig,
        fglobal: cfg.fglobal,
        fglobal_reltol: cfg.fgrel,
        algorithm: if cfg.orig { DirectAlgorithm::GablonskyOriginal } else { DirectAlgorithm::GablonskyLocallyBiased },
        parallel,
        parallel_batch,
        min_parallel_evals: 1,
        engine,
        ..Default::default()
    }
}

fn run(cfg: &Cfg, engine: Engine, parallel: bool, parallel_batch: bool) -> Run {
    let fp = cfg.f;
    let (closure, trace) = record(move |x: &[f64]| {
        let (f, flag) = fp(x);
        if flag {
            f64::NAN
        } else {
            f
        }
    });
    let bounds: Vec<(f64, f64)> = cfg.lb.iter().cloned().zip(cfg.ub.iter().cloned()).collect();
    let opts = options(cfg, engine, parallel, parallel_batch);
    let t0 = std::time::Instant::now();
    let out = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let mut s = Direct::new(closure, &bounds, opts)?;
        let r = s.minimize(None)?;
        Ok::<_, direct_nlopt::DirectError>((r, s.storage.fast_retired_levels(), s.iinfeasible > 0))
    }));
    let secs = t0.elapsed().as_secs_f64();
    match out {
        Ok(Ok((r, retired, saw_infeasible))) => {
            let t = snapshot(&trace);
            let nit = Some(r.nit);
            Run { res: Ok(outcome(&r, t)), retired, saw_infeasible, nit, secs }
        }
        Ok(Err(e)) => Run { res: Err(e.to_string()), retired: None, saw_infeasible: false, nit: None, secs },
        Err(_) => panic!("[{}] {:?}: the run panicked", cfg.short(), engine),
    }
}

fn outcome(r: &DirectResult, t: eval_trace::Trace) -> Outcome {
    Outcome::new(&r.x, r.fun, r.nfev as i64, r.return_code as i32, t)
}

/// Reference vs Fast must be identical; returns a description of the first difference.
fn diff(cfg: &Cfg, a: &Run, b: &Run) -> Option<String> {
    match (&a.res, &b.res) {
        (Ok(x), Ok(y)) => compare(x, y),
        (Err(x), Err(y)) if x == y => None,
        (x, y) => Some(format!("results of different kinds: reference={:?} fast={:?}", x.as_ref().map(|_| "Ok"), y.as_ref().map(|_| "Ok")))
            .map(|m| format!("{m} for {}", cfg.short())),
    }
}

fn obj(name: &str) -> ObjFn {
    OBJS.iter().find(|o| o.name == name).unwrap_or_else(|| panic!("unknown objective {name}")).f
}

fn big_cfg(name: &str, n: usize, lb: f64, ub: f64, orig: bool, maxf: i32, eps: f64) -> Cfg {
    Cfg {
        id: 0,
        n,
        orig,
        f: obj(name),
        name: name.to_string(),
        lb: vec![lb; n],
        ub: vec![ub; n],
        maxf,
        maxt: -1,
        eps,
        epsabs: 0.0,
        vol: 0.0,
        sig: -1.0,
        fglobal: f64::NEG_INFINITY,
        fgrel: 0.0,
    }
}

/// Assert Fast == Reference for `cfg` (serial), including `nit`, and that the mirror's life cycle
/// matches the objective: trusted to the end for feasible runs, retired after a flagged point.
fn assert_engines_agree(cfg: &Cfg) -> Run {
    assert_engines_agree_timed(cfg).0
}

/// As [`assert_engines_agree`], returning `(fast run, reference seconds)`.
fn assert_engines_agree_timed(cfg: &Cfg) -> (Run, f64) {
    let r = run(cfg, Engine::Reference, false, false);
    let f = run(cfg, Engine::Fast, false, false);
    if let Some(d) = diff(cfg, &r, &f) {
        panic!("Fast differs from Reference for [{}]: {d}", cfg.short());
    }
    if f.res.is_ok() {
        // a list is retired exactly when a flagged node was inserted into it
        assert_eq!(f.retired.map(|r| r > 0), Some(f.saw_infeasible), "mirror life cycle for [{}]", cfg.short());
        assert_eq!(r.saw_infeasible, f.saw_infeasible, "[{}]", cfg.short());
        assert_eq!(r.nit, f.nit, "nit for [{}]", cfg.short());
    }
    let ref_secs = r.secs;
    (f, ref_secs)
}

// ─────────────────────────────────────────────────────────────────────────────
// Fuzz
// ─────────────────────────────────────────────────────────────────────────────

fn fuzz(seed: u64, count: usize, full: bool) {
    let cfgs = gen_configs(seed, count, full);
    let (mut mirror_to_end, mut retired, mut errors) = (0, 0, 0);
    for cfg in &cfgs {
        let f = assert_engines_agree(cfg);
        match (&f.res, f.retired) {
            (Err(_), _) => errors += 1,
            (Ok(_), Some(0)) => mirror_to_end += 1,
            (Ok(_), _) => retired += 1,
        }
    }
    println!("fuzz seed {seed:#x}: {count} configs; mirror used to the end {mirror_to_end}, retired {retired}, errors {errors}");
    // both life cycles must be exercised, or the test proves nothing about them
    assert!(mirror_to_end > count / 3, "too few runs stayed on the mirror: {mirror_to_end}");
    assert!(retired > count / 20, "too few runs exercised the fallback: {retired}");
}

/// Small runs (capacity below the `Fast` literal-walk threshold: no mirror at all) with objectives
/// that flag or NaN-out regions: identical to `Reference`, and the lists that received a flagged
/// node are still counted as retired (`assert_engines_agree` checks both).
#[test]
fn small_budget_hidden_constraints_fast_equals_reference() {
    let mut flagged_runs = 0;
    for name in ["flag_halfspace", "flag_annulus", "flag_stripes", "flag_center", "flag_all", "nan_region", "inf_hole", "neginf_region"] {
        for n in [2usize, 3, 5] {
            for orig in [true, false] {
                for maxf in [100, 250, 600] {
                    let cfg = big_cfg(name, n, -2.0, 3.0, orig, maxf, 1e-4);
                    let f = assert_engines_agree(&cfg);
                    flagged_runs += usize::from(f.saw_infeasible);
                }
            }
        }
    }
    assert!(flagged_runs > 50, "too few runs sampled an infeasible point: {flagged_runs}");
}

#[test]
fn fuzz_quick_fast_equals_reference() {
    fuzz(0x9E37_79B9_7F4A_7C15, 1500, false);
}

#[test]
fn fuzz_second_seed_fast_equals_reference() {
    fuzz(0x2545_F491_4F6C_DD1D, 1200, false);
}

#[test]
#[ignore = "6000 configs with large budgets (about a minute)"]
fn fuzz_full_fast_equals_reference() {
    fuzz(0xD1B5_4A32_D192_ED03, 6000, true);
}

// ─────────────────────────────────────────────────────────────────────────────
// Large budgets
// ─────────────────────────────────────────────────────────────────────────────

struct Big {
    obj: &'static str,
    n: usize,
    lb: f64,
    ub: f64,
    maxf: i32,
}

fn run_big(cases: &[Big], epss: &[f64]) {
    for c in cases {
        for &orig in &[false, true] {
            for &eps in epss {
                // DIRECT_ORIGINAL expands every tie of a level: keep its budgets smaller
                let maxf = if orig { c.maxf / 5 } else { c.maxf };
                let cfg = big_cfg(c.obj, c.n, c.lb, c.ub, orig, maxf, eps);
                let (f, ref_secs) = assert_engines_agree_timed(&cfg);
                let r = f.res.as_ref().expect("no error expected");
                println!(
                    "{:>12} n={} {} eps={:+e} maxf={}: {} calls, reference {:.2}s, fast {:.2}s",
                    c.obj, c.n, if orig { "ORIG" } else { "L   " }, eps, maxf, r.calls, ref_secs, f.secs
                );
                assert!(r.calls as i32 >= maxf.min(5000), "[{}] stopped after {} calls", cfg.short(), r.calls);
                if !has_infeasible(c.obj) {
                    assert_eq!(f.retired, Some(0), "[{}] feasible runs stay on the mirror", cfg.short());
                }
            }
        }
    }
}

#[test]
#[cfg_attr(feature = "cross-check", ignore = "cross-check is O(MAXFUNC) per list operation")]
fn large_budget_smooth_objectives() {
    run_big(&[
        Big { obj: "rosenbrock", n: 5, lb: -5.0, ub: 5.0, maxf: 50_000 },
        Big { obj: "sphere_off", n: 2, lb: -5.0, ub: 5.0, maxf: 50_000 },
        Big { obj: "rastrigin", n: 3, lb: -5.12, ub: 5.12, maxf: 50_000 },
        Big { obj: "ackley", n: 4, lb: -3.0, ub: 5.0, maxf: 50_000 },
        Big { obj: "abs_off", n: 1, lb: -2.0, ub: 3.0, maxf: 50_000 },
    ], &[1e-4, -1e-4]);
}

#[test]
#[cfg_attr(feature = "cross-check", ignore = "cross-check is O(MAXFUNC) per list operation")]
fn large_budget_tie_heavy_objectives() {
    run_big(&[
        Big { obj: "plateau3", n: 2, lb: -2.0, ub: 2.0, maxf: 50_000 },
        Big { obj: "plateau3", n: 3, lb: -2.0, ub: 2.0, maxf: 50_000 },
        Big { obj: "symplateau", n: 2, lb: -1.0, ub: 1.0, maxf: 50_000 },
        Big { obj: "step2", n: 3, lb: -3.0, ub: 3.0, maxf: 50_000 },
        Big { obj: "fewvalues", n: 4, lb: -2.0, ub: 2.0, maxf: 50_000 },
        Big { obj: "negzero", n: 2, lb: -2.0, ub: 2.0, maxf: 50_000 },
        Big { obj: "const", n: 2, lb: -1.0, ub: 1.0, maxf: 50_000 },
        Big { obj: "tiny", n: 3, lb: -2.0, ub: 2.0, maxf: 50_000 },
    ], &[1e-4]);
}

/// Moderate budgets: cheap enough for the lockstep `cross-check` feature, long enough for lists of
/// thousands of nodes (the `large_budget_*` tests are skipped under that feature).
#[test]
fn medium_budget_mix() {
    run_big(&[
        Big { obj: "rosenbrock", n: 4, lb: -5.0, ub: 5.0, maxf: 8_000 },
        Big { obj: "rastrigin", n: 3, lb: -5.12, ub: 5.12, maxf: 8_000 },
        Big { obj: "sphere_off", n: 2, lb: -5.0, ub: 5.0, maxf: 8_000 },
        Big { obj: "plateau3", n: 2, lb: -2.0, ub: 2.0, maxf: 8_000 },
        Big { obj: "symplateau", n: 3, lb: -1.0, ub: 1.0, maxf: 8_000 },
        Big { obj: "fewvalues", n: 3, lb: -2.0, ub: 2.0, maxf: 8_000 },
        Big { obj: "const", n: 2, lb: -1.0, ub: 1.0, maxf: 8_000 },
        Big { obj: "flag_center", n: 2, lb: -2.0, ub: 2.0, maxf: 1_500 },
    ], &[1e-4, -1e-4]);
}

#[test]
#[ignore = "3e5 evaluations on both engines (about a minute)"]
fn large_budget_3e5() {
    run_big(&[
        Big { obj: "rosenbrock", n: 5, lb: -5.0, ub: 5.0, maxf: 300_000 },
        Big { obj: "rastrigin", n: 10, lb: -5.12, ub: 5.12, maxf: 300_000 },
        Big { obj: "sphere_off", n: 2, lb: -5.0, ub: 5.0, maxf: 300_000 },
        Big { obj: "plateau3", n: 3, lb: -2.0, ub: 2.0, maxf: 300_000 },
        Big { obj: "fewvalues", n: 4, lb: -2.0, ub: 2.0, maxf: 300_000 },
        Big { obj: "const", n: 3, lb: -1.0, ub: 1.0, maxf: 300_000 },
    ], &[1e-4, -1e-4]);
}

#[test]
#[cfg_attr(feature = "cross-check", ignore = "cross-check is O(MAXFUNC) per list operation")]
fn max_feval_unset_uses_the_default_budget_on_both_engines() {
    // max_feval = 0: C's 100000-evaluation default
    for &orig in &[false, true] {
        let mut cfg = big_cfg("rosenbrock", 3, -5.0, 5.0, orig, 0, 1e-4);
        cfg.maxf = 0;
        assert_engines_agree(&cfg);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Infeasible objectives: the Fast mirror retires, results must not change
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn infeasible_objectives_fall_back_identically() {
    let names = [
        "flag_halfspace",
        "flag_annulus",
        "flag_stripes",
        "flag_center",
        "flag_all",
        "nan_region",
        "inf_hole",
        "neginf_region",
        "overflow",
    ];
    let mut retired = 0;
    for name in names {
        for &n in &[1usize, 2, 3] {
            for &orig in &[false, true] {
                // `replace_infeasible` is O(infeasible x rectangles) per iteration: small budgets
                for &maxf in &[40, 300, 900] {
                    let cfg = big_cfg(name, n, -2.0, 2.0, orig, maxf, 1e-4);
                    let f = assert_engines_agree(&cfg);
                    if f.retired.is_some_and(|r| r > 0) {
                        retired += 1;
                    }
                }
            }
        }
    }
    assert!(retired > names.len() * 4, "the fallback was hardly exercised: {retired}");
}

#[test]
fn infeasible_after_a_long_feasible_phase() {
    // feasible near the minimum, infeasible far away: the mirror serves thousands of operations
    // before the first flagged point retires it
    fn late_infeasible(x: &[f64]) -> (f64, bool) {
        let r2: f64 = x.iter().map(|v| (v - 0.3) * (v - 0.3)).sum();
        if x[0] > 3.2 && r2 > 9.0 {
            (0.0, true)
        } else {
            (r2, false)
        }
    }
    for &orig in &[false, true] {
        let mut cfg = big_cfg("sphere0", 3, -4.0, 4.0, orig, 6000, 1e-4);
        cfg.f = late_infeasible;
        let f = assert_engines_agree(&cfg);
        assert!(f.retired.is_some_and(|r| r > 0), "the flagged region is reached");
    }
}

/// `dirreplaceinf_` takes `MIN(f_k)` over the feasible centres in a box; C's `a < b ? a : b` keeps
/// the *last* of several equal values, which for `+0.0` / `-0.0` is visible in the stored value's
/// sign. The Fast engine's index must pick the same slot (the `cross-check` build compares the
/// stored bits after every call).
#[test]
fn signed_zero_feasible_values_next_to_flagged_points() {
    fn zeros_beside_a_hole(x: &[f64]) -> (f64, bool) {
        if x.iter().sum::<f64>() > 0.9 * x.len() as f64 * 0.5 + 0.4 {
            return (f64::NAN, true);
        }
        // a checkerboard of +0.0 and -0.0 with a few distinct values mixed in
        let cell: i64 = x.iter().map(|v| (v * 6.0).floor() as i64).sum();
        match cell.rem_euclid(5) {
            0 | 2 => (0.0, false),
            1 | 3 => (-0.0, false),
            _ => (1.0 + (cell.rem_euclid(3) as f64), false),
        }
    }
    let mut retired = 0;
    for &orig in &[false, true] {
        for &n in &[2usize, 3, 4] {
            for &maxf in &[300, 1500] {
                let mut cfg = big_cfg("sphere0", n, 0.0, 1.0, orig, maxf, 1e-4);
                cfg.f = zeros_beside_a_hole;
                let f = assert_engines_agree(&cfg);
                retired += f.retired.is_some_and(|r| r > 0) as usize;
            }
        }
    }
    assert!(retired >= 6, "the hole is hardly reached: {retired}");
}

// ─────────────────────────────────────────────────────────────────────────────
// Parallel == serial
// ─────────────────────────────────────────────────────────────────────────────
//
// `parallel` (points of one rectangle concurrently) and `parallel_batch` (points of all selected
// rectangles of an iteration concurrently) change only the order of the objective calls: the
// result (x, f, nfev, nit, return code — including the -4/-6 capacity exits) and the *set* of
// objective calls must equal the serial run, for both engines.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Order-independent record of the objective calls: their number and the wrapping sum of a hash of
/// every `(x, f)` (a multiset digest; thread safe, commutative).
#[derive(Default)]
struct CallSet {
    calls: AtomicU64,
    sum: AtomicU64,
}

impl CallSet {
    fn add(&self, x: &[f64], f: f64) {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for bits in x.iter().map(|v| v.to_bits()).chain([f.to_bits()]) {
            for b in bits.to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.sum.fetch_add(h, Ordering::Relaxed);
    }
}

#[derive(Debug, PartialEq)]
struct Summary {
    x: Vec<u64>,
    fun: u64,
    nfev: usize,
    nit: usize,
    rc: i32,
    calls: u64,
    call_set: u64,
}

fn summarize(cfg: &Cfg, engine: Engine, parallel: bool, parallel_batch: bool) -> Result<Summary, String> {
    let fp = cfg.f;
    let set = Arc::new(CallSet::default());
    let s2 = Arc::clone(&set);
    let bounds: Vec<(f64, f64)> = cfg.lb.iter().cloned().zip(cfg.ub.iter().cloned()).collect();
    let mut d = Direct::new(
        move |x: &[f64]| {
            let (f, flagged) = fp(x);
            let v = if flagged { f64::NAN } else { f };
            s2.add(x, v);
            v
        },
        &bounds,
        options(cfg, engine, parallel, parallel_batch),
    )
    .map_err(|e| e.to_string())?;
    let r = d.minimize(None).map_err(|e| e.to_string())?;
    assert_eq!(d.evals, set.calls.load(Ordering::Relaxed), "[{}] evals counter", cfg.short());
    Ok(Summary {
        x: r.x.iter().map(|v| v.to_bits()).collect(),
        fun: r.fun.to_bits(),
        nfev: r.nfev,
        nit: r.nit,
        rc: r.return_code as i32,
        calls: set.calls.load(Ordering::Relaxed),
        call_set: set.sum.load(Ordering::Relaxed),
    })
}

/// Serial vs per-rectangle parallel vs batch parallel, both engines; returns the serial summary.
fn assert_parallel_equals_serial(cfg: &Cfg) -> Result<Summary, String> {
    let serial = summarize(cfg, Engine::Reference, false, false);
    for engine in [Engine::Reference, Engine::Fast] {
        for (parallel, batch) in [(false, false), (true, false), (true, true)] {
            if engine == Engine::Reference && !parallel {
                continue;
            }
            let got = summarize(cfg, engine, parallel, batch);
            assert_eq!(
                got, serial,
                "[{}] {:?} parallel={} batch={} differs from the serial Reference run",
                cfg.short(),
                engine,
                parallel,
                batch
            );
        }
    }
    serial
}

#[test]
fn parallel_equals_serial_on_the_fuzz() {
    let cfgs = gen_configs(0x0A11_CE5E_ED01, 400, false);
    let mut exits = std::collections::BTreeMap::new();
    for cfg in &cfgs {
        match assert_parallel_equals_serial(cfg) {
            Ok(s) => *exits.entry(s.rc).or_insert(0usize) += 1,
            Err(_) => *exits.entry(i32::MIN).or_insert(0usize) += 1,
        }
    }
    println!("parallel == serial over {} configs; return codes {:?}", cfgs.len(), exits);
    assert!(exits.len() >= 3, "the fuzz should end in several different ways: {exits:?}");
}

/// Storage exhaustion (`-4`) and the depth limit (`-6`) must be hit at the same rectangle as in the
/// serial run: same x, nfev and set of objective calls. (Batch mode used to detect them before
/// evaluating anything.)
#[test]
fn parallel_capacity_exits_equal_serial() {
    let mut cfgs = Vec::new();
    for &orig in &[false, true] {
        // no feasible point: the budget is extended until the rectangle storage runs out (-4)
        for &n in &[3usize, 5, 10] {
            for &maxf in &[2, 7, 60] {
                cfgs.push(big_cfg("flag_all", n, 0.5, 3.5, orig, maxf, 1e-4));
            }
            cfgs.push(big_cfg("nan_region", n, 0.5, 3.5, orig, 2, 1e-4));
        }
        cfgs.push(big_cfg("flag_halfspace", 5, 0.5, 3.5, orig, 300, 1e-4));
    }
    // Jones' double insertion drives the depth to the limit (-6) within ~10^4 evaluations
    for &(name, n, lb, ub) in &[("sphere0", 1, -1.0, 1.0), ("sphere0", 2, -1.0, 1.0), ("abs_off", 1, -3.0, 3.0), ("sphere_off", 2, -3.0, 3.0)] {
        cfgs.push(big_cfg(name, n, lb, ub, true, 50_000, 1e-4));
    }
    let mut exits = std::collections::BTreeMap::new();
    for cfg in &cfgs {
        if let Ok(s) = assert_parallel_equals_serial(cfg) {
            *exits.entry(s.rc).or_insert(0usize) += 1;
        }
    }
    println!("capacity configs {}: return codes {:?}", cfgs.len(), exits);
    assert!(exits.get(&-4).copied().unwrap_or(0) >= 4, "too few -4 exits to prove anything: {exits:?}");
    assert!(exits.get(&-6).copied().unwrap_or(0) >= 1, "no -6 exit: {exits:?}");
}

/// Hidden constraints: flagged points retire Fast mirror levels and `replace_infeasible` runs;
/// parallel evaluation must not change any of it.
#[test]
fn parallel_equals_serial_with_hidden_constraints() {
    for name in ["flag_annulus", "flag_halfspace", "flag_stripes", "nan_region", "inf_hole"] {
        for &orig in &[false, true] {
            let cfg = big_cfg(name, 3, -2.0, 2.0, orig, 1500, 1e-4);
            assert_parallel_equals_serial(&cfg).unwrap();
        }
    }
    for &orig in &[false, true] {
        let mut cfg = big_cfg("sphere0", 3, -4.0, 4.0, orig, 2500, 1e-4);
        cfg.f = |x: &[f64]| (x.iter().map(|v| (v - 0.5) * (v - 0.5)).sum(), x[0] + x[1] + x[2] > 1.0);
        assert_parallel_equals_serial(&cfg).unwrap();
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// One Direct, several runs, switching engines
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn one_solver_rerun_across_engines() {
    for &orig in &[false, true] {
        let cfg = big_cfg("rastrigin", 3, -5.12, 5.12, orig, 8000, -1e-4);
        let fp = cfg.f;
        let bounds: Vec<(f64, f64)> = cfg.lb.iter().cloned().zip(cfg.ub.iter().cloned()).collect();
        let mut d = Direct::new(move |x: &[f64]| fp(x).0, &bounds, options(&cfg, Engine::Reference, false, false)).unwrap();
        let mut results: Vec<(Vec<u64>, u64, usize, usize, DirectReturnCode)> = Vec::new();
        for engine in [Engine::Reference, Engine::Fast, Engine::Fast, Engine::Reference, Engine::Fast] {
            d.options.engine = engine;
            let r = d.minimize(None).unwrap();
            assert_eq!(d.storage.fast_retired_levels(), if engine == Engine::Fast { Some(0) } else { None });
            results.push((r.x.iter().map(|v| v.to_bits()).collect(), r.fun.to_bits(), r.nfev, r.nit, r.return_code));
        }
        assert!(results.windows(2).all(|w| w[0] == w[1]), "orig={orig}: {results:?}");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Public API
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn builder_engine_option_is_honoured() {
    for algorithm in [DirectAlgorithm::GablonskyOriginal, DirectAlgorithm::GablonskyLocallyBiased] {
        let go = |engine| {
            DirectBuilder::new(|x: &[f64]| (x[0] - 0.1).powi(2) + (x[1] + 0.2).abs(), vec![(-3.0, 3.0), (-2.0, 4.0)])
                .algorithm(algorithm)
                .max_feval(5000)
                .engine(engine)
                .minimize()
                .unwrap()
        };
        let (r, f) = (go(Engine::Reference), go(Engine::Fast));
        assert_eq!(r.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), f.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!((r.fun.to_bits(), r.nfev, r.nit, r.return_code), (f.fun.to_bits(), f.nfev, f.nit, f.return_code));
    }
}
