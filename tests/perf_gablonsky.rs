//! Timing tables for the Gablonsky engines (`#[ignore]`d: run on a quiet machine).
//!
//!   cargo test --release --test perf_gablonsky -- --ignored --nocapture perf_tie_heavy
//!   cargo test --release --test perf_gablonsky -- --ignored --nocapture perf_hidden_constraints
//!   cargo test --release --test perf_gablonsky -- --ignored --nocapture perf_parallel_speedup
//!   cargo test --release --features nlopt-compare --test perf_gablonsky -- --ignored --nocapture perf_small_budget
//!
//! Environment:
//!   PERF_REPS=<n>     repetitions per cell, median reported (default 3; `perf_small_budget`: 300-4000
//!                     paired repetitions per cell depending on the budget)
//!   PERF_REFERENCE=0  skip the Reference engine (it is 10-100x slower on long runs)
//!   PERF_BIG=1        include the 3e5-evaluation tie-heavy cases
//!   PERF_ONLY=<text>  only rows whose label contains the text (for profiling a single case)
//!                     (`perf_small_budget` labels: `L sphere d=2 mf=1000`, `Orig rosenbrock d=10 mf=100`)
//!
//! Every row checks that the engines produce identical results (x, f, nfev, nit, return code).
//! With `--features nlopt-compare` the table also has a column for the NLopt C implementation
//! (same objective, checked bitwise against the Rust result).

mod gablonsky_fuzz;
#[cfg(feature = "nlopt-compare")]
mod nlopt_ffi;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use direct_nlopt::direct::Direct;
use direct_nlopt::types::{DirectAlgorithm, DirectOptions, DirectResult, Engine};
use direct_nlopt::DirectBuilder;
use gablonsky_fuzz::OBJS;

/// A shareable objective.
type Objective = Arc<dyn Fn(&[f64]) -> f64 + Send + Sync>;

fn reps() -> usize {
    std::env::var("PERF_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3)
}

fn with_reference() -> bool {
    std::env::var("PERF_REFERENCE").map_or(true, |v| v != "0")
}

fn obj(name: &str) -> fn(&[f64]) -> (f64, bool) {
    OBJS.iter().find(|o| o.name == name).unwrap_or_else(|| panic!("unknown objective {name}")).f
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

type Sig = (Vec<u64>, u64, usize, usize, i32);

fn sig(r: &DirectResult) -> Sig {
    (r.x.iter().map(|v| v.to_bits()).collect(), r.fun.to_bits(), r.nfev, r.nit, r.return_code as i32)
}

/// Time `reps` runs; returns (median seconds, signature of the last run).
fn time_engine(
    f: Objective,
    bounds: &[(f64, f64)],
    opts: DirectOptions,
    reps: usize,
) -> (f64, Sig) {
    let mut times = Vec::new();
    let mut last = None;
    for _ in 0..reps {
        let f = Arc::clone(&f);
        let t0 = Instant::now();
        let mut d = Direct::new(move |x: &[f64]| f(x), &bounds.to_vec(), opts.clone()).unwrap();
        let r = d.minimize(None).unwrap();
        times.push(t0.elapsed().as_secs_f64());
        last = Some(sig(&r));
    }
    (median(times), last.unwrap())
}

fn nan_wrap(f: fn(&[f64]) -> (f64, bool)) -> Objective {
    Arc::new(move |x: &[f64]| {
        let (v, flag) = f(x);
        if flag {
            f64::NAN
        } else {
            v
        }
    })
}

fn options(orig: bool, maxf: usize, eps: f64, engine: Engine) -> DirectOptions {
    DirectOptions {
        max_feval: maxf,
        magic_eps: eps,
        magic_eps_abs: 0.0,
        volume_reltol: 0.0,
        sigma_reltol: -1.0,
        fglobal: f64::NEG_INFINITY,
        fglobal_reltol: 0.0,
        algorithm: if orig { DirectAlgorithm::GablonskyOriginal } else { DirectAlgorithm::GablonskyLocallyBiased },
        engine,
        ..Default::default()
    }
}

/// The NLopt C `direct_optimize` on the same objective: (median seconds, x bits, f bits, calls, rc).
#[cfg(feature = "nlopt-compare")]
fn time_c(f: &Objective, bounds: &[(f64, f64)], orig: bool, maxf: usize, eps: f64, reps: usize) -> (f64, Sig) {
    use nlopt_ffi::{DirectAlgorithmC, DirectObjectiveFuncC};
    use std::os::raw::{c_double, c_int, c_void};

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
    struct Data<'a> {
        f: &'a Objective,
        calls: AtomicU64,
    }
    extern "C" fn objective(n: c_int, x: *const c_double, undef: *mut c_int, data: *mut c_void) -> c_double {
        let d = unsafe { &*(data as *const Data) };
        let xs = unsafe { std::slice::from_raw_parts(x, n as usize) };
        let v = (d.f)(xs);
        d.calls.fetch_add(1, Ordering::Relaxed);
        if !v.is_finite() {
            unsafe { *undef = 1 };
        }
        v
    }

    let n = bounds.len();
    let (lb, ub): (Vec<f64>, Vec<f64>) = bounds.iter().cloned().unzip();
    let mut times = Vec::new();
    let mut last = None;
    for _ in 0..reps {
        let data = Data { f, calls: AtomicU64::new(0) };
        let mut x = vec![0.0f64; n];
        let mut minf = 0.0f64;
        let mut force_stop: c_int = 0;
        let t0 = Instant::now();
        let rc = unsafe {
            direct_optimize_raw(
                objective,
                &data as *const Data as *mut c_void,
                n as c_int,
                lb.as_ptr(),
                ub.as_ptr(),
                x.as_mut_ptr(),
                &mut minf,
                maxf as c_int,
                -1,
                0.0,
                0.0,
                eps,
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
        times.push(t0.elapsed().as_secs_f64());
        let calls = data.calls.load(Ordering::Relaxed) as usize;
        // `nit` is not exported by C: reported as 0 here and ignored by the comparison
        last = Some((x.iter().map(|v| v.to_bits()).collect(), minf.to_bits(), calls, 0, rc));
    }
    (median(times), last.unwrap())
}

fn row(label: &str, f: Objective, bounds: &[(f64, f64)], orig: bool, maxf: usize) {
    if let Ok(only) = std::env::var("PERF_ONLY") {
        if !label.contains(&only) {
            return;
        }
    }
    let n = reps();
    let (tf, sf) = time_engine(Arc::clone(&f), bounds, options(orig, maxf, 1e-4, Engine::Fast), n);
    #[cfg(feature = "nlopt-compare")]
    let c_cell = {
        let (tc, sc) = time_c(&f, bounds, orig, maxf, 1e-4, n);
        assert_eq!((&sc.0, sc.1, sc.2, sc.4), (&sf.0, sf.1, sf.2, sf.4), "{label}: C differs from Rust");
        format!("{tc:.3}")
    };
    #[cfg(not(feature = "nlopt-compare"))]
    let c_cell = "-".to_string();
    let c_ratio = c_cell.parse::<f64>().map_or("-".to_string(), |tc| format!("{:.2}", tf / tc));
    if with_reference() {
        let (tr, sr) = time_engine(f, bounds, options(orig, maxf, 1e-4, Engine::Reference), 1.max(n / 3));
        assert_eq!(sr, sf, "{label}: engines differ");
        println!("| {label} | {} | {c_cell} | {:.3} | {:.3} | {c_ratio} | {:.1}x |", sf.2, tr, tf, tr / tf);
    } else {
        println!("| {label} | {} | {c_cell} | - | {:.3} | {c_ratio} | - |", sf.2, tf);
    }
}

#[test]
#[ignore = "timing table"]
fn perf_tie_heavy() {
    println!("| case | nfev | C s | Reference s | Fast s | Fast / C | Reference / Fast |");
    println!("|---|---|---|---|---|---|---|");
    let sq = |lb: f64, ub: f64, n: usize| vec![(lb, ub); n];
    let mut cases: Vec<(&str, usize, f64, f64, bool, usize)> = vec![
        ("const", 2, -1.0, 1.0, false, 50_000),
        ("const", 3, -1.0, 1.0, false, 50_000),
        ("plateau3", 3, -2.0, 2.0, false, 50_000),
        ("step2", 3, -3.0, 3.0, false, 50_000),
        ("symplateau", 2, -1.0, 1.0, false, 50_000),
        ("fewvalues", 4, -2.0, 2.0, false, 50_000),
        ("negzero", 2, -2.0, 2.0, false, 50_000),
        ("plateau3", 3, -2.0, 2.0, true, 50_000),
        ("const", 3, -1.0, 1.0, true, 50_000),
        // smooth objectives: no regression
        ("rosenbrock", 5, -5.0, 5.0, false, 50_000),
        ("rastrigin", 10, -5.12, 5.12, false, 50_000),
        ("sphere_off", 2, -5.0, 5.0, false, 50_000),
    ];
    if std::env::var("PERF_BIG").is_ok_and(|v| v == "1") {
        cases.extend([
            ("const", 3, -1.0, 1.0, false, 300_000),
            ("plateau3", 3, -2.0, 2.0, false, 300_000),
            ("step2", 3, -3.0, 3.0, false, 300_000),
            ("fewvalues", 4, -2.0, 2.0, false, 300_000),
            ("rosenbrock", 5, -5.0, 5.0, false, 300_000),
            ("rastrigin", 10, -5.12, 5.12, false, 300_000),
        ]);
    }
    for (name, n, lb, ub, orig, maxf) in cases {
        let label = format!("{name} {n}D {} {maxf}", if orig { "ORIG" } else { "L" });
        row(&label, nan_wrap(obj(name)), &sq(lb, ub, n), orig, maxf);
    }
}

/// Hidden constraints: 3-D shifted sphere, NaN on the half space `x0 + x1 + x2 > 1`.
#[test]
#[ignore = "timing table"]
fn perf_hidden_constraints() {
    println!("| case | nfev | C s | Reference s | Fast s | Fast / C | Reference / Fast |");
    println!("|---|---|---|---|---|---|---|");
    let halfspace: Objective = Arc::new(|x: &[f64]| {
        if x[0] + x[1] + x[2] > 1.0 {
            f64::NAN
        } else {
            x.iter().map(|v| (v - 0.3) * (v - 0.3)).sum()
        }
    });
    let b = vec![(-3.0, 3.0); 3];
    for &maxf in &[2000usize, 4000, 8000, 16000] {
        for &orig in &[false, true] {
            if orig && maxf > 8000 {
                continue;
            }
            row(&format!("halfspace-NaN 3D {} {maxf}", if orig { "ORIG" } else { "L" }), Arc::clone(&halfspace), &b, orig, maxf);
        }
    }
    // a bounded infeasible pocket (the feasible set is most of the box)
    let pocket: Objective = Arc::new(|x: &[f64]| {
        if x.iter().map(|v| v * v).sum::<f64>() < 1.0 {
            f64::NAN
        } else {
            x.iter().map(|v| (v - 0.8) * (v - 0.8)).sum()
        }
    });
    for &maxf in &[4000usize, 16000] {
        row(&format!("pocket-NaN 3D L {maxf}"), Arc::clone(&pocket), &b, false, maxf);
    }
    let b5 = vec![(-2.0, 2.0); 5];
    row("flag_annulus 5D L 6000", nan_wrap(obj("flag_annulus")), &b5, false, 6000);
}

/// Busy-loop objective of about `micros` microseconds.
fn expensive(micros: u64, n: usize) -> impl Fn(&[f64]) -> f64 + Send + Sync + 'static {
    let calls = Arc::new(AtomicU64::new(0));
    move |x: &[f64]| {
        calls.fetch_add(1, Ordering::Relaxed);
        let t0 = Instant::now();
        let mut s = 0.0;
        for i in 0..n {
            s += (x[i] - 0.1 * i as f64).powi(2);
        }
        while t0.elapsed().as_micros() < micros as u128 {
            s += 1e-300;
            std::hint::black_box(s);
        }
        s
    }
}

#[test]
#[ignore = "timing table; set RAYON_NUM_THREADS before running"]
fn perf_parallel_speedup() {
    let threads = rayon::current_num_threads();
    println!("rayon threads: {threads}");
    println!("| case | serial s | parallel s | parallel_batch s | speedup | batch speedup | identical |");
    println!("|---|---|---|---|---|---|---|");
    for &(n, maxf) in &[(5usize, 2000usize), (5, 5000), (10, 2000), (10, 5000)] {
        let bounds = vec![(-5.0, 5.0); n];
        let mut secs = [0.0f64; 3];
        let mut sigs = Vec::new();
        for (k, (par, batch)) in [(false, false), (true, false), (true, true)].into_iter().enumerate() {
            let mut opts = options(false, maxf, 1e-4, Engine::Fast);
            opts.parallel = par;
            opts.parallel_batch = batch;
            opts.min_parallel_evals = 2;
            let f = expensive(50, n);
            let t0 = Instant::now();
            let mut d = Direct::new(f, &bounds, opts).unwrap();
            let r = d.minimize(None).unwrap();
            secs[k] = t0.elapsed().as_secs_f64();
            sigs.push(sig(&r));
        }
        println!(
            "| {n}D {maxf} evals (50 us) | {:.3} | {:.3} | {:.3} | {:.2}x | {:.2}x | {} |",
            secs[0],
            secs[1],
            secs[2],
            secs[0] / secs[1],
            secs[0] / secs[2],
            if sigs[0] == sigs[1] && sigs[0] == sigs[2] { "yes" } else { "NO" }
        );
    }
}

// ──────────────────────────────────────────────────────────────────────────────────────────
// Small budgets: paired in-process timing
// ──────────────────────────────────────────────────────────────────────────────────────────
//
// At 100-1000 evaluations a run takes 10-200 us, so machine-state drift between separate
// processes (turbo, other load) is larger than the effects being measured. This test therefore
// runs the three implementations inside one process and rotates them within every repetition
// (C, Fast, Reference; then Fast, Reference, C; ...), so that each sees the same machine state.
// It drops the first repetitions as warm-up and reports the median per implementation.
//
// The C column calls `direct_optimize` with an objective written in C (nlopt-shim/nlopt_perf_shim.c,
// the same code as benchmarks/c_reference/gablonsky_driver.c), so it pays no Rust callback per
// evaluation. The Rust columns go through the public builder with a plain `fn` objective, as a
// user would. Every repetition checks that all implementations agree on x, f, nfev and the
// return code, bit for bit.

#[cfg(feature = "nlopt-compare")]
extern "C" {
    fn nlopt_shim_perf_gablonsky(
        func_id: std::os::raw::c_int,
        dim: std::os::raw::c_int,
        lower: *const f64,
        upper: *const f64,
        x: *mut f64,
        minf: *mut f64,
        max_feval: std::os::raw::c_int,
        magic_eps: f64,
        algorithm: std::os::raw::c_int,
        calls: *mut std::os::raw::c_long,
    ) -> std::os::raw::c_int;
}

fn perf_sphere(x: &[f64]) -> f64 {
    let mut s = 0.0;
    for &xi in x {
        s += xi * xi;
    }
    s
}

fn perf_rosenbrock(x: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..x.len() - 1 {
        let t1 = x[i + 1] - x[i] * x[i];
        let t2 = 1.0 - x[i];
        sum += 100.0 * t1 * t1 + t2 * t2;
    }
    sum
}

#[derive(Clone, Copy, PartialEq)]
enum Impl {
    C,
    Fast,
    Reference,
}

/// One timed run of `which`: (seconds, signature). The signature is compared across
/// implementations, so it holds what C reports as well: x, f, calls, return code.
fn small_run(
    which: Impl,
    func_id: usize,
    orig: bool,
    dim: usize,
    maxf: usize,
) -> (f64, (Vec<u64>, u64, usize, i32)) {
    const EPS: f64 = 1e-4;
    let f: fn(&[f64]) -> f64 = if func_id == 0 { perf_sphere } else { perf_rosenbrock };
    match which {
        #[cfg(feature = "nlopt-compare")]
        Impl::C => {
            let (lb, ub) = (vec![-5.0f64; dim], vec![5.0f64; dim]);
            let mut x = vec![0.0f64; dim];
            let mut minf = 0.0f64;
            let mut calls: std::os::raw::c_long = 0;
            let t0 = Instant::now();
            let rc = unsafe {
                nlopt_shim_perf_gablonsky(
                    func_id as _,
                    dim as _,
                    lb.as_ptr(),
                    ub.as_ptr(),
                    x.as_mut_ptr(),
                    &mut minf,
                    maxf as _,
                    EPS,
                    (!orig) as _,
                    &mut calls,
                )
            };
            let dt = t0.elapsed().as_secs_f64();
            (dt, (x.iter().map(|v| v.to_bits()).collect(), minf.to_bits(), calls as usize, rc))
        }
        #[cfg(not(feature = "nlopt-compare"))]
        Impl::C => unreachable!("the C implementation needs --features nlopt-compare"),
        Impl::Fast | Impl::Reference => {
            let engine = if which == Impl::Fast { Engine::Fast } else { Engine::Reference };
            let t0 = Instant::now();
            let r = DirectBuilder::new(f, vec![(-5.0, 5.0); dim])
                .algorithm(if orig { DirectAlgorithm::GablonskyOriginal } else { DirectAlgorithm::GablonskyLocallyBiased })
                .max_feval(maxf)
                .magic_eps(EPS)
                .engine(engine)
                .parallel(false)
                .minimize()
                .expect("minimize");
            let dt = t0.elapsed().as_secs_f64();
            (dt, (r.x.iter().map(|v| v.to_bits()).collect(), r.fun.to_bits(), r.nfev, r.return_code as i32))
        }
    }
}

/// Median seconds per implementation of one cell, `[C, Fast, Reference]` (`None` = not run).
fn small_cell(func_id: usize, orig: bool, dim: usize, maxf: usize, impls: &[Impl]) -> [Option<f64>; 3] {
    let reps = std::env::var("PERF_REPS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or((2_000_000 / maxf).clamp(300, 4000));
    let warm = (reps / 10).min(30);
    let mut times: [Vec<f64>; 3] = Default::default();
    let mut expected = None;
    for r in 0..reps {
        for k in 0..impls.len() {
            let which = impls[(r + k) % impls.len()];
            let (dt, sig) = small_run(which, func_id, orig, dim, maxf);
            match &expected {
                None => expected = Some(sig),
                Some(e) => assert_eq!(
                    e, &sig,
                    "func {func_id} orig {orig} d={dim} mf={maxf}: implementations differ"
                ),
            }
            if r >= warm {
                times[which as usize].push(dt);
            }
        }
    }
    let mut out = [None; 3];
    for which in impls {
        out[*which as usize] = Some(median(std::mem::take(&mut times[*which as usize])));
    }
    out
}

fn geomean(v: &[f64]) -> f64 {
    (v.iter().map(|x| x.ln()).sum::<f64>() / v.len() as f64).exp()
}

/// The Gablonsky gap map: Original / DIRECT-L, sphere / Rosenbrock, d in {2, 5, 10}, budgets
/// 100..5000, each as Fast / C (Reference / C) of paired medians, with a geomean row per
/// budget. Without `nlopt-compare` there is no C column and the ratios are against Fast.
#[test]
#[ignore = "timing table; run on a quiet machine"]
fn perf_small_budget() {
    const BUDGETS: [usize; 6] = [100, 200, 500, 1000, 2000, 5000];
    let have_c = cfg!(feature = "nlopt-compare");
    let mut impls = Vec::new();
    if have_c {
        impls.push(Impl::C);
    }
    impls.push(Impl::Fast);
    if with_reference() {
        impls.push(Impl::Reference);
    }
    let den = if have_c { Impl::C } else { Impl::Fast };
    let den_name = if have_c { "C" } else { "Fast" };

    // rows: (label, cells per budget)
    let mut rows: Vec<(String, Vec<Option<[Option<f64>; 3]>>)> = Vec::new();
    for orig in [true, false] {
        for (func_id, func) in [(0usize, "sphere"), (1, "rosenbrock")] {
            for dim in [2usize, 5, 10] {
                let name = format!("{} {func} d={dim}", if orig { "Orig" } else { "L" });
                let cells: Vec<_> = BUDGETS
                    .iter()
                    .map(|&mf| {
                        let label = format!("{name} mf={mf}");
                        if std::env::var("PERF_ONLY").is_ok_and(|only| !label.contains(&only)) {
                            return None;
                        }
                        Some(small_cell(func_id, orig, dim, mf, &impls))
                    })
                    .collect();
                if cells.iter().any(Option::is_some) {
                    rows.push((name, cells));
                }
            }
        }
    }

    let cell_ratio = |c: &Option<[Option<f64>; 3]>, which: Impl| -> Option<f64> {
        let c = c.as_ref()?;
        Some(c[which as usize]? / c[den as usize]?)
    };
    let header = |title: &str| {
        println!("\n{title}\n");
        print!("| case |");
        for mf in BUDGETS {
            print!(" mf={mf} |");
        }
        println!("\n|---|{}", "---|".repeat(BUDGETS.len()));
    };

    header(&format!("Fast / {den_name} (Reference / {den_name}); medians of paired repetitions"));
    for (name, cells) in &rows {
        print!("| {name} |");
        for c in cells {
            match (cell_ratio(c, Impl::Fast), cell_ratio(c, Impl::Reference)) {
                (Some(f), Some(r)) => print!(" {f:.2} ({r:.2}) |"),
                (Some(f), None) => print!(" {f:.2} |"),
                _ => print!(" - |"),
            }
        }
        println!();
    }
    print!("| **geomean** |");
    for (i, _) in BUDGETS.iter().enumerate() {
        let col = |which| rows.iter().filter_map(|(_, cells)| cell_ratio(&cells[i], which)).collect::<Vec<_>>();
        let (f, r) = (col(Impl::Fast), col(Impl::Reference));
        match (f.is_empty(), r.is_empty()) {
            (false, false) => print!(" **{:.2}** ({:.2}) |", geomean(&f), geomean(&r)),
            (false, true) => print!(" **{:.2}** |", geomean(&f)),
            _ => print!(" - |"),
        }
    }
    println!();
    print!("| rows with Fast > 1 |");
    for (i, _) in BUDGETS.iter().enumerate() {
        let f: Vec<f64> = rows.iter().filter_map(|(_, cells)| cell_ratio(&cells[i], Impl::Fast)).collect();
        if f.is_empty() {
            print!(" - |");
        } else {
            print!(" {}/{} |", f.iter().filter(|x| **x > 1.0).count(), f.len());
        }
    }
    println!();

    header(&format!("{den_name} median microseconds per run"));
    for (name, cells) in &rows {
        print!("| {name} |");
        for c in cells {
            match c.as_ref().and_then(|c| c[den as usize]) {
                Some(t) => print!(" {:.1} |", t * 1e6),
                None => print!(" - |"),
            }
        }
        println!();
    }
}
