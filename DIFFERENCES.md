# Differences from NLopt's DIRECT implementations

`direct-nlopt-rs` re-implements both DIRECT code bases that ship in NLopt 2.10.1:

| NLopt code | NLopt algorithms | This crate (`DirectAlgorithm`) |
|---|---|---|
| Gablonsky Fortran→C translation, `algs/direct/` (`direct_optimize()`) | `GN_ORIG_DIRECT`, `GN_ORIG_DIRECT_L` | `GablonskyOriginal`, `GablonskyLocallyBiased` |
| Johnson's red-black-tree re-implementation, `algs/cdirect/cdirect.c` (`cdirect()`, `cdirect_unscaled()`) | `GN_DIRECT`, `GN_DIRECT_L`, `GN_DIRECT_L_RAND`, `GN_DIRECT_NOSCAL`, `GN_DIRECT_L_NOSCAL`, `GN_DIRECT_L_RAND_NOSCAL` (but see §2.4 for the last three) | `Original`, `LocallyBiased`, `Randomized`, `OriginalUnscaled`, `LocallyBiasedUnscaled`, `LocallyBiasedRandomizedUnscaled` |

This page states exactly what "identical to NLopt" means (§1), when your own NLopt build can still differ (§2), which C quirks are copied on purpose (§3), what this crate does differently and how to switch it off (§4), and what is missing (§5).

## 1. Fidelity contract

### 1.1 What "identical" means

A run is identical to the C reference when all of these agree:

1. the sequence of points passed to the objective, compared as raw bit patterns of every coordinate (the test suites also hash every `(x, f)` pair in call order),
2. the return code,
3. `nfev`: C's `numfunc` for the Gablonsky backend, the count of `cdirect()`'s evaluations for CDirect,
4. the bits of `minf` and of the returned `x`.

Return codes are compared in each code's own space. The Gablonsky backend uses `direct_return_code` as is. `cdirect()` returns an `nlopt_result`; the fixed mapping is `MAXEVAL_REACHED`→`MaxFevalExceeded`, `MINF_MAX_REACHED` and the end-of-iteration `FTOL_REACHED`→`GlobalFound` (with `ftol` unset the latter can only be the `stopval` test), `XTOL_REACHED`→`VolTol`, `MAXTIME_REACHED`→`MaxTimeExceeded`, `FORCED_STOP`→`ForcedStop`. `nit` has no C counterpart; it is compared only between engines and between serial and parallel runs.

### 1.2 Scope

| Entry point | Algorithms | C counterpart |
|---|---|---|
| Rust API: `DirectBuilder`, `direct_optimize`, `minimize`, `minimize_l`, `minimize_randomized`, with either `Engine` | all 8 | `cdirect()` / `cdirect_unscaled()` for the six CDirect variants, `direct_optimize()` for the two Gablonsky ones |
| Rust low level: `CDirect::new(..).minimize()`, `direct::Direct::new(..).minimize(..)` | CDirect (6) / Gablonsky (2) | the same routines without the public-API wrappers of §4 |
| C FFI: `direct_nlopt_optimize`, `direct_nlopt_optimize_full` (`include/direct_nlopt.h`) | the two Gablonsky variants only (`direct_algorithm` 0 and 1) | `direct_optimize()`, drop-in |

There is no C entry point for the six CDirect variants. The contract covers serial runs (`parallel: false`, the default) with either engine. Parallel runs are not "identical to C" by definition, but they are tested to equal the serial run (§4.1).

### 1.3 The canonical C reference

* **Source tree.** The NLopt 2.10.1 checkout at `../nlopt` (a sibling of this crate; the version is in its `NEWS.md` and `CMakeLists.txt`), read-only. It is not a submodule and is not vendored; the repository records no commit or checksum for it, so it is identified by the compiled files:

  | File | SHA-256 (first 16 hex) | File | SHA-256 (first 16 hex) |
  |---|---|---|---|
  | `algs/cdirect/cdirect.c` | `e4ceb9642b89d14c` | `util/stop.c` | `d96262bf61e3ed11` |
  | `algs/direct/DIRect.c` | `1058bb7310c64a59` | `util/redblack.c` | `da5063670df2e2d8` |
  | `algs/direct/DIRsubrout.c` | `62b76d58dc68fda4` | `util/qsort_r.c` | `b707401c8dc0d690` |
  | `algs/direct/DIRserial.c` | `57021c23cc7c80e1` | `util/mt19937ar.c` | `6de34ccd8e34a46c` |
  | `algs/direct/direct_wrap.c` | `d844b1a0f277044e` | `util/timer.c` | `1003d0b9cd812324` |

* **What is built.** Only those ten files, by `build.rs` (feature `nlopt-compare`, needs a C compiler) and, from the same translation units in the same include order, by `benchmarks/c_reference/build.sh` (standalone drivers for `benchmarks/compare_rust_c.sh`; an `-O3` build exists for speed measurements only). NLopt's top-level API (`nlopt_optimize`) is *not* built: the reference calls `cdirect()`, `cdirect_unscaled()` and `direct_optimize()` directly, against the minimal `nlopt.h`, `nlopt-util.h` and `nlopt_config.h` in `nlopt-shim/` plus three shim sources (test helpers, a tracing wrapper, and the native-C objectives of the small-budget timing test, which only call `direct_optimize()`). The few `nlopt_optimize` behaviours that sit above those routines (§2.4, §4) were read from NLopt's source and are not covered by the differential suites.
* **Flags.** `-O2`, and `-ffp-contract=off -fno-fast-math` (added when the compiler accepts them), no `-march`, and `.inherit_rustflags(false)` so the crate's `-C target-cpu=native` is not passed on to C. `-O3` with the same floating-point flags gives the same results: a driver from `benchmarks/c_reference/build.sh` and its `_O3` twin print identical `nfev`, `minf` and `x` (checked on 90 CDirect and 80 Gablonsky configurations: 3 or 4 objectives, `n` ∈ {2, 3, 5, 7, 10}, budgets 5000 and 50000).
* **Sort.** `HAVE_QSORT_R` is left undefined in `nlopt-shim/nlopt_config.h`, so `nlopt_qsort_r` is NLopt's portable `qsort_r_fallback` on every platform. The crate ports that function literally (`cdirect::port::qsort_r_fallback`); a differential test compares its permutations with the C original.
* **RNG.** The real `util/mt19937ar.c`. The Rust port (`cdirect::port::Mt19937`) is tested draw by draw against `nlopt_init_genrand` / `nlopt_iurand`.

### 1.4 Why `target-cpu=native` is bit-safe

`.cargo/config.toml` builds the crate with `-C target-cpu=native`. That only widens the instruction set LLVM may use. rustc does not enable floating-point contraction or fast-math, so `a * b + c` stays a multiply and an add, and the crate never reassociates: the only parallel code maps the objective over points and never reduces floating-point values. The one way to get an FMA is `f64::mul_add`; it is denied for the whole crate (`clippy.toml` `disallowed-methods`, enforced by `[lints.clippy] disallowed_methods = "deny"` in `Cargo.toml`) and `src/` does not use it. The algorithm cores call only `sqrt` and `fabs`, which are exact, so the platform's libm does not matter either (it can matter for *your objective*).

`benchmarks/check_native_parity.sh` checks this. It builds `test_differential_cdirect` and `test_differential_gablonsky` (feature `nlopt-compare`) twice in separate target directories under `$CARGO_TARGET_DIR/parity/`, once with the default flags (native) and once with `RUSTFLAGS=""` (the target's baseline CPU), runs their default tests serially, and diffs the 14 FNV-1a digests they print (8 CDirect matrices and 6 Gablonsky runs, which cover both engines; each digest has a C and a Rust column). It exits 1 on any difference, a failing test, a missing digest, or if the two builds did not get the expected `rustflags`.

### 1.5 How it is verified

Sizes are configurations per engine unless noted. Run `cargo test --release --features nlopt-compare` for the default sets and add `-- --ignored` for the large ones.

| What | Test file | Size |
|---|---|---|
| CDirect vs C: all six variants, scaled and unscaled | `test_differential_cdirect` | finite matrix 5760 (`--ignored`: 6912); ±inf regions 1600; ±inf with NaN hull slopes 2304; `stopval` 288; seeded randomized 144; random-bounds fuzz 1200; zero-diameter columns 32 (`--ignored`: 8 more at 3e5 evaluations); 96 runs of 30000 evaluations (`--ignored`); 4 non-termination probes × 2 engines in child processes (`--ignored`), each must stop after exactly `max_feval` evaluations like C. NaN objectives: 256 configurations, only termination is required, 189 happen to equal C (§4.2) |
| Gablonsky vs C | `test_differential_gablonsky` | fuzz 1500 (`--ignored`: 6000); every shared objective 960; signed zeros with hidden constraints 108 |
| C FFI vs C | `test_differential_gablonsky_ffi` | `force_stop` raised at call *k*, `start`/`maxtime`, every error path and which outputs it writes |
| Single routines vs C | `test_cdirect_hull_compare` (80000 random point sets, quirk cases), `test_dirchoose_compare`, `test_divide_compare`, `test_thirds_levels_compare`, `test_linked_list_compare`, `test_get_longest_dims_compare`, `test_level_compare`, `test_scaling_compare` | |
| Golden files generated from C | `test_golden_regression` | bitwise `nfev`, `f`, `x` |
| Step-by-step trace vs C | `test_trace_comparison` (`--features nlopt-compare,trace`) | Gablonsky, line by line |
| Rust vs C benchmark rows | `benchmarks/compare_rust_c.sh --full` | 68 rows (36 CDirect, 32 Gablonsky), both engines; exits non-zero on any bitwise difference in `x`, `minf`, `nfev` |
| Native vs baseline-CPU build | `benchmarks/check_native_parity.sh` | 14 digests of the two differential suites (§1.4) |
| `Fast` == `Reference` (no C compiler needed) | `test_engine_equivalence_cdirect`, `test_engine_equivalence_gablonsky` | CDirect: matrix 9600 (`--ignored`: 20736), fuzz 1500 (30000), stop values 1296, long runs 56 (`--ignored`: 300 at 5·10⁴ and 3·10⁵ evaluations). Gablonsky: fuzz 1500 + 1200 (6000), budgets up to 3·10⁵, hidden constraints, capacity exits. `--features cross-check` runs both data-structure sets in lockstep and panics on the first difference |
| Parallel == serial | the same two files | CDirect: matrix 9600 × 2 engines, fuzz 1200 × 2, stop values 1296 × 2, long runs 13 × 2 (`--ignored`: 20736 × 2 and 10000 × 2). Gablonsky: fuzz 400 (per-rectangle and batch modes, both engines), capacity exits, hidden constraints |

Other commands: `cargo test --release --test test_engine_equivalence_cdirect` (and `_gablonsky`), the same with `--features cross-check`, and `benchmarks/compare_rust_c.sh --full`.

## 2. When your NLopt build can differ from this crate

### 2.1 Platform `qsort_r`: ties when sorting dimensions (CDirect)

NLopt calls the C library's `qsort_r` when its configuration defines `HAVE_QSORT_R` on macOS, FreeBSD or Linux (`util/qsort_r.c`); other platforms use the portable fallback, which is also what this crate and the reference use. The only caller is `sort_fv()` in `cdirect.c`, which orders the dimensions by `min(f−, f+)`. The fallback is a stable insertion sort below 7 elements and a Bentley–McIlroy quicksort from 7 on, so a different `qsort_r` can order *equal* keys differently only when all three hold:

* the sorted array has at least **7** entries; it has one entry per dimension, so `n ≥ 7`;
* the division trisects all longest sides: always for `LocallyBiased` and `LocallyBiasedUnscaled`; for `Original` and `OriginalUnscaled` only while all sides are equally long (for example the first division); never for the `Randomized` variants (they trisect one side) and never for the Gablonsky backend (no sorting call);
* two or more dimensions have exactly the same `min(f−, f+)`.

The effect is a different trisection order, hence different rectangles and points, not just different last bits. In a one-off experiment (macOS 15, x86-64, Apple clang 17; not part of the test suite) libc `qsort_r` returned the same permutation as the fallback for every tie-heavy input with `n ≤ 6` (20000 random arrays per size) and a different one for 97% of them at `n = 7`. Building the C reference with `HAVE_QSORT_R` defined, and nothing else changed, changed the end result in 4 of 54 CDirect configurations with `n ≥ 7` (all at `n = 7`: Rosenbrock and a shifted sphere) and in none of the 72 with `n ≤ 6` (three objectives, `n` ∈ {2, 3, 5, 6, 7, 8, 10}, three algorithms, 5000 and 50000 evaluations). FreeBSD and glibc were not tested. To match this crate, build NLopt with `HAVE_QSORT_R` undefined, keep `n ≤ 6`, or use a `Randomized` variant.

### 2.2 Randomized variants and seeding

`Randomized` and `LocallyBiasedRandomizedUnscaled` draw from MT19937 (`nlopt_iurand(n)` is `genrand_int32() % n`), once per division of a rectangle that has more than one longest side, to pick the side. NLopt's generator is thread-local; `nlopt_optimize()` seeds it from `gettimeofday` plus the thread id unless `nlopt_srand()` was called in that thread, and a later run continues the same stream. A stock NLopt run of these variants is therefore not reproducible.

This crate gives every run a private generator seeded with `DirectOptions::seed` (builder: `.seed(n)`), **default 5489**, MT19937's canonical seed; only the low 32 bits are used, as in `nlopt_init_genrand`. A run equals NLopt's exactly when NLopt was seeded with `nlopt_srand(seed)` immediately before the call. The other variants ignore the seed.

```rust
use direct_nlopt::{DirectAlgorithm, DirectBuilder, Engine, Result};

fn main() -> Result<()> {
    let result = DirectBuilder::new(|x: &[f64]| x.iter().map(|v| v * v).sum(), vec![(-5.0, 5.0); 8])
        .algorithm(DirectAlgorithm::Randomized)
        .seed(1234)                // default 5489
        .engine(Engine::Reference) // default Engine::Fast
        .max_feval(5000)
        .minimize()?;
    println!("{} evaluations, f = {}", result.nfev, result.fun);
    Ok(())
}
```

### 2.3 Build flags

* NLopt's CMake file adds `-ffp-contract=off` for GNU and Clang compilers (option `DISABLE_FP_CONTRACT`, default ON) and builds `Release` by default, so a stock NLopt uses the same contraction setting as the reference. A build that turns the option off, or a compiler outside GNU/Clang, can fuse multiply-adds. In a one-off experiment (not part of the test suite) the sources of `benchmarks/c_reference/build.sh` were compiled with `-O2 -march=native -ffp-contract=fast` on an FMA-capable x86-64 CPU, once for the NLopt files only and once for the driver file that holds the objectives only. With FMA only in the NLopt code the results changed in 30 of 45 CDirect and 18 of 30 Gablonsky configurations (3 objectives, `n` ∈ {2, 3, 5, 7, 10}); with FMA only in the objective, in 20 of 45 and 14 of 30. Compilers that fuse by default on other targets (for example GCC on AArch64) were not tested.
* Your objective is compiled by your compiler. If it is contracted, its values differ from the same formula in Rust, which never fuses, and the trajectory changes with them.

### 2.4 `nlopt_optimize()` versus the routines compared here

The reference exercises `cdirect()` and `direct_optimize()`. `nlopt_optimize()` wraps them and differs in these ways (read from the 2.10.1 source, not run):

* **`GN_DIRECT_NOSCAL`, `GN_DIRECT_L_NOSCAL`, `GN_DIRECT_L_RAND_NOSCAL` all run DIRECT-L.** In `api/optimize.c:577-583` the `*_NOSCAL` case computes `which_alg` from comparisons with the *scaled* enumerators (`algorithm != NLOPT_GN_DIRECT`, `algorithm == NLOPT_GN_DIRECT_L_RAND`); the first is always true and the second always false there, so `cdirect_unscaled()` receives `which_alg = 13` for all three names. `GN_DIRECT_NOSCAL` is therefore not original DIRECT and `GN_DIRECT_L_RAND_NOSCAL` is not randomized. This crate's `OriginalUnscaled` is `cdirect_unscaled(.., which_alg = 0)` and `LocallyBiasedRandomizedUnscaled` is `cdirect_unscaled(.., which_alg = 16)`: the algorithm each name intends, bit for bit what calling `cdirect_unscaled()` with that `which_alg` does (that is what the differential suite compares), but not what `nlopt_optimize()` runs for those two names. To reproduce `nlopt_optimize(GN_DIRECT_NOSCAL)` or `nlopt_optimize(GN_DIRECT_L_RAND_NOSCAL)` use `LocallyBiasedUnscaled`; no RNG is involved. The scaled names are not affected (`GN_DIRECT` → 0, `GN_DIRECT_L` → 13, `GN_DIRECT_L_RAND` → 16; the expression was evaluated against the real enumerators).
* It requires finite bounds (`NLOPT_INVALID_ARGS` otherwise) and eliminates dimensions with `lb == ub`. The public API of this crate does both for all eight variants, reporting non-finite bounds as `Err(InvalidBounds)` (§4.4), so there it is not a deviation from NLopt; the low-level `direct::Direct::new` and the FFI keep `direct_optimize()`'s behaviour and do not check finiteness.
* It seeds the RNG from the clock (§2.2).
* For the two `ORIG_DIRECT` algorithms it calls the objective through `f_direct`: NaN and ±inf values, and violated constraints, mark the point as "undefined" (infeasible). It passes `max_iter = -1`, `volume_reltol = xtol_rel^n` and `fglobal = stopval`.
* It maps result codes. `direct_optimize()`'s `-6` has no case in the switch, so `nlopt_optimize` returns `NLOPT_SUCCESS` for it, and `-3`/`-4`/`-5` become `NLOPT_FAILURE`.

§3 and §4 say which of these this crate follows.

## 3. NLopt behaviour reproduced on purpose

These look like bugs, or like arbitrary choices, but define NLopt's results, so they are copied.

| Behaviour | What C does | Effect | Where |
|---|---|---|---|
| `dirreplaceinf_` indexes the side-length array transposed (Gablonsky) | The box of an infeasible rectangle *i* is built from `length[i + j*n]` (`DIRsubrout.c:572`); every other routine uses `length[j + i*n]` | For `n = 1` nothing; for `n ≥ 2` the box is made from unrelated rectangle/dimension entries, which changes which feasible value replaces an infeasible one. Only runs with infeasible points are affected | `RectangleStorage::flagged_box`, `replace_infeasible_walk` |
| Hull pop-loop quirk (CDirect) | `convex_hull()` looks back with `t2 = hull[it2--]; … if (it2 < 0) break;`, leaving the loop before the turn test when `t2` is the first hull point | The second hull vertex is never removed, even when it is not convex: the set of rectangles tried for division differs from a textbook lower hull | `cdirect::port::convex_hull`; the `Fast` hull walk |
| Hull entries see post-division state (CDirect) | The hull array holds pointers to the live rectangle records and `divide_rect()` rewrites a divided rectangle's diameter in place | The slope test of a later hull point uses the *new* diameter of earlier points divided in the same pass, which changes which later rectangles qualify | `Search::divide_hull_pass` overwrites the hull entry after each division |
| Key order with C comparisons (CDirect) | The tree compares with `<` / `>` on doubles, then on age | `-0.0` and `+0.0` are equal keys, then the older rectangle comes first | `RectKey::cmp` |
| `MIN` / `MAX` macros | `MIN(a,b)=(a)<(b)?(a):(b)`, `MAX(a,b)=(a)>(b)?(a):(b)`: the second operand wins whenever the comparison is false (a NaN operand, or `-0.0` against `+0.0`), unlike `f64::min`/`max` | The operand order is kept at every C site: CDirect `K = MAX(K1, K2)` in the slope test and `MIN(f−, f+)` in the dimension sort; Gablonsky `fmax`, `dirreplaceinf_` (`MIN` fold, `MAX(fmax + 1, f)`), `dirdivide_` weights, the `dirchoose_` threshold, Jones' epsilon update. For CDirect, `f64::min`/`max` would give the same results (a NaN slope only occurs at a point whose value is ±inf, where the test is false either way), so there this is insurance rather than something you will see | `c_min`/`c_max` in `cdirect.rs` and `storage.rs` |
| Stop checks (CDirect) | After every evaluation except the very first: forced stop, then `minf < stopval` (strict), then max evaluations, then max time. At the end of an iteration that lowered `minf`: `minf <= stopval` | A `stopval` equal to the exact minimum does not stop the run mid-iteration (`fglobal = 0` on a sphere whose centre is the optimum never stops it) | `Search::check_stop`, `Search::drive` |
| Stop checks (Gablonsky) | At the end of each iteration, in this order: volume tolerance, sigma tolerance, `fglobal` (non-strict, `minf <= fglobal` with `fglobal_reltol = 0`), then the budget `numfunc > max_feval`. `force_stop` is polled before and after every objective call, `max_time` after each rectangle's sample points | `nfev` can exceed `max_feval` by up to one iteration; after a stop `nfev` is C's `numfunc`, which does not count the points of an aborted rectangle | `Direct::run`, `Direct::evaluate_sample_points` |
| Budget and capacity rules (Gablonsky) | `max_feval = 0` means 100000 evaluations; `max_iter = 0` means `MAXFUNC/5` iterations; storage is `MAXFUNC = max_feval + 1000 + max_feval/2` rectangles and `MAXDEEP = max_iter + 1000` levels (`MAXFUNC/5` when `max_iter = 0`), selection arrays hold `MAXDIV = 5000`; `max_iter = N` runs N−1 main iterations | Running out of rectangles ends with `-4`, out of levels or `MAXDIV` with `-6` (§4.5). If no feasible point exists when the budget is reached, C raises the budget by `max_feval` again and keeps going, until its iteration cap or the rectangle storage ends the run | `storage::c_capacities`, `Direct::run` |
| Non-finite objective values | Gablonsky: NaN/±inf are *infeasible* (hidden constraint), as `nlopt_optimize`'s `f_direct` flags them; a bare `direct_optimize()` would store the value. CDirect: ±inf are ordinary values | Gablonsky replaces an infeasible value from nearby feasible ones (see the transposed index above) and never returns ±inf; CDirect keeps ±inf raw, so `-inf` can become the minimum and be returned | `Evaluator::eval`; `Search::stored` |
| RNG details (CDirect) | MT19937, `% n` draws, in C's order | The same random choices for the same seed (§2.2) | `cdirect::port::Mt19937` |
| Result when nothing improves (CDirect) | `x` keeps the caller's `x0` (scaled variants: after the `(x0 − lb)/(ub − lb)` → `lb + x·(ub − lb)` round trip), `minf = +inf` | This crate has no `x0`; it behaves as if `x0` were the box centre, round trip included | `CDirect::minimize` |

## 4. Deliberate differences (opt-ins and safety)

| Feature | Default | What C does | To get C's behaviour |
|---|---|---|---|
| Parallel evaluation | off (`parallel: false`) | Always sequential | Leave it off (§4.1) |
| NaN as hidden constraint, CDirect | automatic, only when the objective returns NaN | NaN enters the tree key; `<` and `>` are both false, so the order is not a strict weak order and the outcome depends on tree shape (§4.2) | Return `f64::INFINITY` instead of NaN: ±inf is stored raw, as in C |
| Constraints (`add_linear_constraint`, `linear_constraints`, `add_nonlinear_constraint`) | none | `nlopt_add_inequality_constraint` is accepted only for the two `ORIG_DIRECT` algorithms (`f_direct`: objective first, then constraints; violated if `> 0`) and rejected with `NLOPT_INVALID_ARGS` for the six CDirect ones. This crate accepts them on all eight variants, checks them *before* the objective, and returns `+inf` without calling the objective at a violating point (a NaN constraint value counts as satisfied, as in C) | Do not use them; fold them into the objective: return NaN/±inf (Gablonsky) or `+inf` (CDirect) |
| `max_iter` on CDirect | 0 (off) | `cdirect()` has no iteration limit | Leave 0 |
| Callback (`with_callback`) | none | None (a stop is requested from the objective via `nlopt_force_stop`) | Leave unset (§4.3) |
| Fixed dimensions (`lb == ub`) | eliminated by the public builder API | `nlopt_optimize` eliminates them (same); `direct_optimize()` returns `-1`; `cdirect()` accepts them | `direct::Direct::new` (rejects, `-1`), `CDirect::new` (accepts), or the FFI (rejects) (§4.4) |
| Gablonsky error codes `-3` … `-6` | `Ok(DirectResult)` with the code, `success == false` | `direct_optimize()` returns the code with `x`/`minf` written | Nothing to do; test `result.return_code` (§4.5) |
| Reads and writes that are undefined in C | clean `-6` (or `Err(MaxFevalTooBig)`) | Out-of-bounds access, `int` overflow | n/a (§4.6) |
| Panic in the FFI | contained, returns `-5` | Cannot panic | n/a (§4.7) |
| Engine | `Engine::Fast` | One implementation | `Engine::Reference`, the literal port; results are identical (§4.8) |

### 4.1 Parallel evaluation

`parallel: true` (builder `.parallel(true)`, `.min_parallel_evals(n)`) evaluates the objective with rayon; the objective must be `Send + Sync` (already required). For an objective that is a pure function of `x`, **the result is bit-identical to the serial run**: `x`, `fun`, `nfev`, `nit`, the return code and the callback sequence. What differs is how the objective is called:

* it is called concurrently and out of order, so an objective that depends on call order or keeps unsynchronised state sees something different;
* CDirect evaluates ahead of time the points of the rectangles it expects to divide, then replays the serial algorithm on those values: same slope tests with the live minimum, same RNG draws, same stop checks after every counted evaluation. Values that turn out not to be needed are discarded and **not counted in `nfev`, but the objective did see them**; the measured share is the *wasted calls* column of [`PERFORMANCE.md` §5.1](PERFORMANCE.md#51-cdirect-parallel_speedup_report). Speculation never goes beyond the remaining `max_feval`;
* the Gablonsky backend (`parallel`: the points of one rectangle; `parallel_batch`: all selected rectangles of an iteration in one batch, set with `.parallel_batch(true)` or through `DirectOptions`) evaluates exactly the points the serial run evaluates, applies them in serial order, and ends capacity exits (`-4`, `-6`) at the same rectangle;
* where a run stops is timing-dependent for `max_time` (wall clock; in parallel mode the stop can also land anywhere in a batch) and, with the low-level `Direct`, for a stop requested by the objective itself through `Direct::force_stop`. Callback stops are checked between iterations and stay deterministic;
* `min_parallel_evals` (default 4, the builder clamps it to at least 1) is the smallest batch that runs in parallel: the points of a rectangle (`parallel`), of an iteration (`parallel_batch`) or the speculative points of an iteration (CDirect). Smaller batches take the serial path. Speedups depend on the objective's cost and the dimension; they are in [`PERFORMANCE.md`](PERFORMANCE.md).

### 4.2 CDirect and NaN

`cdirect.c` has no handling of NaN; with NaN keys its tree order is meaningless. Here a NaN value is stored as a `+inf` placeholder and counted in `nfev`. At the start of each iteration, once a finite value exists, every placeholder rectangle is re-valued: the smallest finite value among rectangles whose centre lies in its box plus `1e-6·|value|` (the constant is an `f32`), else the largest finite value seen plus 1. NaN never becomes the minimum. Before the first finite value the placeholder behaves exactly like `+inf`; an objective that is NaN (or `+inf`) everywhere stops at `max_feval` with the box centre and `fun = inf`. Runs that never see NaN are not affected. For comparison, 189 of the 256 NaN test configurations happen to equal C. The Gablonsky backend treats NaN as infeasible, as C does (§3).

### 4.3 Callbacks and iteration limits

`with_callback(|x, f, nfev, nit| -> bool)` receives the best point in the caller's coordinates. CDirect calls it after every iteration that does not end the run; the Gablonsky backend after every iteration that improved the best point (so never when the centre is the optimum). Returning `true` ends the run with `DirectReturnCode::ForcedStop` (`-102`, `success == false`, a normal `Ok` result). A callback that always returns `false` leaves results bit-identical. `max_iter` on CDirect stops after that many iterations with `MaxIterExceeded`. On the Gablonsky backend `max_iter = N` runs N−1 iterations, as in C (§3).

### 4.4 Fixed dimensions and bounds

The public API (`DirectBuilder::minimize`, `direct_optimize`, `minimize`, `minimize_l`, `minimize_randomized`) does what `nlopt_optimize` does with the bounds, on all eight variants:

* the bounds are checked first, before the objective is called and before fixed dimensions are eliminated, in dimension order: a NaN or infinite `lb` or `ub` (NLopt's `finite_domain` check) or `ub < lb` is `Err(InvalidBounds)`, carrying the first offending dimension in the caller's numbering. `(inf, inf)` is therefore an error, not a fixed dimension;
* when some `lb[i] == ub[i]` (the `elimdim` wrapper), the backend optimises the remaining dimensions; the objective, the constraints and the callback still receive full-dimension points, and the returned `x` is expanded. If every dimension is fixed the objective is evaluated once, `nfev` is 1 and the code is `NoFreeDimensions` (`7`, `success == true`; NLopt returns `NLOPT_SUCCESS` and its counter stays 0).

The low-level constructors keep the validation of the C routine they port, which is what the differential suites exercise: `direct::Direct::new` and the FFI reject `ub <= lb` (`-1`) and do not check finiteness, like `direct_optimize()`; `CDirect::new(..).minimize()` returns `Err(InvalidBounds)` for non-finite bounds or `lb > ub` and accepts `lb == ub`, like `cdirect()` plus NLopt's finite-domain check. Dimension 0 is `Err(InvalidArgs)` on every path (FFI: `-101`).

### 4.5 Gablonsky error codes

`-3` … `-6` are results, not errors, as `direct_optimize()` reports them: the code is in `return_code` and `minf`, `x` and `nfev` follow C. `-4` is "no free rectangle slots left". C produces `-6` in two places: the depth limit (`actdeep + 1 >= MAXDEEP`, then `x` is the best point) and an overflow of `MAXDIV` in `dirdoubleinsert_` (Original only). For `-4` and the `dirdoubleinsert_` `-6`, C skips its final `x` computation, so `x` is C's scratch buffer: the normalised `[0,1]^n` coordinates of the last point handed to the objective, after the unscale/rescale round trip of `dirinfcn_`, not scaled to the bounds. C's serial code never produces `-3` or `-5`; the FFI uses `-5` for a caught panic. `-1`, `-2`, `-100` and `-101` are `Err`; the FFI returns the same integers and leaves `x` and `minf` untouched for exactly those four.

### 4.6 Undefined behaviour in C

Where C reads or writes outside an array, this crate stops with `-6` (`CapacityExceeded`) instead:

* a rectangle whose level would index past `anchor[]` (`dirinsertlist_`);
* `dirchoose_` producing more non-empty levels than `MAXDIV` (C writes past `s`), or reading a `levels[]` entry C never initialises (for `GablonskyOriginal` only `(MAXDEEP/n)*n` of the `MAXDEEP + 1` entries are set);
* the volume and sigma tests indexing `thirds[]` or `levels[]` beyond what was filled.

Also: a `max_feval` or `max_iter` large enough to overflow C's `int` capacities returns `Err(MaxFevalTooBig)` (`-2`) instead of undefined arithmetic; `dirreplaceinf_` in C keeps `a[32]`, `b[32]`, `x[32]` on the stack, so a problem with more than 32 dimensions and infeasible points overflows them, while this crate sizes them by `n` and has no such limit; and a force stop on the very first evaluation, where C reads an uninitialised `minpos`, returns the box centre. These cases are excluded from the differential suites because C's behaviour is undefined.

### 4.7 FFI panic containment

No panic crosses the C boundary: `direct_nlopt_optimize*` catches unwinding and returns `-5` (`DIRECT_NLOPT_SAMPLE_FAILED`). Arguments are checked: a NULL objective, bounds, `x` or `minf`, `dimension < 1` and an unknown `direct_algorithm` return `-101`. The FFI always runs serially with the default engine (there is no engine argument), treats NaN/±inf and `*undefined_flag != 0` as infeasible, ignores `logfile`, and takes `start`/`maxtime` on the clock of `direct_nlopt_seconds()` (origin: its first call in the process), not `nlopt_seconds()`; take `start` from `direct_nlopt_seconds()` immediately before the call.

### 4.8 `Engine::Fast` and `Engine::Reference`

`DirectOptions::engine` / `DirectBuilder::engine` choose the data structures. **Both return identical results** (same objective-call sequence, `x`, `minf`, `nfev`, `nit`, return code). `Fast` is the default. `Reference` is the literal port of the C structures, the oracle for the equivalence tests and the fallback. CDirect `Fast` keeps rectangles in a slab with one ordered column per diameter and reads the hull from the first node of each column; Gablonsky `Fast` mirrors the per-depth lists whose walks are expensive positionally (a level is walked as in C until at least 8 insertions visited 16 nodes or more on average) and answers `dirreplaceinf_` from a k-d tree. Both fall back to the C algorithm when an assumption of the fast path breaks, and stay there: CDirect switches to the reference hull for the rest of the run (for example when a non-finite slope meets a zero-diameter column); Gablonsky retires a single per-depth list from the positional mirror for the rest of the run once it receives an infeasible, replaced or force-stopped node. `--features cross-check` runs the fast structures in lockstep with the reference ones and panics with a diagnostic on the first difference (testing only, slow).

### 4.9 Smaller API differences

| Topic | C | This crate |
|---|---|---|
| Result | `x`, `minf`, a code | also `nit`, `success` (code > 0), `message` |
| `max_feval = 0` | `cdirect`: no limit; `direct_optimize`: 100000 | the same split |
| `fglobal_reltol > 0` on CDirect | no such parameter (`stopval` only) | extension: threshold `fglobal + reltol·abs(fglobal)` (`reltol` if `fglobal == 0`), same strict comparison; the default 0 is exactly `stopval` |
| `magic_eps_abs`, `volume_reltol`, `sigma_reltol` | `direct_optimize` only | the same: CDirect ignores them |

## 5. Not implemented

* **`algs/cdirect/hybrid.c`** (`cdirect_hybrid`: a hybrid inspired by DIRECT that runs a local optimizer inside each rectangle and then takes the largest remaining one). NLopt compiles it, but no `nlopt_algorithm` dispatches to it (in the 2.10.1 tree its only references are its own definition and the declarations in `cdirect.h`), so no NLopt user can select it. It has nothing to do with `GN_DIRECT_L_RAND`, which runs `cdirect()` with `which_alg = 16`.
* **`algs/direct/DIRparallel.c`**, Gablonsky's parallel driver (a master/worker program with process-id helper routines). NLopt does not build it: its CMake source list has `DIRserial.c` only. Parallelism here is rayon (§4.1), not a port of it.
* **NLopt's stopping object** (`nlopt_stopping`). Present: maximum evaluations (`max_feval`), maximum time (`max_time`), `stopval` (`fglobal`, plus the `fglobal_reltol` extension), a stop requested by a callback (and, on the Gablonsky backend, by the FFI's `force_stop` flag or `Direct::force_stop`), the Gablonsky tolerances `volume_reltol` and `sigma_reltol` (NLopt sets the first from `xtol_rel^n`), and `max_iter` (Gablonsky as in C, CDirect as an extension). Absent: `ftol_rel`, `ftol_abs` (`cdirect` tests them at the end of each iteration), `xtol_rel`, `xtol_abs` (`cdirect`'s `small()` test; the Gablonsky counterpart exists only as `volume_reltol`), `x_weights` and the stop messages. CDirect behaves like NLopt with its default tolerances: `ftol` never fires, and the `xtol` test (`VolTol`) only fires when every rectangle divided in an iteration has width 0.
* **Top-level `nlopt_opt` features**: an initial point `x0`, `maximize`, `nlopt_set_param` (the DIRECT parameters are `DirectOptions` fields), equality constraints, `nlopt_srand` (use the `seed` option). The FFI accepts `logfile` for signature compatibility and ignores it, so there is no DIRECT progress log.
* **A C entry point for the six CDirect variants.**
