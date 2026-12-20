# direct-nlopt-rs

A Rust implementation of [NLOPT](https://github.com/stevengj/nlopt)'s DIRECT (DIviding RECTangles) and DIRECT-L global optimization algorithms — **both** of NLopt's DIRECT code bases — that reproduces the C results bit for bit, with a fast engine and optional rayon parallelization.

## Overview

DIRECT is a deterministic, derivative-free global optimization algorithm for finding the global minimum of a function over a bounded domain. It works by recursively subdividing the search space into hyperrectangles and evaluating the objective at their centers. No gradients, smoothness assumptions, or convexity are required.

This crate ports **both** of NLOPT's DIRECT implementations to Rust:

1. **Gablonsky Fortran→C translation** ("Gablonsky" backend, `algs/direct/`) — Translated from Gablonsky's original Fortran code by Steven G. Johnson. Uses Struct-of-Arrays (SoA) layout with linked lists. Supports DIRECT (Jones 1993) and DIRECT-L (Gablonsky 2001).

2. **SGJ C re-implementation** ("CDirect" backend, `algs/cdirect/`) — From-scratch C implementation by Steven G. Johnson using red-black trees. Supports DIRECT, DIRECT-L, randomized variants, and unscaled coordinate modes.

### Fidelity

In serial mode (`parallel: false`) both backends are **bit-identical to the pinned NLopt C reference** (NLopt 2.10.1 sources compiled with `-O2 -ffp-contract=off`, no `-march`, NLopt's portable `qsort_r` fallback and the real MT19937 generator), for **both engines** (`Engine::Reference` and `Engine::Fast`, see [Engines](#engines)): the same points are passed to the objective in the same order, and `x`, `fun`, `nfev` and the return code are equal bit for bit. Parallel runs return the same results as serial runs (see [Parallelization](#parallelization)). The claim is enforced by differential test suites that compile the C code and compare every evaluated point ([Testing against C](#testing-against-c)).

What NLopt does not have is either an opt-in or an automatic extension of the public API. *Opt-ins*: parallel evaluation, the progress callback, linear/nonlinear constraints, and `max_iter` and a positive `fglobal_reltol` on CDirect. *Automatic* (no switch): NaN as a hidden constraint on CDirect (only when the objective returns NaN), elimination of fixed dimensions (`lb == ub`), and `Err(InvalidBounds)` for non-finite bounds on all variants; the last two do what `nlopt_optimize()` does rather than the raw `direct_optimize()`. [`DIFFERENCES.md`](DIFFERENCES.md) states the precise contract and every caveat — including that stock NLopt builds use the platform's `qsort_r`, so NLopt itself is platform-dependent for ties from 7 dimensions up ([§2.1](DIFFERENCES.md#21-platform-qsort_r-ties-when-sorting-dimensions-cdirect): CDirect orders the trisected dimensions with `qsort_r`; the pinned reference uses NLopt's portable fallback, which the Rust code reproduces).

## Usage

Add to your `Cargo.toml` (the library is imported as `direct_nlopt`):

```toml
[dependencies]
direct-nlopt-rs = "0.1"
# or from a checkout:
# direct-nlopt-rs = { path = "../direct-nlopt-rs" }
```

### Quick Start

```rust
use direct_nlopt::minimize;

// Simple: minimize sphere function with DIRECT-L (default)
let result = minimize(
    |x: &[f64]| x.iter().map(|xi| xi * xi).sum(),
    &vec![(-5.0, 5.0), (-5.0, 5.0)],
    500,
).unwrap();
println!("Minimum: {:.6} at {:?}", result.fun, result.x);
assert!(result.fun < 1e-2);
```

### Builder Pattern

```rust
use direct_nlopt::{DirectBuilder, DirectAlgorithm};

let result = DirectBuilder::new(
    |x: &[f64]| {
        // Rosenbrock function
        100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2)
    },
    vec![(-5.0, 5.0), (-5.0, 5.0)],
)
.algorithm(DirectAlgorithm::GablonskyLocallyBiased)
.max_feval(5000)
.parallel(true)
.minimize()
.unwrap();

assert!(result.fun < 0.01);
```

### Full Configuration

```rust
use direct_nlopt::{direct_optimize, DirectOptions, DirectAlgorithm, DIRECT_UNKNOWN_FGLOBAL, Engine};

let result = direct_optimize(
    |x: &[f64]| x.iter().map(|xi| xi * xi).sum(),
    &vec![(-5.0, 5.0); 3],
    DirectOptions {
        max_feval: 5000,
        max_iter: 200,
        max_time: 30.0,
        magic_eps: 1e-4,
        magic_eps_abs: 0.0,
        volume_reltol: 0.0,
        sigma_reltol: -1.0,
        fglobal: DIRECT_UNKNOWN_FGLOBAL,
        fglobal_reltol: 0.0,
        algorithm: DirectAlgorithm::GablonskyLocallyBiased,
        parallel: true,
        parallel_batch: false,
        min_parallel_evals: 4,
        seed: 5489,
        engine: Engine::Fast,
    },
).unwrap();
assert!(result.success);
```

`DirectOptions::default()` is: all limits off (`0`), `magic_eps: 0.0`, `magic_eps_abs: 0.0`, `volume_reltol: 0.0`, `sigma_reltol: -1.0`, `fglobal: DIRECT_UNKNOWN_FGLOBAL` (`-inf`), `fglobal_reltol: 0.0`, `algorithm: LocallyBiased`, `parallel: false`, `parallel_batch: false`, `min_parallel_evals: 4`, `seed: 5489`, `engine: Fast`. A `0` limit is "no limit" on CDirect; on Gablonsky it selects C's defaults (see [Termination Criteria](#termination-criteria)). Which options each backend uses is listed in the same section.

### Callback for Progress Monitoring / Early Stopping

```rust
use direct_nlopt::{DirectBuilder, DirectAlgorithm};

let result = DirectBuilder::new(
    |x: &[f64]| x.iter().map(|xi| xi * xi).sum(),
    vec![(-5.0, 5.0), (-5.0, 5.0)],
)
.max_feval(5000)
.algorithm(DirectAlgorithm::LocallyBiased)
.with_callback(|x_best, f_best, nfev, nit| {
    println!("Iteration {nit}: f={f_best:.6e}, nfev={nfev}");
    f_best < 1e-6  // return true to stop early
})
.minimize()
.unwrap();
```

The callback gets the best point in your coordinates and returns `true` to stop with `DirectReturnCode::ForcedStop`. CDirect calls it after every iteration that does not end the run; Gablonsky after every iteration that improved the best point. It is not part of NLopt.

### Hidden Constraints (Infeasible Regions)

Return `f64::NAN` to mark a point as infeasible. Both backends re-value such a point from the feasible points near it, so the search is steered away from the infeasible region without a penalty constant: the point takes the smallest feasible value found in its neighbourhood (plus `1e-6·|f|`). Where there is no feasible neighbour, Gablonsky leaves the value at `+inf` (as C does) and CDirect uses `fmax + 1`:

```rust
use direct_nlopt::{DirectBuilder, DirectAlgorithm};

let result = DirectBuilder::new(
    |x: &[f64]| {
        // Infeasible outside unit circle
        if x[0] * x[0] + x[1] * x[1] > 1.0 {
            return f64::NAN;
        }
        (x[0] - 0.3).powi(2) + (x[1] - 0.4).powi(2)
    },
    vec![(-2.0, 2.0), (-2.0, 2.0)],
)
.algorithm(DirectAlgorithm::GablonskyLocallyBiased)
.max_feval(1000)
.minimize()
.unwrap();
```

How non-finite values are treated differs by backend:

| Objective returns | Gablonsky | CDirect |
|---|---|---|
| `NaN` | infeasible (hidden constraint) | hidden constraint — **extension**: NLopt's tree comparator is not a strict weak order on NaN, so C has no defined behaviour there |
| `+inf` | infeasible | stored as an ordinary value (NLopt's behaviour) |
| `-inf` | infeasible | stored as an ordinary value; it can become the minimum (NLopt's behaviour) |

On the Gablonsky backend, as in C, the evaluation budget keeps being renewed (`numfunc + max_feval`) until the first feasible point has been found, so a run whose objective is infeasible everywhere ends only at C's iteration cap (`MaxIterExceeded`) or when the rectangle storage is exhausted (`-4`), whichever comes first.

Linear and nonlinear inequality constraints are available on the builder. They wrap the objective so that a violated constraint returns `+inf` *without* calling the objective (`+inf` is infeasible on Gablonsky and a very large value on CDirect):

```rust
use direct_nlopt::DirectBuilder;

let result = DirectBuilder::new(
    |x: &[f64]| (x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2),
    vec![(-5.0, 5.0), (-5.0, 5.0)],
)
.add_linear_constraint(vec![1.0, 1.0], 2.0) // x0 + x1 <= 2
.max_feval(1500)
.minimize()
.unwrap();
assert!(result.x[0] + result.x[1] <= 2.0);
```

### Fixed Dimensions

Dimensions with `lb[i] == ub[i]` are accepted by the builder API (`DirectBuilder`, `direct_optimize`, `minimize*`) and eliminated like NLOPT's `nlopt_optimize()` does: the objective still receives full-dimension points with the fixed coordinates equal to the bound, and the returned `x` is full-dimension. If every dimension is fixed the objective is evaluated once (`DirectReturnCode::NoFreeDimensions`). The low-level `Direct` core and the C FFI reject `lb == ub`, as C's `direct_optimize()` does.

Bounds are validated before anything else: on all eight variants a NaN or infinite `lb` or `ub`, or `ub < lb`, returns `Err(DirectError::InvalidBounds { dim })` (the first offending dimension, numbered as you passed them) before the objective is called and before any fixed dimension is eliminated, so `(inf, inf)` is an error, not a fixed dimension. NLopt's `nlopt_optimize()` rejects non-finite bounds for every DIRECT algorithm as well. The low-level `Direct::new` and the C FFI follow C's `direct_optimize()`, which does not check finiteness.

```rust
use direct_nlopt::DirectBuilder;

let result = DirectBuilder::new(
    |x: &[f64]| (x[0] - 1.0).powi(2) + x[1] + (x[2] + 1.0).powi(2),
    vec![(-4.0, 4.0), (2.5, 2.5), (-4.0, 4.0)], // x[1] is fixed at 2.5
)
.max_feval(500)
.minimize()
.unwrap();
assert_eq!(result.x.len(), 3);
assert_eq!(result.x[1], 2.5);
```

## Algorithm Variants

| Rust Variant | NLOPT Name | Backend | Description |
|---|---|---|---|
| `DirectAlgorithm::Original` | `GN_DIRECT` | CDirect | Jones' original DIRECT (1993) |
| `DirectAlgorithm::LocallyBiased` | `GN_DIRECT_L` | CDirect | DIRECT-L, locally biased (**default**) |
| `DirectAlgorithm::Randomized` | `GN_DIRECT_L_RAND` | CDirect | DIRECT-L with randomized tie-breaking |
| `DirectAlgorithm::OriginalUnscaled` | `GN_DIRECT_NOSCAL` † | CDirect | Original, unscaled coordinates |
| `DirectAlgorithm::LocallyBiasedUnscaled` | `GN_DIRECT_L_NOSCAL` | CDirect | DIRECT-L, unscaled |
| `DirectAlgorithm::LocallyBiasedRandomizedUnscaled` | `GN_DIRECT_L_RAND_NOSCAL` † | CDirect | DIRECT-L randomized, unscaled |
| `DirectAlgorithm::GablonskyOriginal` | `GN_ORIG_DIRECT` | Gablonsky | Jones' original via Fortran translation |
| `DirectAlgorithm::GablonskyLocallyBiased` | `GN_ORIG_DIRECT_L` | Gablonsky | DIRECT-L via Fortran translation |

† These two run `cdirect_unscaled()` with the intended `which_alg` (0 / 16). `nlopt_optimize()` with the corresponding NLopt name actually runs DIRECT-L unscaled (`which_alg = 13`) for all three `*_NOSCAL` names, because NLopt 2.10.1's dispatch in `src/api/optimize.c` compares against the scaled enum values. To reproduce NLopt's behaviour use `LocallyBiasedUnscaled`. Details: [`DIFFERENCES.md` §2.4](DIFFERENCES.md#24-nlopt_optimize-versus-the-routines-compared-here).

The two backends differ in more than the data structures:

| | CDirect | Gablonsky |
|---|---|---|
| Parallel evaluation | `parallel` (speculative replay of a whole iteration); `parallel_batch` is ignored | `parallel` (per rectangle) and `parallel_batch` (all rectangles of an iteration) |
| Non-finite objective values | NaN = hidden constraint (extension); `±inf` stored raw | NaN, `+inf`, `-inf` = infeasible |
| Randomized variants and `seed` | yes | no |
| Options used | `max_feval`, `max_time`, `magic_eps`, `fglobal` (= NLopt's `stopval`), plus the extensions `max_iter`, `fglobal_reltol`, callback | `max_feval`, `max_iter`, `max_time`, `magic_eps` (negative = Jones' update formula), `magic_eps_abs`, `volume_reltol`, `sigma_reltol`, `fglobal`/`fglobal_reltol`, plus the callback |
| Via the C FFI | no | yes |

### Randomized variants and the seed

`Randomized` and `LocallyBiasedRandomizedUnscaled` break ties with NLopt's MT19937 generator. The run owns a private generator initialised from `DirectOptions::seed` (builder: `.seed(n)`), exactly as `nlopt_srand(seed)` would; the **default seed is 5489**, MT19937's canonical seed, so runs are reproducible (stock NLopt seeds from the clock unless the caller invokes `nlopt_srand`). All other variants ignore the seed.

```rust
use direct_nlopt::{DirectBuilder, DirectAlgorithm};

let run = |seed: u64| {
    DirectBuilder::new(
        |x: &[f64]| x.iter().map(|xi| (xi - 0.3).abs()).sum(),
        vec![(-5.0, 5.0); 4],
    )
    .algorithm(DirectAlgorithm::Randomized)
    .max_feval(2000)
    .seed(seed)
    .minimize()
    .unwrap()
};
assert_eq!(run(7).x, run(7).x); // same seed, same run
```

### Which Variant to Choose?

- **`LocallyBiased` (default)**: Good general-purpose choice. Uses the SGJ cdirect backend. Supports parallelization.
- **`GablonskyLocallyBiased`**: Equivalent algorithm via the Gablonsky backend. Supports parallelization (`parallel`, `parallel_batch`), the volume/sigma stopping rules and the C FFI, and produces identical results to NLOPT's `GN_ORIG_DIRECT_L`.
- **`Original`**: Jones' original DIRECT. Less locally biased — better for highly multimodal functions but slower to converge near optima. Supports parallelization.
- **`Randomized`**: Breaks ties randomly. Can help escape symmetry traps. Supports parallelization.

For hidden constraints return NaN, which both backends understand; only the Gablonsky backend also treats `±inf` as infeasible.

## Engines

Both backends can run on one of two engines, selected with `DirectOptions::engine` (builder: `.engine(..)`) at the start of every run:

- **`Engine::Fast`** (the default) — optimised data structures. Results are identical to the Reference engine: same objective-call sequence, same `x`, `fun`, `nfev`, `nit` and return code, bit for bit.
- **`Engine::Reference`** — the literal port of the C code. It is the oracle that Fast is tested against and the fallback.

```rust
use direct_nlopt::{DirectBuilder, DirectAlgorithm, DirectOptions, Engine};

let objective = |x: &[f64]| x.iter().map(|xi| xi * xi).sum::<f64>();
let bounds = vec![(-5.0, 5.0); 3];

let reference = DirectBuilder::new(objective, bounds.clone())
    .engine(Engine::Reference)
    .max_feval(500)
    .minimize()
    .unwrap();
let fast = DirectBuilder::new(objective, bounds)
    .options(DirectOptions { max_feval: 500, engine: Engine::Fast, ..Default::default() })
    .minimize()
    .unwrap();
assert_eq!(reference.x, fast.x);
assert_eq!(reference.nfev, fast.nfev);
```

**What Fast does differently.**

- *CDirect*: the Reference engine keeps the rectangles in a `BTreeMap` (see [CDirect data structures](#cdirect-data-structures)) and recomputes the convex hull from a copy of all keys each iteration, O(N). The Fast engine keeps them in a slab with one sorted column per diameter and walks the cached first node of each column. If a precondition of that walk ever fails, the store switches to the Reference hull **permanently for the rest of the run**.
- *Gablonsky*: the SoA arrays and linked lists are the same, but Fast adds a positional index of the per-depth lists (binary search instead of C's linear walk, `O(log n + block)` even in long runs of equal values), an anchor high-water mark that bounds the `dirchoose_` scan, and an indexed search with a cache for `dirreplaceinf_`. A list is simply walked, as in C, until its walks prove expensive (at least 8 insertions that visited 16 nodes or more on average, a deterministic count); only then is it indexed. The fallback is **per depth**: a list that receives an infeasible, replaced or force-stopped node (which `replace_infeasible` re-values without re-sorting), or whose index stops agreeing with `anchor[]`, is served by C's linear walks for the rest of the run, while the other depths stay indexed.

With the `cross-check` cargo feature the Fast engine runs in lockstep with the Reference one and panics with a diagnostic on the first difference (Gablonsky: every list operation against C's walk, O(`MAXFUNC`) per operation; CDirect: the hull is computed both ways on every call). It is for testing only and slow.

## Parallelization

Function evaluations can be parallelized using [rayon](https://docs.rs/rayon) on **all algorithm variants**. For a pure objective the result is **bit-identical to the serial run** on both backends — `x`, `fun`, `nfev`, `nit`, return code and callback sequence — including `parallel_batch` and the Gablonsky capacity exits (`-4`, `-6`). Only the order of the objective calls differs, so the objective must be thread-safe (`Fn + Send + Sync`) and must not depend on call order.

- **Gablonsky backend** (`GablonskyOriginal`, `GablonskyLocallyBiased`):
  - `parallel` evaluates the 2·maxi sample points of one rectangle concurrently.
  - `parallel_batch` (needs `parallel`) evaluates the sample points of all rectangles selected in an iteration in one batch, up to the first rectangle that would hit a capacity limit; that rectangle and the rest then go through the serial routine.
  - In both modes the results are applied rectangle by rectangle in the serial order. Every point that is evaluated is one the serial run evaluates: nothing is wasted.
- **CDirect backend** (`Original`, `LocallyBiased`, `Randomized`, and their `Unscaled` variants): each iteration predicts which rectangles will be divided, evaluates all of their sample points concurrently ahead of time, and then replays the serial algorithm on top of those values — same slope tests with the live minimum, same RNG draws, same stop tests after every evaluation. A value is used only where the serial algorithm would evaluate that very point; anything not predicted is evaluated on the spot. **Predicted values that are never needed are discarded and not counted in `nfev`**, so the objective is called slightly more often than `nfev` says (the measured share is the *wasted calls* column of [`PERFORMANCE.md` §5.2](PERFORMANCE.md#52-cdirect)). Speculation within an iteration is capped by the remaining `max_feval` budget.

A `max_time` that expires while a batch is being evaluated ends the run at a timing-dependent point (the time spent in the batch counts, and later points of the batch may already have been evaluated). Everything else, including the callback, is deterministic. (Likewise, a stop that the objective itself raises through `Direct::force_stop` in the middle of a concurrent batch is timing-dependent; the C FFI is serial and polls its `force_stop` pointer exactly like C.)

### Options

| Option | Default | Description |
|---|---|---|
| `parallel` | `false` | Enable parallel evaluation of sample points |
| `parallel_batch` | `false` | Gablonsky only (ignored by CDirect); needs `parallel`. Batch the sample points of all rectangles selected in an iteration. Builder: `.parallel_batch(true)` |
| `min_parallel_evals` | `4` | Smallest batch that is evaluated in parallel; smaller ones run serially. A batch is the points of one rectangle (Gablonsky `parallel`), of one iteration (Gablonsky `parallel_batch`), or the speculative points of an iteration (CDirect). The builder raises values below 1 to 1 |

```rust
use direct_nlopt::{direct_optimize, DirectAlgorithm, DirectBuilder, DirectOptions};

let sphere = |x: &[f64]| x.iter().map(|xi| xi * xi).sum::<f64>();
let serial = direct_optimize(
    sphere,
    &vec![(-5.0, 5.0); 6],
    DirectOptions { max_feval: 2000, algorithm: DirectAlgorithm::GablonskyOriginal, ..Default::default() },
).unwrap();
let batch = DirectBuilder::new(sphere, vec![(-5.0, 5.0); 6])
    .algorithm(DirectAlgorithm::GablonskyOriginal)
    .max_feval(2000)
    .parallel(true)
    .parallel_batch(true)
    .minimize()
    .unwrap();
assert_eq!((serial.nfev, serial.nit), (batch.nfev, batch.nit));
assert_eq!(serial.x, batch.x);
```

### When to Use Parallel Mode

Measured on 8 cores / 16 threads against NLopt's C DIRECT, which is serial only (objective cost per call; ratios are times relative to C's or to serial, below 1 is faster; geometric means over d = 5 and 10, 2000 and 5000 evaluations, default `min_parallel_evals`; [`PERFORMANCE.md` §5](PERFORMANCE.md#5-parallel-scaling) has the tables):

- **Below about 0.5 µs per call: keep `parallel: false`.** At 0.3 µs every parallel configuration is slower than serial (1.2x to 6.4x on 4 to 16 threads).
- **About 1 µs: use a small pool.** On 4 threads CDirect takes 0.63 of C's time and Gablonsky `parallel_batch` 0.51; on 16 threads CDirect is already slower than C (1.11), so do not take the default pool size blindly (`RAYON_NUM_THREADS=4`, or `pool.install` on a 4-thread pool). From about 0.5 µs `parallel_batch` is faster than serial on 4 threads (0.87 of serial, 0.55 at 1 µs), CDirect from about 1 µs (0.77 of serial).
- **2 µs and up: more threads pay.** 16 threads beat serial from about 2 µs for CDirect (0.71 of serial) and from 1 µs for `parallel_batch` (0.64). At 10 µs the time is 0.30 of C's for CDirect and 0.19 for `parallel_batch`; at 50 µs 0.19 and 0.15 (5.3x and 6.7x faster than C). For CDirect 4, 8 and 16 threads are about equally good up to 10 µs; 16 are clearly best only at 50 µs. A 16-thread pool on 8 cores (SMT) runs each call about 1.75x slower, so it delivers about 9x one thread at best.
- **Gablonsky `parallel` alone** shares only the 2·maxi points of one rectangle. On 4 threads every d = 10 row beats serial from 1 µs, the d = 5 `GablonskyLocallyBiased` rows only from 5 µs; it stops scaling past 4-8 threads (16 threads: slower than C below 10 µs, 0.52 of C at 50 µs, against 0.40 on 8 threads). `parallel_batch` was faster than `parallel` on 4 or more threads in every group measured, so use it on the Gablonsky backend.
- **`min_parallel_evals`**: the default of 4 is a reasonable setting. At 1 µs a value of 1 was no better for CDirect or `parallel_batch` and better for Gablonsky `parallel` (4 threads 0.74 of serial instead of 0.82, 8 threads 0.90 instead of 1.20).
- **The result does not change**: parallel runs return the serial `x`, `fun` and `nfev` (CDirect discards 0.0-0.2% of its objective calls, not counted in `nfev`). Parallel mode costs at most 8% over serial from 1 µs up when only one thread is available.

Control the rayon thread count with the `RAYON_NUM_THREADS` environment variable or by running the optimizer inside a `rayon::ThreadPool::install`.

## Termination Criteria

| Option | Return code | Gablonsky | CDirect |
|---|---|---|---|
| `max_feval` | `MaxFevalExceeded` | checked once per iteration, like C (`nfev` can end above it); `0` = C's default budget of 100 000 | checked after every evaluation (`nfev == max_feval`); `0` = no limit |
| `max_iter` | `MaxIterExceeded` | native; `0` = C's default cap of `MAXFUNC / 5`; a positive value also sets the depth capacity | extension; `0` = no limit |
| `max_time` | `MaxTimeExceeded` | checked after every rectangle | checked after every evaluation |
| `fglobal` + `fglobal_reltol` | `GlobalFound` | at the end of an iteration: `minf <= fglobal + fglobal_reltol * abs(fglobal)` (`minf <= fglobal_reltol` when `fglobal == 0`). With `fglobal_reltol == 0` that is `minf <= fglobal` | `fglobal` is NLopt's `stopval`: strict `minf < fglobal` after every evaluation, and `minf <= fglobal` at the end of an iteration that improved `minf`. A positive `fglobal_reltol` is an extension (threshold `fglobal + fglobal_reltol * abs(fglobal)`, or `fglobal_reltol` when `fglobal == 0`) |
| `volume_reltol` | `VolTol` | the rectangle that holds the best point has at most this fraction of the original volume; `<= 0` disables | not used (NLopt's `cdirect` has no such rule) |
| `sigma_reltol` | `SigmaTol` | the measure of the rectangle that holds the best point is at most `100 * sigma_reltol`; `<= 0` disables (default `-1`) | not used |
| callback returns `true` | `ForcedStop` | after every iteration that improved the best point | after every iteration that does not end the run |

`fglobal: DIRECT_UNKNOWN_FGLOBAL` (`-inf`, the default) disables the `fglobal` rule on both backends. `magic_eps_abs` and the negative-`magic_eps` Jones update formula are Gablonsky-only; CDirect uses `magic_eps` as given.

Return codes: positive codes are successful terminations (`DirectResult::success`). The public API reports C's argument errors `-1`, `-2`, `-100`, `-101` as `Err(DirectError)`. C's other negative codes that a run can end with — `-4` (rectangle storage exhausted), `-6` (depth or `MAXDIV` capacity exhausted) and `ForcedStop` (`-102`) — come back as `Ok(DirectResult)` with that `return_code`, `success == false`, and C's `x`/`fun`/`nfev` semantics (after `-4`, and after the `MAXDIV` flavour of `-6`, `x` is C's scratch buffer: the last point passed to the objective in normalised `[0,1]^n` coordinates, not scaled to the bounds). `-3` and `-5` exist in `DirectReturnCode` for completeness but the Rust core never produces them (the C FFI reports a caught internal panic as `-5`). `NoFreeDimensions` (`7`) is produced only by the builder API when every dimension is fixed.

## NLOPT Correspondence

### Function Mapping — Gablonsky Translation

| NLOPT C Function | Rust Equivalent | Module |
|---|---|---|
| `direct_direct_()` | `Direct::minimize()` | `direct.rs` |
| `direct_dirinit_()` | `Direct::initialize()` | `direct.rs` |
| `direct_dirpreprc_()` | `Direct::new()` scaling | `direct.rs` |
| `direct_dirheader_()` | `Direct::validate_inputs()` | `direct.rs` |
| `direct_dirsamplepoints_()` | `Direct::sample_points()` | `direct.rs` |
| `direct_dirsamplef_()` | `Direct::evaluate_sample_points()` | `direct.rs` |
| `direct_dirdivide_()` (+ `dirinsertlist_2__`, `dirsearchmin_`) | `Direct::divide_rectangle()` | `direct.rs` |
| `direct_dirinfcn_()` | `Direct::evaluate()` + `to_actual()` / `to_normalized()` | `direct.rs` |
| `direct_dirchoose_()` | `PotentiallyOptimal::select()` | `storage.rs` |
| `direct_dirdoubleinsert_()` | `PotentiallyOptimal::double_insert()` | `storage.rs` |
| `direct_dirinitlist_()` | `RectangleStorage::init_lists()` | `storage.rs` |
| `direct_dirinsertlist_()` | `RectangleStorage::insert_into_list()` | `storage.rs` |
| `direct_dirget_i__()` | `RectangleStorage::get_longest_dims()` | `storage.rs` |
| `direct_dirgetlevel_()` | `RectangleStorage::get_level()` | `storage.rs` |
| `direct_dirgetmaxdeep_()` | `RectangleStorage::get_max_deep()` | `storage.rs` |
| `direct_dirreplaceinf_()` | `RectangleStorage::replace_infeasible()` | `storage.rs` |
| `direct_dirresortlist_()` | `RectangleStorage::resort_list()` (private) | `storage.rs` |
| thirds / levels in `direct_dirinit_()` | `RectangleStorage::precompute_thirds()` / `precompute_levels()` | `storage.rs` |
| `direct_optimize()` | `direct_optimize()` / `DirectBuilder`; C ABI: `direct_nlopt_optimize()` | `lib.rs`, `ffi.rs` |

### Function Mapping — SGJ CDirect

`CDirect` is the public entry point; the search itself lives in private items of `cdirect.rs` and `cdirect/store.rs` (so these names appear in the source, not in the rendered API docs).

| NLOPT C Function (`cdirect.c` unless noted) | Rust Equivalent | Module |
|---|---|---|
| `cdirect()` (+ `cdirect_uf()`) | `CDirect::minimize()` (scaled variants) | `cdirect.rs` |
| `cdirect_unscaled()` | `CDirect::run()` / `Search::drive()` | `cdirect.rs` |
| `divide_rect()` | `Search::divide_rect()` (`plan_division()` + `apply_division()`) | `cdirect.rs` |
| `convex_hull()` | `port::convex_hull()`, `ReferenceStore::hull()`; the Fast engine: `FastStore::hull()` / `FastStore::walk()` | `cdirect.rs`, `cdirect/store.rs` |
| `divide_good_rects()` | `Search::divide_good_rects()` | `cdirect.rs` |
| `rect_diameter()` | `rect_diameter()` | `cdirect.rs` |
| `function_eval()` + `FUNCTION_EVAL` | `Search::function_eval()` + `Search::check_stop()` | `cdirect.rs` |
| `cdirect_hyperrect_compare()` | `RectKey::cmp()` | `cdirect.rs` |
| `sort_fv()` | `sort_fv()` | `cdirect.rs` |
| `small()` | `Search::small()` | `cdirect.rs` |
| `qsort_r_fallback()` (`util/qsort_r.c`) | `port::qsort_r_fallback()` | `cdirect.rs` |
| MT19937 (`util/mt19937ar.c`) | `port::Mt19937` | `cdirect.rs` |
| *(parallel extension)* | `Search::speculate()` + `Search::divide_hull()` (speculative evaluation, serial replay) | `cdirect.rs` |

### Data Structure Mapping — Gablonsky Backend

| Data | NLOPT C Variable | Rust Field (`RectangleStorage`) |
|---|---|---|
| Centers | `c__[MAXFUNC×n]` | `centers: Vec<f64>` |
| F-values | `f[MAXFUNC×2]` | `f_values: Vec<f64>` |
| Side lengths | `length[MAXFUNC×n]` | `lengths: Vec<i32>` |
| Linked list | `point[MAXFUNC]` | `point: Vec<i32>` |
| Depth anchors | `anchor[MAXDEEP+2]` | `anchor: Vec<i32>` |
| Free list head | `free` | `free: i32` |
| Precomp thirds | `thirds[MAXDEEP+1]` | `thirds: Vec<f64>` |
| Precomp levels | `levels[MAXDEEP+1]` | `levels: Vec<f64>` |

Both engines keep exactly these arrays authoritative; the Fast engine's index (private `FastIndex`) is derived from them and never replaces them.

The four per-slot arrays (`centers`, `f_values`, `lengths`, `point`) reserve room for all `MAXFUNC + 1` slots but hold only the prefix a run has used, extended with the zeros (and the free-list chain `point[i] = i + 1`) the full arrays would contain; `MAXFUNC` stays the logical capacity, so the `-4` exit is at the same slot as in C (the public `RectangleStorage::new` / `try_new` and `PotentiallyOptimal::new` still hold every slot and row; only the buffers a run builds for itself are lazy). C's `malloc` never touches an unused slot either; zero-filling all of them used to cost about 1 µs (2-D) to 3–4 µs (10-D) of a 100-evaluation run.

### CDirect data structures

NLopt's `cdirect.c` keeps all rectangles in one red-black tree (`nlopt_rb_tree`) ordered by `(diameter, f, age)`, and `convex_hull()` walks the whole tree each iteration. The Rust ports order the rectangles by the same total key (ages are unique, so the in-order sequence is identical):

- **Reference engine** (`store::ReferenceStore`): one `BTreeMap<RectKey, Rect>`; the hull copies every key into a `Vec` and runs `port::convex_hull()`, a transcription of C's `convex_hull()`, O(N) per iteration. It is the oracle and the fallback.
- **Fast engine** (`store::FastStore`): payloads (`[center, widths]`) live in a slab addressed by `u32` slots (no per-rectangle allocation); rectangles are grouped in one `Column` per diameter (kept sorted by diameter), each holding a `SortedList` of `(f, age) → slot` in sorted chunks of at most 256 entries and caching its first node. The hull is a walk over the columns' cached first nodes, O(#columns + ties) per iteration.

## Performance

Over the 68-row Rust-vs-C grid (`benchmarks/compare_rust_c.sh --full`) every row is bit-identical to C for **both** engines, and the Fast engine is faster than C on every row (Fast/C 0.03–0.94; the Reference engine is 1.04–5.13× C). The gap grows with the budget and is largest on tie-heavy and hidden-constraint workloads. Caveat for small budgets: Gablonsky at 100–1000 evaluations (runs of 10–200 µs) is still up to about 1.2× C on individual configurations, and 1.3× in the worst case (geometric mean over 12 configurations 1.04 at 100 evaluations, 1.03–1.04 at 200, 1.02 at 500, 0.93 at 1000; Fast is faster than C on average from about 700–1000 evaluations on); CDirect has no such gap. All numbers, the machine, load and methodology are in [`PERFORMANCE.md`](PERFORMANCE.md).

## Building

The `release` profile uses thin LTO, `codegen-units = 16` and `opt-level = 3`:

```sh
cargo build --release   # target/release/libdirect_nlopt.{rlib,a,dylib|so}; crate types: rlib, cdylib, staticlib
```

**CPU-specific code.** `.cargo/config.toml` sets `-C target-cpu=native` for every cargo build inside this checkout, so the binaries are **not portable** to older CPUs. This does not change any result: rustc never contracts `a*b + c` into an FMA unless `mul_add` is called, and the algorithm code never calls it (clippy denies `f64::mul_add` and `f32::mul_add`; `benchmarks/check_native_parity.sh` builds the differential suites with and without `target-cpu=native` and checks that all their digests are identical, see [`DIFFERENCES.md` §1.4](DIFFERENCES.md#14-why-target-cpunative-is-bit-safe)). To build a portable binary, override the flags with the `RUSTFLAGS` environment variable, which takes precedence over `build.rustflags` in the config file even when empty:

```sh
RUSTFLAGS="" cargo build --release                          # the target triple's baseline CPU
RUSTFLAGS="-C target-cpu=x86-64-v2" cargo build --release   # or an explicit level
```

`cargo build --config 'build.rustflags=[...]'` is **not** a substitute: config arrays are merged, so `target-cpu=native` stays in the rustc command line. (A project that depends on this crate is not affected by this repository's `.cargo/config.toml`.)

**Profiling.** The `profiling` profile is `release` plus line tables (`debug = "line-tables-only"`). `examples/profile_workloads.rs` runs one algorithm serially on a cheap objective, so algorithm overhead dominates the profile:

```sh
# profile_workloads <algorithm> <dim> <maxfeval> <reps> [sphere|rosenbrock|rastrigin|sphere_shift]
cargo build --profile profiling --example profile_workloads
target/profiling/examples/profile_workloads LocallyBiased 5 50000 200 rosenbrock
# environment: PW_ENGINE=reference|fast (default: the library default), PW_MAGIC_EPS=<eps>

samply record --save-only -o profile.json -- target/profiling/examples/profile_workloads LocallyBiased 5 50000 200 rosenbrock   # plain JSON, not gzipped
samply load profile.json

cargo flamegraph --root --profile profiling --example profile_workloads -- LocallyBiased 5 50000 200 rosenbrock
```

[samply](https://github.com/mstange/samply) (`cargo install samply`) needs no root on macOS. `cargo flamegraph` (`cargo install flamegraph`) uses dtrace there, which needs elevated permissions: without `--root` it stops with "DTrace requires elevated permissions on MacOS". `cargo flamegraph --root` needs `sudo`; drop `--root` on Linux.

## Testing against C

The `nlopt-compare` feature compiles NLopt's DIRECT sources (`build.rs`, via the `cc` crate) and links them into the test binaries, so the Rust code can be compared with the C code in-process. It needs:

- a C compiler (`cc`), and
- an NLopt source tree checked out as a **sibling directory `../nlopt`** (relative to this crate; NLopt 2.10.1): `build.rs` compiles `../nlopt/src/algs/direct`, `../nlopt/src/algs/cdirect` and `../nlopt/src/util` and stops with an assertion if they are missing. The C code is built with `-O2 -ffp-contract=off -fno-fast-math` and no `-march`; `HAVE_QSORT_R` is deliberately undefined (`nlopt-shim/nlopt_config.h`), so ties are sorted by NLopt's portable `qsort_r_fallback`.

```sh
cargo test --release                                  # unit, doc and engine-equivalence tests (G2); no C compiler needed
cargo test --release --features cross-check           # the same, with Fast checked against Reference at every step (large-budget cases are skipped)
cargo test --release --features nlopt-compare         # + differential tests against C (G1), goldens

# the long differential / equivalence suites are #[ignore]d
cargo test --release --features nlopt-compare --test test_differential_cdirect -- --ignored
cargo test --release --features nlopt-compare --test test_differential_gablonsky -- --ignored
cargo test --release --test test_engine_equivalence_cdirect --test test_engine_equivalence_gablonsky -- --ignored

# Rust-vs-C timing and bitwise parity of the whole grid (see PERFORMANCE.md)
benchmarks/compare_rust_c.sh --full

# native vs baseline-CPU build: the differential suites' digests must be identical
benchmarks/check_native_parity.sh
```

A bare `-- --ignored` over *all* test targets also runs `regenerate_*_golden_files` (it **rewrites** `tests/golden/*.json` from the C code) and the timing tables (`perf_*`, `parallel_wasted_rate_on_timing_workloads`). Skip them with `-- --ignored --skip regenerate_ --skip perf_ --skip parallel_wasted_rate`. In `test_differential_cdirect`, `known_hang_probes_ratchet` runs child processes under a watchdog (`DIFF_HANG_TIMEOUT`, default 20 s).

`benchmarks/compare_rust_c.sh [--full] [--no-gate] [--engine reference|fast|both]` builds the C reference drivers (`benchmarks/c_reference/build.sh`), runs them and `examples/profile_workloads` interleaved, and prints one row per configuration with a bitwise-parity verdict and the timing ratio; it exits 1 on any parity mismatch. Unless `--no-gate` is given it first waits for a quiet machine (no running cargo/rustc).

## Feature Flags

| Feature | Description |
|---|---|
| `trace` | Step-by-step algorithm tracing of the Gablonsky backend (`Direct::set_tracer`, `TraceWriter`) for comparison with NLOPT's tracing shim |
| `nlopt-compare` | Compile NLOPT's C code for comparison testing (requires a C compiler and `../nlopt`, see [Testing against C](#testing-against-c)) |
| `cross-check` | Run the Fast engine in lockstep with the Reference engine and panic on the first difference. Testing only; slow |
| `ffi` | **No effect.** The C FFI (`src/ffi.rs`, the `direct_nlopt_*` exports) is always compiled; the flag is accepted for compatibility |
| `parallel` | **No effect.** rayon is a normal dependency and parallel evaluation is chosen at run time with `DirectOptions::parallel`; the flag is accepted for compatibility |

## C FFI

The crate exposes `direct_nlopt_optimize()`, a drop-in for NLOPT's `direct_optimize()` (same arguments and `direct_return_code` values; `start`/`maxtime` and the `force_stop` pointer are honoured like C; no panic crosses the boundary), plus `direct_nlopt_optimize_full()` (also returns `nfev` and `nit`), `direct_nlopt_seconds()` and `direct_nlopt_version()`. It runs the Gablonsky translation serially (`algorithm` 0 = original, 1 = DIRECT-L); the SGJ variants and parallel evaluation are Rust-only. Use the hand-maintained `include/direct_nlopt.h` header and take `start` from `direct_nlopt_seconds()`. See `src/ffi.rs` for the exact contract.

The crate builds a static and a dynamic library (`cargo build --release`):

```c
#include <stdio.h>
#include "direct_nlopt.h"

static double sphere(int n, const double *x, int *undefined_flag, void *data) {
    double s = 0.0;
    (void)undefined_flag; (void)data;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    return s;
}

int main(void) {
    double lb[2] = {-5.0, -5.0}, ub[2] = {5.0, 5.0}, x[2], minf;
    direct_nlopt_result r = direct_nlopt_optimize_full(
        sphere, NULL, 2, lb, ub, x, &minf,
        /* max_feval */ 500, /* max_iter */ 0,
        /* start */ direct_nlopt_seconds(), /* maxtime */ 0.0,
        /* magic_eps */ 1e-4, /* magic_eps_abs */ 0.0,
        /* volume_reltol */ 0.0, /* sigma_reltol */ -1.0,
        /* force_stop */ NULL, DIRECT_UNKNOWN_FGLOBAL, DIRECT_UNKNOWN_FGLOBAL_RELTOL,
        DIRECT_NLOPT_ALGORITHM_GABLONSKY);
    printf("rc=%d nfev=%d nit=%d minf=%g\n", r.return_code, r.nfev, r.nit, minf);
    return r.return_code > 0 ? 0 : 1;
}
```

```sh
cc -O2 -I include -o example example.c target/release/libdirect_nlopt.a -lm -lpthread -ldl   # static
cc -O2 -I include -o example example.c -L target/release -ldirect_nlopt -lm -lpthread -ldl   # dynamic
```

The dynamic variant also needs the library on the loader path at run time (`LD_LIBRARY_PATH=target/release`, or `DYLD_LIBRARY_PATH=target/release` on macOS). `tests/test_c_ffi.c` is a complete test program using the same libraries.

## References

- Jones, D.R., Perttunen, C.D. & Stuckman, B.E. "Lipschitzian optimization without the Lipschitz constant." *J Optim Theory Appl* 79, 157–181 (1993).
- Gablonsky, J.M. & Kelley, C.T. "A Locally-Biased form of the DIRECT Algorithm." *Journal of Global Optimization* 21, 27–37 (2001).
- NLOPT: <https://github.com/stevengj/nlopt>

## Attribution

The bulk of this implementation was generated using **Claude Opus 4.6** (Anthropic) and the
**ralph-wiggum method** — an automated multi-step agentic workflow that iteratively builds,
tests, and refines code through a structured PRD (Product Requirements Document) plan. The
NLOPT C source code (both the Gablonsky Fortran→C translation and the SGJ cdirect
re-implementation) served as the sole source material for the faithful port.

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for
details. This matches the license of the NLOPT DIRECT source code from which this
implementation was derived.
