# Fidelity & performance plan (adopted 2026-12-18)

## Byte-for-byte contract
- Identical = same sequence of x bit patterns passed to the objective, same return code, nfev, minf bits and x bits as the canonical C reference.
- Canonical C reference = NLopt sources in ../nlopt built by build.rs with `-O2 -ffp-contract=off`, no `-march`, `HAVE_QSORT_R` undefined (portable `qsort_r_fallback`), real `mt19937ar.c` RNG.
- Rust core code never uses `mul_add`, fast-math, or reassociating reductions. `target-cpu=native` is therefore bit-safe.
- Engines: **Reference** (literal C semantics; the oracle and the fallback) and **Fast** (optimized data structures; must be trace-identical; falls back to the Reference algorithm when its invariant breaks and stays there: CDirect for the rest of the run, Gablonsky per depth list).
- Non-faithful features, explicit opt-ins: parallel evaluation, callbacks, `max_iter` on CDirect, constraints, positive `fglobal_reltol` on CDirect.
- Non-faithful features, automatic public-API extensions (no switch): CDirect NaN as a hidden constraint (only when the objective returns NaN); `lb == ub` elimination; non-finite bounds → `Err(InvalidBounds)` on all variants (matches `nlopt_optimize`). The low-level `direct::Direct::new` and the FFI keep `direct_optimize()`'s validation.

## Decisions
1. Tie-sort: NLopt's portable `qsort_r_fallback` is canonical (port it literally). Real NLopt builds use the platform `qsort_r` on macOS/FreeBSD/glibc, so NLopt itself is platform-dependent for ties at n ≥ 7.
2. CDirect non-finite values: Reference is faithful for ±inf (stored raw; −inf can become minf). NaN is handled by the hidden-constraint extension and documented as a divergence.
3. Default engine: Fast, once it passes gates G1+G2 for that backend; Reference stays selectable. (flipped 2026-12-18 after G1+G2 passed for both backends)
4. Gablonsky C error codes −3/−4/−5/−6: return `Ok(DirectResult)` with that code and C's minf/x/nfev semantics, not `Err`.
5. Randomized variants: deterministic default seed (MT19937 `init_genrand`) plus a seed option.
6. `lb == ub`: accepted at the public API by eliminating fixed dimensions (NLopt `nlopt_optimize` elimdim semantics); backend cores unchanged.
7. NOSCAL variants keep the intended `which_alg`: `OriginalUnscaled` 0, `LocallyBiasedRandomizedUnscaled` 16, `LocallyBiasedUnscaled` 13. NLopt's `nlopt_optimize` dispatch compares against the scaled enumerators and runs 13 for all three NOSCAL names (`api/optimize.c:577-583`); to reproduce it use `LocallyBiasedUnscaled`. Documented in DIFFERENCES §2.4.

## Gates
- **G1** C oracle (`--features nlopt-compare`): CDirect differential matrix, Gablonsky differential fuzz, seeded Randomized. Reference must reach 100%.
- **G2** Fast vs Reference (no C compiler): same matrices, large budgets (5e4–3e5), `cross-check` lockstep feature.
- **G3** Native (`target-cpu=native`) and baseline-CPU (`RUSTFLAGS=""`) builds produce identical digests. Automated: `benchmarks/check_native_parity.sh` (14 digests of the differential suites).

## Baselines (2026-12-18)
- CDirect: 710/1728 matrix configs bitwise-identical to C (1728/1728 with fixes A+H+Q+Z; 3456/3456 adding S and budgets {1,2,7}). Randomized 22/72 (72/72 with MT19937 port).
- Gablonsky: 1189/1200 fuzz configs identical (10 = capacity −4 returned as Err, 1 = max_iter=0 rule).
- Speed vs C (thin+native): CDirect LocallyBiased 10–18× slower at 50k evals; Original 1.5–3.3×; Gablonsky ≈ C.

### Status after Phase 3 (2026-12-19)
- Dated snapshot. Current timings and speedups: PERFORMANCE.md (canonical); fidelity facts and test sizes: DIFFERENCES.md.
- Verification (release, `CARGO_TARGET_DIR=target/p1-verify`), 0 failures:
  - `cargo test --release`: 359 passed, 10 ignored.
  - `--features nlopt-compare`: 872 passed, 18 ignored.
  - `nlopt-compare trace`, `test_trace_comparison`: 10 passed.
  - `--ignored` differential and equivalence matrix (`nlopt-compare`): 0/8 known-hang probes hang. CDirect vs C bit-identical: zero_d_deep 16/16, large 192/192, full 13824/13824. Gablonsky vs C: full Reference 6000/6000, Fast 6000/6000. Fast == Reference bitwise: matrix-full 20736, fuzz-large 30000, long-exhaustive 300. Parallel == serial: par-matrix-full 20736 configs x 2 engines, par-fuzz-large 10000 x 2. Gablonsky fuzz 6000 configs (mirror to end 4578, retired 1327, errors 95).
  - `cross-check --lib`: 249 passed. `cross-check` equivalence: 19 passed, 10 ignored.
  - Doc tests: 8 passed. `clippy --lib` (default, `cross-check`, `trace`): 0 warnings.
  - `benchmarks/compare_rust_c.sh --full`: 68 rows, all bitwise identical for both engines. Fast/C 0.03–0.93, no row at or above 1 (Gablonsky 0.03–0.93, CDirect 0.19–0.63). Reference/C 1.1–4.8.
- Highlights (from the Phase 3 brief):
  - Gablonsky tie-heavy 3e5 const 3D: Fast 0.058 s vs C 50.5 s.
  - Hidden-constraint halfspace L 16000: Fast 3.58 s vs C 231 s.
  - CDirect LocallyBiased d=2 sphere_shift 3e5: Fast 214 ms vs C 3067 ms.
  - Parallel results equal serial bitwise for both backends (CDirect speculative replay; Gablonsky serial-order apply).
  - 50 µs objective at 16 threads: CDirect 7.5–8.8x; Gablonsky parallel_batch 6.7–8x.
- Codegen-units data (measured before the cgu change; A = thin, cgu=1, previous; B = thin, cgu=16, adopted; C = fat, cgu=1; single samples):
  - Cold full build: A 48.2 s, B 32.1 s, C 52.1 s.
  - Crate-only rebuild with deps cached: A 15.5 s, B 10.7 s, C 19.1 s.
  - Fast-engine runtime, 7 interleaved rounds, median of 5 reps per round, median across rounds (A ms / B ms (B/A) / C ms (C/A)):
    - LocallyBiased 2 50000 sphere: 12.74 / 11.11 (0.87) / 11.28 (0.89)
    - Original 10 50000 sphere: 20.29 / 20.96 (1.03) / 22.27 (1.10)
    - GablonskyLocallyBiased 10 50000 sphere: 14.12 / 12.76 (0.90) / 16.18 (1.15)
    - GablonskyOriginal 2 50000 sphere_shift: 3.61 / 3.18 (0.88) / 2.89 (0.80)
    - LocallyBiased 5 300000 rosenbrock (1 rep per round): 106.55 / 112.69 (1.06) / 119.20 (1.12)
  - Geometric mean B/A 0.95, C/A 1.00. Spread between min and median per config is about 10–15%. Decision (2026-12-19): B adopted.

### Status after Phase 4 (2026-12-19)
- Verification (release), 0 failures:
  - `cargo test --release`: 352 passed, 10 ignored, plus 13 doctests (5 of them from the README).
  - `--features nlopt-compare`: 865 passed, 18 ignored, plus 13 doctests.
  - `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`: clean. `clippy --lib`: 0 warnings.
  - `benchmarks/check_native_parity.sh` (G3): passed, 14/14 digests identical.
  - `benchmarks/compare_rust_c.sh --full`: 68/68 rows bit-identical for both engines. Fast/C 0.03–0.94 (geomean 0.32). Reference/C 1.04–5.13 (geomean 1.42).
- Open items:
  - The `ffi` and `parallel` cargo features are no-ops.
  - Gablonsky at 100–1000 evals (runs of 10–200 µs): `Fast` / C geometric mean over 12 configurations 1.04 at 100, 1.03–1.04 at 200, 1.02–1.03 at 500, 0.92–0.93 at 1000 (Phase 6; before 1.18, 1.19–1.20, 1.13, 1.03–1.05, and in Phase 5 before 1.44–1.46, 1.30–1.31, 1.16, 1.04), up to about 1.2 on single configurations (1.28 worst); `Reference` / C is 1.03–1.05 at 100–200 and 1.07–1.14 above (was 1.13–1.18 at every budget). What remains is the `unsafe`-only part of the accessor bounds checks, about 6% (to be decided separately), and per-insertion bookkeeping on `Fast` runs of 650–1000 evaluations. `PERFORMANCE.md` §6.
  - `cargo clippy --all-targets --features nlopt-compare` still reports the 8 pre-existing errors in `tests/nlopt_ffi.rs` and `tests/test_divide_compare.rs`.
  - The `DirectReturnCode` Display strings for -1/-2 are C-flavoured.

### Status after Phase 6 (2026-12-19)
- Verification (release, `CARGO_TARGET_DIR=target/p6-layout`), 0 failures:
  - G1: `cargo test --release --features nlopt-compare` all binaries pass (lib 260 tests, including the new hull-sweep, literal-walk and walk-mode tests); `test_differential_gablonsky -- --ignored` passes (99 s).
  - G2: `test_engine_equivalence_gablonsky -- --ignored` passes (2 tests, 366 s), including the new small-budget hidden-constraint test in the default run; `--features cross-check`: lib 263 passed, equivalence 12 passed, 5 ignored (the compacted hull sweep is compared with the literal sweep on every call).
  - G3: `benchmarks/check_native_parity.sh`: 14/14 digests identical.
  - Grid: `benchmarks/compare_rust_c.sh --full`: 68/68 rows bit-identical for both engines (rows not bitwise identical: reference 0, fast 0). Fast/C geomean 0.30 (Gablonsky 0.215, was 0.234; CDirect 0.412, was 0.416, unchanged code), Reference/C 1.36 (Gablonsky 1.15, was 1.23). The machine was about 10–25% slower than in the Phase 4 run (C's own times), so single 50000-evaluation rows move by that much either way; no row regresses beyond that in Fast/C.
  - Long workloads, Fast only, A/B of the tree before and after in the same session (3 alternating runs each): `const 3D L 300000` 0.045–0.051 s before, 0.047–0.048 s after; `halfspace-NaN 3D L 16000` 4.21–4.34 s before, 4.23–4.28 s after (this session's machine ran that case 35% slower than the 3.14 s of Phase 4 in both trees).
  - `clippy --lib` (default, `cross-check`, `trace`): 0 warnings. `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`: clean.
- Methodology notes: ratios to C between separately built binaries move by up to ±7% because C's own code placement shifts (its geometric-mean time varies ±15% between builds); decisions in this phase came from in-binary A/B (all variants, `Reference` and C interleaved in random order, bit-identity asserted on every repetition). The same source built in two directories is byte-identical; a second build needs a code-moving change (the final measurement appends a 40-byte `nop` function).

## Phases
0. Safety net & build (done): pinned C reference, eval-trace differential harness + ratchet tests, thin LTO + native, profiling profile, working Rust-vs-C benchmark script.
1. Reference fidelity (done).
   - CDirect: A hull entries see post-division diameter/age (C hull holds live pointers); H C's pop-loop quirk (`t2 = hull[it2--]; if (it2 < 0) break;`); Q literal `qsort_r_fallback` in sort_fv; Z comparator with C `<`/`>` semantics (±0 equal, then age); S stop semantics (no check after first eval, strict `minf < stopval`, honor positive codes, fixes all-NaN infinite loop); R MT19937 + seed; N raw ±inf; callback x in user coordinates; shim hull made a literal transcription of cdirect.c.
   - Gablonsky: F1 fglobal/stopval with reltol 0; F2 max_iter=0 → MAXFUNC/5; F3 max_feval=0 → MAXFUNC−1000; F4 MAXFUNC usable slots; F5 −3..−6 as Ok results; F6 nfev after force-stop/max-time; F10 maxdeep from max_iter; L2–L4 out-of-range indexing.
   - FFI: catch_unwind, c_int algorithm, real error codes, per-eval force_stop/maxtime, null checks, re-runnable minimize.
   - Regenerate tests/golden from C.
2. Engine seam (done): `Engine::{Reference, Fast}` in options/builder; per-backend data-structure traits; `cross-check` feature.
3. Fast paths (done; each gated by G1+G2 + timing):
   - CDirect: C1 hull dedupe when duplicates are off (~11×); C2 skip replace_infeasible when nothing is infeasible (~25%); C3 hull from a per-diameter index, no per-iteration copy; C4 arena storage, scratch buffers, monomorphized scaled evaluation.
   - Gablonsky: G1 positional per-depth list index (3–9× measured); G2 anchor high-water mark in select (−46% on top); G3 blocked index; G4 spatial index for replace_infeasible; G5 scratch buffers, avoid double zeroing.
   - Parallelism: redesign so parallel results equal serial (apply in serial order) where possible.
4. Docs (done): README / DIFFERENCES / PERFORMANCE rewritten to match the contract and measured numbers; README doctested; rustdoc and `include/direct_nlopt.h` audited.
   - Also delivered: the G3 script (`benchmarks/check_native_parity.sh`), the public-API bounds check (`validate_bounds`), `performance_report` writing under `CARGO_TARGET_DIR` instead of overwriting PERFORMANCE.md.

5. Small budgets (done; G1–G3 and the grid): per-slot arrays and `PotentiallyOptimal` rows materialised on demand (`MAXFUNC` / `MAXDEEP` / `MAXDIV` stay the logical capacities, no `unsafe`), `Fast` mirrors a per-depth list only once its walks prove expensive, one vtable hop per objective call, small-n copies, `1/3^k` table; new instrument `perf_small_budget` (`tests/perf_gablonsky.rs`: paired in-process C / Fast / Reference timing); `Fast` / C geomean at 100 / 200 / 500 / 1000 evals 1.45 / 1.30 / 1.16 / 1.04 → 1.17 / 1.18 / 1.11 / 1.03 (details: `PERFORMANCE.md` §6).

6. Small-budget codegen and walk strategy (done; gates in the status block of this phase): `to_actual` re-sliced (shared, about 6–7% of both engines); `Fast` keeps no mirror and walks lists as C does when the capacity `MAXFUNC` is below 2000 (about 8–10% at 100–200 evaluations, break-even at about 650–700); live-candidate hull sweep in `select` for `Fast` with 8 or more candidates (cross-check compares it with the literal sweep on every call); safe slice forms in `copy_slot`, `sample_points_opt`, `update_minimum` and the `select` anchor scan. Node layout measured and refuted (a 16-byte `{f, next}` record: `Fast` neutral, `Reference` up to +35%; the dependent `next` chain wants the dense 4-byte `point[]`). `Fast` / C geomean at 100 / 200 / 500 / 1000 evals 1.18 / 1.19 / 1.13 / 1.04 → 1.04 / 1.03 / 1.02 / 0.93; `Reference` / C 1.17 / 1.17 / 1.16 / 1.16 → 1.04 / 1.03 / 1.07 / 1.08 (`PERFORMANCE.md` §6).

## Future opt-in (non-identical) ideas

Not implemented; each would need its own explicitly opt-in tier and contract, because the results are not guaranteed bit-identical to C.

- **Division-free hull test in `select` (Gablonsky).** Replace the slope quotients of `dirchoose_`'s hull sweep (`help2 = (f_i - f_j) / (d_i - d_j)`, compared with `<= 0`, the running min and max, and `helpgreater <= helplower`) by cross-multiplied comparisons. The divisions dominate the sweep (8-15% of a 500-evaluation DIRECT run, less for DIRECT-L), so the estimate is a further 3-10% on top of the bit-identical live-candidate sweep, mostly for `GablonskyOriginal` at 500 evaluations and up. Near-ties round differently when multiplied instead of divided, so a candidate could be selected or dropped differently from C: similar, not identical, solutions.
- **Incremental `x_actual` (bit-identical, skipped).** A sample point differs from its parent in one coordinate, so only that coordinate of the actual-space vector needs recomputing. After the re-sliced `to_actual` the saving is at most 1-3% at d = 10; not worth the extra scratch-`x` bookkeeping on the error exits.

Artifacts from the audit: target/audit-artifacts/{cdirect,gablonsky}/ (prototype patches, probes, READMEs).
