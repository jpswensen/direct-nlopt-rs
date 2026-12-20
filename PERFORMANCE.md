# Performance

Rust `direct-nlopt-rs` (default engine `Engine::Fast`, plus `Engine::Reference`) compared with the pinned NLOPT C DIRECT reference. Every number below was produced by the command shown in its section; Section 7 lists them all.

## 1. Summary

- **Bit-identity.** All 68 grid rows match the C reference bitwise (x, f, nfev) for both `Fast` and `Reference`. Long-workload runs also agree on f and x; small-budget runs agree on nfev.
- **Grid (68 rows).** `Fast` / C geomean 0.32 (range 0.03–0.94, i.e. Fast is faster than C on every row). `Reference` / C geomean 1.42 (range 1.04–5.13).
- **Long workloads.** Constant-objective tie-heavy 3-D run (300,001 evals): Fast 0.049 s, C 45.4 s, Reference 59.6 s. Hidden-constraint NaN half-space 3-D run (16,007 evals): Fast 3.14 s, Reference 161.3 s, C 195.6 s (Reference is faster than C on this row). CDirect LocallyBiased d=2 sphere_shift (300,000 evals): Fast 84 ms, C 2,535 ms, Reference 2,955 ms.
- **Parallel scaling.** `Fast` with `parallel: true`, returning exactly the serial result, against C serial (NLopt's C DIRECT has no parallel mode) over objective costs of 0.3 to 50 µs per call, on 1, 4, 8 and 16 threads (Section 5). On 16 threads the time relative to C is 0.19 at 50 µs for CDirect, 0.15 for Gablonsky `parallel_batch` and 0.52 for `parallel`; 0.30 / 0.19 / 0.88 at 10 µs; at 1 µs 16 threads are slower than C for CDirect (1.11) and `parallel` (2.32), and 4 threads are best (0.63 / 0.76; `parallel_batch` 0.51). Parallel mode starts to pay at about 0.5-1 µs per call on 4 threads and 1-2 µs on 16 (`parallel`: 10 µs on 16). CDirect discards 0.0-0.2% of its objective calls.
- **Small budgets (100–5000 evals, Gablonsky).** Over 12 configurations (Original / DIRECT-L, sphere / Rosenbrock, d = 2, 5, 10) the geometric mean of `Fast` / C is 1.04 at 100 evaluations, 1.03–1.04 at 200, 1.02–1.03 at 500, 0.92–0.93 at 1000, 0.77–0.78 at 2000 and 0.53–0.54 at 5000 (two builds, three runs each); `Reference` / C is 1.03–1.05 at 100–200 evaluations and 1.07–1.14 from 500 on. A run at these sizes takes 10–200 µs. Section 6 has the tables, the command and the earlier figures.

## 2. Machine and build

| item | value |
|---|---|
| CPU | Intel Core i9-9980HK, 2.40 GHz, 8 cores / 16 threads |
| Memory | 32 GiB |
| OS | macOS 15.7.8 (Darwin 24.6.0), x86_64 |
| Rust | rustc 1.99.0, cargo 1.99.0 (Homebrew) |
| C | Apple clang 17.0.0; `-O2 -ffp-contract=off -fno-fast-math -w`, no `-march` (`benchmarks/c_reference/build.sh`) |
| Rust release profile | `lto = "thin"`, `codegen-units = 16`, `opt-level = 3` (`Cargo.toml`) |
| Rust target CPU | `-C target-cpu=native` (`.cargo/config.toml`); does not change floating-point results |

Load gate: every timing block started with the 1-minute load average at or below 3 (`uptime`), and the gate was re-checked before each block. Other users' processes raised the load between some blocks; the after-values below are recorded, not gated.

| block | 1-min load before | 1-min load after |
|---|---|---|
| Rust-vs-C grid (Section 3) | 2.86 | 2.59 |
| CDirect long workload (Section 4) | 2.64 | 2.41 |
| Gablonsky tie-heavy (Section 4) | 2.36 | 24.67 |
| Gablonsky hidden-constraint, C column (Section 4) | 2.91 | 2.15 |
| Gablonsky hidden-constraint, Fast and Reference (Section 4) | 2.15 | 2.13 |
| CDirect parallel, 1 / 10 / 50 µs and `min_parallel_evals` = 1 (Section 5.2; one run) | 2.89 | 2.50 |
| Gablonsky parallel, same groups (Section 5.3; one run) | 2.50 | 4.31 |
| Cost sweep 0.3 / 0.5 / 2 / 5 µs, CDirect and Gablonsky (Section 5.4; two runs) | 2.88 / 2.81 | 2.81 / 3.92 |
| Small budgets, lazy storage and adaptive mirror, before (Section 6; run 1 / run 2) | 2.79 / 2.58 | 2.77 / 3.25 |
| Small budgets, lazy storage and adaptive mirror, after (Section 6; run 1 / run 2) | 2.86 / 2.92 | 2.92 / 2.99 |
| Small budgets, codegen and walk-strategy changes, before and after (Section 6; 3 runs of each of 4 binaries) | 2.67–2.99 per run | not recorded |

## 3. Rust vs C: 68-row grid

`benchmarks/compare_rust_c.sh --full`. Dimensions 2 and 10; maxfeval 5000 and 50000; CDirect (Original, LocallyBiased, Randomized) on sphere, rosenbrock and sphere_shift; Gablonsky (GablonskyOriginal, GablonskyLocallyBiased) on sphere, rosenbrock, rastrigin and sphere_shift. Times are medians of per-repetition wall time, warm-up excluded; 3 rounds; 20 repetitions for maxfeval 5000 and 5 for 50000. Each row checks bitwise identity of x, f and nfev against C for `Fast` and `Reference`.

Ratios by group (`Reference`/C and `Fast`/C; geomean in parentheses):

| family | d | maxfeval | rows | Reference / C | Fast / C |
|---|---|---|---|---|---|
| gablonsky | 2 | 5000 | 8 | 1.08–1.28 (1.16) | 0.150–0.780 (0.535) |
| cdirect | 2 | 5000 | 9 | 1.40–1.92 (1.55) | 0.420–0.540 (0.486) |
| gablonsky | 2 | 50000 | 8 | 1.15–1.31 (1.23) | 0.040–0.200 (0.104) |
| cdirect | 2 | 50000 | 9 | 1.24–1.58 (1.35) | 0.190–0.500 (0.277) |
| gablonsky | 10 | 5000 | 8 | 1.04–1.36 (1.21) | 0.280–0.940 (0.517) |
| cdirect | 10 | 5000 | 9 | 1.12–2.19 (1.57) | 0.370–0.630 (0.514) |
| gablonsky | 10 | 50000 | 8 | 1.17–1.39 (1.32) | 0.030–0.270 (0.105) |
| cdirect | 10 | 50000 | 9 | 1.25–5.13 (2.10) | 0.310–0.690 (0.434) |
| all | | | 68 | 1.04–5.13 (1.42) | 0.030–0.940 (0.318) |

Full table (`$CARGO_TARGET_DIR/c_reference/table.md`; times in ms):

| config | C median ms | reference identical | reference Rust median ms | reference Rust / C | fast identical | fast Rust median ms | fast Rust / C |
|---|---|---|---|---|---|---|---|
| gablonsky GablonskyOriginal sphere d=2 mf=5000 | 3.403 | yes | 3.765 | 1.11 | yes | 1.232 | 0.36 |
| gablonsky GablonskyLocallyBiased sphere d=2 mf=5000 | 1.138 | yes | 1.301 | 1.14 | yes | 0.868 | 0.76 |
| gablonsky GablonskyOriginal rosenbrock d=2 mf=5000 | 1.651 | yes | 1.966 | 1.19 | yes | 1.156 | 0.70 |
| gablonsky GablonskyLocallyBiased rosenbrock d=2 mf=5000 | 1.193 | yes | 1.523 | 1.28 | yes | 0.936 | 0.78 |
| gablonsky GablonskyOriginal rastrigin d=2 mf=5000 | 1.656 | yes | 1.951 | 1.18 | yes | 1.033 | 0.62 |
| gablonsky GablonskyLocallyBiased rastrigin d=2 mf=5000 | 1.281 | yes | 1.553 | 1.21 | yes | 0.835 | 0.65 |
| gablonsky GablonskyOriginal sphere_shift d=2 mf=5000 | 9.194 | yes | 9.919 | 1.08 | yes | 1.392 | 0.15 |
| gablonsky GablonskyLocallyBiased sphere_shift d=2 mf=5000 | 1.049 | yes | 1.171 | 1.12 | yes | 0.777 | 0.74 |
| cdirect Original sphere d=2 mf=5000 | 1.606 | yes | 2.296 | 1.43 | yes | 0.863 | 0.54 |
| cdirect LocallyBiased sphere d=2 mf=5000 | 2.165 | yes | 3.121 | 1.44 | yes | 0.908 | 0.42 |
| cdirect Randomized sphere d=2 mf=5000 | 2.302 | yes | 3.839 | 1.67 | yes | 1.147 | 0.50 |
| cdirect Original rosenbrock d=2 mf=5000 | 1.964 | yes | 3.770 | 1.92 | yes | 1.058 | 0.54 |
| cdirect LocallyBiased rosenbrock d=2 mf=5000 | 2.144 | yes | 3.382 | 1.58 | yes | 0.980 | 0.46 |
| cdirect Randomized rosenbrock d=2 mf=5000 | 2.332 | yes | 3.745 | 1.61 | yes | 1.108 | 0.48 |
| cdirect Original sphere_shift d=2 mf=5000 | 1.916 | yes | 2.679 | 1.40 | yes | 1.025 | 0.53 |
| cdirect LocallyBiased sphere_shift d=2 mf=5000 | 1.835 | yes | 2.631 | 1.43 | yes | 0.839 | 0.46 |
| cdirect Randomized sphere_shift d=2 mf=5000 | 2.411 | yes | 3.734 | 1.55 | yes | 1.106 | 0.46 |
| gablonsky GablonskyOriginal sphere d=2 mf=50000 | 12.003 | yes | 14.541 | 1.21 | yes | 2.426 | 0.20 |
| gablonsky GablonskyLocallyBiased sphere d=2 mf=50000 | 78.517 | yes | 103.044 | 1.31 | yes | 10.609 | 0.14 |
| gablonsky GablonskyOriginal rosenbrock d=2 mf=50000 | 224.960 | yes | 284.655 | 1.27 | yes | 8.478 | 0.04 |
| gablonsky GablonskyLocallyBiased rosenbrock d=2 mf=50000 | 94.974 | yes | 116.094 | 1.22 | yes | 11.700 | 0.12 |
| gablonsky GablonskyOriginal rastrigin d=2 mf=50000 | 23.692 | yes | 29.767 | 1.26 | yes | 2.868 | 0.12 |
| gablonsky GablonskyLocallyBiased rastrigin d=2 mf=50000 | 169.781 | yes | 205.467 | 1.21 | yes | 11.137 | 0.07 |
| gablonsky GablonskyOriginal sphere_shift d=2 mf=50000 | 25.065 | yes | 29.773 | 1.19 | yes | 2.375 | 0.09 |
| gablonsky GablonskyLocallyBiased sphere_shift d=2 mf=50000 | 86.745 | yes | 99.917 | 1.15 | yes | 10.970 | 0.13 |
| cdirect Original sphere d=2 mf=50000 | 29.915 | yes | 37.518 | 1.25 | yes | 15.073 | 0.50 |
| cdirect LocallyBiased sphere d=2 mf=50000 | 47.435 | yes | 63.297 | 1.33 | yes | 10.419 | 0.22 |
| cdirect Randomized sphere d=2 mf=50000 | 61.838 | yes | 85.227 | 1.38 | yes | 11.970 | 0.19 |
| cdirect Original rosenbrock d=2 mf=50000 | 30.705 | yes | 48.423 | 1.58 | yes | 14.874 | 0.48 |
| cdirect LocallyBiased rosenbrock d=2 mf=50000 | 48.452 | yes | 61.719 | 1.27 | yes | 10.311 | 0.21 |
| cdirect Randomized rosenbrock d=2 mf=50000 | 54.189 | yes | 77.944 | 1.44 | yes | 12.256 | 0.23 |
| cdirect Original sphere_shift d=2 mf=50000 | 25.420 | yes | 32.427 | 1.28 | yes | 12.426 | 0.49 |
| cdirect LocallyBiased sphere_shift d=2 mf=50000 | 45.683 | yes | 56.614 | 1.24 | yes | 9.285 | 0.20 |
| cdirect Randomized sphere_shift d=2 mf=50000 | 57.771 | yes | 79.384 | 1.37 | yes | 11.665 | 0.20 |
| gablonsky GablonskyOriginal sphere d=10 mf=5000 | 4.034 | yes | 5.479 | 1.36 | yes | 1.113 | 0.28 |
| gablonsky GablonskyLocallyBiased sphere d=10 mf=5000 | 0.966 | yes | 1.184 | 1.23 | yes | 0.713 | 0.74 |
| gablonsky GablonskyOriginal rosenbrock d=10 mf=5000 | 1.087 | yes | 1.253 | 1.15 | yes | 1.021 | 0.94 |
| gablonsky GablonskyLocallyBiased rosenbrock d=10 mf=5000 | 1.994 | yes | 2.231 | 1.12 | yes | 0.847 | 0.42 |
| gablonsky GablonskyOriginal rastrigin d=10 mf=5000 | 4.077 | yes | 5.118 | 1.26 | yes | 1.289 | 0.32 |
| gablonsky GablonskyLocallyBiased rastrigin d=10 mf=5000 | 1.106 | yes | 1.354 | 1.22 | yes | 0.799 | 0.72 |
| gablonsky GablonskyOriginal sphere_shift d=10 mf=5000 | 1.563 | yes | 2.118 | 1.36 | yes | 0.978 | 0.63 |
| gablonsky GablonskyLocallyBiased sphere_shift d=10 mf=5000 | 1.685 | yes | 1.744 | 1.04 | yes | 0.721 | 0.43 |
| cdirect Original sphere d=10 mf=5000 | 1.833 | yes | 2.906 | 1.59 | yes | 1.088 | 0.59 |
| cdirect LocallyBiased sphere d=10 mf=5000 | 1.916 | yes | 2.141 | 1.12 | yes | 0.716 | 0.37 |
| cdirect Randomized sphere d=10 mf=5000 | 2.833 | yes | 4.532 | 1.60 | yes | 1.185 | 0.42 |
| cdirect Original rosenbrock d=10 mf=5000 | 2.476 | yes | 3.640 | 1.47 | yes | 1.294 | 0.52 |
| cdirect LocallyBiased rosenbrock d=10 mf=5000 | 1.998 | yes | 2.753 | 1.38 | yes | 0.979 | 0.49 |
| cdirect Randomized rosenbrock d=10 mf=5000 | 2.355 | yes | 5.151 | 2.19 | yes | 1.487 | 0.63 |
| cdirect Original sphere_shift d=10 mf=5000 | 2.090 | yes | 3.099 | 1.48 | yes | 1.162 | 0.56 |
| cdirect LocallyBiased sphere_shift d=10 mf=5000 | 1.938 | yes | 3.177 | 1.64 | yes | 1.058 | 0.55 |
| cdirect Randomized sphere_shift d=10 mf=5000 | 2.608 | yes | 5.046 | 1.93 | yes | 1.430 | 0.55 |
| gablonsky GablonskyOriginal sphere d=10 mf=50000 | 319.495 | yes | 429.490 | 1.34 | yes | 10.714 | 0.03 |
| gablonsky GablonskyLocallyBiased sphere d=10 mf=50000 | 46.363 | yes | 59.395 | 1.28 | yes | 9.734 | 0.21 |
| gablonsky GablonskyOriginal rosenbrock d=10 mf=50000 | 54.105 | yes | 71.761 | 1.33 | yes | 14.793 | 0.27 |
| gablonsky GablonskyLocallyBiased rosenbrock d=10 mf=50000 | 278.086 | yes | 380.380 | 1.37 | yes | 12.523 | 0.05 |
| gablonsky GablonskyOriginal rastrigin d=10 mf=50000 | 252.701 | yes | 349.431 | 1.38 | yes | 15.311 | 0.06 |
| gablonsky GablonskyLocallyBiased rastrigin d=10 mf=50000 | 96.909 | yes | 126.885 | 1.31 | yes | 13.502 | 0.14 |
| gablonsky GablonskyOriginal sphere_shift d=10 mf=50000 | 94.697 | yes | 131.383 | 1.39 | yes | 10.709 | 0.11 |
| gablonsky GablonskyLocallyBiased sphere_shift d=10 mf=50000 | 71.281 | yes | 83.576 | 1.17 | yes | 13.190 | 0.19 |
| cdirect Original sphere d=10 mf=50000 | 33.624 | yes | 65.918 | 1.96 | yes | 16.588 | 0.49 |
| cdirect LocallyBiased sphere d=10 mf=50000 | 28.832 | yes | 35.916 | 1.25 | yes | 10.184 | 0.35 |
| cdirect Randomized sphere d=10 mf=50000 | 72.125 | yes | 130.223 | 1.81 | yes | 22.674 | 0.31 |
| cdirect Original rosenbrock d=10 mf=50000 | 34.709 | yes | 75.684 | 2.18 | yes | 22.444 | 0.65 |
| cdirect LocallyBiased rosenbrock d=10 mf=50000 | 30.358 | yes | 45.972 | 1.51 | yes | 12.130 | 0.40 |
| cdirect Randomized rosenbrock d=10 mf=50000 | 56.358 | yes | 289.023 | 5.13 | yes | 20.793 | 0.37 |
| cdirect Original sphere_shift d=10 mf=50000 | 24.850 | yes | 48.670 | 1.96 | yes | 17.043 | 0.69 |
| cdirect LocallyBiased sphere_shift d=10 mf=50000 | 31.118 | yes | 48.532 | 1.56 | yes | 10.634 | 0.34 |
| cdirect Randomized sphere_shift d=10 mf=50000 | 43.058 | yes | 148.558 | 3.45 | yes | 20.016 | 0.46 |

## 4. Long workloads

Median of 3 unless noted. Reference is a single run per cell: `perf_gablonsky` runs `max(1, PERF_REPS/3)` Reference repetitions. The CDirect row's C figure is the median of 3 in-process repetitions; its Fast and Reference figures are medians of 3 separate process runs of one repetition each.

| workload | nfev | C | Reference | Fast | Fast / C | Reference / C |
|---|---|---|---|---|---|---|
| constant objective, tie-heavy, 3-D, DIRECT-L (`const 3D L 300000`) | 300,001 | 45.409 s | 59.605 s | 0.049 s | 0.0011 | 1.31 |
| halfspace NaN, 3-D shifted sphere, DIRECT-L (`halfspace-NaN 3D L 16000`) | 16,007 | 195.595 s | 161.304 s | 3.139 s | 0.016 | 0.82 |
| CDirect LocallyBiased, d=2, sphere_shift (300,000) | 300,000 | 2.535 s | 2.955 s | 0.084 s | 0.033 | 1.17 |

The constant objective returns 1.0 everywhere (`o_const` in `tests/gablonsky_fuzz.rs`). The halfspace objective (`halfspace` in `tests/perf_gablonsky.rs`) is NaN where `x0 + x1 + x2 > 1`. The `perf_gablonsky` harness asserts that the engines agree on x, f, nfev and nit; the CDirect run's printed f and x agree across C, Fast and Reference.

The halfspace row was measured under a quiet gate (1-min load ≤ 3, no cargo or rustc running). Its C figure is the harness's C column (`time_c` in `tests/perf_gablonsky.rs`): NLOPT `direct_optimize` calling the same Rust closure through an FFI callback, checked bitwise against Fast in the same run; it is the median of 3 in one run. `gablonsky_driver` has no halfspace objective. Fast is the median of 9 and Reference the median of 3 (`PERF_REPS=9`, no feature); the Fast median of the C-column run was 3.371 s. C's cost of about 12 ms per evaluation is consistent with its `dirreplaceinf_` double loop (`DIRsubrout.c:523–643`), which rescans every free rectangle for each infeasible one on every iteration, whereas Fast answers the same nearest-feasible query from a k-d tree (`RectangleStorage::replace_infeasible_indexed` in `src/storage.rs`) at about 0.2 ms per evaluation. Reference runs the same double loop as C (`RectangleStorage::replace_infeasible_walk`) and is 18% faster than C on this row; the harness does not show why.

## 5. Parallel scaling

`tests/perf_parallel.rs` times `Fast` with `parallel: true` against NLopt's C DIRECT and against the serial engines, over a sweep of objective costs, for both backends. NLopt's C DIRECT is serial only, so every "C" figure below is C serial: the question is when a parallel `Fast` run beats both C and a serial `Fast` run. Parallel runs return exactly the serial result (`x`, `fun`, `nfev`; checked in every repetition of every row).

**Results** (geometric means over the rows of each group, default `min_parallel_evals`; the tables are in 5.2-5.4):

- **Serial engines.** From 10 µs per call on the objective dominates and C, `Reference` and `Fast` are within 5% of one another (`Fast` / C 0.97-0.99, `Reference` / C 0.99-1.05, both backends). At 1 µs the engines' own cost shows: CDirect `Fast` / C 0.82, `Reference` / C 1.16; Gablonsky 0.93 and 1.00.
- **16 threads against C.** CDirect: 1.11 at 1 µs (slower), 0.30 at 10 µs, 0.19 at 50 µs (3.3x and 5.3x faster than C). Gablonsky `parallel_batch`: 0.59, 0.19, 0.15 (1.7x, 5.3x, 6.7x). Gablonsky `parallel`: 2.32, 0.88, 0.52.
- **Best thread count.** CDirect: 4 at 1 µs (0.63 of C's time, 0.77 of `Fast` serial's), 8 at 10 µs (0.30; 16 threads 0.30 as well), 16 at 50 µs. `parallel_batch`: 4 at 1 µs (0.51 of C), 16 at 10 and 50 µs. `parallel`: 4 at 1 and 10 µs (0.76 and 0.53 of C), 8 at 50 µs (0.40); it does not scale past 4-8 threads because a rectangle has only 2·maxi points.
- **Break-even** (best thread count; no row slower than `Fast` serial unless stated). CDirect: 4 threads from about 1 µs (0.77 of serial; at 0.5 µs 1.01, 6 of 12 rows slower; at 0.3 µs 1.46), 16 threads from about 2 µs (0.71; 1.34 at 1 µs). `parallel_batch`: 4 threads from 0.5-1 µs (0.87 at 0.5 µs with 1 of 8 rows slower, 0.55 at 1 µs), 16 threads from 1 µs (0.64). `parallel`: geometric mean below 1 on 4 threads from 1 µs (0.82), but the `GablonskyLocallyBiased` d = 5 rows stay slower than serial up to 2 µs; every row wins from 5 µs; 16 threads only from 10 µs (0.89).
- **Overhead.** A 1-thread pool costs 0-8% over serial from 1 µs up (`par 1t / Fast` 1.00-1.08) and 11-18% at 0.3-0.5 µs. `min_parallel_evals` = 1 at 1 µs does not help CDirect (0.78 / 0.98 / 1.36 of serial on 4 / 8 / 16 threads against 0.77 / 0.87 / 1.34 with the default), helps Gablonsky `parallel` (0.74 / 0.90 / 2.36 against 0.82 / 1.20 / 2.49) and leaves `parallel_batch` unchanged (its batches have at least 4 points).
- **Dimension and budget.** Gablonsky `parallel` gains more at d = 10 than at d = 5 (10 µs, 4 threads: `par / Fast` 0.35-0.56 against 0.51-0.77), because a rectangle has more points to share; CDirect and `parallel_batch` depend only weakly on d and not on `max_feval` (2000 or 5000).
- **Wasted calls (CDirect).** 0.0-0.2% of the objective calls (`Original`, d = 5: 0.1% and 0.2%; all other rows 0.0%).

### 5.1 Method

- **Rows.** CDirect: `LocallyBiased`, `Original`, `Randomized` x d in {5, 10} x `max_feval` in {2000, 5000} (12 rows). Gablonsky: `GablonskyLocallyBiased`, `GablonskyOriginal` x d in {5, 10} x `max_feval` in {2000, 5000} (8 rows, each in the modes `parallel` and `parallel_batch`). Box `[-5, 5]^d`, `magic_eps` 1e-4, `min_parallel_evals` at its default of 4; the last group of each table (1 µs) repeats the 1 µs rows with `min_parallel_evals` = 1 to show the overhead of parallelising small batches.
- **Columns.** C serial (`cdirect` / `direct_optimize`, in-process through an `extern "C"` callback into the same Rust objective, as in Sections 3-4), `Reference` serial, `Fast` serial, and `Fast` parallel on rayon pools of 1, 4, 8 and 16 threads (`par Nt`; Gablonsky `parallel_batch`: `batch Nt`). All thread counts run in one process: one `rayon::ThreadPool` per count, each run is `pool.install(|| direct_optimize(..))`, and the library's `par_chunks` calls run inside the installed pool (1 thread: the parallel machinery on a single worker). Ratios are ratios of times, below 1 is faster: `par Nt / C` is parallel `Fast` over C serial, `par Nt / Fast` over `Fast` serial. `wasted calls` (CDirect) is the share of objective calls beyond the counted `nfev` (discarded speculation, measured in a separate counted run: it does not depend on the objective cost or the thread count).
- **Objective.** A shifted sphere `sum (x_i - 0.3)^2` plus a deterministic spin (a fixed number of iterations of a 24-chain floating-point multiply-add loop, result discarded through `black_box`), so the value is a pure function of `x` and all columns see the same cost per call. C calls the identical Rust function through the callback, so the cost is equal by construction; the callback itself is not measurable: the difference between a call through the C entry (with its call counter) and a direct call is -2 to -1 ns per call (noise about 3 ns), under 0.2% of a 1 µs call. The spin count is calibrated once per run for every cost level; the calibration tables below give the measured µs per call on one thread and with 4, 8 and 16 threads running the objective at the same time.
- **SMT.** The CPU has 8 cores and 16 hardware threads. With all 16 busy a call takes 1.6-2.0x (typically 1.75x) as long as on one thread (two threads on a core share its execution ports, and the clock can drop with all cores active; the two effects are not separated here), with 8 busy 1.2-1.5x (typically 1.25x), with 4 busy 1.0-1.35x (calibration tables; the calibration itself varies by about 10% between runs). So 16 threads deliver about 9x the throughput of one, 8 threads about 6.5x; the 16-thread columns cannot reach 16x. An objective that uses a core less heavily than this loop would scale better on SMT, a heavier one worse.
- **Timing.** Per row the columns run in a rotating, alternately reversed order in every repetition (so they see the same machine state); the first repetition is a warm-up and dropped; the tables show the median of 15 repetitions (cost sweep in 5.4: 9). Load gate before every block: no cargo or rustc process, 1-min load average at most 3 (`uptime`); loads are in Section 2. The `after` loads include the run itself.

Commands (from the repository root; `PERF_REPS` repetitions per row, `PERF_ONLY=<text>` filters rows by label such as `LocallyBiased d=5 mf=2000 c=10us`, `PERF_COSTS=<µs list>` sets the cost levels, default `1,10,50`; without `--features nlopt-compare` there is no C column):

```sh
PERF_REPS=15 cargo test --release --features nlopt-compare --test perf_parallel -- --ignored --nocapture perf_parallel_cdirect
PERF_REPS=15 cargo test --release --features nlopt-compare --test perf_parallel -- --ignored --nocapture perf_parallel_gablonsky
# cost sweep around the break-even point (Section 5.4)
PERF_REPS=9 PERF_COSTS=0.3,0.5,2,5 cargo test --release --features nlopt-compare --test perf_parallel -- --ignored --nocapture perf_parallel_cdirect   # and perf_parallel_gablonsky
```

### 5.2 CDirect

Calibration of this run (target µs; spin iterations; measured µs per call on one thread for d = 5 and d = 10, and the mean per call with 4, 8, 16 threads busy):

| target µs | spin iterations | µs/call, 1 thread (d=5) | d=10 | µs/call, 4 threads busy | 8 busy | 16 busy |
|---|---|---|---|---|---|---|
| 1 | 395 | 0.87 | 1.01 | 0.94 | 1.09 | 1.49 |
| 10 | 4370 | 9.75 | 9.12 | 9.98 | 11.66 | 15.61 |
| 50 | 24306 | 52.67 | 50.93 | 71.06 | 66.43 | 86.82 |

For every group the first table has the times in ms (`par Nt`: `Fast` parallel on N threads) and the serial ratios, the second the ratios of the parallel times.

#### Objective ~1 µs (measured 0.87 µs/call at d=5, 1.01 at d=10), `min_parallel_evals` = 4

| algorithm | d | evals | nfev | C ms | Reference ms | Fast ms | par 1t ms | par 4t ms | par 8t ms | par 16t ms | Reference/C | Fast/C | wasted calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LocallyBiased | 5 | 2000 | 2000 | 2.84 | 2.97 | 2.27 | 2.33 | 1.58 | 1.70 | 2.45 | 1.04 | 0.80 | 0.0% |
| LocallyBiased | 5 | 5000 | 5000 | 7.43 | 8.37 | 5.77 | 5.91 | 5.03 | 6.05 | 8.16 | 1.13 | 0.78 | 0.0% |
| LocallyBiased | 10 | 2000 | 2000 | 2.89 | 3.22 | 2.37 | 2.42 | 1.48 | 1.54 | 2.08 | 1.11 | 0.82 | 0.0% |
| LocallyBiased | 10 | 5000 | 5000 | 7.67 | 8.98 | 6.27 | 6.50 | 3.97 | 4.09 | 7.60 | 1.17 | 0.82 | 0.0% |
| Original | 5 | 2000 | 2000 | 2.63 | 3.03 | 2.26 | 2.38 | 2.21 | 2.87 | 3.20 | 1.15 | 0.86 | 0.1% |
| Original | 5 | 5000 | 5000 | 7.33 | 8.02 | 6.44 | 6.83 | 3.79 | 4.39 | 5.78 | 1.09 | 0.88 | 0.2% |
| Original | 10 | 2000 | 2000 | 2.83 | 3.27 | 2.35 | 2.69 | 2.02 | 2.83 | 3.51 | 1.15 | 0.83 | 0.0% |
| Original | 10 | 5000 | 5000 | 7.26 | 7.70 | 5.80 | 6.31 | 3.81 | 4.07 | 6.34 | 1.06 | 0.80 | 0.0% |
| Randomized | 5 | 2000 | 2000 | 2.76 | 3.35 | 2.17 | 2.51 | 1.65 | 1.81 | 3.50 | 1.21 | 0.78 | 0.0% |
| Randomized | 5 | 5000 | 5000 | 7.05 | 9.34 | 6.17 | 6.70 | 5.25 | 6.68 | 8.52 | 1.32 | 0.87 | 0.0% |
| Randomized | 10 | 2000 | 2000 | 2.78 | 3.38 | 2.30 | 2.56 | 2.00 | 2.14 | 5.82 | 1.22 | 0.83 | 0.0% |
| Randomized | 10 | 5000 | 5000 | 7.48 | 9.68 | 6.08 | 6.90 | 5.90 | 5.40 | 11.2 | 1.29 | 0.81 | 0.0% |

| algorithm | d | evals | par 1t / C | par 4t / C | par 8t / C | par 16t / C | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast |
|---|---|---|---|---|---|---|---|---|---|---|
| LocallyBiased | 5 | 2000 | 0.82 | 0.56 | 0.60 | 0.86 | 1.03 | 0.70 | 0.75 | 1.08 |
| LocallyBiased | 5 | 5000 | 0.80 | 0.68 | 0.81 | 1.10 | 1.03 | 0.87 | 1.05 | 1.42 |
| LocallyBiased | 10 | 2000 | 0.84 | 0.51 | 0.53 | 0.72 | 1.02 | 0.62 | 0.65 | 0.88 |
| LocallyBiased | 10 | 5000 | 0.85 | 0.52 | 0.53 | 0.99 | 1.04 | 0.63 | 0.65 | 1.21 |
| Original | 5 | 2000 | 0.90 | 0.84 | 1.09 | 1.21 | 1.05 | 0.98 | 1.27 | 1.41 |
| Original | 5 | 5000 | 0.93 | 0.52 | 0.60 | 0.79 | 1.06 | 0.59 | 0.68 | 0.90 |
| Original | 10 | 2000 | 0.95 | 0.71 | 1.00 | 1.24 | 1.14 | 0.86 | 1.20 | 1.49 |
| Original | 10 | 5000 | 0.87 | 0.53 | 0.56 | 0.87 | 1.09 | 0.66 | 0.70 | 1.09 |
| Randomized | 5 | 2000 | 0.91 | 0.60 | 0.65 | 1.27 | 1.16 | 0.76 | 0.83 | 1.62 |
| Randomized | 5 | 5000 | 0.95 | 0.74 | 0.95 | 1.21 | 1.09 | 0.85 | 1.08 | 1.38 |
| Randomized | 10 | 2000 | 0.92 | 0.72 | 0.77 | 2.10 | 1.11 | 0.87 | 0.93 | 2.52 |
| Randomized | 10 | 5000 | 0.92 | 0.79 | 0.72 | 1.49 | 1.14 | 0.97 | 0.89 | 1.83 |

#### Objective ~10 µs (measured 9.75 µs/call at d=5, 9.12 at d=10), `min_parallel_evals` = 4

| algorithm | d | evals | nfev | C ms | Reference ms | Fast ms | par 1t ms | par 4t ms | par 8t ms | par 16t ms | Reference/C | Fast/C | wasted calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LocallyBiased | 5 | 2000 | 2000 | 21.4 | 21.9 | 20.6 | 21.0 | 6.83 | 5.27 | 5.95 | 1.02 | 0.96 | 0.0% |
| LocallyBiased | 5 | 5000 | 5000 | 52.4 | 51.7 | 50.5 | 48.7 | 16.7 | 15.8 | 15.6 | 0.99 | 0.96 | 0.0% |
| LocallyBiased | 10 | 2000 | 2000 | 20.7 | 20.5 | 19.1 | 19.8 | 6.70 | 5.42 | 4.97 | 0.99 | 0.92 | 0.0% |
| LocallyBiased | 10 | 5000 | 5000 | 51.5 | 53.4 | 51.0 | 50.9 | 18.2 | 15.8 | 13.9 | 1.04 | 0.99 | 0.0% |
| Original | 5 | 2000 | 2000 | 20.8 | 22.8 | 22.2 | 20.9 | 7.17 | 6.19 | 6.43 | 1.10 | 1.07 | 0.1% |
| Original | 5 | 5000 | 5000 | 53.5 | 57.4 | 51.0 | 49.6 | 18.8 | 13.9 | 13.0 | 1.07 | 0.95 | 0.2% |
| Original | 10 | 2000 | 2000 | 20.5 | 21.7 | 21.5 | 21.1 | 8.43 | 6.90 | 6.56 | 1.06 | 1.05 | 0.0% |
| Original | 10 | 5000 | 5000 | 52.9 | 57.3 | 51.9 | 52.3 | 17.7 | 14.8 | 13.8 | 1.08 | 0.98 | 0.0% |
| Randomized | 5 | 2000 | 2000 | 21.3 | 22.5 | 20.9 | 19.6 | 6.91 | 6.15 | 6.72 | 1.06 | 0.98 | 0.0% |
| Randomized | 5 | 5000 | 5000 | 51.9 | 59.3 | 53.8 | 53.2 | 19.2 | 18.4 | 18.2 | 1.14 | 1.04 | 0.0% |
| Randomized | 10 | 2000 | 2000 | 20.7 | 20.6 | 19.4 | 19.9 | 7.65 | 6.44 | 9.14 | 0.99 | 0.94 | 0.0% |
| Randomized | 10 | 5000 | 5000 | 53.9 | 55.9 | 51.5 | 55.0 | 19.6 | 18.3 | 19.0 | 1.04 | 0.96 | 0.0% |

| algorithm | d | evals | par 1t / C | par 4t / C | par 8t / C | par 16t / C | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast |
|---|---|---|---|---|---|---|---|---|---|---|
| LocallyBiased | 5 | 2000 | 0.98 | 0.32 | 0.25 | 0.28 | 1.02 | 0.33 | 0.26 | 0.29 |
| LocallyBiased | 5 | 5000 | 0.93 | 0.32 | 0.30 | 0.30 | 0.97 | 0.33 | 0.31 | 0.31 |
| LocallyBiased | 10 | 2000 | 0.96 | 0.32 | 0.26 | 0.24 | 1.04 | 0.35 | 0.28 | 0.26 |
| LocallyBiased | 10 | 5000 | 0.99 | 0.35 | 0.31 | 0.27 | 1.00 | 0.36 | 0.31 | 0.27 |
| Original | 5 | 2000 | 1.01 | 0.34 | 0.30 | 0.31 | 0.94 | 0.32 | 0.28 | 0.29 |
| Original | 5 | 5000 | 0.93 | 0.35 | 0.26 | 0.24 | 0.97 | 0.37 | 0.27 | 0.25 |
| Original | 10 | 2000 | 1.03 | 0.41 | 0.34 | 0.32 | 0.98 | 0.39 | 0.32 | 0.31 |
| Original | 10 | 5000 | 0.99 | 0.33 | 0.28 | 0.26 | 1.01 | 0.34 | 0.28 | 0.27 |
| Randomized | 5 | 2000 | 0.92 | 0.32 | 0.29 | 0.32 | 0.94 | 0.33 | 0.29 | 0.32 |
| Randomized | 5 | 5000 | 1.02 | 0.37 | 0.35 | 0.35 | 0.99 | 0.36 | 0.34 | 0.34 |
| Randomized | 10 | 2000 | 0.96 | 0.37 | 0.31 | 0.44 | 1.03 | 0.39 | 0.33 | 0.47 |
| Randomized | 10 | 5000 | 1.02 | 0.36 | 0.34 | 0.35 | 1.07 | 0.38 | 0.35 | 0.37 |

#### Objective ~50 µs (measured 52.67 µs/call at d=5, 50.93 at d=10), `min_parallel_evals` = 4

| algorithm | d | evals | nfev | C ms | Reference ms | Fast ms | par 1t ms | par 4t ms | par 8t ms | par 16t ms | Reference/C | Fast/C | wasted calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LocallyBiased | 5 | 2000 | 2000 | 118 | 113 | 107 | 112 | 40.2 | 30.1 | 20.7 | 0.96 | 0.91 | 0.0% |
| LocallyBiased | 5 | 5000 | 5000 | 287 | 284 | 280 | 282 | 91.6 | 64.7 | 46.3 | 0.99 | 0.97 | 0.0% |
| LocallyBiased | 10 | 2000 | 2000 | 110 | 115 | 108 | 110 | 38.0 | 28.0 | 20.2 | 1.04 | 0.98 | 0.0% |
| LocallyBiased | 10 | 5000 | 5000 | 276 | 273 | 270 | 267 | 93.8 | 67.1 | 47.2 | 0.99 | 0.98 | 0.0% |
| Original | 5 | 2000 | 2000 | 104 | 104 | 99.8 | 103 | 33.6 | 22.6 | 17.4 | 1.00 | 0.96 | 0.1% |
| Original | 5 | 5000 | 5000 | 262 | 257 | 258 | 264 | 79.2 | 50.6 | 37.9 | 0.98 | 0.99 | 0.2% |
| Original | 10 | 2000 | 2000 | 103 | 103 | 101 | 104 | 32.8 | 23.0 | 17.7 | 1.00 | 0.98 | 0.0% |
| Original | 10 | 5000 | 5000 | 257 | 253 | 252 | 255 | 79.4 | 50.6 | 39.1 | 0.98 | 0.98 | 0.0% |
| Randomized | 5 | 2000 | 2000 | 104 | 102 | 102 | 102 | 39.0 | 31.3 | 24.1 | 0.98 | 0.98 | 0.0% |
| Randomized | 5 | 5000 | 5000 | 255 | 255 | 252 | 255 | 90.5 | 69.5 | 52.9 | 1.00 | 0.99 | 0.0% |
| Randomized | 10 | 2000 | 2000 | 106 | 103 | 101 | 102 | 41.4 | 34.9 | 28.7 | 0.97 | 0.96 | 0.0% |
| Randomized | 10 | 5000 | 5000 | 261 | 255 | 253 | 256 | 97.4 | 77.1 | 59.0 | 0.98 | 0.97 | 0.0% |

| algorithm | d | evals | par 1t / C | par 4t / C | par 8t / C | par 16t / C | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast |
|---|---|---|---|---|---|---|---|---|---|---|
| LocallyBiased | 5 | 2000 | 0.95 | 0.34 | 0.26 | 0.18 | 1.04 | 0.38 | 0.28 | 0.19 |
| LocallyBiased | 5 | 5000 | 0.98 | 0.32 | 0.23 | 0.16 | 1.01 | 0.33 | 0.23 | 0.17 |
| LocallyBiased | 10 | 2000 | 1.01 | 0.35 | 0.25 | 0.18 | 1.03 | 0.35 | 0.26 | 0.19 |
| LocallyBiased | 10 | 5000 | 0.97 | 0.34 | 0.24 | 0.17 | 0.99 | 0.35 | 0.25 | 0.17 |
| Original | 5 | 2000 | 1.00 | 0.32 | 0.22 | 0.17 | 1.03 | 0.34 | 0.23 | 0.17 |
| Original | 5 | 5000 | 1.01 | 0.30 | 0.19 | 0.14 | 1.02 | 0.31 | 0.20 | 0.15 |
| Original | 10 | 2000 | 1.01 | 0.32 | 0.22 | 0.17 | 1.02 | 0.32 | 0.23 | 0.17 |
| Original | 10 | 5000 | 0.99 | 0.31 | 0.20 | 0.15 | 1.01 | 0.32 | 0.20 | 0.16 |
| Randomized | 5 | 2000 | 0.98 | 0.37 | 0.30 | 0.23 | 1.00 | 0.38 | 0.31 | 0.24 |
| Randomized | 5 | 5000 | 1.00 | 0.35 | 0.27 | 0.21 | 1.01 | 0.36 | 0.28 | 0.21 |
| Randomized | 10 | 2000 | 0.96 | 0.39 | 0.33 | 0.27 | 1.00 | 0.41 | 0.35 | 0.28 |
| Randomized | 10 | 5000 | 0.98 | 0.37 | 0.30 | 0.23 | 1.01 | 0.38 | 0.30 | 0.23 |

#### Objective ~1 µs (measured 0.87 µs/call at d=5, 1.01 at d=10), `min_parallel_evals` = 1

| algorithm | d | evals | nfev | C ms | Reference ms | Fast ms | par 1t ms | par 4t ms | par 8t ms | par 16t ms | Reference/C | Fast/C | wasted calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LocallyBiased | 5 | 2000 | 2000 | 2.55 | 2.81 | 2.06 | 2.38 | 1.54 | 1.80 | 2.06 | 1.10 | 0.81 | 0.0% |
| LocallyBiased | 5 | 5000 | 5000 | 6.93 | 7.67 | 5.50 | 5.79 | 4.75 | 6.25 | 7.68 | 1.11 | 0.79 | 0.0% |
| LocallyBiased | 10 | 2000 | 2000 | 2.47 | 2.72 | 2.13 | 2.30 | 1.55 | 1.62 | 1.84 | 1.10 | 0.86 | 0.0% |
| LocallyBiased | 10 | 5000 | 5000 | 6.43 | 7.73 | 5.50 | 5.60 | 3.78 | 4.87 | 5.45 | 1.20 | 0.85 | 0.0% |
| Original | 5 | 2000 | 2000 | 2.47 | 2.83 | 2.24 | 2.38 | 2.21 | 2.96 | 3.31 | 1.14 | 0.90 | 0.1% |
| Original | 5 | 5000 | 5000 | 6.57 | 6.97 | 5.37 | 5.74 | 3.36 | 4.75 | 6.39 | 1.06 | 0.82 | 0.2% |
| Original | 10 | 2000 | 2000 | 2.66 | 3.07 | 2.23 | 2.40 | 2.00 | 2.77 | 3.57 | 1.15 | 0.84 | 0.0% |
| Original | 10 | 5000 | 5000 | 6.94 | 7.99 | 6.41 | 6.81 | 4.22 | 5.35 | 6.52 | 1.15 | 0.92 | 0.0% |
| Randomized | 5 | 2000 | 2000 | 2.50 | 3.01 | 2.15 | 2.38 | 1.67 | 1.89 | 3.84 | 1.20 | 0.86 | 0.0% |
| Randomized | 5 | 5000 | 5000 | 6.78 | 8.42 | 5.70 | 5.98 | 5.12 | 6.83 | 8.91 | 1.24 | 0.84 | 0.0% |
| Randomized | 10 | 2000 | 2000 | 2.59 | 3.40 | 2.22 | 2.45 | 1.72 | 2.05 | 5.59 | 1.31 | 0.86 | 0.0% |
| Randomized | 10 | 5000 | 5000 | 6.80 | 8.97 | 5.55 | 6.06 | 4.23 | 5.71 | 9.31 | 1.32 | 0.82 | 0.0% |

| algorithm | d | evals | par 1t / C | par 4t / C | par 8t / C | par 16t / C | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast |
|---|---|---|---|---|---|---|---|---|---|---|
| LocallyBiased | 5 | 2000 | 0.93 | 0.60 | 0.71 | 0.81 | 1.16 | 0.75 | 0.88 | 1.00 |
| LocallyBiased | 5 | 5000 | 0.84 | 0.69 | 0.90 | 1.11 | 1.05 | 0.86 | 1.14 | 1.40 |
| LocallyBiased | 10 | 2000 | 0.93 | 0.63 | 0.66 | 0.75 | 1.08 | 0.73 | 0.76 | 0.87 |
| LocallyBiased | 10 | 5000 | 0.87 | 0.59 | 0.76 | 0.85 | 1.02 | 0.69 | 0.89 | 0.99 |
| Original | 5 | 2000 | 0.96 | 0.89 | 1.19 | 1.34 | 1.06 | 0.99 | 1.32 | 1.48 |
| Original | 5 | 5000 | 0.87 | 0.51 | 0.72 | 0.97 | 1.07 | 0.63 | 0.89 | 1.19 |
| Original | 10 | 2000 | 0.90 | 0.75 | 1.04 | 1.34 | 1.08 | 0.90 | 1.24 | 1.60 |
| Original | 10 | 5000 | 0.98 | 0.61 | 0.77 | 0.94 | 1.06 | 0.66 | 0.84 | 1.02 |
| Randomized | 5 | 2000 | 0.95 | 0.67 | 0.76 | 1.54 | 1.11 | 0.77 | 0.88 | 1.79 |
| Randomized | 5 | 5000 | 0.88 | 0.76 | 1.01 | 1.31 | 1.05 | 0.90 | 1.20 | 1.56 |
| Randomized | 10 | 2000 | 0.95 | 0.66 | 0.79 | 2.16 | 1.10 | 0.78 | 0.92 | 2.52 |
| Randomized | 10 | 5000 | 0.89 | 0.62 | 0.84 | 1.37 | 1.09 | 0.76 | 1.03 | 1.68 |
Geometric means over the 12 rows of each group (`best threads`: the thread count with the smallest `par / Fast` mean; the last column counts the rows in which that thread count is slower than `Fast` serial):

| cost µs | min_parallel_evals | mode | Reference/C | Fast/C | par 1t / C | par 4t / C | par 8t / C | par 16t / C | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast | best threads | rows slower than Fast serial at best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | parallel | 1.16 | 0.82 | 0.89 | 0.63 | 0.71 | 1.11 | 1.08 | 0.77 | 0.87 | 1.34 | 4 | 0/12 |
| 10 | 4 | parallel | 1.05 | 0.98 | 0.98 | 0.35 | 0.30 | 0.30 | 1.00 | 0.35 | 0.30 | 0.31 | 8 | 0/12 |
| 50 | 4 | parallel | 0.99 | 0.97 | 0.99 | 0.34 | 0.25 | 0.19 | 1.02 | 0.35 | 0.26 | 0.19 | 16 | 0/12 |
| 1 | 1 | parallel | 1.17 | 0.85 | 0.91 | 0.66 | 0.83 | 1.15 | 1.08 | 0.78 | 0.98 | 1.36 | 4 | 0/12 |

### 5.3 Gablonsky

`parallel` evaluates the 2·maxi points of one rectangle concurrently (`par Nt`); `parallel_batch` evaluates all rectangles of an iteration in one batch (`batch Nt`). Calibration of this run:

| target µs | spin iterations | µs/call, 1 thread (d=5) | d=10 | µs/call, 4 threads busy | 8 busy | 16 busy |
|---|---|---|---|---|---|---|
| 1 | 489 | 1.00 | 1.02 | 1.14 | 1.25 | 1.76 |
| 10 | 4626 | 9.43 | 9.76 | 11.01 | 11.71 | 16.79 |
| 50 | 24252 | 49.56 | 49.74 | 53.27 | 59.64 | 86.95 |

#### Objective ~1 µs (measured 1.00 µs/call at d=5, 1.02 at d=10), `min_parallel_evals` = 4

| algorithm | d | evals | nfev | C ms | Reference ms | Fast ms | par 1t ms | par 4t ms | par 8t ms | par 16t ms | batch 1t ms | batch 4t ms | batch 8t ms | batch 16t ms | Reference/C | Fast/C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GablonskyLocallyBiased | 5 | 2000 | 2019 | 2.50 | 2.49 | 2.41 | 2.55 | 2.64 | 6.27 | 11.4 | 2.56 | 1.29 | 1.36 | 1.58 | 1.00 | 0.96 |
| GablonskyLocallyBiased | 5 | 5000 | 5007 | 6.40 | 6.42 | 6.03 | 6.27 | 7.23 | 14.7 | 28.4 | 6.33 | 3.64 | 3.48 | 3.38 | 1.00 | 0.94 |
| GablonskyLocallyBiased | 10 | 2000 | 2043 | 2.55 | 2.50 | 2.40 | 2.48 | 1.55 | 2.06 | 4.36 | 2.48 | 1.27 | 1.29 | 1.40 | 0.98 | 0.94 |
| GablonskyLocallyBiased | 10 | 5000 | 5021 | 7.04 | 6.85 | 6.02 | 6.39 | 4.66 | 5.96 | 14.7 | 6.26 | 3.09 | 3.20 | 3.53 | 0.97 | 0.86 |
| GablonskyOriginal | 5 | 2000 | 2045 | 2.57 | 2.64 | 2.52 | 2.54 | 2.35 | 3.36 | 7.93 | 2.54 | 1.53 | 1.91 | 1.84 | 1.03 | 0.98 |
| GablonskyOriginal | 5 | 5000 | 5301 | 7.06 | 7.16 | 6.27 | 6.52 | 5.89 | 8.34 | 18.4 | 6.48 | 3.03 | 3.86 | 4.12 | 1.01 | 0.89 |
| GablonskyOriginal | 10 | 2000 | 2069 | 2.57 | 2.56 | 2.47 | 2.57 | 1.50 | 1.62 | 2.59 | 2.64 | 1.40 | 1.72 | 1.86 | 1.00 | 0.96 |
| GablonskyOriginal | 10 | 5000 | 5691 | 7.43 | 7.58 | 6.78 | 6.85 | 3.97 | 4.60 | 10.6 | 6.88 | 3.65 | 3.90 | 4.16 | 1.02 | 0.91 |

| algorithm | d | evals | mode | par 1t / C | par 4t / C | par 8t / C | par 16t / C | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GablonskyLocallyBiased | 5 | 2000 | parallel | 1.02 | 1.06 | 2.50 | 4.56 | 1.06 | 1.10 | 2.60 | 4.74 |
| GablonskyLocallyBiased | 5 | 2000 | parallel_batch | 1.02 | 0.52 | 0.55 | 0.63 | 1.06 | 0.54 | 0.57 | 0.66 |
| GablonskyLocallyBiased | 5 | 5000 | parallel | 0.98 | 1.13 | 2.30 | 4.44 | 1.04 | 1.20 | 2.44 | 4.71 |
| GablonskyLocallyBiased | 5 | 5000 | parallel_batch | 0.99 | 0.57 | 0.54 | 0.53 | 1.05 | 0.60 | 0.58 | 0.56 |
| GablonskyLocallyBiased | 10 | 2000 | parallel | 0.97 | 0.61 | 0.81 | 1.71 | 1.03 | 0.65 | 0.86 | 1.82 |
| GablonskyLocallyBiased | 10 | 2000 | parallel_batch | 0.97 | 0.50 | 0.51 | 0.55 | 1.03 | 0.53 | 0.54 | 0.58 |
| GablonskyLocallyBiased | 10 | 5000 | parallel | 0.91 | 0.66 | 0.85 | 2.08 | 1.06 | 0.77 | 0.99 | 2.43 |
| GablonskyLocallyBiased | 10 | 5000 | parallel_batch | 0.89 | 0.44 | 0.45 | 0.50 | 1.04 | 0.51 | 0.53 | 0.59 |
| GablonskyOriginal | 5 | 2000 | parallel | 0.99 | 0.91 | 1.31 | 3.08 | 1.01 | 0.93 | 1.33 | 3.15 |
| GablonskyOriginal | 5 | 2000 | parallel_batch | 0.99 | 0.60 | 0.74 | 0.71 | 1.01 | 0.61 | 0.76 | 0.73 |
| GablonskyOriginal | 5 | 5000 | parallel | 0.92 | 0.83 | 1.18 | 2.60 | 1.04 | 0.94 | 1.33 | 2.93 |
| GablonskyOriginal | 5 | 5000 | parallel_batch | 0.92 | 0.43 | 0.55 | 0.58 | 1.03 | 0.48 | 0.62 | 0.66 |
| GablonskyOriginal | 10 | 2000 | parallel | 1.00 | 0.58 | 0.63 | 1.01 | 1.04 | 0.61 | 0.65 | 1.05 |
| GablonskyOriginal | 10 | 2000 | parallel_batch | 1.03 | 0.54 | 0.67 | 0.72 | 1.07 | 0.57 | 0.69 | 0.75 |
| GablonskyOriginal | 10 | 5000 | parallel | 0.92 | 0.53 | 0.62 | 1.43 | 1.01 | 0.59 | 0.68 | 1.56 |
| GablonskyOriginal | 10 | 5000 | parallel_batch | 0.93 | 0.49 | 0.52 | 0.56 | 1.01 | 0.54 | 0.57 | 0.61 |

#### Objective ~10 µs (measured 9.43 µs/call at d=5, 9.76 at d=10), `min_parallel_evals` = 4

| algorithm | d | evals | nfev | C ms | Reference ms | Fast ms | par 1t ms | par 4t ms | par 8t ms | par 16t ms | batch 1t ms | batch 4t ms | batch 8t ms | batch 16t ms | Reference/C | Fast/C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GablonskyLocallyBiased | 5 | 2000 | 2019 | 20.6 | 20.4 | 20.4 | 20.3 | 15.7 | 18.1 | 29.5 | 20.7 | 6.05 | 4.49 | 4.44 | 0.99 | 0.99 |
| GablonskyLocallyBiased | 5 | 5000 | 5007 | 50.6 | 49.2 | 49.7 | 48.8 | 38.2 | 42.4 | 79.5 | 51.0 | 16.4 | 11.8 | 10.9 | 0.97 | 0.98 |
| GablonskyLocallyBiased | 10 | 2000 | 2043 | 20.3 | 20.0 | 20.3 | 20.2 | 11.1 | 12.8 | 15.4 | 20.7 | 6.39 | 4.40 | 3.79 | 0.98 | 1.00 |
| GablonskyLocallyBiased | 10 | 5000 | 5021 | 50.5 | 50.6 | 48.4 | 50.5 | 26.9 | 28.5 | 46.5 | 51.6 | 15.6 | 11.0 | 9.30 | 1.00 | 0.96 |
| GablonskyOriginal | 5 | 2000 | 2045 | 20.7 | 20.8 | 20.7 | 20.8 | 12.1 | 15.2 | 21.4 | 20.5 | 6.60 | 4.80 | 4.38 | 1.00 | 1.00 |
| GablonskyOriginal | 5 | 5000 | 5301 | 53.7 | 54.0 | 52.1 | 52.5 | 26.8 | 31.8 | 48.8 | 53.9 | 16.9 | 11.4 | 9.48 | 1.00 | 0.97 |
| GablonskyOriginal | 10 | 2000 | 2069 | 20.5 | 20.5 | 20.1 | 20.1 | 7.08 | 6.16 | 8.85 | 20.4 | 6.43 | 4.89 | 3.98 | 1.00 | 0.98 |
| GablonskyOriginal | 10 | 5000 | 5691 | 56.6 | 56.7 | 55.8 | 55.5 | 19.9 | 19.4 | 30.9 | 56.6 | 17.6 | 11.8 | 9.86 | 1.00 | 0.98 |

| algorithm | d | evals | mode | par 1t / C | par 4t / C | par 8t / C | par 16t / C | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GablonskyLocallyBiased | 5 | 2000 | parallel | 0.98 | 0.76 | 0.88 | 1.43 | 0.99 | 0.77 | 0.89 | 1.44 |
| GablonskyLocallyBiased | 5 | 2000 | parallel_batch | 1.00 | 0.29 | 0.22 | 0.21 | 1.01 | 0.30 | 0.22 | 0.22 |
| GablonskyLocallyBiased | 5 | 5000 | parallel | 0.96 | 0.76 | 0.84 | 1.57 | 0.98 | 0.77 | 0.85 | 1.60 |
| GablonskyLocallyBiased | 5 | 5000 | parallel_batch | 1.01 | 0.32 | 0.23 | 0.22 | 1.02 | 0.33 | 0.24 | 0.22 |
| GablonskyLocallyBiased | 10 | 2000 | parallel | 0.99 | 0.55 | 0.63 | 0.76 | 1.00 | 0.55 | 0.63 | 0.76 |
| GablonskyLocallyBiased | 10 | 2000 | parallel_batch | 1.02 | 0.31 | 0.22 | 0.19 | 1.02 | 0.32 | 0.22 | 0.19 |
| GablonskyLocallyBiased | 10 | 5000 | parallel | 1.00 | 0.53 | 0.56 | 0.92 | 1.04 | 0.56 | 0.59 | 0.96 |
| GablonskyLocallyBiased | 10 | 5000 | parallel_batch | 1.02 | 0.31 | 0.22 | 0.18 | 1.07 | 0.32 | 0.23 | 0.19 |
| GablonskyOriginal | 5 | 2000 | parallel | 1.00 | 0.58 | 0.73 | 1.03 | 1.00 | 0.58 | 0.73 | 1.03 |
| GablonskyOriginal | 5 | 2000 | parallel_batch | 0.99 | 0.32 | 0.23 | 0.21 | 0.99 | 0.32 | 0.23 | 0.21 |
| GablonskyOriginal | 5 | 5000 | parallel | 0.98 | 0.50 | 0.59 | 0.91 | 1.01 | 0.51 | 0.61 | 0.94 |
| GablonskyOriginal | 5 | 5000 | parallel_batch | 1.00 | 0.31 | 0.21 | 0.18 | 1.03 | 0.32 | 0.22 | 0.18 |
| GablonskyOriginal | 10 | 2000 | parallel | 0.99 | 0.35 | 0.30 | 0.43 | 1.00 | 0.35 | 0.31 | 0.44 |
| GablonskyOriginal | 10 | 2000 | parallel_batch | 1.00 | 0.31 | 0.24 | 0.19 | 1.02 | 0.32 | 0.24 | 0.20 |
| GablonskyOriginal | 10 | 5000 | parallel | 0.98 | 0.35 | 0.34 | 0.54 | 1.00 | 0.36 | 0.35 | 0.55 |
| GablonskyOriginal | 10 | 5000 | parallel_batch | 1.00 | 0.31 | 0.21 | 0.17 | 1.02 | 0.32 | 0.21 | 0.18 |

#### Objective ~50 µs (measured 49.56 µs/call at d=5, 49.74 at d=10), `min_parallel_evals` = 4

| algorithm | d | evals | nfev | C ms | Reference ms | Fast ms | par 1t ms | par 4t ms | par 8t ms | par 16t ms | batch 1t ms | batch 4t ms | batch 8t ms | batch 16t ms | Reference/C | Fast/C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GablonskyLocallyBiased | 5 | 2000 | 2019 | 105 | 103 | 102 | 102 | 64.9 | 64.3 | 95.4 | 105 | 35.6 | 26.9 | 20.1 | 0.98 | 0.97 |
| GablonskyLocallyBiased | 5 | 5000 | 5007 | 257 | 253 | 262 | 252 | 162 | 156 | 220 | 255 | 82.6 | 58.9 | 42.6 | 0.98 | 1.02 |
| GablonskyLocallyBiased | 10 | 2000 | 2043 | 106 | 103 | 103 | 105 | 49.0 | 39.9 | 46.3 | 105 | 35.8 | 25.6 | 19.0 | 0.97 | 0.97 |
| GablonskyLocallyBiased | 10 | 5000 | 5021 | 258 | 255 | 251 | 253 | 119 | 99.0 | 149 | 258 | 84.7 | 59.2 | 43.8 | 0.99 | 0.97 |
| GablonskyOriginal | 5 | 2000 | 2045 | 105 | 103 | 103 | 105 | 50.5 | 42.6 | 61.8 | 105 | 31.9 | 19.9 | 15.1 | 0.98 | 0.98 |
| GablonskyOriginal | 5 | 5000 | 5301 | 268 | 269 | 267 | 269 | 118 | 97.9 | 147 | 274 | 78.1 | 47.9 | 35.0 | 1.00 | 1.00 |
| GablonskyOriginal | 10 | 2000 | 2069 | 105 | 104 | 104 | 109 | 45.2 | 33.9 | 28.5 | 108 | 31.3 | 19.4 | 14.2 | 0.99 | 0.99 |
| GablonskyOriginal | 10 | 5000 | 5691 | 291 | 288 | 290 | 294 | 115 | 80.4 | 95.9 | 290 | 82.1 | 49.4 | 36.7 | 0.99 | 1.00 |

| algorithm | d | evals | mode | par 1t / C | par 4t / C | par 8t / C | par 16t / C | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GablonskyLocallyBiased | 5 | 2000 | parallel | 0.97 | 0.62 | 0.61 | 0.91 | 1.01 | 0.64 | 0.63 | 0.94 |
| GablonskyLocallyBiased | 5 | 2000 | parallel_batch | 1.00 | 0.34 | 0.26 | 0.19 | 1.03 | 0.35 | 0.26 | 0.20 |
| GablonskyLocallyBiased | 5 | 5000 | parallel | 0.98 | 0.63 | 0.61 | 0.85 | 0.96 | 0.62 | 0.60 | 0.84 |
| GablonskyLocallyBiased | 5 | 5000 | parallel_batch | 0.99 | 0.32 | 0.23 | 0.17 | 0.97 | 0.32 | 0.23 | 0.16 |
| GablonskyLocallyBiased | 10 | 2000 | parallel | 0.98 | 0.46 | 0.38 | 0.44 | 1.02 | 0.48 | 0.39 | 0.45 |
| GablonskyLocallyBiased | 10 | 2000 | parallel_batch | 0.99 | 0.34 | 0.24 | 0.18 | 1.02 | 0.35 | 0.25 | 0.18 |
| GablonskyLocallyBiased | 10 | 5000 | parallel | 0.98 | 0.46 | 0.38 | 0.58 | 1.01 | 0.47 | 0.39 | 0.60 |
| GablonskyLocallyBiased | 10 | 5000 | parallel_batch | 1.00 | 0.33 | 0.23 | 0.17 | 1.03 | 0.34 | 0.24 | 0.17 |
| GablonskyOriginal | 5 | 2000 | parallel | 1.00 | 0.48 | 0.41 | 0.59 | 1.02 | 0.49 | 0.41 | 0.60 |
| GablonskyOriginal | 5 | 2000 | parallel_batch | 1.00 | 0.30 | 0.19 | 0.14 | 1.02 | 0.31 | 0.19 | 0.15 |
| GablonskyOriginal | 5 | 5000 | parallel | 1.00 | 0.44 | 0.36 | 0.55 | 1.01 | 0.44 | 0.37 | 0.55 |
| GablonskyOriginal | 5 | 5000 | parallel_batch | 1.02 | 0.29 | 0.18 | 0.13 | 1.02 | 0.29 | 0.18 | 0.13 |
| GablonskyOriginal | 10 | 2000 | parallel | 1.03 | 0.43 | 0.32 | 0.27 | 1.05 | 0.43 | 0.33 | 0.27 |
| GablonskyOriginal | 10 | 2000 | parallel_batch | 1.02 | 0.30 | 0.18 | 0.13 | 1.03 | 0.30 | 0.19 | 0.14 |
| GablonskyOriginal | 10 | 5000 | parallel | 1.01 | 0.40 | 0.28 | 0.33 | 1.01 | 0.40 | 0.28 | 0.33 |
| GablonskyOriginal | 10 | 5000 | parallel_batch | 1.00 | 0.28 | 0.17 | 0.13 | 1.00 | 0.28 | 0.17 | 0.13 |

#### Objective ~1 µs (measured 1.00 µs/call at d=5, 1.02 at d=10), `min_parallel_evals` = 1

| algorithm | d | evals | nfev | C ms | Reference ms | Fast ms | par 1t ms | par 4t ms | par 8t ms | par 16t ms | batch 1t ms | batch 4t ms | batch 8t ms | batch 16t ms | Reference/C | Fast/C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GablonskyLocallyBiased | 5 | 2000 | 2019 | 2.55 | 2.48 | 2.39 | 2.58 | 2.14 | 3.11 | 9.64 | 2.48 | 1.25 | 1.32 | 1.51 | 0.98 | 0.94 |
| GablonskyLocallyBiased | 5 | 5000 | 5007 | 6.09 | 6.12 | 5.88 | 6.22 | 5.42 | 7.45 | 24.3 | 6.05 | 3.06 | 3.49 | 3.34 | 1.00 | 0.96 |
| GablonskyLocallyBiased | 10 | 2000 | 2043 | 2.49 | 2.52 | 2.30 | 2.44 | 1.75 | 1.79 | 3.93 | 2.54 | 1.19 | 1.39 | 1.44 | 1.01 | 0.92 |
| GablonskyLocallyBiased | 10 | 5000 | 5021 | 6.63 | 6.62 | 5.72 | 5.98 | 4.08 | 4.83 | 13.7 | 6.10 | 2.89 | 2.68 | 3.27 | 1.00 | 0.86 |
| GablonskyOriginal | 5 | 2000 | 2045 | 2.56 | 2.48 | 2.37 | 2.50 | 1.84 | 2.48 | 6.70 | 2.41 | 1.53 | 1.68 | 2.02 | 0.97 | 0.93 |
| GablonskyOriginal | 5 | 5000 | 5301 | 6.86 | 6.95 | 6.05 | 6.38 | 4.43 | 5.64 | 17.9 | 6.22 | 3.17 | 3.85 | 4.10 | 1.01 | 0.88 |
| GablonskyOriginal | 10 | 2000 | 2069 | 2.50 | 2.52 | 2.42 | 2.55 | 1.43 | 1.55 | 2.69 | 2.54 | 1.42 | 1.80 | 1.98 | 1.01 | 0.97 |
| GablonskyOriginal | 10 | 5000 | 5691 | 7.63 | 7.58 | 6.58 | 6.95 | 4.10 | 4.33 | 9.99 | 6.86 | 3.14 | 3.76 | 4.05 | 0.99 | 0.86 |

| algorithm | d | evals | mode | par 1t / C | par 4t / C | par 8t / C | par 16t / C | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GablonskyLocallyBiased | 5 | 2000 | parallel | 1.01 | 0.84 | 1.22 | 3.78 | 1.08 | 0.90 | 1.30 | 4.03 |
| GablonskyLocallyBiased | 5 | 2000 | parallel_batch | 0.97 | 0.49 | 0.52 | 0.59 | 1.04 | 0.52 | 0.55 | 0.63 |
| GablonskyLocallyBiased | 5 | 5000 | parallel | 1.02 | 0.89 | 1.22 | 3.99 | 1.06 | 0.92 | 1.27 | 4.14 |
| GablonskyLocallyBiased | 5 | 5000 | parallel_batch | 0.99 | 0.50 | 0.57 | 0.55 | 1.03 | 0.52 | 0.59 | 0.57 |
| GablonskyLocallyBiased | 10 | 2000 | parallel | 0.98 | 0.70 | 0.72 | 1.58 | 1.06 | 0.76 | 0.78 | 1.71 |
| GablonskyLocallyBiased | 10 | 2000 | parallel_batch | 1.02 | 0.48 | 0.56 | 0.58 | 1.11 | 0.52 | 0.60 | 0.63 |
| GablonskyLocallyBiased | 10 | 5000 | parallel | 0.90 | 0.62 | 0.73 | 2.06 | 1.05 | 0.71 | 0.84 | 2.39 |
| GablonskyLocallyBiased | 10 | 5000 | parallel_batch | 0.92 | 0.44 | 0.40 | 0.49 | 1.07 | 0.51 | 0.47 | 0.57 |
| GablonskyOriginal | 5 | 2000 | parallel | 0.97 | 0.72 | 0.97 | 2.61 | 1.05 | 0.77 | 1.04 | 2.82 |
| GablonskyOriginal | 5 | 2000 | parallel_batch | 0.94 | 0.60 | 0.66 | 0.79 | 1.02 | 0.65 | 0.71 | 0.85 |
| GablonskyOriginal | 5 | 5000 | parallel | 0.93 | 0.65 | 0.82 | 2.61 | 1.05 | 0.73 | 0.93 | 2.96 |
| GablonskyOriginal | 5 | 5000 | parallel_batch | 0.91 | 0.46 | 0.56 | 0.60 | 1.03 | 0.52 | 0.64 | 0.68 |
| GablonskyOriginal | 10 | 2000 | parallel | 1.02 | 0.57 | 0.62 | 1.08 | 1.05 | 0.59 | 0.64 | 1.11 |
| GablonskyOriginal | 10 | 2000 | parallel_batch | 1.01 | 0.57 | 0.72 | 0.79 | 1.05 | 0.59 | 0.74 | 0.82 |
| GablonskyOriginal | 10 | 5000 | parallel | 0.91 | 0.54 | 0.57 | 1.31 | 1.06 | 0.62 | 0.66 | 1.52 |
| GablonskyOriginal | 10 | 5000 | parallel_batch | 0.90 | 0.41 | 0.49 | 0.53 | 1.04 | 0.48 | 0.57 | 0.62 |
Geometric means over the 8 rows of each group and mode:

| cost µs | min_parallel_evals | mode | Reference/C | Fast/C | par 1t / C | par 4t / C | par 8t / C | par 16t / C | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast | best threads | rows slower than Fast serial at best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | parallel | 1.00 | 0.93 | 0.96 | 0.76 | 1.11 | 2.32 | 1.04 | 0.82 | 1.20 | 2.49 | 4 | 2/8 |
| 1 | 4 | parallel_batch | 1.00 | 0.93 | 0.97 | 0.51 | 0.56 | 0.59 | 1.04 | 0.55 | 0.60 | 0.64 | 4 | 0/8 |
| 10 | 4 | parallel | 0.99 | 0.98 | 0.99 | 0.53 | 0.57 | 0.88 | 1.00 | 0.54 | 0.58 | 0.89 | 4 | 0/8 |
| 10 | 4 | parallel_batch | 0.99 | 0.98 | 1.00 | 0.31 | 0.22 | 0.19 | 1.02 | 0.32 | 0.23 | 0.20 | 16 | 0/8 |
| 50 | 4 | parallel | 0.99 | 0.99 | 0.99 | 0.48 | 0.40 | 0.52 | 1.01 | 0.49 | 0.41 | 0.53 | 8 | 0/8 |
| 50 | 4 | parallel_batch | 0.99 | 0.99 | 1.00 | 0.31 | 0.21 | 0.15 | 1.02 | 0.32 | 0.21 | 0.16 | 16 | 0/8 |
| 1 | 1 | parallel | 1.00 | 0.92 | 0.97 | 0.68 | 0.83 | 2.16 | 1.06 | 0.74 | 0.90 | 2.36 | 4 | 0/8 |
| 1 | 1 | parallel_batch | 1.00 | 0.92 | 0.96 | 0.49 | 0.55 | 0.61 | 1.05 | 0.54 | 0.60 | 0.66 | 4 | 0/8 |

### 5.4 Cost sweep

The same rows at 0.3, 0.5, 2 and 5 µs (9 repetitions; calibration of the CDirect and then the Gablonsky run below), merged with the 1, 10 and 50 µs groups above (15 repetitions); geometric means with the default `min_parallel_evals` = 4.

| target µs | spin iterations | µs/call, 1 thread (d=5) | d=10 | µs/call, 4 threads busy | 8 busy | 16 busy |
|---|---|---|---|---|---|---|
| 0.3 | 142 | 0.30 | 0.30 | 0.32 | 0.36 | 0.53 |
| 0.5 | 242 | 0.50 | 0.52 | 0.65 | 0.64 | 0.88 |
| 2 | 964 | 1.96 | 1.96 | 2.19 | 2.63 | 3.96 |
| 5 | 2472 | 5.13 | 5.02 | 5.59 | 7.92 | 8.99 |

| target µs | spin iterations | µs/call, 1 thread (d=5) | d=10 | µs/call, 4 threads busy | 8 busy | 16 busy |
|---|---|---|---|---|---|---|
| 0.3 | 139 | 0.30 | 0.30 | 0.32 | 0.37 | 0.52 |
| 0.5 | 239 | 0.51 | 0.51 | 0.54 | 0.61 | 0.87 |
| 2 | 905 | 1.91 | 1.94 | 2.56 | 2.43 | 3.28 |
| 5 | 2234 | 4.82 | 4.84 | 5.35 | 5.93 | 7.89 |

CDirect (`parallel`; `best threads` 1 with every row slower means that parallel mode does not pay at that cost):

| cost µs | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast | best threads | rows slower than Fast serial at best | par 4t / C | par 16t / C |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 1.18 | 1.46 | 1.78 | 3.33 | 1 | 12/12 | 1.05 | 2.39 |
| 0.5 | 1.12 | 1.01 | 1.24 | 1.99 | 4 | 6/12 | 0.79 | 1.55 |
| 1 | 1.08 | 0.77 | 0.87 | 1.34 | 4 | 0/12 | 0.63 | 1.11 |
| 2 | 1.04 | 0.53 | 0.57 | 0.71 | 4 | 0/12 | 0.48 | 0.64 |
| 5 | 1.02 | 0.40 | 0.38 | 0.41 | 8 | 0/12 | 0.38 | 0.39 |
| 10 | 1.00 | 0.35 | 0.30 | 0.31 | 8 | 0/12 | 0.35 | 0.30 |
| 50 | 1.02 | 0.35 | 0.26 | 0.19 | 16 | 0/12 | 0.34 | 0.19 |

Gablonsky `parallel`:

| cost µs | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast | best threads | rows slower than Fast serial at best | par 4t / C | par 16t / C |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 1.15 | 1.66 | 2.05 | 6.39 | 1 | 8/8 | 1.35 | 5.19 |
| 0.5 | 1.11 | 1.09 | 1.55 | 4.28 | 4 | 7/8 | 0.95 | 3.71 |
| 1 | 1.04 | 0.82 | 1.20 | 2.49 | 4 | 2/8 | 0.76 | 2.32 |
| 2 | 1.03 | 0.75 | 0.99 | 1.77 | 4 | 2/8 | 0.71 | 1.69 |
| 5 | 1.01 | 0.62 | 0.76 | 1.17 | 4 | 0/8 | 0.61 | 1.14 |
| 10 | 1.00 | 0.54 | 0.58 | 0.89 | 4 | 0/8 | 0.53 | 0.88 |
| 50 | 1.01 | 0.49 | 0.41 | 0.53 | 8 | 0/8 | 0.48 | 0.52 |

Gablonsky `parallel_batch`:

| cost µs | par 1t / Fast | par 4t / Fast | par 8t / Fast | par 16t / Fast | best threads | rows slower than Fast serial at best | par 4t / C | par 16t / C |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 1.13 | 1.21 | 1.38 | 1.87 | 1 | 8/8 | 0.99 | 1.52 |
| 0.5 | 1.12 | 0.87 | 1.00 | 1.45 | 4 | 1/8 | 0.75 | 1.26 |
| 1 | 1.04 | 0.55 | 0.60 | 0.64 | 4 | 0/8 | 0.51 | 0.59 |
| 2 | 1.02 | 0.43 | 0.42 | 0.45 | 8 | 0/8 | 0.41 | 0.43 |
| 5 | 1.01 | 0.34 | 0.27 | 0.26 | 16 | 0/8 | 0.33 | 0.25 |
| 10 | 1.02 | 0.32 | 0.23 | 0.20 | 16 | 0/8 | 0.31 | 0.19 |
| 50 | 1.02 | 0.32 | 0.21 | 0.16 | 16 | 0/8 | 0.31 | 0.15 |

## 6. Small budgets

Gablonsky, `GablonskyOriginal` and `GablonskyLocallyBiased` (DIRECT-L), sphere and Rosenbrock on `[-5, 5]^d`, d in {2, 5, 10}, `magic_eps` 1e-4, 100 to 5000 evaluations. Measured in one process by `perf_small_budget` (`tests/perf_gablonsky.rs`): the NLopt C `direct_optimize` (with an objective written in C, `nlopt-shim/nlopt_perf_shim.c`, so that it pays no Rust callback per evaluation), Rust `Fast` and Rust `Reference` (through `DirectBuilder`, with a plain `fn` objective) run one after the other and rotate their order in every repetition (C, Fast, Reference; Fast, Reference, C; ...), so all three see the same machine state. Each cell has `max(300, min(4000, 2e6 / maxfeval))` repetitions; the first `min(reps / 10, 30)` are dropped as warm-up; the table shows the ratio of medians. Every repetition checks that the three implementations agree on x, f, nfev and the return code, bit for bit.

Command (run from the repository root; `PERF_ONLY` takes a label such as `"L sphere d=2"` or `"Orig rosenbrock d=10 mf=100"`, `PERF_REPS` sets the repetitions per cell, `PERF_REFERENCE=0` skips Reference; without `--features nlopt-compare` there is no C column and the ratios are against Fast):

```sh
cargo test --release --features nlopt-compare --test perf_gablonsky -- --ignored --nocapture perf_small_budget
```

### Lazy storage and adaptive mirror

Cells are `Fast / C (Reference / C)`; the last rows are geometric means over the 12 rows and how many rows have Fast slower than C.

**Before** (the tree before the lazy-storage and adaptive-mirror changes, run 1 of 2):

| case | mf=100 | mf=200 | mf=500 | mf=1000 | mf=2000 | mf=5000 |
|---|---|---|---|---|---|---|
| Orig sphere d=2 | 1.48 (1.40) | 1.34 (1.30) | 1.12 (1.19) | 0.96 (1.18) | 0.75 (1.15) | 0.39 (1.17) |
| Orig sphere d=5 | 1.48 (1.43) | 1.37 (1.33) | 1.04 (1.22) | 0.82 (1.21) | 0.59 (1.22) | 0.43 (1.24) |
| Orig sphere d=10 | 1.36 (1.31) | 1.17 (1.13) | 1.16 (1.09) | 1.03 (1.11) | 0.68 (1.21) | 0.25 (1.36) |
| Orig rosenbrock d=2 | 1.44 (1.46) | 1.32 (1.28) | 1.22 (1.21) | 1.08 (1.21) | 0.94 (1.22) | 0.64 (1.15) |
| Orig rosenbrock d=5 | 1.44 (1.43) | 1.27 (1.26) | 1.26 (1.19) | 1.19 (1.22) | 1.10 (1.22) | 0.85 (1.20) |
| Orig rosenbrock d=10 | 1.41 (1.37) | 1.29 (1.26) | 1.09 (1.05) | 1.09 (1.05) | 1.07 (1.07) | 0.94 (1.11) |
| L sphere d=2 | 1.38 (1.43) | 1.35 (1.38) | 1.21 (1.21) | 1.19 (1.16) | 1.11 (1.12) | 0.77 (1.11) |
| L sphere d=5 | 1.51 (1.48) | 1.38 (1.30) | 1.27 (1.24) | 1.16 (1.20) | 1.03 (1.17) | 0.82 (1.16) |
| L sphere d=10 | 1.47 (1.41) | 1.24 (1.26) | 1.08 (1.18) | 0.96 (1.16) | 0.85 (1.17) | 0.71 (1.16) |
| L rosenbrock d=2 | 1.36 (1.45) | 1.34 (1.35) | 1.22 (1.23) | 1.33 (1.22) | 1.03 (1.18) | 0.86 (1.15) |
| L rosenbrock d=5 | 1.47 (1.41) | 1.35 (1.30) | 1.23 (1.24) | 0.98 (1.16) | 0.80 (1.16) | 0.60 (1.18) |
| L rosenbrock d=10 | 1.76 (1.70) | 1.24 (1.27) | 1.02 (1.16) | 0.86 (1.15) | 0.72 (1.15) | 0.44 (1.18) |
| **geomean** | **1.46** (1.44) | **1.30** (1.28) | **1.16** (1.18) | **1.04** (1.17) | **0.87** (1.17) | **0.60** (1.18) |
| rows with Fast > 1 | 12/12 | 12/12 | 12/12 | 7/12 | 5/12 | 0/12 |

**After** (run 1 of 2):

| case | mf=100 | mf=200 | mf=500 | mf=1000 | mf=2000 | mf=5000 |
|---|---|---|---|---|---|---|
| Orig sphere d=2 | 1.28 (1.20) | 1.23 (1.19) | 1.10 (1.15) | 0.94 (1.14) | 0.74 (1.15) | 0.38 (1.17) |
| Orig sphere d=5 | 1.32 (1.23) | 1.31 (1.23) | 1.07 (1.22) | 0.87 (1.24) | 0.62 (1.25) | 0.44 (1.26) |
| Orig sphere d=10 | 1.12 (1.08) | 1.19 (1.07) | 1.13 (1.06) | 1.03 (1.10) | 0.72 (1.24) | 0.27 (1.38) |
| Orig rosenbrock d=2 | 1.23 (1.25) | 1.19 (1.17) | 1.17 (1.18) | 1.05 (1.17) | 0.89 (1.15) | 0.63 (1.12) |
| Orig rosenbrock d=5 | 1.21 (1.20) | 1.18 (1.17) | 1.25 (1.18) | 1.18 (1.21) | 1.09 (1.23) | 0.85 (1.22) |
| Orig rosenbrock d=10 | 1.12 (1.07) | 1.12 (1.07) | 1.11 (1.05) | 1.12 (1.05) | 1.10 (1.09) | 0.94 (1.11) |
| L sphere d=2 | 1.15 (1.21) | 1.17 (1.21) | 1.14 (1.14) | 1.08 (1.10) | 1.06 (1.09) | 0.75 (1.09) |
| L sphere d=5 | 1.16 (1.14) | 1.26 (1.19) | 1.23 (1.19) | 1.08 (1.12) | 0.99 (1.10) | 0.86 (1.16) |
| L sphere d=10 | 1.17 (1.13) | 1.12 (1.12) | 0.92 (1.00) | 0.95 (1.14) | 0.85 (1.17) | 0.72 (1.13) |
| L rosenbrock d=2 | 1.11 (1.22) | 1.18 (1.22) | 1.15 (1.19) | 1.24 (1.23) | 1.08 (1.22) | 0.82 (1.13) |
| L rosenbrock d=5 | 1.15 (1.13) | 1.23 (1.16) | 1.14 (1.18) | 0.94 (1.04) | 0.78 (1.11) | 0.59 (1.17) |
| L rosenbrock d=10 | 1.12 (1.07) | 1.01 (1.02) | 0.97 (1.11) | 0.80 (1.08) | 0.70 (1.12) | 0.43 (1.17) |
| **geomean** | **1.18** (1.16) | **1.18** (1.15) | **1.11** (1.14) | **1.02** (1.13) | **0.87** (1.16) | **0.60** (1.17) |
| rows with Fast > 1 | 12/12 | 12/12 | 10/12 | 7/12 | 4/12 | 0/12 |

Geometric means over the 12 rows, both runs of each (`Fast / C (Reference / C)`):

| run | mf=100 | mf=200 | mf=500 | mf=1000 | mf=2000 | mf=5000 |
|---|---|---|---|---|---|---|
| before, run 1 | 1.46 (1.44) | 1.30 (1.28) | 1.16 (1.18) | 1.04 (1.17) | 0.87 (1.17) | 0.60 (1.18) |
| before, run 2 | 1.44 (1.41) | 1.31 (1.28) | 1.16 (1.19) | 1.04 (1.17) | 0.87 (1.17) | 0.60 (1.18) |
| after, run 1 | 1.18 (1.16) | 1.18 (1.15) | 1.11 (1.14) | 1.02 (1.13) | 0.87 (1.16) | 0.60 (1.17) |
| after, run 2 | 1.17 (1.15) | 1.18 (1.15) | 1.12 (1.14) | 1.04 (1.15) | 0.88 (1.17) | 0.60 (1.18) |

Single cells move by up to 0.1 between runs (for example `L sphere d=2` at 1000 evaluations: 1.19 and 1.31 before, 1.08 and 1.27 after); the geometric means move by 0.02. Code placement matters as much as run-to-run noise: a build that differs from the measured one by 16 bytes of code (a guard in a branch no run takes, which shifts every function after it) measured 1.21–1.22 / 1.22–1.23 / 1.16–1.17 / 1.07–1.08 / 0.90–0.92 / 0.63 (`Reference` / C 1.19–1.23) in four runs, so differences of up to 0.05 between two builds of equivalent code are not evidence about the code. Median C time per run (after, run 1), in microseconds:

| case | mf=100 | mf=200 | mf=500 | mf=1000 | mf=2000 | mf=5000 |
|---|---|---|---|---|---|---|
| Orig sphere d=2 | 10.3 | 20.7 | 63.9 | 132.6 | 411.4 | 2882.2 |
| Orig sphere d=5 | 10.7 | 18.4 | 78.0 | 274.9 | 675.0 | 1558.7 |
| Orig sphere d=10 | 13.4 | 34.5 | 52.8 | 98.8 | 434.3 | 4013.4 |
| Orig rosenbrock d=2 | 10.3 | 21.8 | 65.9 | 167.1 | 403.8 | 1745.5 |
| Orig rosenbrock d=5 | 9.9 | 18.6 | 61.6 | 147.2 | 356.9 | 1344.4 |
| Orig rosenbrock d=10 | 15.1 | 18.8 | 65.3 | 116.2 | 281.3 | 951.1 |
| L sphere d=2 | 9.5 | 15.2 | 49.2 | 138.6 | 260.7 | 974.1 |
| L sphere d=5 | 9.1 | 18.2 | 46.5 | 104.3 | 250.7 | 964.4 |
| L sphere d=10 | 10.5 | 24.6 | 67.3 | 123.7 | 266.5 | 962.8 |
| L rosenbrock d=2 | 9.5 | 19.9 | 61.6 | 133.3 | 319.6 | 1108.5 |
| L rosenbrock d=5 | 9.4 | 16.6 | 62.7 | 165.4 | 436.2 | 1433.9 |
| L rosenbrock d=10 | 11.4 | 27.4 | 65.6 | 162.7 | 389.6 | 1764.9 |

What changed (every change keeps the result bit-identical; the gates are in `analysis/PLAN.md`):

- The four per-slot arrays no longer zero-fill `MAXFUNC = 1.5 * max_feval + 1000` slots per run: they reserve room and hold the slots a run has used (see the README, "Data Structure Mapping"), and `PotentiallyOptimal` allocates its rows on demand. C's `malloc` never touches unused slots either. This is the largest single part of the gain at 100 and 200 evaluations, and the larger the dimension the more (it is nearly all of it for d = 10): the zeroed storage was 95 KB per run for d = 2 and 205 KB for d = 10 at `max_feval = 100`.
- `Fast` mirrors a per-depth list only when its walks turn out expensive (at least 8 insertions that visited 16 nodes or more on average) instead of at 33 nodes. At 100–1000 evaluations in 2-D the lists are short and walking them is cheaper than the mirror.
- One vtable hop per objective call instead of two (`Arc<Box<dyn Fn>>`), a copy of the centre and side lengths of a new rectangle without a `memmove` call for d <= 3, and `1/3^k` read from a table the process fills once instead of recomputed per run.

### Codegen and walk-strategy changes

Geometric means over the 12 rows, `Fast / C (Reference / C)`, three runs of each of two builds per source. The same source built in two directories gives byte-identical binaries, so the second build of each has a 40-byte `nop` function appended to `lib.rs` (it moves everything after it). C's own time moves by up to ±15% between binaries (code placement and machine state: its geometric-mean time at 100 evaluations is 10.1, 10.6 µs for the two "before" binaries and 10.0, 11.8 µs for the two "after" binaries), so ratios are only comparable within one binary.

| binary | mf=100 | mf=200 | mf=500 | mf=1000 | mf=2000 | mf=5000 |
|---|---|---|---|---|---|---|
| before, build 1 | 1.18 (1.17) | 1.20 (1.17) | 1.13 (1.16) | 1.05 (1.16) | 0.88 (1.18) | 0.60 (1.20) |
| before, build 2 | 1.18 (1.17) | 1.19 (1.16) | 1.13 (1.16) | 1.03 (1.16) | 0.87 (1.18) | 0.60 (1.19) |
| after, build 1 | 1.04 (1.04) | 1.03 (1.03) | 1.02 (1.07) | 0.93 (1.08) | 0.78 (1.11) | 0.53 (1.14) |
| after, build 2 | 1.04 (1.04) | 1.04 (1.05) | 1.03 (1.07) | 0.92 (1.07) | 0.77 (1.10) | 0.54 (1.13) |

Per case, after (build 1, run 1; `Fast / C (Reference / C)`):

| case | mf=100 | mf=200 | mf=500 | mf=1000 | mf=2000 | mf=5000 |
|---|---|---|---|---|---|---|
| Orig sphere d=2 | 1.17 (1.19) | 1.18 (1.18) | 1.15 (1.15) | 0.92 (1.14) | 0.72 (1.14) | 0.36 (1.14) |
| Orig sphere d=5 | 1.13 (1.11) | 1.13 (1.11) | 1.16 (1.15) | 0.78 (1.18) | 0.55 (1.20) | 0.39 (1.23) |
| Orig sphere d=10 | 0.98 (0.94) | 0.95 (0.92) | 0.93 (0.92) | 0.90 (0.98) | 0.62 (1.18) | 0.22 (1.36) |
| Orig rosenbrock d=2 | 1.18 (1.21) | 1.11 (1.16) | 1.04 (1.18) | 0.94 (1.17) | 0.82 (1.14) | 0.53 (1.10) |
| Orig rosenbrock d=5 | 1.07 (1.05) | 1.00 (1.01) | 0.98 (1.10) | 0.97 (1.15) | 0.85 (1.17) | 0.65 (1.16) |
| Orig rosenbrock d=10 | 1.00 (0.96) | 0.96 (0.94) | 0.88 (0.93) | 0.95 (0.94) | 0.90 (0.99) | 0.77 (1.07) |
| L sphere d=2 | 1.12 (1.16) | 1.13 (1.16) | 1.06 (1.12) | 1.28 (1.09) | 1.04 (1.07) | 0.70 (1.07) |
| L sphere d=5 | 1.03 (1.05) | 1.03 (1.04) | 1.05 (1.07) | 1.06 (1.08) | 0.94 (1.08) | 0.73 (1.09) |
| L sphere d=10 | 0.95 (0.95) | 0.97 (0.97) | 0.99 (0.99) | 0.84 (1.02) | 0.76 (1.06) | 0.66 (1.14) |
| L rosenbrock d=2 | 1.07 (1.15) | 1.09 (1.14) | 1.04 (1.16) | 1.20 (1.19) | 0.96 (1.14) | 0.72 (1.09) |
| L rosenbrock d=5 | 1.02 (1.02) | 0.99 (1.01) | 1.02 (1.03) | 0.91 (1.05) | 0.76 (1.07) | 0.56 (1.09) |
| L rosenbrock d=10 | 0.94 (0.94) | 0.98 (0.98) | 1.01 (1.02) | 0.76 (1.05) | 0.65 (1.07) | 0.40 (1.13) |
| **geomean** | **1.05** (1.06) | **1.04** (1.05) | **1.02** (1.07) | **0.95** (1.08) | **0.78** (1.11) | **0.53** (1.14) |

What changed (every change keeps the result bit-identical; effects are from in-binary A/B runs in which `Fast` variants, `Reference` and C run interleaved in random order, because ratios between separately built binaries move by ±7% with C's code placement):

- **`to_actual` re-sliced** (shared by both engines): the four slices are cut to `dim` before the loop, which drops the per-element bounds checks and lets it vectorise (it used to run scalar, with four checks per element, for d < 16). `Fast` and `Reference` both get about 6–7% at 100–500 evaluations.
- **Literal walks for small runs** (`Fast` only): capacity `MAXFUNC` below 2000 (`max_feval` below about 650, decided once, so also the same for an unset `max_feval`, which has `MAXFUNC = 101000`) keeps no mirror and walks the lists as C does. The per-insertion bookkeeping of the indexed path (walk accounting, level lookups, take/put of the index, removal lookups) cost 8–10% of a 100–200 evaluation run and the mirror does not pay until about 650–700 evaluations: literal / indexed time is 0.93, 0.97, 0.99, 1.00, 1.02, 1.04, 1.07, 1.11 at 300, 500, 600, 700, 800, 900, 1000, 1200 evaluations.
- **`select` hull sweep over the live candidates** (`Fast` only, 8 or more candidates): the same decisions with fewer divisions; 1–2% at 500 evaluations, 4% at 1000, 6% at 2000, 7% at 5000 (it costs about 1% below 500, where few candidates are alive).
- **Safe slice forms in `Direct`/`RectangleStorage`**: fixed-size row copies in `copy_slot`, the centre offsets in `sample_points_opt` and the value-and-flag read in `update_minimum` use one range check instead of one per element, and `select`'s anchor scan iterates a slice (about 2% of `Reference`; the iteration order is C's).
- **Measured and not kept** (each within ±1.5% in-binary, or worse): a 16-byte `{f, next}` node record (`Fast` neutral, `Reference` +5% at 100 and +35% at 5000 evaluations: the walk is a dependent-load chain, so the dense 4-byte `point[]` is the best layout and a bigger record only grows the footprint of the chain), unchecked or inlined walks, removing the stop-flag checks, restructuring the division loops, other mirror trigger values, a smaller first mirror block, switching the mirror off below 800 slots.

Bounds checks (cross-build, absolute times of `Fast` / `Reference`, same harness; each group made unchecked on top of the tree before the accessor rewrites): value accessors (`fv`, `ff`, `f_val`, `f_flag`, `set_f`) 1.6% / 2.4%, `select` indexing 1.0% / 4.1%, sampling and division accessors (`center`, `set_center`, `copy_slot`, `divide_rectangle`, `thirds`) 2.5% / 2.0%, level and list accessors (`get_level`, walks) about 0%. Everything unchecked together was about 6% below the final tree for both engines (±3%); that is what only `unsafe` could still get.

## 7. Reproducing and profiling

Run from the repository root. `CARGO_TARGET_DIR` defaults to `target`; the C drivers need the NLOPT checkout at `../nlopt` (see `benchmarks/c_reference/build.sh`).

- Grid (Section 3): `benchmarks/compare_rust_c.sh --full` writes `$CARGO_TARGET_DIR/c_reference/table.md`, `compare.md` and `rows.tsv`. It exits non-zero if any row is not bitwise identical.
- Tie-heavy (Section 4): `PERF_REPS=3 PERF_BIG=1 PERF_ONLY="const 3D L 300000" cargo test --release --features nlopt-compare --test perf_gablonsky -- --ignored --nocapture perf_tie_heavy`
- Hidden constraints (Section 4): C column `PERF_REPS=3 PERF_REFERENCE=0 PERF_ONLY="halfspace-NaN 3D L 16000" cargo test --release --features nlopt-compare --test perf_gablonsky -- --ignored --nocapture perf_hidden_constraints`; Fast and Reference `PERF_REPS=9 PERF_ONLY="halfspace-NaN 3D L 16000" cargo test --release --test perf_gablonsky -- --ignored --nocapture perf_hidden_constraints` (no feature; Reference gets 3 repetitions).
- CDirect long (Section 4): `$CARGO_TARGET_DIR/release/examples/profile_workloads LocallyBiased 2 300000 1 sphere_shift` with `PW_ENGINE=fast` or `PW_ENGINE=reference` (one repetition per process), and `$CARGO_TARGET_DIR/c_reference/cdirect_driver sphere_shift 2 300000 13 3 0` (args: func, dim, maxfeval, which_alg 13 = LocallyBiased, reps, magic_eps).
- CDirect parallel (Sections 5.2, 5.4): `PERF_REPS=15 cargo test --release --features nlopt-compare --test perf_parallel -- --ignored --nocapture perf_parallel_cdirect` (about 4 minutes; `PERF_ONLY=<label text>` for some rows, `PERF_COSTS=<µs list>` for other cost levels, default `1,10,50`; the 0.3 / 0.5 / 2 / 5 µs sweep is `PERF_REPS=9 PERF_COSTS=0.3,0.5,2,5`, about 30 seconds). Thread counts 1, 4, 8, 16 run in one process, one rayon pool each. Without the feature the C column is dropped.
- Gablonsky parallel (Sections 5.3, 5.4): the same with `perf_parallel_gablonsky`.
- Small budgets (Section 6): `cargo test --release --features nlopt-compare --test perf_gablonsky -- --ignored --nocapture perf_small_budget` (about a minute; `PERF_ONLY="L sphere d=2"` for some rows, `PERF_REPS=<n>` for the repetitions per cell). Without the feature the C column is dropped.
- Report: `./run_performance_report.sh` (or `cargo run --release --example performance_report`) writes `$CARGO_TARGET_DIR/performance_report.md`. It does not overwrite this file.
- Profiling: see [README, "Building" (the *Profiling* paragraph)](README.md#building) for the `profiling` profile and the `profile_workloads` commands.
