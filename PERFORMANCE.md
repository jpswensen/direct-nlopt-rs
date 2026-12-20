# Performance

Rust `direct-nlopt-rs` (default engine `Engine::Fast`, plus `Engine::Reference`) compared with the pinned NLOPT C DIRECT reference. Every number below was produced by the command shown in its section; Section 7 lists them all.

## 1. Summary

- **Bit-identity.** All 68 grid rows match the C reference bitwise (x, f, nfev) for both `Fast` and `Reference`. Long-workload runs also agree on f and x; small-budget runs agree on nfev.
- **Grid (68 rows).** `Fast` / C geomean 0.32 (range 0.03–0.94, i.e. Fast is faster than C on every row). `Reference` / C geomean 1.42 (range 1.04–5.13).
- **Long workloads.** Constant-objective tie-heavy 3-D run (300,001 evals): Fast 0.049 s, C 45.4 s, Reference 59.6 s. Hidden-constraint NaN half-space 3-D run (16,007 evals): Fast 3.14 s, Reference 161.3 s, C 195.6 s (Reference is faster than C on this row). CDirect LocallyBiased d=2 sphere_shift (300,000 evals): Fast 84 ms, C 2,535 ms, Reference 2,955 ms.
- **Parallel scaling.** On a 50 µs objective, CDirect parallel mode reaches 5.4–9.9x on 16 threads, and 0.0–1.7% of its objective calls are discarded speculation (not counted in `nfev`). Gablonsky `parallel_batch` reaches 7.6–9.4x on 16 threads; `parallel` reaches 1.5–3.0x.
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
| CDirect parallel report (Section 5) | 2.94 | 3.92 |
| Gablonsky parallel, RAYON 1 / 4 / 8 / 16 (Section 5) | 2.64 / 2.77 / 3.00 / 3.00 | 2.64 / 5.07 / 3.00 / 3.00 |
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

### 5.1 CDirect (`parallel_speedup_report`)

16 logical CPUs; objective spins for about 50 µs per call. Columns: serial time; speedup on 1, 4, 8 and 16 rayon threads; wasted calls (objective calls beyond the counted nfev, maximum over the thread counts). Every parallel run equals the serial run (asserted by the test).

| algorithm | d | evals | serial ms | 1 thread | 4 threads | 8 threads | 16 threads | wasted calls |
|---|---|---|---|---|---|---|---|---|
| LocallyBiased | 5 | 2000 | 103 | 1.02x | 3.54x | 4.72x | 5.85x | 0.0% |
| LocallyBiased | 5 | 5000 | 254 | 1.00x | 3.58x | 5.76x | 8.74x | 0.0% |
| LocallyBiased | 10 | 2000 | 102 | 1.01x | 3.19x | 4.81x | 8.22x | 0.0% |
| LocallyBiased | 10 | 5000 | 255 | 1.00x | 3.52x | 6.14x | 8.75x | 0.0% |
| Original | 5 | 2000 | 102 | 0.98x | 3.46x | 6.11x | 9.24x | 1.0% |
| Original | 5 | 5000 | 255 | 0.99x | 3.59x | 6.59x | 9.27x | 0.7% |
| Original | 10 | 2000 | 103 | 0.99x | 3.55x | 5.98x | 8.59x | 1.7% |
| Original | 10 | 5000 | 256 | 0.99x | 3.51x | 6.41x | 9.93x | 1.0% |
| Randomized | 5 | 2000 | 101 | 0.99x | 3.24x | 5.15x | 6.15x | 0.0% |
| Randomized | 5 | 5000 | 255 | 0.99x | 3.50x | 4.45x | 5.69x | 0.0% |
| Randomized | 10 | 2000 | 103 | 1.00x | 3.47x | 4.97x | 5.37x | 0.0% |
| Randomized | 10 | 5000 | 255 | 1.00x | 3.26x | 4.98x | 6.26x | 0.0% |

### 5.2 Gablonsky (`perf_parallel_speedup`, objective ~50 µs)

`parallel` evaluates objective calls in parallel; `parallel_batch` batches them. Speedup is relative to the serial run in the same process. All rows identical to serial.

RAYON_NUM_THREADS=1:

| case | serial s | parallel s | parallel_batch s | speedup | batch speedup | identical |
|---|---|---|---|---|---|---|
| 5D 2000 evals | 0.105 | 0.108 | 0.105 | 0.97x | 1.00x | yes |
| 5D 5000 evals | 0.261 | 0.281 | 0.261 | 0.93x | 1.00x | yes |
| 10D 2000 evals | 0.102 | 0.105 | 0.103 | 0.97x | 0.99x | yes |
| 10D 5000 evals | 0.255 | 0.267 | 0.257 | 0.95x | 0.99x | yes |

RAYON_NUM_THREADS=4:

| case | serial s | parallel s | parallel_batch s | speedup | batch speedup | identical |
|---|---|---|---|---|---|---|
| 5D 2000 evals | 0.104 | 0.043 | 0.028 | 2.44x | 3.67x | yes |
| 5D 5000 evals | 0.261 | 0.115 | 0.075 | 2.28x | 3.50x | yes |
| 10D 2000 evals | 0.103 | 0.035 | 0.028 | 2.94x | 3.64x | yes |
| 10D 5000 evals | 0.256 | 0.091 | 0.073 | 2.81x | 3.50x | yes |

RAYON_NUM_THREADS=8:

| case | serial s | parallel s | parallel_batch s | speedup | batch speedup | identical |
|---|---|---|---|---|---|---|
| 5D 2000 evals | 0.104 | 0.047 | 0.019 | 2.21x | 5.54x | yes |
| 5D 5000 evals | 0.259 | 0.124 | 0.044 | 2.09x | 5.90x | yes |
| 10D 2000 evals | 0.102 | 0.038 | 0.017 | 2.67x | 5.88x | yes |
| 10D 5000 evals | 0.258 | 0.108 | 0.046 | 2.39x | 5.64x | yes |

RAYON_NUM_THREADS=16:

| case | serial s | parallel s | parallel_batch s | speedup | batch speedup | identical |
|---|---|---|---|---|---|---|
| 5D 2000 evals | 0.104 | 0.058 | 0.014 | 1.79x | 7.61x | yes |
| 5D 5000 evals | 0.259 | 0.170 | 0.029 | 1.53x | 8.86x | yes |
| 10D 2000 evals | 0.102 | 0.034 | 0.012 | 3.00x | 8.37x | yes |
| 10D 5000 evals | 0.255 | 0.102 | 0.027 | 2.49x | 9.43x | yes |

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
- CDirect parallel (Section 5.1): `cargo test --release --test test_engine_equivalence_cdirect -- --ignored --nocapture parallel_speedup_report`
- Gablonsky parallel (Section 5.2): `RAYON_NUM_THREADS=<1|4|8|16> cargo test --release --test perf_gablonsky -- --ignored --nocapture perf_parallel_speedup`
- Small budgets (Section 6): `cargo test --release --features nlopt-compare --test perf_gablonsky -- --ignored --nocapture perf_small_budget` (about a minute; `PERF_ONLY="L sphere d=2"` for some rows, `PERF_REPS=<n>` for the repetitions per cell). Without the feature the C column is dropped.
- Report: `./run_performance_report.sh` (or `cargo run --release --example performance_report`) writes `$CARGO_TARGET_DIR/performance_report.md`. It does not overwrite this file.
- Profiling: see [README, "Building" (the *Profiling* paragraph)](README.md#building) for the `profiling` profile and the `profile_workloads` commands.
