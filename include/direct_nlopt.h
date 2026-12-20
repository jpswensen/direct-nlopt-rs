/* C header for direct-nlopt-rs (src/ffi.rs). Maintained by hand: keep in sync with src/ffi.rs.
 *
 * `direct_nlopt_optimize()` is a drop-in for NLopt's `direct_optimize()` (direct.h): same
 * arguments, same return codes, same `x` / `minf` results, same objective-call sequence. It
 * runs the Gablonsky translation (NLopt's GN_ORIG_DIRECT / GN_ORIG_DIRECT_L) serially, with the
 * library's default (Fast) engine, whose results are bit-identical to the C code's. The SGJ
 * `cdirect` variants and parallel evaluation are only available from Rust.
 *
 * Link against the static library (`target/release/libdirect_nlopt.a`, plus -lm -lpthread
 * -ldl) or the dynamic one (`-L target/release -ldirect_nlopt`); `cargo build --release`
 * builds both. See tests/test_c_ffi.c for a complete program.
 *
 * Every name is prefixed (`direct_nlopt_*`, `DIRECT_NLOPT_*`) so this header can be included
 * next to NLopt's own `direct.h`; only the two NLopt "unknown" macros keep their NLopt names
 * and are guarded by `#ifndef`. */

#ifndef DIRECT_NLOPT_RS_H
#define DIRECT_NLOPT_RS_H

#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* `fglobal` value meaning "the global minimum is unknown" (same as NLopt's direct.h). */
#ifndef DIRECT_UNKNOWN_FGLOBAL
#define DIRECT_UNKNOWN_FGLOBAL (-HUGE_VAL)
#endif

/* Default `fglobal_reltol` (same as NLopt's direct.h). */
#ifndef DIRECT_UNKNOWN_FGLOBAL_RELTOL
#define DIRECT_UNKNOWN_FGLOBAL_RELTOL 0.0
#endif

/* Algorithm selector, the values of NLopt's `direct_algorithm`. Passed as a plain `int`;
 * any other value is rejected with DIRECT_NLOPT_INVALID_ARGS. */
typedef enum direct_nlopt_algorithm {
  DIRECT_NLOPT_ALGORITHM_ORIGINAL = 0,  /* Jones' original DIRECT (1993) */
  DIRECT_NLOPT_ALGORITHM_GABLONSKY = 1  /* Gablonsky's locally-biased DIRECT-L (2001) */
} direct_nlopt_algorithm;

/* Return codes, the values of NLopt's `direct_return_code`.
 *
 * `x` and `*minf` are written for every code except INVALID_BOUNDS, MAXFEVAL_TOOBIG,
 * OUT_OF_MEMORY and INVALID_ARGS (where they are left untouched), exactly like C. */
typedef enum direct_nlopt_return_code {
  DIRECT_NLOPT_INVALID_BOUNDS = -1,       /* some ub[i] <= lb[i]; finiteness is not checked, as in C */
  DIRECT_NLOPT_MAXFEVAL_TOOBIG = -2,      /* max_feval / max_iter overflow C's int capacities */
  DIRECT_NLOPT_INIT_FAILED = -3,
  DIRECT_NLOPT_SAMPLEPOINTS_FAILED = -4,  /* rectangle storage exhausted; x = C's scratch buffer: the
                                             last point passed to f, in normalised [0,1]^n
                                             coordinates (not scaled to the bounds) */
  DIRECT_NLOPT_SAMPLE_FAILED = -5,        /* also: internal error (a panic was caught) */
  DIRECT_NLOPT_CAPACITY_EXCEEDED = -6,    /* depth arrays / MAXDIV exhausted (no name in NLopt); after
                                             a MAXDIV overflow x is the scratch buffer, as for -4 */
  DIRECT_NLOPT_OUT_OF_MEMORY = -100,
  DIRECT_NLOPT_INVALID_ARGS = -101,       /* NULL pointer, dimension < 1, unknown algorithm */
  DIRECT_NLOPT_FORCED_STOP = -102,
  DIRECT_NLOPT_MAXFEVAL_EXCEEDED = 1,
  DIRECT_NLOPT_MAXITER_EXCEEDED = 2,
  DIRECT_NLOPT_GLOBAL_FOUND = 3,
  DIRECT_NLOPT_VOLTOL = 4,
  DIRECT_NLOPT_SIGMATOL = 5,
  DIRECT_NLOPT_MAXTIME_EXCEEDED = 6
} direct_nlopt_return_code;

/* Objective function, NLopt's `direct_objective_func`. Set `*undefined_flag` to a nonzero
 * value (or return NaN / +-Inf) to mark the point infeasible. */
typedef double (*direct_nlopt_objective_func)(int n, const double *x, int *undefined_flag,
                                              void *data);

/* Result of direct_nlopt_optimize_full(). */
typedef struct direct_nlopt_result {
  int return_code;  /* a direct_nlopt_return_code */
  int nfev;         /* C's `numfunc`, saturated to INT_MAX */
  int nit;          /* iterations performed, saturated to INT_MAX */
} direct_nlopt_result;

/* Seconds on the clock used for `start` / `maxtime` (origin: first call in the process).
 * Pass `start = direct_nlopt_seconds()` taken immediately before the optimisation call;
 * NLopt's nlopt_seconds() has a different origin and must not be mixed in. */
double direct_nlopt_seconds(void);

/* Global minimisation, NLopt's `direct_optimize()`.
 *
 *  - `max_feval <= 0`: C's default budget (100000 evaluations; the limit is checked once per
 *    iteration, so the count can end above it). `max_iter <= 0`: C's default iteration cap
 *    (MAXFUNC / 5).
 *  - `maxtime > 0`: stop (MAXTIME_EXCEEDED) once direct_nlopt_seconds() - start >= maxtime.
 *  - `force_stop` may be NULL. Otherwise it is polled before and after every objective call;
 *    set it (e.g. from the objective) to stop with FORCED_STOP.
 *  - `logfile` is accepted for signature compatibility and ignored.
 *  - Returns a direct_nlopt_return_code; never aborts the process (an internal panic is
 *    reported as DIRECT_NLOPT_SAMPLE_FAILED).
 */
int direct_nlopt_optimize(direct_nlopt_objective_func f, void *f_data, int dimension,
                          const double *lower_bounds, const double *upper_bounds, double *x,
                          double *minf, int max_feval, int max_iter, double start,
                          double maxtime, double magic_eps, double magic_eps_abs,
                          double volume_reltol, double sigma_reltol, int *force_stop,
                          double fglobal, double fglobal_reltol, void *logfile, int algorithm);

/* As direct_nlopt_optimize() (without `logfile`) but also returns nfev and nit. */
direct_nlopt_result direct_nlopt_optimize_full(
    direct_nlopt_objective_func f, void *f_data, int dimension, const double *lower_bounds,
    const double *upper_bounds, double *x, double *minf, int max_feval, int max_iter,
    double start, double maxtime, double magic_eps, double magic_eps_abs, double volume_reltol,
    double sigma_reltol, int *force_stop, double fglobal, double fglobal_reltol, int algorithm);

/* Version string of the library (static, NUL-terminated; do not free). */
const char *direct_nlopt_version(void);

#ifdef __cplusplus
}
#endif

#endif /* DIRECT_NLOPT_RS_H */
