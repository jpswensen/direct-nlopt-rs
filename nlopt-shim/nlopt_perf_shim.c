/* nlopt_perf_shim.c — native-C objectives for the small-budget timing test
 * (tests/perf_gablonsky.rs, perf_small_budget).
 *
 * Calls the NLopt Gablonsky `direct_optimize()` with an objective written in C, the same
 * code as benchmarks/c_reference/gablonsky_driver.c, so that the C column of the timing
 * table does not pay for a Rust callback per evaluation. The arguments are those of the
 * driver: no iteration/time limit, no volume or sigma tolerance, no fglobal. */

#include <math.h>
#include <stddef.h>
#include "direct.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static long perf_calls = 0;

static double perf_sphere(int n, const double *x, int *undefined_flag, void *data) {
    (void)undefined_flag; (void)data;
    perf_calls++;
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += x[i] * x[i];
    return sum;
}

static double perf_rosenbrock(int n, const double *x, int *undefined_flag, void *data) {
    (void)undefined_flag; (void)data;
    perf_calls++;
    double sum = 0.0;
    for (int i = 0; i < n - 1; i++) {
        double t1 = x[i + 1] - x[i] * x[i];
        double t2 = 1.0 - x[i];
        sum += 100.0 * t1 * t1 + t2 * t2;
    }
    return sum;
}

/* func_id: 0 = sphere, 1 = rosenbrock. algorithm: 0 = DIRECT_ORIGINAL, 1 = DIRECT_GABLONSKY.
 * Returns direct_optimize()'s return code; *calls is the number of objective calls. */
int nlopt_shim_perf_gablonsky(int func_id, int dim, const double *lower, const double *upper,
                              double *x, double *minf, int max_feval, double magic_eps,
                              int algorithm, long *calls) {
    perf_calls = 0;
    int rc = (int)direct_optimize(func_id == 0 ? perf_sphere : perf_rosenbrock, NULL, dim,
                                  lower, upper, x, minf, max_feval, -1, 0.0, 0.0, magic_eps, 0.0,
                                  0.0, -1.0, NULL, -HUGE_VAL, 0.0, NULL,
                                  (direct_algorithm)algorithm);
    *calls = perf_calls;
    return rc;
}
