/* Gablonsky/Original DIRECT C reference driver (NLopt src/algs/direct, direct_optimize).
 * Prints x and minf with %.17e (round-trip exact) and the objective call count, for
 * bitwise comparison against the Rust implementation (benchmarks/compare_rust_c.sh).
 *
 * usage: gablonsky_driver <sphere|rosenbrock|rastrigin|sphere_shift> <dim> <maxfeval>
 *                         <algo 0=ORIGINAL 1=GABLONSKY> <magic_eps> <reps>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "direct.h"

static long nfev = 0;

static double sphere(int n, const double *x, int *undefined_flag, void *data) {
    (void)undefined_flag; (void)data;
    nfev++;
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += x[i] * x[i];
    return sum;
}

static double rosenbrock(int n, const double *x, int *undefined_flag, void *data) {
    (void)undefined_flag; (void)data;
    nfev++;
    double sum = 0.0;
    for (int i = 0; i < n - 1; i++) {
        double t1 = x[i + 1] - x[i] * x[i];
        double t2 = 1.0 - x[i];
        sum += 100.0 * t1 * t1 + t2 * t2;
    }
    return sum;
}

static double rastrigin(int n, const double *x, int *undefined_flag, void *data) {
    (void)undefined_flag; (void)data;
    nfev++;
    double sum = 10.0 * n;
    for (int i = 0; i < n; i++)
        sum += x[i] * x[i] - 10.0 * cos(2.0 * M_PI * x[i]);
    return sum;
}

static double sphere_shift(int n, const double *x, int *undefined_flag, void *data) {
    (void)undefined_flag; (void)data;
    nfev++;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double d = x[i] - 0.3;
        sum += d * d;
    }
    return sum;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s <sphere|rosenbrock|rastrigin|sphere_shift> <dim> <maxfeval> <algo 0=ORIGINAL 1=GABLONSKY> <magic_eps> <reps>\n", argv[0]);
        return 2;
    }
    const char *fname = argv[1];
    int dim = atoi(argv[2]);
    int maxfeval = atoi(argv[3]);
    int algo = atoi(argv[4]);
    double magic_eps = strtod(argv[5], NULL);
    int reps = atoi(argv[6]);

    direct_objective_func f;
    double lo = -5.0, hi = 5.0;
    if (!strcmp(fname, "sphere")) f = sphere;
    else if (!strcmp(fname, "rosenbrock")) f = rosenbrock;
    else if (!strcmp(fname, "rastrigin")) { f = rastrigin; lo = -5.12; hi = 5.12; }
    else if (!strcmp(fname, "sphere_shift")) f = sphere_shift;
    else { fprintf(stderr, "unknown func %s\n", fname); return 2; }

    double *lower = malloc(sizeof(double) * dim);
    double *upper = malloc(sizeof(double) * dim);
    double *x = malloc(sizeof(double) * dim);
    double *x_first = malloc(sizeof(double) * dim);
    double *rep_ms = malloc(sizeof(double) * reps);
    for (int i = 0; i < dim; i++) { lower[i] = lo; upper[i] = hi; }

    direct_return_code rc = 0;
    double minf = 0.0;
    long nfev_last = 0;
    int consistent = 1;
    for (int r = 0; r < reps; r++) {
        nfev = 0;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        rc = direct_optimize(f, NULL, dim, lower, upper, x, &minf,
                             maxfeval, -1, 0.0, 0.0, magic_eps, 0.0,
                             0.0, -1.0, NULL,
                             -HUGE_VAL, 0.0, NULL,
                             (direct_algorithm)algo);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        rep_ms[r] = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
        nfev_last = nfev;
        if (r == 0) memcpy(x_first, x, sizeof(double) * dim);
        else if (memcmp(x_first, x, sizeof(double) * dim) != 0) consistent = 0;
    }

    printf("driver=gablonsky algo=%d func=%s dim=%d maxfeval=%d magic_eps=%g reps=%d rc=%d nfev=%ld minf=%.17e consistent=%d rep_ms=",
           algo, fname, dim, maxfeval, magic_eps, reps, (int)rc, nfev_last, minf, consistent);
    for (int r = 0; r < reps; r++) printf("%s%.3f", r ? "," : "", rep_ms[r]);
    printf(" x=");
    for (int i = 0; i < dim; i++) printf("%s%.17e", i ? "," : "", x[i]);
    printf("\n");

    free(lower); free(upper); free(x); free(x_first); free(rep_ms);
    return 0;
}
