/* CDirect C reference driver: calls NLopt's scaled cdirect() (the path NLopt uses for
 * GN_DIRECT / GN_DIRECT_L / GN_DIRECT_L_RAND) with full-precision output, for bitwise
 * comparison against the Rust implementation (benchmarks/compare_rust_c.sh).
 *
 * usage: cdirect_driver <sphere|rosenbrock|sphere_shift> <dim> <maxfeval> <which_alg> <reps> [magic_eps=0.0] [seed=5489]
 *   which_alg: 0 = GN_DIRECT (Rust Original), 13 = GN_DIRECT_L (Rust LocallyBiased),
 *              16 = GN_DIRECT_L_RAND (Rust Randomized)
 * Bounds [-5,5]^dim.
 *
 * The MT19937 generator (thread-local state in util/mt19937ar.c) is re-seeded with
 * nlopt_init_genrand(seed) before EVERY repetition, exactly like Rust's per-run
 * `DirectOptions::seed` (default 5489, MT's canonical seed). Without this the repetitions of a
 * randomized variant would continue one random stream and the last one would not be
 * comparable with a single Rust run.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "nlopt.h"
#include "nlopt-util.h"
#include "cdirect.h"

static long nfev_obj = 0;

static double sphere(unsigned n, const double *x, double *grad, void *data) {
    (void)grad; (void)data;
    nfev_obj++;
    double sum = 0.0;
    for (unsigned i = 0; i < n; i++) sum += x[i] * x[i];
    return sum;
}

static double rosenbrock(unsigned n, const double *x, double *grad, void *data) {
    (void)grad; (void)data;
    nfev_obj++;
    double sum = 0.0;
    for (unsigned i = 0; i + 1 < n; i++) {
        double t1 = x[i + 1] - x[i] * x[i];
        double t2 = 1.0 - x[i];
        sum += 100.0 * t1 * t1 + t2 * t2;
    }
    return sum;
}

static double sphere_shift(unsigned n, const double *x, double *grad, void *data) {
    (void)grad; (void)data;
    nfev_obj++;
    double sum = 0.0;
    for (unsigned i = 0; i < n; i++) {
        double d = x[i] - 0.3;
        sum += d * d;
    }
    return sum;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <sphere|rosenbrock|sphere_shift> <dim> <maxfeval> <which_alg> <reps> [magic_eps=0.0] [seed=5489]\n", argv[0]);
        return 2;
    }
    const char *fname = argv[1];
    int dim = atoi(argv[2]);
    int maxfeval = atoi(argv[3]);
    int which_alg = atoi(argv[4]);
    int reps = atoi(argv[5]);
    double magic_eps = argc > 6 ? strtod(argv[6], NULL) : 0.0;
    unsigned long seed = argc > 7 ? strtoul(argv[7], NULL, 10) : 5489UL;

    nlopt_func f;
    if (!strcmp(fname, "sphere")) f = sphere;
    else if (!strcmp(fname, "rosenbrock")) f = rosenbrock;
    else if (!strcmp(fname, "sphere_shift")) f = sphere_shift;
    else { fprintf(stderr, "unknown func %s\n", fname); return 2; }

    double *lb = malloc(sizeof(double) * dim);
    double *ub = malloc(sizeof(double) * dim);
    double *x = malloc(sizeof(double) * dim);
    double *x_first = malloc(sizeof(double) * dim);
    double *rep_ms = malloc(sizeof(double) * reps);
    for (int i = 0; i < dim; i++) { lb[i] = -5.0; ub[i] = 5.0; }

    nlopt_result rc = NLOPT_SUCCESS;
    double minf = 0.0;
    int nevals = 0;
    long nfev_obj_last = 0;
    int consistent = 1;
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < dim; i++) x[i] = 0.0;
        nlopt_stopping stop;
        memset(&stop, 0, sizeof stop);
        stop.n = dim;
        stop.minf_max = -HUGE_VAL;
        stop.nevals_p = &nevals;
        stop.maxeval = maxfeval;
        nevals = 0;
        nfev_obj = 0;
        nlopt_init_genrand(seed);
        double t0 = now_ms();
        rc = cdirect(dim, f, NULL, lb, ub, x, &minf, &stop, magic_eps, which_alg);
        double t1 = now_ms();
        rep_ms[r] = t1 - t0;
        nfev_obj_last = nfev_obj;
        if (nfev_obj != nevals) {
            fprintf(stderr, "warning: objective calls %ld != stop counter %d\n", nfev_obj, nevals);
        }
        if (r == 0) memcpy(x_first, x, sizeof(double) * dim);
        else if (memcmp(x_first, x, sizeof(double) * dim) != 0) consistent = 0;
    }

    printf("driver=cdirect which_alg=%d func=%s dim=%d maxfeval=%d magic_eps=%g reps=%d rc=%d nfev=%d obj_calls=%ld minf=%.17e consistent=%d rep_ms=",
           which_alg, fname, dim, maxfeval, magic_eps, reps, (int)rc, nevals, nfev_obj_last, minf, consistent);
    for (int r = 0; r < reps; r++) printf("%s%.3f", r ? "," : "", rep_ms[r]);
    printf(" x=");
    for (int i = 0; i < dim; i++) printf("%s%.17e", i ? "," : "", x[i]);
    printf("\n");

    free(lb); free(ub); free(x); free(x_first); free(rep_ms);
    return 0;
}
