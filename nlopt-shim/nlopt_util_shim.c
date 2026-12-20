/* Helper functions for comparison testing of NLOPT DIRECT code.
   nlopt_seconds() and nlopt_iurand() are NLOPT's own timer.c and mt19937ar.c,
   compiled by build.rs. This shim provides the thirds/levels/hull/diameter helpers. */

#include <math.h>
#include <float.h>

/* ─── Thirds/levels precomputation helpers for comparison testing ───
   These extract the exact loops from direct_dirinit_() in DIRsubrout.c
   so that tests can compare NLOPT C output with Rust without needing
   the full dirinit_ setup. */

void nlopt_shim_precompute_thirds(double *thirds, int maxdeep)
{
    double help2 = 3.0;
    int i;
    for (i = 1; i <= maxdeep; ++i) {
        thirds[i] = 1.0 / help2;
        help2 *= 3.0;
    }
    thirds[0] = 1.0;
}

/* ─── cdirect rect_diameter / convex_hull test entry points ───
   These call the REAL static functions of cdirect.c: the file is #included into this
   translation unit (its extern symbols renamed so they do not clash with the copy that
   build.rs compiles separately), so the hull and diameter code under test is NLOPT's own
   source, quirks included, not a transcription of it. */

#define cdirect_hyperrect_compare shim_cdirect_hyperrect_compare
#define cdirect_unscaled shim_cdirect_unscaled
#define cdirect_uf shim_cdirect_uf
#define cdirect shim_cdirect
#include "cdirect.c"

/* rect_diameter() of cdirect.c (rounds to float precision). */
double nlopt_shim_rect_diameter(int n, const double *w, int which_diam)
{
    params p;
    p.which_diam = which_diam;
    return rect_diameter(n, w, &p);
}

/* convex_hull() of cdirect.c.
   Input: npts entries sorted by (diameter, f_value) lexicographically, ties in index order
   (index = age). diameters[i], f_values[i]: the (d, f) coordinates of entry i.
   hull_indices[]: output indices of hull points (allocated by caller, size >= npts).
   allow_dups: nonzero to include duplicate points at (xmin,yminmin), (xmax,ymaxmin) and
   equal points along the way (Jones DIRECT); zero for DIRECT-L.
   Returns the number of hull points. */
int nlopt_shim_convex_hull(int npts, const double *diameters, const double *f_values,
                           int *hull_indices, int allow_dups)
{
    rb_tree t;
    double *rects, **hull;
    int i, nhull;

    if (npts <= 0) return 0;
    rects = (double *) malloc(sizeof(double) * 3 * (size_t) npts);
    hull = (double **) malloc(sizeof(double *) * ((size_t) npts + 1));
    nlopt_rb_tree_init(&t, shim_cdirect_hyperrect_compare);
    for (i = 0; i < npts; ++i) {
        rects[3 * i] = diameters[i];
        rects[3 * i + 1] = f_values[i];
        rects[3 * i + 2] = i; /* age: keeps equal (d, f) points in input order */
        nlopt_rb_tree_insert(&t, rects + 3 * i);
    }
    nhull = convex_hull(&t, hull, allow_dups);
    for (i = 0; i < nhull; ++i)
        hull_indices[i] = (int) ((hull[i] - rects) / 3);
    nlopt_rb_tree_destroy(&t);
    free(hull);
    free(rects);
    return nhull;
}

void nlopt_shim_precompute_levels(double *levels, int maxdeep, int n, int jones)
{
    int i, j;
    double help2;

    if (jones == 0) {
        /* Jones Original: w[j] = sqrt(n - j + j/9) * 0.5 for j=0..n-1 */
        double w[128]; /* enough for any reasonable n */
        for (j = 0; j <= n - 1; ++j) {
            w[j] = sqrt((double)(n - j) + (double)j / 9.0) * 0.5;
        }
        help2 = 1.0;
        for (i = 1; i <= maxdeep / n; ++i) {
            for (j = 0; j <= n - 1; ++j) {
                levels[(i - 1) * n + j] = w[j] / help2;
            }
            help2 *= 3.0;
        }
    } else {
        /* Gablonsky: levels[k] = 1/3^k */
        help2 = 3.0;
        for (i = 1; i <= maxdeep; ++i) {
            levels[i] = 1.0 / help2;
            help2 *= 3.0;
        }
        levels[0] = 1.0;
    }
}
