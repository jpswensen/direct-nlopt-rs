//! SGJ C re-implementation of DIRECT using ordered trees: a port of NLopt's `cdirect.c`.
//!
//! The serial path (`parallel: false`) is a literal port of `cdirect.c` (Steven G. Johnson):
//! for the same bounds, algorithm variant, `magic_eps`, `max_feval` and (randomized variants)
//! seed it evaluates the objective at bit-identical points in the identical order and returns
//! bit-identical `x`, `fun`, `nfev` and stop reason as NLopt's `cdirect()` /
//! `cdirect_unscaled()` built as in the repository's C reference (`nlopt-shim`, portable
//! `qsort_r_fallback`). This is enforced by `tests/test_differential_cdirect.rs`.
//!
//! # Engines
//!
//! `Search` is generic over `store::RectStore` (the rectangle store plus hull source), chosen
//! once per run from `DirectOptions::engine` and monomorphized (no per-operation dynamic
//! dispatch). Both engines return identical results, bit for bit; the choice only affects speed.
//!
//! * `Engine::Reference` (`store::ReferenceStore`): the literal port. An ordered map plus
//!   `port::convex_hull()` on a copy of all keys, O(N) per iteration; temporary buffers are
//!   allocated per use. It is the oracle for the fast engine and the fallback.
//! * `Engine::Fast` (`store::FastStore`): rectangles live in a slab (payloads copied in place,
//!   no per-rectangle allocation) and are ordered per diameter column by `(f, age)` in sorted
//!   chunks, with each column's first node cached. The hull is a walk over those first nodes,
//!   O(#columns + ties) per iteration instead of O(N) (`store::FastStore::walk` has the
//!   equivalence argument; if one of its preconditions ever fails the store switches to the
//!   reference hull for the rest of the run). The engine also reuses the division scratch
//!   buffers and maps scaled coordinates on the stack.
//!
//! Build with `--features cross-check` to make the fast engine compute the hull both ways on
//! every call and panic, with the first differing key, on any difference (zero cost when off).
//! `tests/test_engine_equivalence_cdirect.rs` compares the engines bit for bit.
//!
//! # NLopt C correspondence
//!
//! | Rust                                  | NLopt C (`cdirect.c` unless noted)           |
//! |---------------------------------------|----------------------------------------------|
//! | `CDirect::run()` / `Search::drive()`  | `cdirect_unscaled()` main loop               |
//! | `CDirect::minimize()` scaled branch   | `cdirect()` + `cdirect_uf()`                 |
//! | `Search::divide_rect()`               | `divide_rect()`                              |
//! | `port::convex_hull()`, `store::ReferenceStore::hull()` | `convex_hull()`             |
//! | `Search::divide_good_rects()`         | `divide_good_rects()`                        |
//! | `rect_diameter()`                     | `rect_diameter()`                            |
//! | `Search::function_eval()` + `check_stop()` | `function_eval()` + `FUNCTION_EVAL`     |
//! | `port::qsort_r_fallback()`            | `util/qsort_r.c` `qsort_r_fallback()`        |
//! | `port::Mt19937`                       | `util/mt19937ar.c`                           |
//! | `RectKey::cmp()`                      | `cdirect_hyperrect_compare()`                |
//!
//! # Behaviours of the C code that are reproduced on purpose
//!
//! These look like bugs but define NLopt's results, so they are replicated literally:
//!
//! * `hull[]` holds *pointers* to the live rectangle arrays, and `divide_rect()` overwrites the
//!   diameter of a rectangle in place. Hull points that were already divided in the current
//!   pass therefore contribute their **post-division** diameter to the slope tests of later
//!   hull points (`Search::divide_good_rects`).
//! * In `convex_hull()` the pop loop reads `t2 = hull[it2--]` and *then* tests `it2 < 0`, so
//!   the second hull vertex is never popped (`port::convex_hull`).
//! * Ties between equal `min(f-, f+)` when ordering the trisected dimensions are broken by
//!   NLopt's portable Bentley–McIlroy `qsort_r_fallback`, which is not stable for n >= 7.
//! * The tree order compares with C's `<` / `>`: `-0.0` equals `+0.0` and ties fall through to
//!   the (unique) age.
//! * Stopping: no stop check after the very first evaluation; afterwards, after every
//!   evaluation, in this order: `minf < minf_max` (strict), `maxeval`, `maxtime`; at the end of
//!   each iteration `minf <= minf_max` if the iteration improved `minf`.
//! * `±inf` objective values are ordinary values (`-inf` can become the minimum).
//!
//! # Extensions (never active unless requested or unless the objective returns NaN)
//!
//! * `parallel: true` evaluates the objective in parallel (rayon) **without changing the result**:
//!   `x`, `fun`, `nfev`, `nit`, the return code and the callback sequence are bit-identical to
//!   the serial run, and the evaluations that are counted are the serial run's. Each iteration
//!   predicts the rectangles that will be divided, evaluates all of their points concurrently
//!   (`Search::speculate`), and then replays the serial algorithm on top of those values
//!   (`Search::divide_hull`): same slope tests with the live minimum, same RNG draws, same stop
//!   tests after every evaluation. A value is used only where the serial algorithm would
//!   evaluate that very point; anything not predicted is evaluated on the spot, and predicted
//!   values that are never needed are discarded without being counted (so the objective is
//!   called a little more often than `nfev` says; speculation in an iteration is capped by the
//!   remaining `max_feval` budget).
//! * `callback` (called once per iteration with the best point **in user coordinates**) and
//!   `max_iter`.
//! * `fglobal_reltol > 0` (NLopt has no such parameter for `cdirect`): the stop threshold
//!   becomes `fglobal + fglobal_reltol * |fglobal|` (or `fglobal_reltol` when `fglobal == 0`).
//!   With `fglobal_reltol == 0` `fglobal` is exactly NLopt's `stopval`.
//! * NaN objective values are treated as hidden constraints: such a rectangle is stored with
//!   the placeholder value `+inf` and, as soon as a finite value is known, re-valued from a
//!   nearby feasible rectangle (or `fmax + 1`). C has no defined behaviour for NaN (its
//!   comparator is not a strict weak order there). Runs that never see NaN are unaffected.
//!
//! # Not supported
//!
//! `ftol_*`/`xtol_*` stopping criteria and `force_stop` (NLopt defaults leave them inactive).
//! There is no initial-point argument: if no evaluation ever lowers the minimum (e.g. an
//! objective that is `+inf`/NaN everywhere) the returned `x` is what NLopt returns for
//! `x0 = (lb + ub) / 2`.

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;

use crate::error::{DirectError, DirectReturnCode, Result};
use crate::types::{Bounds, DirectOptions, DirectResult, Engine};

mod store;
use store::{FastStore, RectMeta, RectStore, ReferenceStore};

/// Arc-wrapped objective function type for internal use.
type ArcObjFn = Arc<dyn Fn(&[f64]) -> f64 + Send + Sync>;

/// Arc-wrapped callback function type for internal use.
type ArcCallbackFn = Arc<dyn Fn(&[f64], f64, usize, usize) -> bool + Send + Sync>;

/// Tolerance for considering sides as equal length (`EQUAL_SIDE_TOL`, cdirect.c).
const EQUAL_SIDE_TOL: f64 = 5e-2;

/// One third (`THIRD`, cdirect.c: `0.3333333333333333333333`, which rounds to `1.0/3.0`).
const THIRD: f64 = 1.0 / 3.0;

// ──────────────────────────────────────────────────────────────────────────────
// Ports of NLopt utility code
// ──────────────────────────────────────────────────────────────────────────────

/// Literal ports of the NLopt C routines whose exact behaviour defines `cdirect.c` results.
///
/// Public (but hidden from the docs) so that the differential tests can compare them with
/// the C originals through FFI.
#[doc(hidden)]
pub mod port {
    /// Port of `qsort_r_fallback()` from `../nlopt/src/util/qsort_r.c`: the Bentley & McIlroy
    /// "Engineering a Sort Function" quicksort (insertion sort below 7 elements, median-of-3 /
    /// pseudo-median-of-9 pivot, three-way partition). It is **not stable** for n >= 7, and
    /// NLopt's `nlopt_qsort_r` uses it whenever `HAVE_QSORT_R` is undefined (as in the
    /// repository's C reference configuration), so the order of equal keys must be reproduced
    /// exactly. `cmp(a, b)` returns <0, 0, >0 like the C comparator (the thunk is captured by
    /// the closure).
    pub fn qsort_r_fallback<T: Copy>(a: &mut [T], cmp: &mut dyn FnMut(&T, &T) -> i32) {
        let n = a.len() as isize;
        qsort_rec(a, 0, n, cmp);
    }

    fn compare_at<T>(a: &[T], i: isize, j: isize, cmp: &mut dyn FnMut(&T, &T) -> i32) -> i32 {
        cmp(&a[i as usize], &a[j as usize])
    }

    fn med3<T>(a: &[T], x: isize, y: isize, z: isize, cmp: &mut dyn FnMut(&T, &T) -> i32) -> isize {
        if compare_at(a, x, y, cmp) < 0 {
            if compare_at(a, y, z, cmp) < 0 {
                y
            } else if compare_at(a, x, z, cmp) < 0 {
                z
            } else {
                x
            }
        } else if compare_at(a, y, z, cmp) > 0 {
            y
        } else if compare_at(a, x, z, cmp) < 0 {
            x
        } else {
            z
        }
    }

    fn insertion<T: Copy>(a: &mut [T], base: isize, n: isize, cmp: &mut dyn FnMut(&T, &T) -> i32) {
        let mut pm = base + 1;
        while pm < base + n {
            let mut pl = pm;
            while pl > base && compare_at(a, pl - 1, pl, cmp) > 0 {
                a.swap(pl as usize, (pl - 1) as usize);
                pl -= 1;
            }
            pm += 1;
        }
    }

    fn vecswap<T>(a: &mut [T], x: isize, y: isize, cnt: isize) {
        for k in 0..cnt {
            a.swap((x + k) as usize, (y + k) as usize);
        }
    }

    fn qsort_rec<T: Copy>(a: &mut [T], mut base: isize, mut n: isize, cmp: &mut dyn FnMut(&T, &T) -> i32) {
        loop {
            let mut swap_cnt = false;
            if n < 7 {
                insertion(a, base, n, cmp);
                return;
            }
            let mut pm = base + n / 2;
            if n > 7 {
                let mut pl = base;
                let mut pn = base + n - 1;
                if n > 40 {
                    let d = n / 8;
                    pl = med3(a, pl, pl + d, pl + 2 * d, cmp);
                    pm = med3(a, pm - d, pm, pm + d, cmp);
                    pn = med3(a, pn - 2 * d, pn - d, pn, cmp);
                }
                pm = med3(a, pl, pm, pn, cmp);
            }
            a.swap(base as usize, pm as usize);
            let mut pa = base + 1;
            let mut pb = pa;
            let mut pc = base + n - 1;
            let mut pd = pc;
            loop {
                while pb <= pc {
                    let r = compare_at(a, pb, base, cmp);
                    if r > 0 {
                        break;
                    }
                    if r == 0 {
                        swap_cnt = true;
                        a.swap(pa as usize, pb as usize);
                        pa += 1;
                    }
                    pb += 1;
                }
                while pb <= pc {
                    let r = compare_at(a, pc, base, cmp);
                    if r < 0 {
                        break;
                    }
                    if r == 0 {
                        swap_cnt = true;
                        a.swap(pc as usize, pd as usize);
                        pd -= 1;
                    }
                    pc -= 1;
                }
                if pb > pc {
                    break;
                }
                a.swap(pb as usize, pc as usize);
                swap_cnt = true;
                pb += 1;
                pc -= 1;
            }
            if !swap_cnt {
                // Switch to insertion sort
                insertion(a, base, n, cmp);
                return;
            }
            let pn = base + n;
            let mut d1 = std::cmp::min(pa - base, pb - pa);
            vecswap(a, base, pb - d1, d1);
            d1 = std::cmp::min(pd - pc, pn - pd - 1);
            vecswap(a, pb, pn - d1, d1);
            d1 = pb - pa;
            let d2 = pd - pc;
            if d1 <= d2 {
                // Recurse on left partition, then iterate on right partition
                if d1 > 1 {
                    qsort_rec(a, base, d1, cmp);
                }
                if d2 > 1 {
                    base = pn - d2;
                    n = d2;
                    continue;
                }
            } else {
                // Recurse on right partition, then iterate on left partition
                if d2 > 1 {
                    qsort_rec(a, pn - d2, d2, cmp);
                }
                if d1 > 1 {
                    n = d1;
                    continue;
                }
            }
            return;
        }
    }

    /// Port of NLopt's MT19937 (`../nlopt/src/util/mt19937ar.c`): `nlopt_init_genrand`,
    /// `nlopt_genrand_int32` and `nlopt_iurand`.
    #[derive(Clone)]
    pub struct Mt19937 {
        mt: [u32; 624],
        mti: usize,
    }

    impl Mt19937 {
        /// `nlopt_init_genrand(seed)` (`nlopt_srand` is this plus a flag). Only the low 32 bits
        /// of `seed` are used, as in C.
        pub fn new(seed: u64) -> Self {
            let mut mt = [0u32; 624];
            mt[0] = (seed & 0xffff_ffff) as u32;
            for i in 1..624 {
                let p = mt[i - 1];
                mt[i] = 1812433253u32.wrapping_mul(p ^ (p >> 30)).wrapping_add(i as u32);
            }
            Mt19937 { mt, mti: 624 }
        }

        /// `nlopt_genrand_int32()`.
        pub fn genrand_int32(&mut self) -> u32 {
            const N: usize = 624;
            const M: usize = 397;
            const MAG01: [u32; 2] = [0, 0x9908_b0df];
            if self.mti >= N {
                let mt = &mut self.mt;
                for kk in 0..N - M {
                    let y = (mt[kk] & 0x8000_0000) | (mt[kk + 1] & 0x7fff_ffff);
                    mt[kk] = mt[kk + M] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
                }
                for kk in N - M..N - 1 {
                    let y = (mt[kk] & 0x8000_0000) | (mt[kk + 1] & 0x7fff_ffff);
                    mt[kk] = mt[kk + M - N] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
                }
                let y = (mt[N - 1] & 0x8000_0000) | (mt[0] & 0x7fff_ffff);
                mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
                self.mti = 0;
            }
            let mut y = self.mt[self.mti];
            self.mti += 1;
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c_5680;
            y ^= (y << 15) & 0xefc6_0000;
            y ^= y >> 18;
            y
        }

        /// `nlopt_iurand(n)`: a uniform integer in `[0, n)`, `genrand_int32() % n`.
        pub fn iurand(&mut self, n: usize) -> usize {
            (self.genrand_int32() % (n as u32)) as usize
        }
    }

    /// First index whose entry is strictly greater than the key `{x, -inf}` under C's
    /// `cdirect_hyperrect_compare` (`nlopt_rb_tree_find_gt(t, kshift)` with
    /// `kshift = {x, -HUGE_VAL}`); `n` if there is none. Entries must be sorted.
    fn find_gt(n: usize, at: &dyn Fn(usize) -> (f64, f64), x: f64) -> usize {
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (d, f) = at(mid);
            if d > x || (d == x && f > f64::NEG_INFINITY) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    /// Port of `convex_hull()` (cdirect.c) over entries sorted by `(d, f, age)`; `at(i)`
    /// returns `(d, f)` of entry `i`. Returns the hull as indices into that order.
    ///
    /// Reproduced literally, including: the `1 ± 1e-13` find_gt shortcuts, the "most points lie
    /// along vertical lines" skip, equal points at the same `d` being skipped (not added) when
    /// `allow_dups` is false, and the pop-loop quirk `t2 = hull[it2--]; if (it2 < 0) break;`
    /// that makes the second hull vertex unpoppable.
    pub fn convex_hull(n: usize, at: &dyn Fn(usize) -> (f64, f64), allow_dups: bool) -> Vec<usize> {
        let mut hull: Vec<usize> = Vec::new();
        if n == 0 {
            return hull;
        }
        let (xmin, yminmin) = at(0);
        let xmax = at(n - 1).0;

        if allow_dups {
            // include any duplicate points at (xmin, yminmin)
            let mut i = 0;
            loop {
                hull.push(i);
                i += 1;
                if !(i < n && at(i).0 == xmin && at(i).1 == yminmin) {
                    break;
                }
            }
        } else {
            hull.push(0);
        }

        if xmin == xmax {
            return hull;
        }

        // set nmax = min node with x == xmax
        let mut nmax = find_gt(n, at, xmax * (1.0 - 1e-13)); // exists since xmin != xmax
        let ymaxmin = at(nmax).1;
        let minslope = (ymaxmin - yminmin) / (xmax - xmin);

        // set n = first node with x != xmin
        let mut k = find_gt(n, at, xmin * (1.0 + 1e-13));

        while k != nmax {
            let (kx, ky) = at(k);
            if ky > yminmin + (kx - xmin) * minslope {
                k += 1;
                continue;
            }

            // performance hack: most of the points in DIRECT lie along vertical lines
            if let Some(&top) = hull.last() {
                let (tx, ty) = at(top);
                if kx == tx {
                    if ky > ty {
                        // skip to the end of this column: n = pred(find_gt(k0 * (1 + 1e-13)))
                        // then the for-loop's succ(n) lands on the first node of the next one
                        k = find_gt(n, at, kx * (1.0 + 1e-13));
                        continue;
                    } else {
                        // equal y values, add to hull
                        if allow_dups {
                            hull.push(k);
                        }
                        k += 1;
                        continue;
                    }
                }
            }

            // remove points until we are making a "left turn" to k
            while hull.len() > 1 {
                let t1 = at(hull[hull.len() - 1]);
                // because we allow equal points in our hull, look backwards in the hull
                // list until we find a point t2 != t1.
                // NB: `it2` is decremented *before* the `it2 < 0` test, exactly as in C.
                let mut it2 = hull.len() as isize - 2;
                let mut t2;
                loop {
                    t2 = at(hull[it2 as usize]);
                    it2 -= 1;
                    if !(it2 >= 0 && t2.0 == t1.0 && t2.1 == t1.1) {
                        break;
                    }
                }
                if it2 < 0 {
                    break;
                }
                // cross product (t1-t2) x (k-t2) > 0 for a left turn:
                if (t1.0 - t2.0) * (ky - t2.1) - (t1.1 - t2.1) * (kx - t2.0) >= 0.0 {
                    break;
                }
                hull.pop();
            }
            hull.push(k);
            k += 1;
        }

        if allow_dups {
            // include any duplicate points at (xmax, ymaxmin)
            loop {
                hull.push(nmax);
                nmax += 1;
                if !(nmax < n && at(nmax).0 == xmax && at(nmax).1 == ymaxmin) {
                    break;
                }
            }
        } else {
            hull.push(nmax);
        }
        hull
    }
}

use port::Mt19937;

// ──────────────────────────────────────────────────────────────────────────────
// Rectangles and the ordered tree
// ──────────────────────────────────────────────────────────────────────────────

/// Lexicographic `(d, f, age)` tree key, ordered by `cdirect_hyperrect_compare()` semantics:
/// C's `<` / `>` on doubles (so `-0.0 == +0.0`), falling through to the next field when equal.
/// Ages are unique, so the order is total (NaN never appears in a key: NaN objective values
/// are stored as `+inf` placeholders, see `State::Pending`).
#[derive(Debug, Clone, Copy)]
struct RectKey {
    d: f64,
    f: f64,
    age: f64,
}

impl PartialEq for RectKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl Eq for RectKey {}
impl PartialOrd for RectKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for RectKey {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering::{Equal, Greater, Less};
        if self.d < other.d {
            return Less;
        }
        if self.d > other.d {
            return Greater;
        }
        if self.f < other.f {
            return Less;
        }
        if self.f > other.f {
            return Greater;
        }
        if self.age < other.age {
            return Less;
        }
        if self.age > other.age {
            return Greater;
        }
        Equal
    }
}

/// Origin of a rectangle's stored function value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// The objective returned a non-NaN value (possibly `±inf`); `f` is that value.
    Feasible,
    /// The objective returned NaN; `f` is the placeholder `+inf`, to be replaced by
    /// `replace_nan_rects` as soon as a finite value exists.
    Pending,
    /// Was `Pending`; `f` is the substituted value.
    Replaced,
}

/// A hyperrectangle: key fields plus `[center(n), widths(n)]`.
#[derive(Debug, Clone)]
struct Rect {
    d: f64,
    f: f64,
    age: f64,
    data: Vec<f64>,
    state: State,
}

impl Rect {
    #[inline]
    fn key(&self) -> RectKey {
        RectKey { d: self.d, f: self.f, age: self.age }
    }
    #[inline]
    fn widths(&self, n: usize) -> &[f64] {
        &self.data[n..2 * n]
    }
    #[inline]
    fn center(&self, n: usize) -> &[f64] {
        &self.data[..n]
    }
}

/// `rect_diameter()`: Jones (Euclidean half-diagonal) or Gablonsky (half the longest side),
/// rounded to single precision so that equal-size rectangles get bit-equal diameters.
#[doc(hidden)]
pub fn rect_diameter(w: &[f64], which_diam: i32) -> f64 {
    if which_diam == 0 {
        let mut sum = 0.0;
        for &wi in w {
            sum += wi * wi;
        }
        // distance from center to a vertex
        (sum.sqrt() * 0.5) as f32 as f64
    } else {
        let mut maxw = 0.0;
        for &wi in w {
            if wi > maxw {
                maxw = wi;
            }
        }
        // half-width of longest side
        (maxw * 0.5) as f32 as f64
    }
}

/// cdirect.c's `#define MIN(a,b) ((a) < (b) ? (a) : (b))`. Not `f64::min`: the operand order
/// decides the result for a NaN (`MIN(x, NaN)` and `MIN(NaN, x)` are both the second operand) and
/// for `-0.0` vs `+0.0` (equal, so the second operand).
#[inline]
fn c_min(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

/// cdirect.c's `#define MAX(a,b) ((a) > (b) ? (a) : (b))` (see [`c_min`]; `f64::max` would return
/// the non-NaN operand where C returns `b`).
#[inline]
fn c_max(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// `sort_fv_compare()`: order dimensions by `MIN(f-, f+)`; NaN is not involved (placeholders).
fn sort_fv_compare(fv: &[f64], a: usize, b: usize) -> i32 {
    let fa = c_min(fv[2 * a], fv[2 * a + 1]);
    let fb = c_min(fv[2 * b], fv[2 * b + 1]);
    if fa < fb {
        -1
    } else if fa > fb {
        1
    } else {
        0
    }
}

/// `sort_fv()`: `isort = 0..n` sorted by [`sort_fv_compare`] with NLopt's `qsort_r_fallback`.
fn sort_fv(isort: &mut Vec<usize>, n: usize, fv: &[f64]) {
    isort.clear();
    isort.extend(0..n);
    port::qsort_r_fallback(isort, &mut |&a, &b| sort_fv_compare(fv, a, b));
}

/// Which way a rectangle is divided (`divide_rect()` branch).
#[derive(Debug, Clone, Copy)]
enum Kind {
    /// Trisect all longest sides, in increasing order of `min(f-, f+)`.
    All { nlongest: usize },
    /// Trisect side `i` only.
    One { i: usize },
}

/// Evaluation plan of one rectangle division: which points to evaluate and in which order.
struct Plan {
    rect: Rect,
    kind: Kind,
    /// `(dimension, w * THIRD)` in evaluation order; each contributes `c - step`, `c + step`.
    dims: Vec<(usize, f64)>,
}

/// Speculatively evaluated points of one predicted division (parallel mode).
struct SpecPlan {
    /// Hull index of the rectangle this plan was predicted for.
    hull_idx: usize,
    /// `(dimension, step)` in evaluation order, as `choose_dims` returned them.
    dims: Vec<(usize, f64)>,
    /// Start of this plan's values in `Speculation::vals` (`2 * dims.len()` of them, fewer if the
    /// evaluation budget ended inside the plan).
    off: usize,
}

/// The values of every point the speculation pass evaluated ahead of the serial replay.
struct Speculation {
    plans: Vec<SpecPlan>,
    /// `f(c ± step)` for each planned `(dim, step)`, minus first.
    vals: Vec<f64>,
    /// Replay position in `plans` (hull indices increase within a pass).
    cursor: usize,
}

impl Speculation {
    /// Index of the prediction made for hull point `i`, if any.
    fn plan_idx(&mut self, i: usize) -> Option<usize> {
        while self.cursor < self.plans.len() && self.plans[self.cursor].hull_idx < i {
            self.cursor += 1;
        }
        (self.plans.get(self.cursor)?.hull_idx == i).then_some(self.cursor)
    }
}

impl SpecPlan {
    /// The precomputed value at `c[dim] +- step` (`k == 0`: minus), if it was evaluated. A
    /// rectangle's step in a dimension is fixed by its widths, so the dimension identifies the
    /// point.
    fn value(&self, vals: &[f64], dim: usize, k: usize) -> Option<f64> {
        let p = self.dims.iter().position(|&(d, _)| d == dim)?;
        let at = 2 * p + k;
        if at < self.dims.len() * 2 { vals.get(self.off + at).copied() } else { None }
    }
}

/// Result of dividing one rectangle (what `divide_good_rects` reads back from the live C
/// array): its new diameter and whether its new widths are all "small".
#[derive(Debug, Clone, Copy)]
struct Divided {
    d: f64,
    small: bool,
}

/// One hull entry. `d` mirrors the live `hull[i][0]` of C: it is overwritten with the new
/// diameter once the rectangle has been divided.
#[derive(Debug, Clone, Copy)]
struct HullPt {
    key: RectKey,
    d: f64,
    f: f64,
}

// ──────────────────────────────────────────────────────────────────────────────
// Search state (C: `params`)
// ──────────────────────────────────────────────────────────────────────────────

/// Temporary buffers of the division code. With `S::REUSE_SCRATCH` they are kept between
/// divisions; otherwise (`Reference`) nothing is handed back, so every use starts from an empty
/// `Vec` and allocates exactly as the original port does.
#[derive(Default)]
struct Scratch {
    /// Pool of `Plan::dims` vectors (several are live at once in the parallel path).
    dims: Vec<Vec<(usize, f64)>>,
    /// Pool of rectangle payload buffers handed back by the store.
    data: Vec<Vec<f64>>,
    fv: Vec<f64>,
    nan: Vec<bool>,
    pt: Vec<f64>,
    isort: Vec<usize>,
    hull: Vec<HullPt>,
    // speculative evaluation (parallel mode)
    points: Vec<f64>,
    raw: Vec<f64>,
    widths: Vec<f64>,
    spec_hull: Vec<HullPt>,
}

/// Give a scratch buffer back for reuse (a no-op for engines that do not reuse).
#[inline]
fn recycle<S: RectStore, T>(slot: &mut Vec<T>, v: Vec<T>) {
    if S::REUSE_SCRATCH {
        *slot = v;
    }
}

struct Search<'a, S: RectStore> {
    func: &'a ArcObjFn,
    n: usize,
    which_diam: i32,
    which_div: i32,
    which_opt: i32,
    magic_eps: f64,
    /// Bounds of the search space (unit cube for scaled variants); used by `small()`.
    lb: &'a [f64],
    ub: &'a [f64],

    minf: f64,
    xmin: Vec<f64>,
    nfev: usize,
    age: u64,
    /// Rectangle store + hull source (the engine seam, see `store.rs`).
    store: S,
    scratch: Scratch,

    /// Largest finite value seen (for the NaN-substitution fallback `fmax + 1`).
    fmax: f64,
    /// Number of tree rectangles in `State::Pending`.
    nan_pending: usize,
    /// Private RNG (randomized variants only).
    rng: Option<Mt19937>,

    // stopping criteria (`nlopt_stopping`)
    minf_max: f64,
    max_feval: usize,
    max_time: f64,
    start: Option<Instant>,

    parallel: bool,
    min_parallel_evals: usize,
}

/// The side choice of `divide_rect()` for a rectangle with widths `w`: fills `dims` with the
/// `(dimension, w * THIRD)` pairs to evaluate, in evaluation order. `draw(m)` is `nlopt_iurand(m)`
/// (used by the randomized division only, `which_div == 2`).
fn choose_dims(
    n: usize,
    which_div: i32,
    w: &[f64],
    dims: &mut Vec<(usize, f64)>,
    mut draw: impl FnMut(usize) -> usize,
) -> Kind {
    let mut wmax = w[0];
    let mut imax = 0;
    for (i, &wi) in w.iter().enumerate().skip(1) {
        if wi > wmax {
            wmax = wi;
            imax = i;
        }
    }
    let longest = |wi: f64| wmax - wi <= wmax * EQUAL_SIDE_TOL;
    let mut nlongest = 0;
    for &wi in w {
        if longest(wi) {
            nlongest += 1;
        }
    }
    if which_div == 1 || (which_div == 0 && nlongest == n) {
        dims.extend((0..n).filter(|&i| longest(w[i])).map(|i| (i, w[i] * THIRD)));
        Kind::All { nlongest }
    } else {
        let mut i = imax;
        if nlongest > 1 && which_div == 2 {
            // randomly choose longest side
            let mut r = draw(nlongest);
            for (k, &wk) in w.iter().enumerate() {
                if longest(wk) {
                    if r == 0 {
                        i = k;
                        break;
                    }
                    r -= 1;
                }
            }
        }
        dims.push((i, w[i] * THIRD));
        Kind::One { i }
    }
}

/// Slope test of `divide_good_rects()` for hull point `i` against the minimum `minf`: returns
/// `(potentially optimal, ip)` where `ip` is the first later hull point with a different diameter.
fn hull_po(hull: &[HullPt], i: usize, magic_eps: f64, minf: f64) -> (bool, usize) {
    let nhull = hull.len();
    let mut k1 = f64::NEG_INFINITY;
    let mut k2 = f64::NEG_INFINITY;
    // find unequal points before (im) and after (ip) to get slope
    let mut im = i as isize - 1;
    while im >= 0 && hull[im as usize].d == hull[i].d {
        im -= 1;
    }
    let mut ip = i + 1;
    while ip < nhull && hull[ip].d == hull[i].d {
        ip += 1;
    }
    if im >= 0 {
        let h = &hull[im as usize];
        k1 = (hull[i].f - h.f) / (hull[i].d - h.d);
    }
    if ip < nhull {
        k2 = (hull[i].f - hull[ip].f) / (hull[i].d - hull[ip].d);
    }
    let k = c_max(k1, k2); // K = MAX(K1, K2)
    let po = hull[i].f - k * hull[i].d <= minf - magic_eps * minf.abs() || ip == nhull;
    (po, ip)
}

/// Next hull index after point `i` was handled (end of the `for` body in C); `draw(m)` is
/// `nlopt_iurand(m)` for the randomized hull walk (`which_opt == 2`).
fn next_hull_index(which_opt: i32, i: usize, ip: usize, mut draw: impl FnMut(usize) -> usize) -> usize {
    if which_opt == 1 {
        ip // i = ip - 1, then ++i
    } else if which_opt == 2 {
        // like DIRECT-L but randomized: possibly do another equal point
        i + draw(ip - i) + 1
    } else {
        i + 1
    }
}

impl<'a, S: RectStore> Search<'a, S> {
    // ── evaluation and stopping ────────────────────────────────────────────────

    /// `function_eval()`: evaluate, track the minimum (strict `<`, so NaN never wins and `-inf`
    /// does), count.
    fn function_eval(&mut self, x: &[f64]) -> f64 {
        let f = (self.func)(x);
        self.record_eval(x, f);
        f
    }

    /// The bookkeeping of `function_eval()` for the value `f` of the objective at `x`: track the
    /// minimum and the largest finite value, count the evaluation. Speculatively evaluated points
    /// are recorded through this when (and only when) the serial algorithm would evaluate them.
    fn record_eval(&mut self, x: &[f64], f: f64) {
        if f < self.minf {
            self.minf = f;
            self.xmin.copy_from_slice(x);
        }
        if f.is_finite() && f > self.fmax {
            self.fmax = f;
        }
        self.nfev += 1;
    }

    /// The stop checks of the `FUNCTION_EVAL` macro, in C's order (`force_stop` has no
    /// counterpart here): `minf < minf_max` (strict), maxeval, maxtime.
    fn check_stop(&self) -> Option<DirectReturnCode> {
        if self.minf < self.minf_max {
            return Some(DirectReturnCode::GlobalFound);
        }
        if self.max_feval > 0 && self.nfev >= self.max_feval {
            return Some(DirectReturnCode::MaxFevalExceeded);
        }
        if self.max_time > 0.0 {
            if let Some(start) = &self.start {
                if start.elapsed().as_secs_f64() >= self.max_time {
                    return Some(DirectReturnCode::MaxTimeExceeded);
                }
            }
        }
        None
    }

    /// `FUNCTION_EVAL(fv, x, ...)`: evaluate, then stop if any criterion is met.
    fn eval_checked(&mut self, x: &[f64]) -> std::result::Result<f64, DirectReturnCode> {
        let f = self.function_eval(x);
        self.stop_after_eval(f)
    }

    /// The stop test that follows each evaluation in `FUNCTION_EVAL`.
    fn stop_after_eval(&self, f: f64) -> std::result::Result<f64, DirectReturnCode> {
        match self.check_stop() {
            Some(code) => Err(code),
            None => Ok(f),
        }
    }

    /// Value stored in a tree key for an objective result: NaN becomes the `+inf` placeholder.
    #[inline]
    fn stored(f: f64) -> (f64, State) {
        if f.is_nan() {
            (f64::INFINITY, State::Pending)
        } else {
            (f, State::Feasible)
        }
    }

    #[inline]
    fn next_age(&mut self) -> f64 {
        let a = self.age as f64;
        self.age += 1;
        a
    }

    fn insert(&mut self, r: Rect) {
        if r.state == State::Pending {
            self.nan_pending += 1;
        }
        let spare = self.store.insert(r);
        if spare.capacity() > 0 {
            self.scratch.data.push(spare);
        }
    }

    /// A payload buffer for a rectangle (empty; a recycled allocation when the store hands them back).
    #[inline]
    fn payload_buf(&mut self) -> Vec<f64> {
        self.scratch.data.pop().unwrap_or_default()
    }

    /// `small()` with NLopt's default tolerances (`xtol_abs == NULL`, `xtol_rel == 0`).
    fn small(&self, w: &[f64]) -> bool {
        for (i, &wi) in w.iter().enumerate().take(self.n) {
            if wi > 0.0 && wi > (self.ub[i] - self.lb[i]) * 0.0 {
                return false;
            }
        }
        true
    }

    // ── dividing rectangles ────────────────────────────────────────────────────

    /// First half of `divide_rect()`: pick the sides to trisect (`rdiv` is removed from the
    /// tree; the second half re-inserts it with its new diameter and age).
    fn plan_division(&mut self, key: &RectKey) -> std::result::Result<Plan, DirectReturnCode> {
        let n = self.n;
        let spare = self.payload_buf();
        let rect = match self.store.remove(key, spare) {
            Some(r) => r,
            None => return Err(DirectReturnCode::SampleFailed), // NLOPT_FAILURE: node not found
        };
        if rect.state == State::Pending {
            self.nan_pending -= 1;
        }
        let mut dims = self.scratch.dims.pop().unwrap_or_default();
        dims.clear();
        let which_div = self.which_div;
        let rng = &mut self.rng;
        let kind = choose_dims(n, which_div, rect.widths(n), &mut dims, |m| {
            rng.as_mut().expect("randomized variant without RNG").iurand(m)
        });
        Ok(Plan { rect, kind, dims })
    }

    /// Second half of `divide_rect()`: trisect and create the children from the evaluated
    /// values. `fv[2*dim + k]` is the value at `c ± step` (k = 0: minus) and `nan[..]` flags
    /// NaN results. Parent and children get ages in C's order.
    fn apply_division(&mut self, plan: Plan, fv: &[f64], nan: &[bool]) -> Divided {
        let n = self.n;
        let Plan { mut rect, kind, dims } = plan;
        let spawn = |s: &mut Search<'a, S>, rect: &Rect, dim: usize, k: usize| {
            let w = rect.data[n + dim];
            // child = copy of the (already narrowed) parent, moved along `dim`
            let raw_nan = nan[2 * dim + k];
            let meta = RectMeta {
                d: rect.d,
                f: if raw_nan { f64::INFINITY } else { fv[2 * dim + k] },
                age: s.next_age(),
                state: if raw_nan { State::Pending } else { State::Feasible },
            };
            if meta.state == State::Pending {
                s.nan_pending += 1;
            }
            s.store.insert_child(&rect.data, dim, w * (if k == 0 { -1.0 } else { 1.0 }), meta);
        };
        match kind {
            Kind::All { nlongest } => {
                let mut isort = std::mem::take(&mut self.scratch.isort);
                sort_fv(&mut isort, n, fv);
                for &si in isort.iter().take(nlongest) {
                    rect.data[n + si] *= THIRD;
                    rect.d = rect_diameter(rect.widths(n), self.which_diam);
                    rect.age = self.next_age();
                    for k in 0..2 {
                        spawn(self, &rect, si, k);
                    }
                }
                recycle::<S, _>(&mut self.scratch.isort, isort);
            }
            Kind::One { i } => {
                rect.data[n + i] *= THIRD;
                rect.d = rect_diameter(rect.widths(n), self.which_diam);
                rect.age = self.next_age();
                for k in 0..2 {
                    spawn(self, &rect, i, k);
                }
            }
        }
        let out = Divided { d: rect.d, small: self.small(rect.widths(n)) };
        self.insert(rect);
        if S::REUSE_SCRATCH {
            self.scratch.dims.push(dims);
        }
        out
    }

    /// `divide_rect()` (serial): evaluate the points of the division one at a time, stopping
    /// immediately when a stop criterion is met, then create the children.
    ///
    /// `spec` (parallel mode) holds values computed ahead of time for this rectangle's points:
    /// they are consumed exactly where the serial algorithm would have evaluated them (same
    /// counting, same stop tests), and anything not covered is evaluated on the spot.
    fn divide_rect(
        &mut self,
        key: &RectKey,
        spec: Option<(&SpecPlan, &[f64])>,
    ) -> std::result::Result<Divided, DirectReturnCode> {
        let plan = self.plan_division(key)?;
        let n = self.n;
        let mut fv = std::mem::take(&mut self.scratch.fv);
        fv.clear();
        fv.resize(2 * n, f64::INFINITY);
        let mut nan = std::mem::take(&mut self.scratch.nan);
        nan.clear();
        nan.resize(2 * n, false);
        let mut pt = std::mem::take(&mut self.scratch.pt);
        pt.clear();
        pt.extend_from_slice(plan.rect.center(n));
        for &(dim, step) in &plan.dims {
            let csave = pt[dim];
            for k in 0..2 {
                pt[dim] = if k == 0 { csave - step } else { csave + step };
                let raw = match spec.and_then(|(p, vals)| p.value(vals, dim, k)) {
                    Some(f) => {
                        self.record_eval(&pt, f);
                        self.stop_after_eval(f)?
                    }
                    None => self.eval_checked(&pt)?,
                };
                nan[2 * dim + k] = raw.is_nan();
                fv[2 * dim + k] = if raw.is_nan() { f64::INFINITY } else { raw };
            }
            pt[dim] = csave;
        }
        let out = self.apply_division(plan, &fv, &nan);
        recycle::<S, _>(&mut self.scratch.fv, fv);
        recycle::<S, _>(&mut self.scratch.nan, nan);
        recycle::<S, _>(&mut self.scratch.pt, pt);
        Ok(out)
    }

    // ── potentially optimal rectangles ─────────────────────────────────────────

    /// Lower convex hull of the tree (`convex_hull()`), with live diameters. The buffer is
    /// handed back with `recycle_hull` (reused across iterations by engines that reuse scratch).
    fn hull(&mut self) -> Vec<HullPt> {
        let mut v = std::mem::take(&mut self.scratch.hull);
        self.store.hull(self.which_opt != 1, &mut v);
        v
    }

    fn recycle_hull(&mut self, v: Vec<HullPt>) {
        recycle::<S, _>(&mut self.scratch.hull, v);
    }

    /// Slope test of `divide_good_rects()` against the live minimum.
    fn hull_test(&self, hull: &[HullPt], i: usize, magic_eps: f64) -> (bool, usize) {
        hull_po(hull, i, magic_eps, self.minf)
    }

    /// Advance `i` after hull point `i` was handled (end of the `for` body in C).
    fn hull_next(&mut self, i: usize, ip: usize) -> usize {
        let which_opt = self.which_opt;
        let rng = &mut self.rng;
        next_hull_index(which_opt, i, ip, |m| rng.as_mut().expect("randomized variant without RNG").iurand(m))
    }

    /// The "WTF? divide largest rectangle with smallest f" branch of `divide_good_rects()`.
    fn largest_smallest_key(&self) -> Option<RectKey> {
        self.store.largest_column_first()
    }

    /// `divide_good_rects()`. Returns `Ok(true)` when every divided rectangle is `small()`
    /// (C's `NLOPT_XTOL_REACHED`).
    ///
    /// With `parallel`, the objective values of the rectangles expected to be divided are
    /// computed ahead of time in parallel ([`Search::speculate`]) and the serial algorithm is
    /// then replayed on top of them, so the result is identical to the serial run.
    fn divide_good_rects(&mut self) -> std::result::Result<bool, DirectReturnCode> {
        let mut hull = self.hull();
        let spec = if self.parallel { self.speculate(&hull) } else { None };
        let r = self.divide_hull(&mut hull, spec);
        self.recycle_hull(hull);
        r
    }

    /// The body of `divide_good_rects()` after the hull has been computed (and, in parallel mode,
    /// the speculative values).
    fn divide_hull(
        &mut self,
        hull: &mut [HullPt],
        mut spec: Option<Speculation>,
    ) -> std::result::Result<bool, DirectReturnCode> {
        let result = self.divide_hull_pass(hull, &mut spec);
        if let Some(sp) = spec {
            recycle::<S, _>(&mut self.scratch.raw, sp.vals);
            if S::REUSE_SCRATCH {
                self.scratch.dims.extend(sp.plans.into_iter().map(|p| p.dims));
            }
        }
        result
    }

    fn divide_hull_pass(
        &mut self,
        hull: &mut [HullPt],
        spec: &mut Option<Speculation>,
    ) -> std::result::Result<bool, DirectReturnCode> {
        let nhull = hull.len();
        let mut magic_eps = self.magic_eps;
        let mut xtol_reached = true;
        loop {
            let mut divided_some = false;
            let mut i = 0;
            if let Some(sp) = spec.as_mut() {
                sp.cursor = 0;
            }
            while i < nhull {
                let (po, ip) = self.hull_test(hull, i, magic_eps);
                if po {
                    // "potentially optimal" rectangle, so subdivide
                    let planned = spec.as_mut().and_then(|sp| sp.plan_idx(i));
                    let out = match (&*spec, planned) {
                        (Some(sp), Some(pi)) => {
                            self.divide_rect(&hull[i].key, Some((&sp.plans[pi], sp.vals.as_slice())))?
                        }
                        _ => self.divide_rect(&hull[i].key, None)?,
                    };
                    divided_some = true;
                    // the C hull entry points at the live rectangle array, now re-diametered
                    hull[i].d = out.d;
                    xtol_reached = xtol_reached && out.small;
                }
                i = self.hull_next(i, ip);
            }
            if !divided_some {
                if magic_eps != 0.0 {
                    magic_eps = 0.0;
                    continue; // try again
                }
                // WTF? divide largest rectangle with smallest f
                if let Some(key) = self.largest_smallest_key() {
                    self.divide_rect(&key, None)?;
                }
                return Ok(false);
            }
            return Ok(xtol_reached);
        }
    }

    /// Speculation pass (parallel mode): predict which rectangles `divide_hull` is going to
    /// divide, evaluate every point of their divisions in parallel, and return the values.
    ///
    /// The prediction runs the serial loop on a copy of the hull with the minimum of the start of
    /// the iteration (the live minimum can only be lower, which makes the slope test harder to
    /// pass, so predictions are mostly a superset of what really happens), the diameters the
    /// divided rectangles will have afterwards (those depend only on the division plan unless an
    /// objective value is `+inf`/NaN), and a copy of the RNG, so nothing here changes the search
    /// state. Nothing the prediction gets wrong can change the result: the replay in
    /// `divide_hull` redoes every decision with the live state, takes a value from here only
    /// where the serial algorithm would evaluate exactly that point, and evaluates anything else
    /// itself. Values never consumed are discarded and not counted. The budget `max_feval` caps the
    /// number of speculative evaluations.
    fn speculate(&mut self, hull: &[HullPt]) -> Option<Speculation> {
        let n = self.n;
        let (which_div, which_opt, which_diam) = (self.which_div, self.which_opt, self.which_diam);
        let minf0 = self.minf;
        let mut budget = if self.max_feval > 0 { self.max_feval.saturating_sub(self.nfev) } else { usize::MAX };
        let mut rng = self.rng.clone();
        let mut ph = std::mem::take(&mut self.scratch.spec_hull);
        ph.clear();
        ph.extend_from_slice(hull);
        let mut widths = std::mem::take(&mut self.scratch.widths);
        let mut points = std::mem::take(&mut self.scratch.points);
        points.clear();
        let mut plans: Vec<SpecPlan> = Vec::new();
        let nhull = ph.len();
        let mut magic_eps = self.magic_eps;
        'passes: loop {
            let mut any = false;
            let mut i = 0;
            while i < nhull && budget > 0 {
                let (po, ip) = hull_po(&ph, i, magic_eps, minf0);
                if po {
                    any = true;
                    if let Some(view) = self.store.get(&hull[i].key) {
                        let mut dims = self.scratch.dims.pop().unwrap_or_default();
                        dims.clear();
                        let w = view.widths(n);
                        let kind = choose_dims(n, which_div, w, &mut dims, |m| {
                            rng.as_mut().expect("randomized variant without RNG").iurand(m)
                        });
                        // diameter after the division, assuming every selected side is trisected
                        widths.clear();
                        widths.extend_from_slice(w);
                        match kind {
                            Kind::All { .. } => {
                                for &(dim, _) in &dims {
                                    widths[dim] *= THIRD;
                                }
                            }
                            Kind::One { i: dim } => widths[dim] *= THIRD,
                        }
                        ph[i].d = rect_diameter(&widths, which_diam);
                        let c = view.center(n);
                        let off = points.len() / n;
                        'dims: for &(dim, step) in &dims {
                            for k in 0..2 {
                                if budget == 0 {
                                    break 'dims;
                                }
                                budget -= 1;
                                let at = points.len();
                                points.extend_from_slice(c);
                                points[at + dim] = if k == 0 { c[dim] - step } else { c[dim] + step };
                            }
                        }
                        plans.push(SpecPlan { hull_idx: i, dims, off });
                    }
                }
                i = next_hull_index(which_opt, i, ip, |m| {
                    rng.as_mut().expect("randomized variant without RNG").iurand(m)
                });
            }
            if !any && magic_eps != 0.0 {
                magic_eps = 0.0;
                continue 'passes;
            }
            break;
        }
        self.scratch.spec_hull = ph;
        self.scratch.widths = widths;

        let m = points.len() / n;
        if plans.is_empty() || m < self.min_parallel_evals {
            // nothing worth evaluating ahead of time
            self.scratch.points = points;
            for p in plans {
                self.scratch.dims.push(p.dims);
            }
            return None;
        }
        let func = Arc::clone(self.func);
        let mut vals = std::mem::take(&mut self.scratch.raw);
        points.par_chunks(n).map(|p| func(p)).collect_into_vec(&mut vals);
        self.scratch.points = points;
        Some(Speculation { plans, vals, cursor: 0 })
    }

    // ── NaN objective values (hidden-constraint extension) ─────────────────────

    /// Replace the placeholder values of NaN rectangles (the CDirect counterpart of the
    /// Gablonsky backend's `dirreplaceinf`): the smallest *finite* feasible value among
    /// rectangles whose centre lies in the NaN rectangle's box, plus `1e-6 * |value|`, else
    /// `fmax + 1`. A no-op (and free) unless a NaN was seen **and** a finite value exists;
    /// before any finite value exists nothing can be substituted, the placeholder `+inf`
    /// then behaves exactly like an objective that returns `+inf` there.
    fn replace_nan_rects(&mut self) {
        if self.nan_pending == 0 || !self.fmax.is_finite() {
            return;
        }
        let n = self.n;
        let pending = self.store.pending_keys();
        for key in pending {
            let mut rect = self.store.remove(&key, Vec::new()).expect("pending rectangle vanished");
            let c = rect.center(n);
            let w = rect.widths(n);
            let lo: Vec<f64> = (0..n).map(|j| c[j] - w[j] * 0.5).collect();
            let hi: Vec<f64> = (0..n).map(|j| c[j] + w[j] * 0.5).collect();
            let mut best = f64::INFINITY;
            let mut found = false;
            self.store.for_each(|r| {
                if r.state == State::Feasible && r.f.is_finite() {
                    let rc = r.center(n);
                    if (0..n).all(|j| lo[j] <= rc[j] && rc[j] <= hi[j]) {
                        // extension only (no C counterpart): `r.f` is finite, so `f64::min` is exact
                        best = best.min(r.f);
                        found = true;
                    }
                }
            });
            rect.f = if found { best + best.abs() * (1e-6_f32 as f64) } else { self.fmax + 1.0 };
            rect.state = State::Replaced;
            self.store.insert(rect);
        }
        self.nan_pending = 0;
    }

    // ── driver ─────────────────────────────────────────────────────────────────

    /// The body of `cdirect_unscaled()`. Returns the stop reason and the iteration count.
    fn drive(
        &mut self,
        callback: Option<&ArcCallbackFn>,
        to_user: &dyn Fn(&[f64]) -> Vec<f64>,
        max_iter: usize,
    ) -> (DirectReturnCode, usize) {
        let n = self.n;
        let mut data = vec![0.0; 2 * n];
        for i in 0..n {
            data[i] = 0.5 * (self.lb[i] + self.ub[i]);
            data[n + i] = self.ub[i] - self.lb[i];
        }
        let d = rect_diameter(&data[n..], self.which_diam);
        // the very first evaluation has no stop check
        let raw = self.function_eval(&data[..n]);
        let (f, state) = Self::stored(raw);
        let age = self.next_age();
        let root = Rect { d, f, age, data, state };
        let root_key = root.key();
        self.insert(root);

        if let Err(code) = self.divide_rect(&root_key, None) {
            return (code, 0);
        }

        let mut nit = 0;
        loop {
            let minf0 = self.minf;
            self.replace_nan_rects();
            let r = self.divide_good_rects();
            nit += 1;
            match r {
                Err(code) => return (code, nit),
                Ok(true) => return (DirectReturnCode::VolTol, nit), // NLOPT_XTOL_REACHED
                Ok(false) => {}
            }
            if self.minf < minf0 && self.minf <= self.minf_max {
                return (DirectReturnCode::GlobalFound, nit); // nlopt_stop_f (NLOPT_FTOL_REACHED)
            }
            if let Some(cb) = callback {
                if cb(&to_user(&self.xmin), self.minf, self.nfev, nit) {
                    return (DirectReturnCode::ForcedStop, nit);
                }
            }
            if max_iter > 0 && nit >= max_iter {
                return (DirectReturnCode::MaxIterExceeded, nit);
            }
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Public API
// ──────────────────────────────────────────────────────────────────────────────

/// Largest dimension for which the fast engine maps scaled coordinates in a stack buffer.
const SCALED_STACK_DIM: usize = 32;

/// CDirect optimizer implementing SGJ's red-black tree DIRECT (NLopt `cdirect.c`).
///
/// Provides the public API for the cdirect-based NLopt algorithm variants: DIRECT,
/// DIRECT-L, DIRECT-L-RAND and their unscaled counterparts. See the module documentation
/// for the exact fidelity contract and the (opt-in) extensions.
///
/// NLopt keeps the rectangles in a red-black tree ordered by `(d, f, age)`. The `Reference`
/// engine uses a `BTreeMap` with the same key order instead; the `Fast` engine a slab with one
/// sorted column per diameter (see the module documentation). The key order is total (ages are
/// unique), so the in-order sequence the algorithm sees is identical in all three.
pub struct CDirect {
    func: ArcObjFn,
    bounds: Bounds,
    options: DirectOptions,
    callback: Option<ArcCallbackFn>,
}

impl CDirect {
    /// Create a new CDirect optimizer.
    pub fn new(
        func: impl Fn(&[f64]) -> f64 + Send + Sync + 'static,
        bounds: Bounds,
        options: DirectOptions,
    ) -> Self {
        Self::with_objective(Arc::new(func), bounds, options)
    }

    /// [`new`](Self::new) for an objective that is already behind a pointer: the builder's
    /// `Box<ObjectiveFn>` is moved into the `Arc` (`Arc::from`), one vtable hop per call instead
    /// of the two of an `Arc<Box<dyn Fn>>`.
    pub(crate) fn with_objective(func: ArcObjFn, bounds: Bounds, options: DirectOptions) -> Self {
        Self { func, bounds, options, callback: None }
    }

    /// Set a callback for progress monitoring and early stopping. It is called after every
    /// iteration that does not end the run, with the best point so far **in the caller's
    /// coordinates**, its value, `nfev`
    /// and the iteration count; returning `true` stops the run with `ForcedStop`.
    pub fn with_callback(
        mut self,
        callback: impl Fn(&[f64], f64, usize, usize) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.callback = Some(Arc::new(callback));
        self
    }

    /// Run the optimizer: `cdirect()` (scaled variants) or `cdirect_unscaled()`.
    ///
    /// Bounds must be finite with `lb <= ub` (`lb == ub` is allowed, as in NLopt's `cdirect`;
    /// NLopt's API rejects non-finite domains and `lb > ub`).
    pub fn minimize(&self) -> Result<DirectResult> {
        let n = self.bounds.len();
        if n == 0 {
            return Err(DirectError::InvalidArgs("dimension must be > 0".into()));
        }
        for (i, &(lo, hi)) in self.bounds.iter().enumerate() {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(DirectError::InvalidBounds { dim: i });
            }
        }
        let which_alg = self.options.algorithm.which_alg().ok_or_else(|| {
            DirectError::InvalidArgs("CDirect requires a cdirect algorithm variant, not Gablonsky".into())
        })?;

        let lb: Vec<f64> = self.bounds.iter().map(|&(lo, _)| lo).collect();
        let ub: Vec<f64> = self.bounds.iter().map(|&(_, hi)| hi).collect();

        // Starting point reported if no evaluation ever lowers the minimum (an objective that is
        // `+inf`/NaN everywhere): the box centre, as if NLopt had been called with
        // `x0 = (lb + ub) / 2`.
        let centre: Vec<f64> = (0..n).map(|i| 0.5 * (lb[i] + ub[i])).collect();

        if self.options.algorithm.is_unscaled() {
            let to_user = |x: &[f64]| x.to_vec();
            let (x, fun, nfev, nit, code) = self.run(&self.func, &lb, &ub, which_alg, &to_user, centre);
            Ok(DirectResult::new(x, fun, nfev, nit, code))
        } else {
            // `cdirect()`: search the unit cube, mapping `x = lb + xu * (ub - lb)` for every
            // evaluation (`cdirect_uf()`); the result is mapped back the same way.
            let (lb_c, ub_c) = (lb.clone(), ub.clone());
            let func = Arc::clone(&self.func);
            // A fresh buffer per call rather than a thread-local RefCell: an objective that
            // itself uses rayon could re-enter the closure on the same thread while a borrow is
            // held. The reference engine allocates it; the fast engine uses the stack (`n <=
            // SCALED_STACK_DIM`). Same arithmetic either way.
            let scaled: ArcObjFn = if self.options.engine == Engine::Fast && n <= SCALED_STACK_DIM {
                Arc::new(move |xu: &[f64]| -> f64 {
                    let mut buf = [0.0; SCALED_STACK_DIM];
                    let x = &mut buf[..xu.len()];
                    for i in 0..xu.len() {
                        x[i] = lb_c[i] + xu[i] * (ub_c[i] - lb_c[i]);
                    }
                    func(x)
                })
            } else {
                Arc::new(move |xu: &[f64]| -> f64 {
                    let mut x = vec![0.0; xu.len()];
                    for i in 0..xu.len() {
                        x[i] = lb_c[i] + xu[i] * (ub_c[i] - lb_c[i]);
                    }
                    func(&x)
                })
            };
            let to_user = |xu: &[f64]| -> Vec<f64> {
                (0..n).map(|i| lb[i] + xu[i] * (ub[i] - lb[i])).collect()
            };
            let unit_lb = vec![0.0; n];
            let unit_ub = vec![1.0; n];
            // `cdirect()` rescales the caller's x0: xu = (x0 - lb) / (ub - lb)
            let xu0: Vec<f64> = (0..n)
                .map(|i| if ub[i] > lb[i] { (centre[i] - lb[i]) / (ub[i] - lb[i]) } else { 0.5 })
                .collect();
            let (xu, fun, nfev, nit, code) = self.run(&scaled, &unit_lb, &unit_ub, which_alg, &to_user, xu0);
            Ok(DirectResult::new(to_user(&xu), fun, nfev, nit, code))
        }
    }

    /// `cdirect_unscaled()` on the given (already scaled, if applicable) box.
    fn run(
        &self,
        func: &ArcObjFn,
        lb: &[f64],
        ub: &[f64],
        which_alg: i32,
        to_user: &dyn Fn(&[f64]) -> Vec<f64>,
        x0: Vec<f64>,
    ) -> (Vec<f64>, f64, usize, usize, DirectReturnCode) {
        match self.options.engine {
            Engine::Reference => self.run_with::<ReferenceStore>(func, lb, ub, which_alg, to_user, x0),
            Engine::Fast => self.run_with::<FastStore>(func, lb, ub, which_alg, to_user, x0),
        }
    }

    /// `run()` with the rectangle store chosen at compile time (monomorphized per engine).
    fn run_with<S: RectStore>(
        &self,
        func: &ArcObjFn,
        lb: &[f64],
        ub: &[f64],
        which_alg: i32,
        to_user: &dyn Fn(&[f64]) -> Vec<f64>,
        x0: Vec<f64>,
    ) -> (Vec<f64>, f64, usize, usize, DirectReturnCode) {
        let o = &self.options;
        let n = lb.len();
        let which_div = (which_alg / 3) % 3;
        let which_opt = (which_alg / 9) % 3;
        // `fglobal` is NLopt's `stopval` (`minf_max`); `fglobal_reltol > 0` is an extension.
        let minf_max = if o.fglobal_reltol == 0.0 || !o.fglobal.is_finite() {
            o.fglobal
        } else if o.fglobal == 0.0 {
            o.fglobal_reltol
        } else {
            o.fglobal + o.fglobal_reltol * o.fglobal.abs()
        };
        let mut s = Search::<S> {
            func,
            n,
            which_diam: which_alg % 3,
            which_div,
            which_opt,
            magic_eps: o.magic_eps,
            lb,
            ub,
            minf: f64::INFINITY,
            xmin: x0,
            nfev: 0,
            age: 0,
            store: S::new(n),
            scratch: Scratch::default(),
            fmax: f64::NEG_INFINITY,
            nan_pending: 0,
            rng: if which_div == 2 || which_opt == 2 { Some(Mt19937::new(o.seed)) } else { None },
            minf_max,
            max_feval: o.max_feval,
            max_time: o.max_time,
            start: if o.max_time > 0.0 { Some(Instant::now()) } else { None },
            parallel: o.parallel,
            min_parallel_evals: o.min_parallel_evals,
        };
        let (code, nit) = s.drive(self.callback.as_ref(), to_user, o.max_iter);
        (s.xmin, s.minf, s.nfev, nit, code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{DirectAlgorithm, DirectOptions};

    /// Sphere function: f(x) = sum(x_i^2)
    fn sphere(x: &[f64]) -> f64 {
        x.iter().map(|xi| xi * xi).sum()
    }

    /// Rosenbrock function: f(x) = sum(100*(x_{i+1}-x_i^2)^2 + (1-x_i)^2)
    fn rosenbrock(x: &[f64]) -> f64 {
        let mut f = 0.0;
        for i in 0..x.len() - 1 {
            f += 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2);
        }
        f
    }

    /// Rastrigin function: f(x) = 10*n + sum(x_i^2 - 10*cos(2*pi*x_i))
    fn rastrigin(x: &[f64]) -> f64 {
        let n = x.len() as f64;
        let sum: f64 = x
            .iter()
            .map(|&xi| xi * xi - 10.0 * (2.0 * std::f64::consts::PI * xi).cos())
            .sum();
        10.0 * n + sum
    }

    /// `MIN` / `MAX` of cdirect.c are `a < b ? a : b` / `a > b ? a : b`: the second operand wins
    /// whenever the comparison is false (NaN, equal values including `-0.0` vs `+0.0`).
    #[test]
    fn c_min_max_follow_the_c_macros() {
        let nan = f64::NAN;
        let inf = f64::INFINITY;
        assert_eq!(c_min(1.0, 2.0), 1.0);
        assert_eq!(c_min(2.0, 1.0), 1.0);
        assert_eq!(c_max(1.0, 2.0), 2.0);
        assert_eq!(c_max(2.0, 1.0), 2.0);
        // NaN: always the second operand (f64::min / f64::max would return the non-NaN one)
        assert_eq!(c_min(1.0, nan).to_bits(), nan.to_bits());
        assert_eq!(c_min(nan, 1.0), 1.0);
        assert_eq!(c_max(1.0, nan).to_bits(), nan.to_bits());
        assert_eq!(c_max(nan, 1.0), 1.0);
        assert!(c_max(inf, nan).is_nan() && c_min(-inf, nan).is_nan());
        // equal values: the second operand, so the sign of a zero is decided by the order
        assert_eq!(c_min(0.0, -0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(c_min(-0.0, 0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(c_max(0.0, -0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(c_max(-0.0, 0.0).to_bits(), 0.0f64.to_bits());
    }

    /// An infinite pair of equal hull values makes a slope NaN; `K = MAX(K1, K2)` then follows C
    /// (a NaN `K2` wins, a NaN `K1` loses) and a NaN `K` is never "potentially optimal".
    #[test]
    fn hull_po_with_nan_slopes_follows_c() {
        let pt = |d: f64, f: f64| HullPt { key: RectKey { d, f, age: 0.0 }, d, f };
        let inf = f64::INFINITY;
        // middle point (2, +inf): K1 = (inf - 5) / 1 = +inf, K2 = (inf - inf) / -1 = NaN -> K = NaN
        let h = [pt(1.0, 5.0), pt(2.0, inf), pt(3.0, inf)];
        assert_eq!(hull_po(&h, 1, 0.0, 1.0), (false, 2));
        // middle point (2, +inf): K1 = (inf - inf) / 1 = NaN loses, K2 = (inf - 7) / -1 = -inf -> K = -inf
        let h = [pt(1.0, inf), pt(2.0, inf), pt(3.0, 7.0)];
        assert_eq!(hull_po(&h, 1, 0.0, 1.0), (false, 2)); // inf - (-inf * 2) is not <= 1
        // finite values: K1 = -4, K2 = 7 -> K = 7, and 0 - 7 * 2 <= 1
        let h = [pt(1.0, 4.0), pt(2.0, 0.0), pt(3.0, 7.0)];
        assert_eq!(hull_po(&h, 1, 0.0, 1.0), (true, 2));
        // the last point is always potentially optimal, whatever the slopes are
        let h = [pt(1.0, inf), pt(2.0, inf)];
        assert_eq!(hull_po(&h, 1, 0.0, 1.0), (true, 2));
    }

    #[test]
    fn test_rect_diameter_jones() {
        // Jones: sqrt(sum(w^2)) * 0.5, rounded to f32
        let w = vec![1.0, 1.0];
        let d = rect_diameter(&w, 0);
        let expected = (2.0_f64.sqrt() * 0.5) as f32 as f64;
        assert!((d - expected).abs() < 1e-10);
    }

    #[test]
    fn test_rect_diameter_gablonsky() {
        // Gablonsky: max(w) * 0.5, rounded to f32
        let w = vec![1.0, 2.0, 0.5];
        let d = rect_diameter(&w, 1);
        let expected = (2.0 * 0.5) as f32 as f64;
        assert!((d - expected).abs() < 1e-10);
    }

    #[test]
    fn test_sphere_2d_direct_original() {
        let bounds = vec![(-5.0, 5.0); 2];
        let opts = DirectOptions {
            max_feval: 500,
            algorithm: DirectAlgorithm::Original,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert!(result.success);
        assert!(result.fun < 1e-2, "fun = {}", result.fun);
        for &xi in &result.x {
            assert!(xi.abs() < 0.2, "x = {:?}", result.x);
        }
    }

    #[test]
    fn test_sphere_2d_direct_l() {
        let bounds = vec![(-5.0, 5.0); 2];
        let opts = DirectOptions {
            max_feval: 500,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert!(result.success);
        assert!(result.fun < 1e-4, "fun = {}", result.fun);
        for &xi in &result.x {
            assert!(xi.abs() < 0.1, "x = {:?}", result.x);
        }
    }

    #[test]
    fn test_sphere_2d_unscaled() {
        let bounds = vec![(-5.0, 5.0); 2];
        let opts = DirectOptions {
            max_feval: 500,
            algorithm: DirectAlgorithm::OriginalUnscaled,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert!(result.success);
        assert!(result.fun < 1e-2, "fun = {}", result.fun);
    }

    #[test]
    fn test_sphere_2d_locally_biased_unscaled() {
        let bounds = vec![(-5.0, 5.0); 2];
        let opts = DirectOptions {
            max_feval: 500,
            algorithm: DirectAlgorithm::LocallyBiasedUnscaled,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert!(result.success);
        assert!(result.fun < 1e-4, "fun = {}", result.fun);
    }

    #[test]
    fn test_sphere_3d_direct_l() {
        let bounds = vec![(-5.0, 5.0); 3];
        let opts = DirectOptions {
            max_feval: 1000,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert!(result.success);
        assert!(result.fun < 1e-3, "fun = {}", result.fun);
    }

    #[test]
    fn test_sphere_5d_direct_l() {
        let bounds = vec![(-5.0, 5.0); 5];
        let opts = DirectOptions {
            max_feval: 3000,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert!(result.success);
        assert!(result.fun < 1e-2, "fun = {}", result.fun);
    }

    #[test]
    fn test_rosenbrock_2d_direct_l() {
        let bounds = vec![(-5.0, 5.0); 2];
        let opts = DirectOptions {
            max_feval: 2000,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let optimizer = CDirect::new(rosenbrock, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert!(result.success);
        assert!(result.fun < 1.0, "fun = {}", result.fun);
    }

    #[test]
    fn test_rosenbrock_2d_direct_original() {
        let bounds = vec![(-5.0, 5.0); 2];
        let opts = DirectOptions {
            max_feval: 2000,
            algorithm: DirectAlgorithm::Original,
            ..Default::default()
        };
        let optimizer = CDirect::new(rosenbrock, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert!(result.success);
        assert!(result.fun < 5.0, "fun = {}", result.fun);
    }

    #[test]
    fn test_rastrigin_2d_direct_l() {
        let bounds = vec![(-5.12, 5.12); 2];
        let opts = DirectOptions {
            max_feval: 2000,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let optimizer = CDirect::new(rastrigin, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert!(result.success);
        assert!(result.fun < 5.0, "fun = {}", result.fun);
    }

    #[test]
    fn test_maxfeval_termination() {
        let bounds = vec![(-5.0, 5.0); 2];
        let opts = DirectOptions {
            max_feval: 50,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts);
        let result = optimizer.minimize().unwrap();
        // C semantics: the budget is honoured exactly for max_feval >= 2
        assert_eq!(result.nfev, 50);
        assert_eq!(result.return_code, DirectReturnCode::MaxFevalExceeded);
    }

    #[test]
    fn test_maxiter_termination() {
        let bounds = vec![(-5.0, 5.0); 2];
        let opts = DirectOptions {
            max_iter: 5,
            max_feval: 10000,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert_eq!(result.return_code, DirectReturnCode::MaxIterExceeded);
        assert_eq!(result.nit, 5);
    }

    #[test]
    fn test_fglobal_termination() {
        let bounds = vec![(-5.0, 5.0); 2];
        let opts = DirectOptions {
            max_feval: 5000,
            fglobal: 0.0,
            fglobal_reltol: 1e-4,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert_eq!(result.return_code, DirectReturnCode::GlobalFound);
        assert!(result.fun <= 1e-4, "fun = {}", result.fun);
    }

    #[test]
    fn test_callback_force_stop() {
        let bounds = vec![(-5.0, 5.0); 2];
        let opts = DirectOptions {
            max_feval: 5000,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts)
            .with_callback(|_x, f, _nfev, _nit| f < 1.0);
        let result = optimizer.minimize().unwrap();
        assert_eq!(result.return_code, DirectReturnCode::ForcedStop);
        assert!(result.fun < 1.0);
    }

    #[test]
    fn test_invalid_bounds() {
        let bounds = vec![(5.0, -5.0)]; // Invalid: lower > upper
        let opts = DirectOptions {
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts);
        assert!(optimizer.minimize().is_err());
    }

    #[test]
    fn test_gablonsky_variant_rejected() {
        let bounds = vec![(-5.0, 5.0); 2];
        let opts = DirectOptions {
            algorithm: DirectAlgorithm::GablonskyOriginal,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts);
        assert!(optimizer.minimize().is_err());
    }

    #[test]
    fn test_1d_sphere() {
        let bounds = vec![(-5.0, 5.0)];
        let opts = DirectOptions {
            max_feval: 200,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let optimizer = CDirect::new(|x: &[f64]| x[0] * x[0], bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert!(result.success);
        assert!(result.fun < 1e-4, "fun = {}", result.fun);
        assert!(result.x[0].abs() < 0.1);
    }

    #[test]
    fn test_asymmetric_bounds() {
        let bounds = vec![(2.0, 10.0), (-1.0, 100.0)];
        let opts = DirectOptions {
            max_feval: 500,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        // Minimum of sphere in [2,10]×[-1,100] is at (2, 0) with f=4
        let optimizer = CDirect::new(sphere, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert!(result.success);
        assert!(result.fun < 5.0, "fun = {}", result.fun);
    }

    fn hull_of(pts: &[(f64, f64)], allow_dups: bool) -> Vec<usize> {
        port::convex_hull(pts.len(), &|i| pts[i], allow_dups)
    }

    #[test]
    fn test_convex_hull_basic() {
        let pts = [(1.0, 5.0), (2.0, 3.0), (3.0, 2.0), (4.0, 4.0), (5.0, 1.0)];
        let hull = hull_of(&pts, false);
        assert_eq!(hull.first(), Some(&0));
        assert_eq!(hull.last(), Some(&4));
        assert!(!hull.contains(&3), "the point above the hull must not be on it");
    }

    #[test]
    fn test_convex_hull_duplicates() {
        let pts = [(1.0, 3.0), (1.0, 3.0), (2.0, 1.0)];
        assert_eq!(hull_of(&pts, true), vec![0, 1, 2], "duplicates at xmin are kept");
        assert_eq!(hull_of(&pts, false), vec![0, 2]);
    }

    /// Equal points at the same x are skipped (not added) when duplicates are not allowed:
    /// this is what keeps DIRECT-L from collecting thousands of tied points.
    #[test]
    fn test_convex_hull_skips_equal_points_without_dups() {
        let pts = [(1.0, 0.0), (2.0, 0.3), (2.0, 0.3), (2.0, 0.3), (3.0, 1.0), (4.0, 3.0)];
        assert_eq!(hull_of(&pts, false), vec![0, 1, 4, 5]);
        assert_eq!(hull_of(&pts, true), vec![0, 1, 2, 3, 4, 5]);
    }

    /// cdirect.c quirk: `t2 = hull[it2--]; if (it2 < 0) break;` never pops the second hull
    /// vertex, so (2,6) stays on the hull although (1,10)-(3,1.5) passes below it.
    #[test]
    fn test_convex_hull_keeps_second_vertex_like_c() {
        let pts = [(1.0, 10.0), (2.0, 6.0), (3.0, 1.5), (4.0, 1.0)];
        assert_eq!(hull_of(&pts, false), vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_rect_key_order_follows_c_comparisons() {
        let k = |d: f64, f: f64, age: f64| RectKey { d, f, age };
        // -0.0 == +0.0, so the order falls through to age
        assert!(k(1.0, -0.0, 5.0) > k(1.0, 0.0, 2.0));
        assert!(k(1.0, 0.0, 5.0) < k(1.0, -0.0, 6.0));
        // f dominates age, d dominates f
        assert!(k(1.0, 1.0, 0.0) > k(1.0, 0.5, 9.0));
        assert!(k(2.0, -9.0, 0.0) > k(1.0, 9.0, 9.0));
    }

    #[test]
    fn test_mt19937_reference_outputs() {
        // canonical MT19937 outputs for init_genrand(5489) (the generator's default seed)
        let mut mt = port::Mt19937::new(5489);
        assert_eq!(mt.genrand_int32(), 3499211612);
        assert_eq!(mt.genrand_int32(), 581869302);
        assert_eq!(mt.genrand_int32(), 3890346734);
    }

    #[test]
    fn test_qsort_fallback_sorts_and_is_insertion_sort_below_seven() {
        // below 7 elements the fallback is a (stable) insertion sort
        let mut v: Vec<(i32, i32)> = vec![(1, 0), (0, 1), (1, 2), (0, 3), (1, 4), (0, 5)];
        port::qsort_r_fallback(&mut v, &mut |a, b| (a.0 > b.0) as i32 - (a.0 < b.0) as i32);
        assert_eq!(v, vec![(0, 1), (0, 3), (0, 5), (1, 0), (1, 2), (1, 4)]);
        // larger arrays are sorted by key
        let mut w: Vec<i32> = (0..200).map(|i| (i * 7919) % 13).collect();
        port::qsort_r_fallback(&mut w, &mut |a, b| (a > b) as i32 - (a < b) as i32);
        assert!(w.windows(2).all(|p| p[0] <= p[1]));
    }

    #[test]
    fn test_max_feval_one_matches_c() {
        // NLopt does no stop check after the very first evaluation, so the first division
        // always evaluates (at least) one more point: n=1, DIRECT-L => 2 evaluations.
        let opts = DirectOptions {
            max_feval: 1,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let r = CDirect::new(|x: &[f64]| x[0] * x[0], vec![(-5.0, 5.0)], opts).minimize().unwrap();
        assert_eq!(r.nfev, 2);
        assert_eq!(r.return_code, DirectReturnCode::MaxFevalExceeded);
    }

    #[test]
    fn test_stopval_is_strict_like_c() {
        // f(centre) == 0 == stopval: C does not stop on equality (`minf < minf_max`)
        let opts = DirectOptions {
            max_feval: 40,
            fglobal: 0.0,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let r = CDirect::new(sphere, vec![(-5.0, 5.0); 2], opts).minimize().unwrap();
        assert_eq!(r.nfev, 40);
        assert_eq!(r.return_code, DirectReturnCode::MaxFevalExceeded);
    }

    #[test]
    fn test_nan_and_inf_everywhere_terminate() {
        for &v in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for alg in [DirectAlgorithm::Original, DirectAlgorithm::LocallyBiased, DirectAlgorithm::Randomized] {
                let opts = DirectOptions { max_feval: 77, algorithm: alg, ..Default::default() };
                let r = CDirect::new(move |_x: &[f64]| v, vec![(-1.0, 1.0); 3], opts).minimize().unwrap();
                assert_eq!(r.nfev, 77, "value {v} alg {alg:?}");
                assert_eq!(r.return_code, DirectReturnCode::MaxFevalExceeded);
            }
        }
    }

    #[test]
    fn test_neg_inf_becomes_minimum() {
        let opts = DirectOptions { max_feval: 60, algorithm: DirectAlgorithm::LocallyBiased, ..Default::default() };
        let r = CDirect::new(
            |x: &[f64]| if x[0] < -0.5 { f64::NEG_INFINITY } else { x[0] * x[0] },
            vec![(-1.0, 1.0)],
            opts,
        )
        .minimize()
        .unwrap();
        assert_eq!(r.fun, f64::NEG_INFINITY);
        assert!(r.x[0] < -0.5);
    }

    #[test]
    fn test_nan_region_is_treated_as_hidden_constraint() {
        let opts = DirectOptions { max_feval: 400, algorithm: DirectAlgorithm::LocallyBiased, ..Default::default() };
        let r = CDirect::new(
            |x: &[f64]| if x[0] > 0.3 { f64::NAN } else { (x[0] - 0.1).powi(2) + x[1] * x[1] },
            vec![(-1.0, 1.0); 2],
            opts,
        )
        .minimize()
        .unwrap();
        assert!(r.fun < 1e-3, "fun = {}", r.fun);
        assert!(r.x[0] <= 0.3);
    }

    #[test]
    fn test_fixed_dimension_bounds_accepted() {
        // lb == ub is allowed (C cdirect accepts it)
        for alg in [DirectAlgorithm::LocallyBiased, DirectAlgorithm::OriginalUnscaled] {
            let opts = DirectOptions { max_feval: 100, algorithm: alg, ..Default::default() };
            let r = CDirect::new(sphere, vec![(1.0, 1.0), (-1.0, 1.0)], opts).minimize().unwrap();
            assert_eq!(r.x[0], 1.0);
            assert_eq!(r.nfev, 100);
        }
    }

    #[test]
    fn test_non_finite_and_inverted_bounds_rejected() {
        for b in [(f64::NAN, 1.0), (0.0, f64::INFINITY), (f64::NEG_INFINITY, 1.0), (2.0, 1.0)] {
            let opts = DirectOptions { max_feval: 10, ..Default::default() };
            assert!(
                matches!(CDirect::new(sphere, vec![b], opts).minimize(), Err(DirectError::InvalidBounds { dim: 0 })),
                "{b:?}"
            );
        }
    }

    #[test]
    fn test_callback_receives_user_coordinates() {
        use std::sync::Mutex;
        for alg in [DirectAlgorithm::LocallyBiased, DirectAlgorithm::LocallyBiasedUnscaled] {
            let seen = Arc::new(Mutex::new(Vec::<f64>::new()));
            let s2 = Arc::clone(&seen);
            let opts = DirectOptions { max_feval: 60, algorithm: alg, ..Default::default() };
            CDirect::new(|x: &[f64]| (x[0] - 13.0).powi(2), vec![(10.0, 20.0)], opts)
                .with_callback(move |x, _f, _nfev, _nit| {
                    s2.lock().unwrap().push(x[0]);
                    false
                })
                .minimize()
                .unwrap();
            let v = seen.lock().unwrap();
            assert!(!v.is_empty());
            assert!(v.iter().all(|&x| (10.0..=20.0).contains(&x)), "{alg:?}: {v:?}");
        }
    }

    #[test]
    fn test_builder_seed_reaches_the_run() {
        let via_builder = crate::DirectBuilder::new(rosenbrock, vec![(-5.0, 5.0); 4])
            .algorithm(DirectAlgorithm::Randomized)
            .max_feval(600)
            .seed(7)
            .minimize()
            .unwrap();
        let opts = DirectOptions { max_feval: 600, algorithm: DirectAlgorithm::Randomized, seed: 7, ..Default::default() };
        let direct = CDirect::new(rosenbrock, vec![(-5.0, 5.0); 4], opts).minimize().unwrap();
        assert_eq!(via_builder.fun.to_bits(), direct.fun.to_bits());
        assert_eq!(via_builder.nfev, direct.nfev);
    }

    #[test]
    fn test_randomized_is_reproducible_and_seed_dependent() {
        let run = |seed: u64| {
            let opts = DirectOptions { max_feval: 600, algorithm: DirectAlgorithm::Randomized, seed, ..Default::default() };
            let r = CDirect::new(rosenbrock, vec![(-5.0, 5.0); 4], opts).minimize().unwrap();
            (r.fun.to_bits(), r.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        };
        assert_eq!(run(7), run(7));
        assert!((1..8u64).any(|s| run(s) != run(7)), "seed has no effect");
    }

    #[test]
    fn test_all_cdirect_variants() {
        // Verify all cdirect algorithm variants can run
        let variants = vec![
            DirectAlgorithm::Original,
            DirectAlgorithm::LocallyBiased,
            DirectAlgorithm::OriginalUnscaled,
            DirectAlgorithm::LocallyBiasedUnscaled,
        ];

        for alg in variants {
            let bounds = vec![(-5.0, 5.0); 2];
            let opts = DirectOptions {
                max_feval: 200,
                algorithm: alg,
                ..Default::default()
            };
            let optimizer = CDirect::new(sphere, bounds, opts);
            let result = optimizer.minimize().unwrap();
            assert!(result.success, "Algorithm {:?} failed", alg);
            assert!(result.fun < 1.0, "Algorithm {:?}: fun = {}", alg, result.fun);
        }
    }

    #[test]
    fn test_magic_eps_effect() {
        // Test with magic_eps = 1e-4 (Jones recommendation)
        let bounds = vec![(-5.0, 5.0); 2];
        let opts = DirectOptions {
            max_feval: 500,
            magic_eps: 1e-4,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let optimizer = CDirect::new(sphere, bounds, opts);
        let result = optimizer.minimize().unwrap();
        assert!(result.success);
        assert!(result.fun < 1e-2, "fun = {}", result.fun);
    }

    #[test]
    fn test_scaled_vs_unscaled_same_problem() {
        // On symmetric bounds [-5,5]^2, scaled and unscaled should give similar results
        let bounds = vec![(-5.0, 5.0); 2];

        let opts_scaled = DirectOptions {
            max_feval: 500,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };
        let r1 = CDirect::new(sphere, bounds.clone(), opts_scaled)
            .minimize()
            .unwrap();

        let opts_unscaled = DirectOptions {
            max_feval: 500,
            algorithm: DirectAlgorithm::LocallyBiasedUnscaled,
            ..Default::default()
        };
        let r2 = CDirect::new(sphere, bounds, opts_unscaled)
            .minimize()
            .unwrap();

        // Both should find a good solution
        assert!(r1.fun < 1e-2, "scaled fun = {}", r1.fun);
        assert!(r2.fun < 1e-2, "unscaled fun = {}", r2.fun);
    }
}
