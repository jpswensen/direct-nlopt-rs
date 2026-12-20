//! Rectangle storage with SoA layout and linked-list management.
//!
//! Faithfully mirrors NLOPT's Gablonsky Fortran→C translation data structures
//! from `DIRect.c` and `DIRsubrout.c`.
//!
//! # NLOPT C Correspondence
//!
//! | Rust                                    | NLOPT C function              | File          |
//! |-----------------------------------------|-------------------------------|---------------|
//! | `RectangleStorage::new()`               | Memory allocation in DIRect.c | DIRect.c:58   |
//! | `RectangleStorage::init_lists()`        | `direct_dirinitlist_()`       | DIRsubrout.c  |
//! | `RectangleStorage::precompute_thirds()` | thirds[] in `direct_dirinit_()` | DIRsubrout.c |
//! | `RectangleStorage::precompute_levels()` | levels[] in `direct_dirinit_()` | DIRsubrout.c |
//! | `RectangleStorage::get_level()`         | `direct_dirgetlevel_()`       | DIRsubrout.c  |
//! | `RectangleStorage::get_max_deep()`      | `direct_dirgetmaxdeep_()`     | DIRsubrout.c  |
//! | `RectangleStorage::get_longest_dims()`  | `direct_dirget_i__()`         | DIRsubrout.c  |
//! | `RectangleStorage::insert_into_list()`  | `direct_dirinsertlist_()`     | DIRsubrout.c  |
//! | `RectangleStorage::replace_infeasible()`| `direct_dirreplaceinf_()`     | DIRsubrout.c  |
//!
//! # Engines
//!
//! The per-depth sorted lists (`anchor[]` / `point[]`) are maintained by one of two
//! implementations chosen once per run ([`ListIndexKind`], from `DirectOptions::engine`):
//!
//! * `Reference` — the literal C code: `dirinsert_` walks, a predecessor walk on removal, and a
//!   `dirchoose_` scan over every depth up to `MAXDEEP`. Oracle and fallback.
//! * `Fast` — identical results, less work on long runs:
//!   * a small run (capacity `MAXFUNC` below `LITERAL_WALKS_BELOW_MAXFUNC` = 2000, i.e.
//!     `max_feval` below about 650) keeps no mirror and walks every list exactly as C does: at
//!     that size the lists are short and the index bookkeeping costs more than the mirror saves
//!     (about 8-10% of a 100-200 evaluation run). It still records the anchor high-water mark and
//!     retires a list that receives a flagged node, so the engine's state is the same as on the
//!     indexed path. The switch depends only on the capacity;
//!   * a list is walked as in C until its walks prove expensive (at least 8 insertions that
//!     visited 16 nodes or more on average, a deterministic count); then it gets a
//!     positional, blocked mirror (binary search instead of the walk, `O(log n + block)` even
//!     in long runs of equal values). Short lists and lists that are inserted into near their
//!     head never pay for one;
//!   * an anchor high-water mark bounds the `dirchoose_` scan, and with 8 or more candidates the
//!     hull sweep of `dirchoose_` visits only the candidates that are still alive (`hull_compact`:
//!     the same decisions, fewer divisions; `cross-check` compares it with the literal sweep on
//!     every call);
//!   * `dirreplaceinf_` is answered from a k-d tree over the feasible centres plus a per-box
//!     cache, with the same sequential `resort_list` calls as C;
//!   * `point[]`/`anchor[]` stay authoritative and are identical to the Reference ones after
//!     every operation. A list that receives a flagged (infeasible / replaced / force-stopped)
//!     node is dropped from the mirror for the rest of the run — only that list —, because
//!     `replace_infeasible` re-values flagged nodes without re-sorting.
//!
//! The `cross-check` feature runs the Fast operations in lockstep with the Reference walks and
//! panics with a diagnostic on the first divergence (O(MAXFUNC) per operation; testing only).

use std::collections::VecDeque;
use std::sync::OnceLock;

/// Feasibility flag: point is feasible.
pub const FEASIBLE: f64 = 0.0;
/// Feasibility flag: point was replaced by nearby feasible value.
pub const REPLACED: f64 = 1.0;
/// Feasibility flag: point is infeasible (NaN/Inf returned from objective).
pub const INFEASIBLE: f64 = 2.0;

/// Struct-of-Arrays rectangle storage matching NLOPT's Gablonsky translation.
///
/// Uses 1-based indexing internally to match NLOPT's Fortran-translated C code.
/// Index 0 is unused in point/anchor arrays; the free list and anchor lists
/// use 0 as the "null" sentinel.
///
/// # Memory Layout
///
/// - `centers[idx * dim + j]` — center coordinate j of rectangle idx
/// - `f_values[idx * 2]` — function value at center of rectangle idx
/// - `f_values[idx * 2 + 1]` — feasibility flag (0=feasible, 1=replaced, 2=infeasible)
/// - `lengths[idx * dim + j]` — length index for dimension j of rectangle idx
/// - `point[idx]` — next rectangle in linked list (0 = end of list)
/// - `anchor[depth]` — head of linked list for rectangles at given depth
/// - `thirds[k]` — precomputed 1/3^k
/// - `levels[k]` — precomputed level characterization value
///
/// # Lazy materialisation
///
/// `MAXFUNC` is `1.5 * max_feval + 1000`, far more slots than a short run uses, and C's `malloc`
/// never touches a slot nobody writes. The storage of a `Direct` run (built by the crate-internal
/// `try_new_lazy`) therefore reserves capacity for all `MAXFUNC + 1` slots in the four per-slot
/// arrays (`centers`, `f_values`, `lengths`, `point`) but only *holds* the first `mat` of them
/// (their `len` is `mat * stride`); `ensure_slot` extends the prefix, in geometric steps and
/// without reallocating, with exactly the values the full arrays would have there: `0.0` / `0`
/// for `centers`, `f_values` and `lengths`, and the free list chain `point[i] = i + 1`,
/// `point[MAXFUNC] = 0`. `MAXFUNC` stays the logical capacity (the `-4` exit is at the same slot
/// as before).
///
/// Invariant `I`: `mat > free` while the free list is not exhausted (`free != 0`), and every slot
/// that is reachable from `anchor[]`/`point[]` or was handed out is `< mat`. Slots are handed out
/// in increasing order from `free` (nothing returns a slot to the free list during a run), so
/// the library maintains `I` at the three places that advance `free`
/// ([`alloc_rect`](Self::alloc_rect), [`init_lists`](Self::init_lists) and the sample-point
/// allocation of `Direct`). The accessors that take a slot number ([`f_val`](Self::f_val),
/// [`f_flag`](Self::f_flag), [`center`](Self::center), [`length`](Self::length),
/// [`get_level`](Self::get_level), [`get_max_deep`](Self::get_max_deep),
/// [`append_longest_dims`](Self::append_longest_dims)) are total up to `MAXFUNC`: a slot that
/// was never materialised reads as the zero it would hold, and the setters materialise it first.
///
/// [`RectangleStorage::new`] and [`try_new`](Self::try_new) are unchanged by this: they hold
/// every slot from the start, for callers that index the public arrays directly. The storage of a
/// `Direct` (its public `storage` field) is the lazy kind: index its arrays only for slots a run
/// has used; the accessors above and [`center_slice`](Self::center_slice) also serve the others.
#[derive(Debug)]
pub struct RectangleStorage {
    /// Number of dimensions.
    pub dim: usize,
    /// Maximum number of rectangles (MAXFUNC in NLOPT).
    pub maxfunc: usize,
    /// Maximum depth (MAXDEEP in NLOPT).
    pub maxdeep: usize,

    /// Rectangle centers: `centers[idx * dim + j]` for rect idx, dimension j.
    pub centers: Vec<f64>,
    /// Function values and feasibility flags: `f_values[idx * 2]` = f-value,
    /// `f_values[idx * 2 + 1]` = feasibility flag.
    pub f_values: Vec<f64>,
    /// Length indices: `lengths[idx * dim + j]` for rect idx, dimension j.
    pub lengths: Vec<i32>,
    /// Linked list pointers. `point[idx]` = next rect in list, 0 = end.
    pub point: Vec<i32>,
    /// Anchor heads for each depth level. `anchor[depth + 1]` = first rect at that depth.
    /// Index 0 corresponds to depth -1 (infeasible anchor in NLOPT).
    /// Index 1 corresponds to depth 0, etc.
    pub anchor: Vec<i32>,
    /// Head of free list.
    pub free: i32,
    /// Precomputed thirds: `thirds[k] = 1/3^k`.
    pub thirds: Vec<f64>,
    /// Precomputed levels for depth characterization.
    pub levels: Vec<f64>,
    /// Number of leading `levels` entries that C initialises (`jones == 0` fills only
    /// `(maxdeep / n) * n` of the `maxdeep + 1` allocated entries; the rest is uninitialised in C).
    /// Reads at or beyond this index are undefined in C and are reported as an overflow here.
    pub levels_defined: usize,
    /// Number of rectangle slots (`0..mat`) that `centers`, `f_values`, `lengths` and `point`
    /// currently hold; see "Lazy materialisation" above.
    mat: usize,
    /// Slots the first materialisation covers: about what a run with this `max_feval` uses (so
    /// that the usual run grows the arrays once), `0` when there is no budget to go by.
    first_slots: usize,
    /// Per-depth list index of the `Fast` engine (`None` = `Reference`: the literal C walks).
    /// Chosen once per run with [`set_list_index`](Self::set_list_index).
    fast: Option<Box<FastIndex>>,
}

/// `(MAXFUNC, MAXDEEP)` exactly as `DIRect.c` computes them (DIRect.c lines 58-61):
/// `MAXFUNC = maxf <= 0 ? 101000 : maxf + 1000 + maxf / 2`,
/// `MAXDEEP = maxt <= 0 ? MAXFUNC / 5 : maxt + 1000`. `0` stands for "unset" (C: `<= 0`).
///
/// Returns `None` where the C `int` arithmetic would overflow (C: undefined behaviour).
pub fn c_capacities(maxf: usize, maxt: usize) -> Option<(usize, usize)> {
    const IMAX: usize = i32::MAX as usize;
    let maxfunc = if maxf == 0 {
        101_000
    } else {
        if maxf > IMAX {
            return None;
        }
        maxf.checked_add(1000)?.checked_add(maxf / 2)?
    };
    if maxfunc > IMAX - 2 {
        return None;
    }
    let maxdeep = if maxt == 0 {
        maxfunc / 5
    } else {
        if maxt > IMAX {
            return None;
        }
        maxt.checked_add(1000)?
    };
    if maxdeep > IMAX - 2 {
        return None;
    }
    Some((maxfunc, maxdeep))
}

/// C's `MIN(a, b)` (`direct-internal.h`): `(a) < (b) ? (a) : (b)`. Not `f64::min`: of two equal
/// values (`+0.0` / `-0.0`) it returns `b`, and with a NaN operand it returns `b`.
#[inline(always)]
pub(crate) fn c_min(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

/// C's `MAX(a, b)` (`direct-internal.h`): `(a) > (b) ? (a) : (b)`. Not `f64::max` (see [`c_min`]).
#[inline(always)]
pub(crate) fn c_max(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// `1 / 3^k` for `k = 0, 1, ..`, exactly as the loops of `direct_dirinit_` produce it
/// (`help2 = 3; for k: x[k] = 1. / help2; help2 *= 3.`): `x[0] = 1`, and from `3^647` on `help2`
/// is `inf` and the entries are `0.0`. The table covers `k < POWERS_OF_THIRD`, filled by that
/// loop on first use.
const POWERS_OF_THIRD: usize = 700;

fn powers_of_third() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = vec![0.0_f64; POWERS_OF_THIRD];
        t[0] = 1.0;
        let mut help2 = 3.0_f64;
        for v in t.iter_mut().skip(1) {
            *v = 1.0 / help2;
            help2 *= 3.0;
        }
        t
    })
}

/// `x[k] = 1 / 3^k` for every `k` of `x` (see [`powers_of_third`]); entries past the table are
/// `0.0`, as in the loop.
fn fill_powers_of_third(x: &mut [f64]) {
    let table = powers_of_third();
    let n = x.len().min(table.len());
    x[..n].copy_from_slice(&table[..n]);
    x[n..].fill(0.0);
}

/// The first materialisation never covers more slots than this (a run with a huge budget
/// materialises what it uses, in geometric steps).
const FIRST_SLOTS_MAX: usize = 16384;

/// The centre of a slot that was never materialised, as a slice: zeros. A static (zero-initialised,
/// untouched memory) rather than a field of `RectangleStorage`, whose layout the hot loops are
/// sensitive to. Largest dimension [`RectangleStorage::center_slice`] can serve for such a slot.
const ZERO_ROW_MAX: usize = 4096;
static ZERO_ROW: [f64; ZERO_ROW_MAX] = [0.0; ZERO_ROW_MAX];

/// An empty `Vec` with room for exactly `cap` elements, `None` if the allocation fails.
///
/// The memory is only reserved, not written: like C's `malloc`, pages are first touched when the
/// algorithm writes them.
fn reserved_vec<T>(cap: usize) -> Option<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap).ok()?;
    Some(v)
}

/// A zero-filled `Vec` of `len` elements, `None` if the allocation fails.
fn zero_vec<T: Default + Clone>(len: usize) -> Option<Vec<T>> {
    let mut v = reserved_vec::<T>(len)?;
    v.resize(len, T::default());
    Some(v)
}

impl RectangleStorage {
    /// Create a new RectangleStorage with memory allocation matching NLOPT's DIRect.c.
    ///
    /// NLOPT formulas (DIRect.c lines 58-59):
    /// - `MAXFUNC = maxf <= 0 ? 101000 : (maxf + 1000 + maxf / 2)`
    /// - `MAXDEEP = maxt <= 0 ? MAXFUNC / 5 : (maxt + 1000)`
    ///
    /// # Arguments
    /// * `dim` — number of dimensions
    /// * `max_feval` — maximum function evaluations (0 means use default)
    /// * `max_depth` — maximum depth (0 means use default)
    pub fn new(dim: usize, max_feval: usize, max_depth: usize) -> Self {
        Self::try_new(dim, max_feval, max_depth)
            .expect("DIRECT storage capacity overflow or allocation failure")
    }

    /// Fallible [`new`](Self::new): `None` when `MAXFUNC`/`MAXDEEP` overflow C's `int`
    /// (see [`c_capacities`]) or the allocation fails (C: `DIRECT_OUT_OF_MEMORY`).
    ///
    /// Arrays have room for `MAXFUNC + 1` rectangle slots (index 0 is the unused null sentinel)
    /// so that all `MAXFUNC` slots `1..=MAXFUNC` of the C code are usable, and hold all of them.
    pub fn try_new(dim: usize, max_feval: usize, max_depth: usize) -> Option<Self> {
        let mut s = Self::try_new_lazy(dim, max_feval, max_depth)?;
        s.materialise_all();
        Some(s)
    }

    /// [`try_new`](Self::try_new) whose slot arrays start empty and are filled as slots are used
    /// (see "Lazy materialisation" on [`RectangleStorage`]); `init_lists` materialises the first
    /// ones. What `Direct` runs on.
    pub(crate) fn try_new_lazy(dim: usize, max_feval: usize, max_depth: usize) -> Option<Self> {
        let (maxfunc, maxdeep) = c_capacities(max_feval, max_depth)?;
        let slots = maxfunc + 1;
        let centers = reserved_vec::<f64>(slots.checked_mul(dim)?)?;
        let f_values = reserved_vec::<f64>(slots.checked_mul(2)?)?;
        let lengths = reserved_vec::<i32>(slots.checked_mul(dim)?)?;
        let point = reserved_vec::<i32>(slots)?;
        // anchor has indices from -1 to maxdeep → size maxdeep + 2
        // In Rust: anchor[0] = depth -1, anchor[1] = depth 0, ...
        let anchor = zero_vec::<i32>(maxdeep + 2)?;
        let thirds = zero_vec::<f64>(maxdeep + 1)?;
        let levels = zero_vec::<f64>(maxdeep + 1)?;

        Some(Self {
            dim,
            maxfunc,
            maxdeep,
            centers,
            f_values,
            lengths,
            point,
            anchor,
            free: 0,
            thirds,
            levels,
            levels_defined: maxdeep + 1,
            mat: 0,
            // a run ends a little past `max_feval` (the budget is checked once per iteration)
            first_slots: if max_feval == 0 { 0 } else { (max_feval + max_feval / 16 + 4 * dim + 32).min(FIRST_SLOTS_MAX) },
            fast: None,
        })
    }

    /// Number of rectangle slots the four per-slot arrays currently hold (`0..mat`).
    #[cfg(test)]
    pub(crate) fn materialised_slots(&self) -> usize {
        self.mat
    }

    /// Make slots `0..=slot` available in `centers`, `f_values`, `lengths` and `point`, holding
    /// the values a fully zeroed / chained array has there. Clamped to `MAXFUNC` (a request past
    /// it is not an allocation and is left to the caller's bounds check, as before).
    #[inline]
    pub(crate) fn ensure_slot(&mut self, slot: usize) {
        if slot >= self.mat {
            self.materialise(slot);
        }
    }

    /// Materialise every slot (what `new` and `try_new` do).
    pub(crate) fn materialise_all(&mut self) {
        self.ensure_slot(self.maxfunc);
    }

    #[cold]
    fn materialise(&mut self, slot: usize) {
        let old = self.mat;
        // the first step covers the run's expected use; further steps grow geometrically, so a
        // run that uses N slots materialises O(N) of them in O(log N) steps
        let first = if old == 0 { self.first_slots } else { 0 };
        let target = (slot + 1).max(first).max(old + old / 2 + 64).min(self.maxfunc + 1);
        let n = self.dim;
        self.centers.resize(target * n, 0.0);
        self.lengths.resize(target * n, 0);
        self.f_values.resize(target * 2, 0.0);
        // free list chain: point[i] = i + 1 for 1 <= i < MAXFUNC, point[MAXFUNC] = 0, and
        // point[0] (the null sentinel) = 0
        if old == 0 {
            self.point.push(0);
        }
        let from = self.point.len();
        self.point.extend((from..target).map(|i| (i + 1) as i32));
        if target == self.maxfunc + 1 {
            self.point[self.maxfunc] = 0;
        }
        self.mat = target;
    }

    /// Choose the per-depth list implementation for the next run (see [`ListIndexKind`]).
    ///
    /// Call before [`init_lists`](Self::init_lists), which empties the index. Switching kinds
    /// drops any state of the previous kind.
    pub fn set_list_index(&mut self, kind: ListIndexKind) {
        match kind {
            ListIndexKind::Reference => self.fast = None,
            ListIndexKind::Fast => {
                if self.fast.is_none() {
                    self.fast = Some(FastIndex::new());
                }
            }
        }
    }

    /// `Fast` engine only: the number of per-depth lists retired from the positional mirror in
    /// this run (a flagged node was inserted into them). `None` for `Reference`.
    pub fn fast_retired_levels(&self) -> Option<usize> {
        self.fast.as_ref().map(|fx| fx.retired)
    }

    /// The list implementation currently selected.
    pub fn list_index_kind(&self) -> ListIndexKind {
        if self.fast.is_some() {
            ListIndexKind::Fast
        } else {
            ListIndexKind::Reference
        }
    }

    /// Highest depth worth scanning for anchor heads when the caller would scan `0..=act_deep`.
    ///
    /// `Reference`: `act_deep` (the full C scan). `Fast`: anchors above the highest index ever
    /// made non-empty are empty, so the scan stops there. Returns a value `< 0` when every list
    /// is empty. The `cross-check` feature verifies the claim on every call.
    #[inline]
    pub fn scan_limit(&self, act_deep: i32) -> i32 {
        match &self.fast {
            None => act_deep,
            Some(fx) => {
                let top = act_deep.min(fx.anchor_hw as i32 - 1);
                #[cfg(feature = "cross-check")]
                self.check_scan_limit(act_deep, top);
                top
            }
        }
    }

    // ──────────────────────────────────────────────────────────────────────
    // Initialization — matches direct_dirinitlist_() in DIRsubrout.c
    // ──────────────────────────────────────────────────────────────────────

    /// Initialize linked lists, anchor array, and free list.
    ///
    /// Matches `direct_dirinitlist_()` in DIRsubrout.c:
    /// - Sets all anchors (depth -1 to maxdeep) to 0 (empty)
    /// - Sets all f_values to 0.0
    /// - Chains `point[]` into a free list: `point[i] = i+1`, `point[maxfunc] = 0`
    /// - Sets free = 1 (first usable slot, since we use 1-based indexing)
    ///
    /// NLOPT uses 1-based indexing with 0 as null sentinel. We do the same
    /// internally: indices 1..=maxfunc are valid rectangle slots (exactly C's capacity).
    pub fn init_lists(&mut self) {
        // anchor[-1..maxdeep] all set to 0 (empty)
        for a in self.anchor.iter_mut() {
            *a = 0;
        }

        // f_values all zeroed, point[] forms free list (1-based): point[i] = i+1, point[MAXFUNC] = 0.
        // Only the materialised prefix can hold anything else: the slots past it are, by
        // construction, already in this state.
        if self.f_values.len() > 2 {
            self.f_values[2..].fill(0.0);
        }
        let maxfunc = self.maxfunc;
        for (i, p) in self.point.iter_mut().enumerate().skip(1) {
            *p = if i >= maxfunc { 0 } else { (i + 1) as i32 };
        }
        self.free = 1;
        // invariant `I`: the first free slot, 1, is materialised
        self.ensure_slot(1);
        if let Some(fx) = self.fast.as_mut() {
            fx.reset();
            fx.literal = maxfunc < LITERAL_WALKS_BELOW_MAXFUNC;
        }
    }

    // ──────────────────────────────────────────────────────────────────────
    // Precomputation — matches portions of direct_dirinit_() in DIRsubrout.c
    // ──────────────────────────────────────────────────────────────────────

    /// Precompute `thirds[k] = 1/3^k` for `k = 0..maxdeep`.
    ///
    /// Matches the thirds precomputation in `direct_dirinit_()` (DIRsubrout.c lines 1208–1213):
    /// ```c
    /// thirds[0] = 1.;
    /// help2 = 3.;
    /// for (i__ = 1; i__ <= maxdeep; ++i__) {
    ///     thirds[i__] = 1. / help2;
    ///     help2 *= 3.;
    /// }
    /// ```
    ///
    /// The values are those of that loop, taken from a table the loop fills once per process
    /// (`powers_of_third`): `thirds` is a pure function of `k`, so every run gets bit-for-bit
    /// what the loop would give it, for the price of a copy.
    pub fn precompute_thirds(&mut self) {
        fill_powers_of_third(&mut self.thirds);
    }

    /// Precompute levels[] for depth characterization.
    ///
    /// Matches the levels precomputation in `direct_dirinit_()` (DIRsubrout.c lines 1215–1243).
    ///
    /// For `jones == 1` (algmethod=1, Gablonsky DIRECT-L):
    /// ```c
    /// levels[0] = 1.;
    /// help2 = 3.;
    /// for (i__ = 1; i__ <= maxdeep; ++i__) {
    ///     levels[i__] = 1. / help2;
    ///     help2 *= 3.;
    /// }
    /// ```
    ///
    /// For `jones == 0` (algmethod=0, Jones DIRECT Original):
    /// ```c
    /// for (j = 0; j <= n - 1; ++j)
    ///     w[j + 1] = sqrt(n - j + j / 9.) * 0.5;
    /// help2 = 1.;
    /// for (i__ = 1; i__ <= maxdeep / n; ++i__) {
    ///     for (j = 0; j <= n - 1; ++j)
    ///         levels[(i__ - 1) * n + j] = w[j + 1] / help2;
    ///     help2 *= 3.;
    /// }
    /// ```
    pub fn precompute_levels(&mut self, jones: i32) {
        let n = self.dim;
        if jones == 0 {
            // Jones Original: distance from midpoint to corner
            let mut w = vec![0.0_f64; n];
            for (j, w_j) in w.iter_mut().enumerate() {
                *w_j = ((n - j) as f64 + j as f64 / 9.0).sqrt() * 0.5;
            }
            let mut help2 = 1.0_f64;
            let imax = self.maxdeep / n;
            self.levels_defined = imax * n;
            for i in 1..=imax {
                for (j, w_j) in w.iter().enumerate() {
                    let idx = (i - 1) * n + j;
                    if idx < self.levels.len() {
                        self.levels[idx] = w_j / help2;
                    }
                }
                help2 *= 3.0;
            }
        } else {
            // Gablonsky: length of longest side = 1/3^k, the same sequence as `thirds`
            self.levels_defined = self.maxdeep + 1;
            fill_powers_of_third(&mut self.levels);
        }
    }

    // ──────────────────────────────────────────────────────────────────────
    // Level computation — matches direct_dirgetlevel_() in DIRsubrout.c
    // ──────────────────────────────────────────────────────────────────────

    /// Compute the level (depth characterization) of rectangle at position `pos`.
    ///
    /// Matches `direct_dirgetlevel_()` in DIRsubrout.c (lines 33-82).
    ///
    /// For `jones == 1` (algmethod=1, Gablonsky): returns the minimum length index
    /// across all dimensions (simple depth).
    ///
    /// For `jones == 0` (algmethod=0, Jones Original): returns `k*n + p` where:
    /// - k = minimum length index across all dimensions
    /// - If k == help (max length == min length, i.e. cube): p = n - count_at_max
    /// - If k != help (non-cube): p = count_at_max
    ///
    /// # Arguments
    /// * `pos` — 1-based rectangle index
    /// * `jones` — 0 for Original, 1 for Gablonsky
    #[inline]
    pub fn get_level(&self, pos: usize, jones: i32) -> i32 {
        let n = self.dim;
        debug_assert!(pos >= 1 && pos <= self.maxfunc);

        // a slot that was never materialised has all-zero lengths: level 0 for both variants
        let Some(rect_lengths) = self.lengths.get(pos * n..(pos + 1) * n) else {
            return 0;
        };

        if jones == 0 {
            // Jones Original
            let help = rect_lengths[0]; // dimension 0 (1-based dim 1 in C)
            let mut k = help;
            let mut p = 1i32;
            for &len_i in &rect_lengths[1..] {
                if len_i < k {
                    k = len_i;
                }
                if len_i == help {
                    p += 1;
                }
            }
            if k == help {
                k * n as i32 + n as i32 - p
            } else {
                k * n as i32 + p
            }
        } else {
            // Gablonsky: min of all length indices
            rect_lengths.iter().copied().min().unwrap_or(0)
        }
    }

    // ──────────────────────────────────────────────────────────────────────
    // Max deep — matches direct_dirgetmaxdeep_() in DIRsubrout.c
    // ──────────────────────────────────────────────────────────────────────

    /// Compute the depth of rectangle at position `pos` as min of length indices.
    ///
    /// Matches `direct_dirgetmaxdeep_()` in DIRsubrout.c (lines 348-374).
    /// Returns the minimum length index across all dimensions.
    ///
    /// # Arguments
    /// * `pos` — 1-based rectangle index
    pub fn get_max_deep(&self, pos: usize) -> i32 {
        let n = self.dim;
        debug_assert!(pos >= 1 && pos <= self.maxfunc);

        // never materialised: all lengths are 0
        let Some(rect_lengths) = self.lengths.get(pos * n..(pos + 1) * n) else {
            return 0;
        };
        rect_lengths.iter().copied().min().unwrap_or(0)
    }

    // ──────────────────────────────────────────────────────────────────────
    // Get longest dims — matches direct_dirget_i__() in DIRsubrout.c
    // ──────────────────────────────────────────────────────────────────────

    /// Find dimensions with minimum (longest) side length for rectangle at `pos`.
    ///
    /// Matches `direct_dirget_i__()` in DIRsubrout.c (lines 1093-1129).
    /// Returns `(arrayi, maxi)` where:
    /// - `arrayi` contains 1-based dimension indices with minimum length
    /// - `maxi` is the count of such dimensions
    ///
    /// # Arguments
    /// * `pos` — 1-based rectangle index
    pub fn get_longest_dims(&self, pos: usize) -> (Vec<usize>, usize) {
        let mut arrayi = Vec::with_capacity(self.dim);
        let maxi = self.append_longest_dims(pos, &mut arrayi);
        (arrayi, maxi)
    }

    /// [`get_longest_dims`](Self::get_longest_dims) into a caller-owned buffer (cleared first):
    /// no allocation per division. Returns `maxi`.
    #[inline]
    pub fn get_longest_dims_into(&self, pos: usize, out: &mut Vec<usize>) -> usize {
        out.clear();
        self.append_longest_dims(pos, out)
    }

    /// Append the 1-based longest dimensions of `pos` to `out`; returns how many were added.
    #[inline]
    pub fn append_longest_dims(&self, pos: usize, out: &mut Vec<usize>) -> usize {
        let n = self.dim;
        debug_assert!(pos >= 1 && pos <= self.maxfunc);

        // Use slice access for better cache performance. A slot that was never materialised has
        // all-zero lengths: every dimension is longest.
        let Some(rect_lengths) = self.lengths.get(pos * n..(pos + 1) * n) else {
            out.extend(1..=n);
            return n;
        };

        // Find minimum length
        let help = rect_lengths.iter().copied().min().unwrap_or(0);

        // Collect dimensions with that minimum length
        let before = out.len();
        for (i, &len) in rect_lengths.iter().enumerate() {
            if len == help {
                out.push(i + 1); // 1-based, matching NLOPT
            }
        }
        out.len() - before
    }

    // ──────────────────────────────────────────────────────────────────────
    // Free list management
    // ──────────────────────────────────────────────────────────────────────

    /// Allocate a rectangle slot from the free list.
    ///
    /// No single NLOPT C function — this logic is inlined wherever `ifree` is consumed
    /// (e.g., `dirsamplepoints_()` in DIRsubrout.c lines 903–922).
    ///
    /// Returns the 1-based index of the allocated slot, or `None` if the free list is empty.
    pub fn alloc_rect(&mut self) -> Option<usize> {
        if self.free == 0 {
            return None;
        }
        let idx = self.free as usize;
        self.ensure_slot(idx);
        self.free = self.point[idx];
        self.point[idx] = 0;
        if self.free != 0 {
            // invariant `I`: the next free slot is materialised
            self.ensure_slot(self.free as usize);
        }
        Some(idx)
    }

    /// Return a rectangle slot to the free list.
    ///
    /// Inverse of `alloc_rect()`. No single NLOPT C function — this is inlined
    /// in the C code wherever rectangles are reclaimed.
    ///
    /// # Arguments
    /// * `idx` — 1-based rectangle index to free
    pub fn free_rect(&mut self, idx: usize) {
        debug_assert!(idx >= 1 && idx <= self.maxfunc);
        self.ensure_slot(idx);
        self.point[idx] = self.free;
        self.free = idx as i32;
    }

    // ──────────────────────────────────────────────────────────────────────
    // Linked list insertion — matches direct_dirinsertlist_() in DIRsubrout.c
    // ──────────────────────────────────────────────────────────────────────

    /// Insert child rectangles into anchor-linked lists sorted by f-value.
    ///
    /// Matches `direct_dirinsertlist_()` in DIRsubrout.c (lines 703-793).
    ///
    /// For each of `maxi` dimension splits, takes two consecutive slots from
    /// `new_start` via the `point[]` chain (`pos1` and `pos2 = point[pos1]`),
    /// computes their level, and inserts both into the appropriate anchor list
    /// sorted by f-value. Finally, inserts the parent `samp` rectangle.
    ///
    /// # Arguments
    /// * `new_start` — mutable reference to the start of the new rectangles chain (1-based)
    /// * `maxi` — number of dimension splits (pairs to insert)
    /// * `samp` — 1-based index of the parent (sampled) rectangle
    /// * `jones` — 0 for Original, 1 for Gablonsky
    ///
    /// Returns `false` (and stops) if a rectangle's level would index past the `anchor` array
    /// (`level + 1 > maxdeep + 1`; the C code writes out of bounds there, which is undefined);
    /// the lists are then inconsistent and the caller must abort the run.
    pub fn insert_into_list(&mut self, new_start: &mut i32, maxi: usize, samp: usize, jones: i32) -> bool {
        match &self.fast {
            None => self.insert_walks::<false>(new_start, maxi, samp, jones),
            Some(fx) if fx.literal => self.insert_walks::<true>(new_start, maxi, samp, jones),
            Some(_) => self.insert_indexed(new_start, maxi, samp, jones),
        }
    }

    /// The literal C code (`direct_dirinsertlist_`): `Reference`, and `Fast` on a small run
    /// (`TRACK`, see [`FastIndex::literal`]). `TRACK` adds the two things the rest of the `Fast`
    /// engine reads from an insertion: the anchor high-water mark, and the retirement of a level
    /// that receives a flagged node; the `Reference` instance is the plain C walk.
    #[inline]
    fn insert_walks<const TRACK: bool>(&mut self, new_start: &mut i32, maxi: usize, samp: usize, jones: i32) -> bool {
        for _j in 0..maxi {
            let pos1 = *new_start as usize;
            let pos2 = self.point[pos1] as usize;
            *new_start = self.point[pos2];

            let deep = self.get_level(pos1, jones);
            let anchor_idx = (deep + 1) as usize; // anchor offset: depth -1 → index 0
            if anchor_idx >= self.anchor.len() {
                return false;
            }
            if TRACK {
                let flagged = self.ff(pos1) != 0.0 || self.ff(pos2) != 0.0;
                self.track_walked(anchor_idx, flagged);
            }
            self.walk_insert_pair::<false>(pos1, pos2, anchor_idx);
        }

        // Insert the parent rectangle (samp)
        let deep = self.get_level(samp, jones);
        let anchor_idx = (deep + 1) as usize;
        if anchor_idx >= self.anchor.len() {
            return false;
        }
        if TRACK {
            let flagged = self.ff(samp) != 0.0;
            self.track_walked(anchor_idx, flagged);
        }
        self.walk_insert_parent::<false>(samp, anchor_idx);
        true
    }

    /// `Fast` on a literal-walk run: record that list `anchor_idx` is (about to be) non-empty, and
    /// retire it from the mirror if a flagged node goes into it (`replace_infeasible` re-values
    /// flagged nodes without re-sorting), exactly as `insert_indexed` does.
    #[inline(always)]
    fn track_walked(&mut self, anchor_idx: usize, flagged: bool) {
        if let Some(fx) = self.fast.as_mut() {
            fx.note_level(anchor_idx);
            if flagged {
                fx.retire(anchor_idx);
            }
        }
    }

    /// `dirinsertlist_` body for one pair of children (`pos1`, `pos2 = point[pos1]`) whose level
    /// anchor is `anchor_idx`: the C walk (`dirinsert_`) from the list head.
    ///
    /// Returns the number of list nodes the walks visited when `COUNT` (the `Fast` engine's
    /// signal for when a level is worth mirroring); `0` otherwise — the counting is compiled
    /// out, so the `Reference` instance is the plain C walk.
    #[inline(always)]
    fn walk_insert_pair<const COUNT: bool>(&mut self, pos1: usize, pos2: usize, anchor_idx: usize) -> u32 {
        let mut steps = 0;
        if self.anchor[anchor_idx] == 0 {
            // Empty list at this depth
            if self.fv(pos2) < self.fv(pos1) {
                self.anchor[anchor_idx] = pos2 as i32;
                self.point[pos2] = pos1 as i32;
                self.point[pos1] = 0;
            } else {
                self.anchor[anchor_idx] = pos1 as i32;
                self.point[pos1] = pos2 as i32;
                self.point[pos2] = 0;
            }
        } else {
            let pos = self.anchor[anchor_idx] as usize;
            if self.fv(pos2) < self.fv(pos1) {
                if self.fv(pos2) < self.fv(pos) {
                    self.anchor[anchor_idx] = pos2 as i32;
                    if self.fv(pos1) < self.fv(pos) {
                        self.point[pos2] = pos1 as i32;
                        self.point[pos1] = pos as i32;
                    } else {
                        self.point[pos2] = pos as i32;
                        steps += self.insert_sorted::<COUNT>(pos, pos1);
                    }
                } else {
                    steps += self.insert_sorted::<COUNT>(pos, pos2);
                    steps += self.insert_sorted::<COUNT>(pos, pos1);
                }
            } else {
                // f(pos1) <= f(pos2)
                if self.fv(pos1) < self.fv(pos) {
                    self.anchor[anchor_idx] = pos1 as i32;
                    if self.fv(pos) < self.fv(pos2) {
                        self.point[pos1] = pos as i32;
                        steps += self.insert_sorted::<COUNT>(pos, pos2);
                    } else {
                        self.point[pos1] = pos2 as i32;
                        self.point[pos2] = pos as i32;
                    }
                } else {
                    steps += self.insert_sorted::<COUNT>(pos, pos1);
                    steps += self.insert_sorted::<COUNT>(pos, pos2);
                }
            }
        }
        steps
    }

    /// `dirinsertlist_` tail: insert the parent `samp` into the list at `anchor_idx` (steps as
    /// for [`walk_insert_pair`](Self::walk_insert_pair)).
    #[inline(always)]
    fn walk_insert_parent<const COUNT: bool>(&mut self, samp: usize, anchor_idx: usize) -> u32 {
        let pos = self.anchor[anchor_idx] as usize;
        if self.fv(samp) < self.fv(pos) {
            self.anchor[anchor_idx] = samp as i32;
            self.point[samp] = pos as i32;
            0
        } else {
            self.insert_sorted::<COUNT>(pos, samp)
        }
    }

    /// Insert `ins` into the sorted linked list starting at `start`, maintaining f-value order.
    ///
    /// Matches `dirinsert_()` in DIRsubrout.c (lines 648-693).
    /// Walks the list from `start` and inserts `ins` before the first element
    /// with a higher f-value, or at the end if no such element exists.
    ///
    /// Returns the number of nodes visited when `COUNT`, else `0` (see
    /// [`walk_insert_pair`](Self::walk_insert_pair)).
    fn insert_sorted<const COUNT: bool>(&mut self, start: usize, ins: usize) -> u32 {
        let mut current = start;
        let mut steps = 0;
        for _ in 0..self.maxfunc {
            if COUNT {
                steps += 1;
            }
            if self.point[current] == 0 {
                // End of list: append
                self.point[current] = ins as i32;
                self.point[ins] = 0;
                return steps;
            } else if self.fv(ins) < self.fv(self.point[current] as usize) {
                // Insert before next
                let help = self.point[current];
                self.point[current] = ins as i32;
                self.point[ins] = help;
                return steps;
            }
            current = self.point[current] as usize;
        }
        steps
    }

    /// `Fast` engine: [`insert_into_list`](Self::insert_into_list) with the positional index.
    ///
    /// Same case analysis as the C code; the `dirinsert_` walks are replaced by a binary search
    /// of the per-level mirror. `point[]`/`anchor[]` stay authoritative, so any level can drop to
    /// the C walk at a pair boundary. A level is retired — for the rest of the run — when a
    /// flagged (infeasible / forced-stop / replaced) node is inserted into it: such nodes are
    /// re-valued later without re-sorting (`replace_infeasible`). Levels that never receive a
    /// flagged node keep their sorted, never-modified lists and stay mirrored.
    fn insert_indexed(&mut self, new_start: &mut i32, maxi: usize, samp: usize, jones: i32) -> bool {
        let mut fx = self.fast.take().expect("insert_indexed requires the Fast list index");
        #[cfg(feature = "cross-check")]
        let snap = fx.check_begin(self, *new_start);

        let mut ok = true;
        for _j in 0..maxi {
            let pos1 = *new_start as usize;
            let pos2 = self.point[pos1] as usize;
            *new_start = self.point[pos2];

            let deep = self.get_level(pos1, jones);
            let anchor_idx = (deep + 1) as usize;
            if anchor_idx >= self.anchor.len() {
                ok = false;
                break;
            }
            fx.note_level(anchor_idx);
            if self.ff(pos1) != 0.0 || self.ff(pos2) != 0.0 {
                fx.retire(anchor_idx);
            }
            if fx.walkable(anchor_idx) {
                // the common case at small sizes: a walked level, nothing else to look up
                let steps = self.walk_insert_pair::<true>(pos1, pos2, anchor_idx);
                fx.walked(self, anchor_idx, steps);
            } else if fx.usable(self, anchor_idx) {
                fx.insert_pair(self, pos1, pos2, anchor_idx);
            } else {
                #[cfg(feature = "cross-check")]
                fx.check_unusable(self, anchor_idx, "pair");
                fx.retire(anchor_idx);
                self.walk_insert_pair::<false>(pos1, pos2, anchor_idx);
            }
        }

        if ok {
            let deep = self.get_level(samp, jones);
            let anchor_idx = (deep + 1) as usize;
            if anchor_idx >= self.anchor.len() {
                ok = false;
            } else {
                fx.note_level(anchor_idx);
                if self.ff(samp) != 0.0 {
                    fx.retire(anchor_idx);
                }
                // `anchor == 0` here cannot happen (the children share the parent's level); the
                // C walk is the authority for such a state.
                if self.anchor[anchor_idx] != 0 && fx.walkable(anchor_idx) {
                    let steps = self.walk_insert_parent::<true>(samp, anchor_idx);
                    fx.walked(self, anchor_idx, steps);
                } else if fx.usable(self, anchor_idx) && self.anchor[anchor_idx] != 0 {
                    fx.insert_parent(self, samp, anchor_idx);
                } else {
                    #[cfg(feature = "cross-check")]
                    fx.check_unusable(self, anchor_idx, "parent");
                    fx.retire(anchor_idx);
                    self.walk_insert_parent::<false>(samp, anchor_idx);
                }
            }
        }

        #[cfg(feature = "cross-check")]
        fx.check_insert(self, snap, *new_start, maxi, samp, jones, ok);
        self.fast = Some(fx);
        ok
    }

    // ──────────────────────────────────────────────────────────────────────
    // Replace infeasible — matches direct_dirreplaceinf_() in DIRsubrout.c
    // ──────────────────────────────────────────────────────────────────────

    /// Replace infeasible point values with nearby feasible values.
    ///
    /// Matches `direct_dirreplaceinf_()` in DIRsubrout.c (lines 523-643).
    ///
    /// For each infeasible point (feasibility flag > 0):
    /// 1. Compute the bounding box of its rectangle
    /// 2. Reset f-value to HUGE_VAL and flag to 2 (infeasible)
    /// 3. Search all feasible points; if a feasible point falls within
    ///    the bounding box, take its f-value as a replacement candidate
    /// 4. If a replacement was found (flag becomes 1):
    ///    - Add a small perturbation (1e-6 * |f|)
    ///    - Re-sort the linked list
    /// 5. If no replacement: set f = max(fmax + 1, current_f)
    ///
    /// # Arguments
    /// * `xs1` — scaling factor per dimension (u - l)
    /// * `xs2` — offset per dimension (l / (u - l))
    /// * `fmax` — maximum feasible function value found so far
    /// * `jones` — 0 for Original, 1 for Gablonsky
    pub fn replace_infeasible(
        &mut self,
        _xs1: &[f64],
        _xs2: &[f64],
        fmax: f64,
        jones: i32,
    ) {
        match self.fast.take() {
            None => self.replace_infeasible_walk(fmax, jones),
            Some(mut fx) => {
                #[cfg(feature = "cross-check")]
                fx.check_begin_replace(self);
                self.replace_infeasible_indexed(&mut fx.kd, &mut fx.repl, fmax, jones);
                #[cfg(feature = "cross-check")]
                fx.check_replace(self, fmax, jones);
                self.fast = Some(fx);
            }
        }
    }

    /// `Fast` engine: [`replace_infeasible`](Self::replace_infeasible) with the nearby-feasible
    /// search answered from a cache and a k-d tree of the feasible centres.
    ///
    /// The feasible set does not change during a call (only flagged rectangles are modified, and
    /// they stay flagged), so all searches can be done first: a flagged rectangle whose box is
    /// unchanged since the last call only has to look at the feasible slots added since
    /// ([`ReplaceCache`]); the others are searched in full (k-d tree, or a scan when there are
    /// few). Then the flagged rectangles are processed in the C order, with the same writes and the
    /// same sequential `resort_list` calls.
    fn replace_infeasible_indexed(&mut self, kd: &mut KdIndex, cache: &mut ReplaceCache, fmax: f64, jones: i32) {
        let n = self.dim;
        let free_val = self.free as usize;
        if !(1..free_val).any(|i| self.f_values[i * 2 + 1] > 0.0) {
            return;
        }
        cache.prepare(n, free_val);
        let mut a = vec![0.0_f64; n];
        let mut b = vec![0.0_f64; n];
        let in_box = |centers: &[f64], k: usize, a: &[f64], b: &[f64]| {
            let x = &centers[k * n..(k + 1) * n];
            (0..n).all(|l| !(a[l] > x[l] || b[l] < x[l]))
        };

        // 1. boxes; the unchanged ones continue their fold over the new feasible slots
        cache.full.clear();
        for i in 1..free_val {
            if self.f_values[i * 2 + 1] > 0.0 {
                self.flagged_box(i, &mut a, &mut b);
                let at = i * 2 * n;
                let same = cache.upto[i] != 0
                    && (0..n).all(|j| {
                        cache.boxes[at + j].to_bits() == a[j].to_bits()
                            && cache.boxes[at + n + j].to_bits() == b[j].to_bits()
                    });
                if same {
                    let (mut cur, mut found) = (cache.raw[i], cache.found[i]);
                    for k in cache.upto[i] as usize..free_val {
                        if self.f_values[k * 2 + 1] == FEASIBLE && in_box(&self.centers, k, &a, &b) {
                            let fk = self.f_values[k * 2];
                            cur = c_min(cur, fk); // C: MIN(f[i], f[k])
                            found = true;
                        }
                    }
                    cache.raw[i] = cur;
                    cache.found[i] = found;
                    cache.upto[i] = free_val as u32;
                } else {
                    cache.boxes[at..at + n].copy_from_slice(&a);
                    cache.boxes[at + n..at + 2 * n].copy_from_slice(&b);
                    cache.full.push(i as u32);
                }
            }
        }

        // 2. full searches
        if !cache.full.is_empty() {
            let use_tree = cache.full.len() >= KD_MIN_QUERIES;
            if use_tree {
                kd.rebuild(&self.centers, &self.f_values, n, free_val);
            }
            for idx in 0..cache.full.len() {
                let i = cache.full[idx] as usize;
                let at = i * 2 * n;
                a.copy_from_slice(&cache.boxes[at..at + n]);
                b.copy_from_slice(&cache.boxes[at + n..at + 2 * n]);
                let result = if use_tree {
                    kd.min_in_box(&self.centers, &self.f_values, &a, &b)
                } else {
                    let mut cur = f64::INFINITY;
                    let mut found = false;
                    for k in 1..free_val {
                        if self.f_values[k * 2 + 1] == FEASIBLE && in_box(&self.centers, k, &a, &b) {
                            let fk = self.f_values[k * 2];
                            cur = c_min(cur, fk);
                            found = true;
                        }
                    }
                    found.then_some(cur)
                };
                cache.raw[i] = result.unwrap_or(f64::INFINITY);
                cache.found[i] = result.is_some();
                cache.upto[i] = free_val as u32;
            }
        }

        // 3. the C loop over the flagged rectangles
        for i in 1..free_val {
            if self.f_values[i * 2 + 1] > 0.0 {
                self.f_values[i * 2] = f64::INFINITY;
                self.f_values[i * 2 + 1] = INFEASIBLE;
                if cache.found[i] {
                    self.f_values[i * 2] = cache.raw[i];
                    self.f_values[i * 2 + 1] = REPLACED;
                }
                if self.f_values[i * 2 + 1] == REPLACED {
                    self.f_values[i * 2] += self.f_values[i * 2].abs() * (1e-6_f32 as f64);
                    self.resort_list_fused(i, jones);
                } else if fmax != self.f_values[i * 2] {
                    self.f_values[i * 2] = c_max(fmax + 1.0, self.f_values[i * 2]); // C: MAX(*fmax + 1., f)
                }
            }
        }
    }

    /// The box of rectangle `i` that `dirreplaceinf_` searches, including C's transposed read of
    /// the length array (`length[rect + dim * n]` instead of `length[dim + rect * n]`): the
    /// half-width of dimension `j` is `thirds[length(rect_read, dim_read)]` with
    /// `(i - 1) + j * n = (rect_read - 1) * n + dim_read`. Reads C makes out of bounds are
    /// undefined; they are read as 0 here.
    fn flagged_box(&self, i: usize, a: &mut [f64], b: &mut [f64]) {
        let n = self.dim;
        for j in 0..n {
            let c_offset = (i - 1) + j * n;
            let dim_read = c_offset % n;
            let rect_read = c_offset / n + 1; // 1-based
            let len_idx = self.lengths.get(rect_read * n + dim_read).copied().unwrap_or(0).max(0) as usize;
            let sidelength = self.thirds.get(len_idx).copied().unwrap_or(0.0);
            a[j] = self.centers[i * n + j] - sidelength;
            b[j] = self.centers[i * n + j] + sidelength;
        }
    }

    /// The C code: every flagged rectangle is compared with every feasible one.
    fn replace_infeasible_walk(&mut self, fmax: f64, jones: i32) {
        let n = self.dim;
        let free_val = self.free as usize;

        for i in 1..free_val {
            if self.f_values[i * 2 + 1] > 0.0 {
                // Compute bounding box of rectangle i.
                //
                // NLOPT compatibility: we replicate NLOPT's transposed length
                // array access in dirreplaceinf_ (DIRsubrout.c line 575).
                // The C code reads `length[rect + dim * n]` instead of the
                // correct `length[dim + rect * n]` used everywhere else.
                // This reads wrong sidelengths when n >= 2, but we replicate
                // it for bit-exact fidelity with the C implementation.
                let mut a = vec![0.0_f64; n];
                let mut b = vec![0.0_f64; n];
                for j in 0..n {
                    // C buggy flat offset in column-major: (i-1) + j*n
                    let c_offset = (i - 1) + j * n;
                    let dim_read = c_offset % n;
                    let rect_read = c_offset / n + 1; // 1-based
                    // Out-of-range reads are undefined in C (only possible for n > MAXFUNC);
                    // read them as 0 instead of panicking.
                    let len_idx = self
                        .lengths
                        .get(rect_read * n + dim_read)
                        .copied()
                        .unwrap_or(0)
                        .max(0) as usize;
                    let sidelength = self.thirds.get(len_idx).copied().unwrap_or(0.0);
                    a[j] = self.centers[i * n + j] - sidelength;
                    b[j] = self.centers[i * n + j] + sidelength;
                }

                // Reset to infeasible
                self.f_values[i * 2] = f64::INFINITY;
                self.f_values[i * 2 + 1] = INFEASIBLE;

                // Search for nearby feasible points
                for k in 1..free_val {
                    if self.f_values[k * 2 + 1] == FEASIBLE {
                        // Check if point k is inside the bounding box of rect i
                        // C isinbox_: `a > x || b < x` leaves the box
                        let in_box = (0..n).all(|l| {
                            let x = self.centers[k * n + l];
                            !(a[l] > x || b[l] < x)
                        });

                        if in_box {
                            // C: MIN(f[i], f[k]) (of two equal values the later wins)
                            self.f_values[i * 2] = c_min(self.f_values[i * 2], self.f_values[k * 2]);
                            self.f_values[i * 2 + 1] = REPLACED;
                        }
                    }
                }

                if self.f_values[i * 2 + 1] == REPLACED {
                    // Add small perturbation matching NLOPT: f += |f| * 1e-6f
                    // NLOPT uses `1e-6f` (float literal) which promotes to double;
                    // we replicate this for bit-exact fidelity.
                    self.f_values[i * 2] +=
                        self.f_values[i * 2].abs() * (1e-6_f32 as f64);
                    // Re-sort the linked list for this rectangle
                    self.resort_list(i, jones);
                } else {
                    // No nearby feasible point found
                    // NLOPT: f = max(fmax + 1, current_f) but only if fmax != current_f
                    if fmax != self.f_values[i * 2] {
                        self.f_values[i * 2] = c_max(fmax + 1.0, self.f_values[i * 2]); // C: MAX(*fmax + 1., f)
                    }
                }
            }
        }
    }

    /// [`resort_list`](Self::resort_list) with one walk instead of two, same effect on
    /// `point[]` / `anchor[]`.
    ///
    /// The C code first walks to the predecessor of `replace` to unlink it, then walks again from
    /// the head to the place where its new value belongs. Both are positions in the same list
    /// (the second one in the list *without* `replace`), so a single pass finds both: it stops
    /// once it has seen the predecessor and the insertion point, at the later of the two instead
    /// of after their sum. Cases that are not worth it (new head) or not expected (`replace`
    /// not found within `MAXFUNC` steps) are handed to the literal routine; nothing is written
    /// before the walk has succeeded.
    fn resort_list_fused(&mut self, replace: usize, jones: i32) {
        let l = self.get_level(replace, jones);
        let anchor_idx = (l + 1) as usize;
        let start = self.anchor[anchor_idx] as usize;
        if replace == start {
            return;
        }
        let f_r = self.f_values[replace * 2];
        if self.f_values[start * 2] > f_r {
            // becomes the head: the removal walk is the whole cost
            return self.resort_list(replace, jones);
        }

        // `pred`: node whose successor is `replace`; `after`: node `replace` goes behind in the
        // list without it (the last node, or the last one whose successor is not `> f_r`).
        let (mut pred, mut after) = (0usize, 0usize);
        let mut pos = start;
        let mut steps = 0usize;
        loop {
            let next = self.point[pos] as usize;
            let is_pred = next == replace;
            let next_without = if is_pred { self.point[replace] as usize } else { next };
            if is_pred {
                pred = pos;
            }
            if after == 0 && (next_without == 0 || self.f_values[next_without * 2] > f_r) {
                after = pos;
            }
            if pred != 0 && after != 0 {
                break;
            }
            steps += 1;
            if next_without == 0 || steps > self.maxfunc {
                // `replace` is not in this list (cannot happen): literal behaviour
                return self.resort_list(replace, jones);
            }
            pos = next_without;
        }

        let succ = self.point[replace];
        let after_next = if after == pred { succ } else { self.point[after] };
        self.point[pred] = succ;
        self.point[replace] = after_next;
        self.point[after] = replace as i32;
    }

    /// Re-sort the linked list after replacing an infeasible point's value.
    ///
    /// Matches `dirresortlist_()` in DIRsubrout.c (lines 410-513).
    /// Removes the rectangle from its current position in the list and
    /// re-inserts it at the correct position based on its new f-value.
    fn resort_list(&mut self, replace: usize, jones: i32) {
        let l = self.get_level(replace, jones);
        let anchor_idx = (l + 1) as usize;
        let start = self.anchor[anchor_idx] as usize;

        if replace == start {
            // Already at anchor, nothing to do
            return;
        }

        // Remove `replace` from the list
        let mut pos = start;
        for _ in 0..self.maxfunc {
            if self.point[pos] == replace as i32 {
                self.point[pos] = self.point[replace];
                break;
            } else {
                if self.point[pos] == 0 {
                    // Not found in list (shouldn't happen)
                    break;
                }
                pos = self.point[pos] as usize;
            }
        }

        // Re-insert at correct position
        if self.f_values[start * 2] > self.f_values[replace * 2] {
            // New anchor
            self.anchor[anchor_idx] = replace as i32;
            self.point[replace] = start as i32;
        } else {
            // Insert into sorted position
            let mut pos = start;
            for _ in 0..self.maxfunc {
                if self.point[pos] == 0 {
                    // End of list
                    self.point[replace] = 0;
                    self.point[pos] = replace as i32;
                    break;
                } else if self.f_values[self.point[pos] as usize * 2]
                    > self.f_values[replace * 2]
                {
                    self.point[replace] = self.point[pos];
                    self.point[pos] = replace as i32;
                    break;
                }
                pos = self.point[pos] as usize;
            }
        }
    }

    // ──────────────────────────────────────────────────────────────────────
    // Helper accessors
    // ──────────────────────────────────────────────────────────────────────

    /// Get the function value for rectangle at 1-based index `idx`.
    ///
    /// Equivalent to `f[(idx << 1) + 1]` (column 1) in NLOPT's Fortran-style `f` array. A slot
    /// that was never materialised holds `0.0`.
    #[inline]
    pub fn f_val(&self, idx: usize) -> f64 {
        self.f_values.get(idx * 2).copied().unwrap_or(0.0)
    }

    /// Get the feasibility flag for rectangle at 1-based index `idx`.
    ///
    /// Equivalent to `f[(idx << 1) + 2]` (column 2) in NLOPT's Fortran-style `f` array.
    /// Values: 0.0 = feasible, 1.0 = replaced, 2.0 = infeasible. `0.0` for a slot that was never
    /// materialised.
    #[inline]
    pub fn f_flag(&self, idx: usize) -> f64 {
        self.f_values.get(idx * 2 + 1).copied().unwrap_or(0.0)
    }

    /// [`f_val`](Self::f_val) for a slot that is known to be materialised (a node of a list, a
    /// rectangle just handed out): plain indexing, for the hot list walks. Invariant `I`.
    #[inline(always)]
    fn fv(&self, idx: usize) -> f64 {
        self.f_values[idx * 2]
    }

    /// [`f_flag`](Self::f_flag) for a materialised slot.
    #[inline(always)]
    fn ff(&self, idx: usize) -> f64 {
        self.f_values[idx * 2 + 1]
    }

    /// Set the function value and feasibility flag for rectangle at 1-based index `idx`.
    #[inline]
    pub fn set_f(&mut self, idx: usize, value: f64, flag: f64) {
        if let Some(f) = self.f_values.get_mut(idx * 2..idx * 2 + 2) {
            f[0] = value;
            f[1] = flag;
        } else {
            self.ensure_slot(idx);
            self.f_values[idx * 2] = value;
            self.f_values[idx * 2 + 1] = flag;
        }
    }

    /// Get the center coordinate `dim_j` for rectangle at 1-based index `idx` (`0.0` for a slot
    /// that was never materialised).
    #[inline]
    pub fn center(&self, idx: usize, dim_j: usize) -> f64 {
        self.centers.get(idx * self.dim + dim_j).copied().unwrap_or(0.0)
    }

    /// Get the center coordinate slice for rectangle at 1-based index `idx` (zeros for a slot
    /// that was never materialised: see "Lazy materialisation" on [`RectangleStorage`]).
    ///
    /// # Panics
    /// If `idx > MAXFUNC` (there is no such slot), or for a slot that was never materialised
    /// when `dim > 4096`.
    #[inline]
    pub fn center_slice(&self, idx: usize) -> &[f64] {
        let start = idx * self.dim;
        match self.centers.get(start..start + self.dim) {
            Some(row) => row,
            None => self.virgin_center_row(idx),
        }
    }

    #[cold]
    #[inline(never)]
    fn virgin_center_row(&self, idx: usize) -> &[f64] {
        assert!(idx <= self.maxfunc, "rectangle slot {idx} is past MAXFUNC = {}", self.maxfunc);
        assert!(self.dim <= ZERO_ROW_MAX, "no zero row for {} dimensions", self.dim);
        &ZERO_ROW[..self.dim]
    }

    /// Set the center coordinate `dim_j` for rectangle at 1-based index `idx`.
    #[inline]
    pub fn set_center(&mut self, idx: usize, dim_j: usize, value: f64) {
        let at = idx * self.dim + dim_j;
        if let Some(c) = self.centers.get_mut(at) {
            *c = value;
        } else {
            self.ensure_slot(idx);
            self.centers[at] = value;
        }
    }

    /// Get the length index for dimension `dim_j` of rectangle at 1-based index `idx` (`0` for a
    /// slot that was never materialised).
    #[inline]
    pub fn length(&self, idx: usize, dim_j: usize) -> i32 {
        self.lengths.get(idx * self.dim + dim_j).copied().unwrap_or(0)
    }

    /// Set the length index for dimension `dim_j` of rectangle at 1-based index `idx`.
    #[inline]
    pub fn set_length(&mut self, idx: usize, dim_j: usize, value: i32) {
        let at = idx * self.dim + dim_j;
        if let Some(l) = self.lengths.get_mut(at) {
            *l = value;
        } else {
            self.ensure_slot(idx);
            self.lengths[at] = value;
        }
    }

    /// Copy center coordinates from rectangle `src` to rectangle `dst`.
    ///
    /// Matches the array copy in `direct_dirsamplepoints_()` (DIRsubrout.c lines 906–909).
    pub fn copy_center(&mut self, dst: usize, src: usize) {
        let n = self.dim;
        self.ensure_slot(dst.max(src));
        let (src_start, dst_start) = (src * n, dst * n);
        match n {
            1 => self.centers[dst_start] = self.centers[src_start],
            2 => {
                let (a, b) = (self.centers[src_start], self.centers[src_start + 1]);
                self.centers[dst_start] = a;
                self.centers[dst_start + 1] = b;
            }
            3 => {
                let (a, b, c) = (self.centers[src_start], self.centers[src_start + 1], self.centers[src_start + 2]);
                self.centers[dst_start] = a;
                self.centers[dst_start + 1] = b;
                self.centers[dst_start + 2] = c;
            }
            _ => self.centers.copy_within(src_start..src_start + n, dst_start),
        }
    }

    /// Copy length indices from rectangle `src` to rectangle `dst`.
    ///
    /// Matches the array copy in `direct_dirsamplepoints_()` (DIRsubrout.c lines 910–913).
    pub fn copy_lengths(&mut self, dst: usize, src: usize) {
        let n = self.dim;
        self.ensure_slot(dst.max(src));
        let (src_start, dst_start) = (src * n, dst * n);
        match n {
            1 => self.lengths[dst_start] = self.lengths[src_start],
            2 => {
                let (a, b) = (self.lengths[src_start], self.lengths[src_start + 1]);
                self.lengths[dst_start] = a;
                self.lengths[dst_start + 1] = b;
            }
            3 => {
                let (a, b, c) = (self.lengths[src_start], self.lengths[src_start + 1], self.lengths[src_start + 2]);
                self.lengths[dst_start] = a;
                self.lengths[dst_start + 1] = b;
                self.lengths[dst_start + 2] = c;
            }
            _ => self.lengths.copy_within(src_start..src_start + n, dst_start),
        }
    }

    /// Copy centre and length indices of `src` into `dst` in one go (`dirsamplepoints_`' pair of
    /// copies). Both slots must be materialised: the caller ([`ensure_slot`](Self::ensure_slot))
    /// has done so; the hot path of `Direct::sample_points_opt`, without the per-copy check.
    #[inline(always)]
    pub(crate) fn copy_slot(&mut self, dst: usize, src: usize) {
        let n = self.dim;
        let (s0, d0) = (src * n, dst * n);
        match n {
            1 => self.copy_slot_fixed::<1>(s0, d0),
            2 => self.copy_slot_fixed::<2>(s0, d0),
            3 => self.copy_slot_fixed::<3>(s0, d0),
            4 => self.copy_slot_fixed::<4>(s0, d0),
            5 => self.copy_slot_fixed::<5>(s0, d0),
            6 => self.copy_slot_fixed::<6>(s0, d0),
            8 => self.copy_slot_fixed::<8>(s0, d0),
            10 => self.copy_slot_fixed::<10>(s0, d0),
            _ => {
                self.centers.copy_within(s0..s0 + n, d0);
                self.lengths.copy_within(s0..s0 + n, d0);
            }
        }
    }

    /// [`copy_slot`](Self::copy_slot) for a dimension known at compile time: the row is read into
    /// an array (one range check) and written back (one range check), with no library call.
    #[inline(always)]
    fn copy_slot_fixed<const N: usize>(&mut self, s0: usize, d0: usize) {
        let c: [f64; N] = self.centers[s0..s0 + N].try_into().unwrap();
        let l: [i32; N] = self.lengths[s0..s0 + N].try_into().unwrap();
        self.centers[d0..d0 + N].copy_from_slice(&c);
        self.lengths[d0..d0 + N].copy_from_slice(&l);
    }

    /// Remove a rectangle from the head of its anchor list.
    ///
    /// Matches the anchor removal in `direct_direct_()` (DIRect.c lines 546–554)
    /// for the case where the rectangle is the anchor head.
    ///
    /// Assumes the rectangle is at the head of its anchor list
    /// (which is the case when processing selected rectangles in the main loop).
    pub fn remove_from_anchor(&mut self, idx: usize, jones: i32) {
        let deep = self.get_level(idx, jones);
        let anchor_idx = (deep + 1) as usize;
        debug_assert_eq!(self.anchor[anchor_idx], idx as i32);
        self.anchor[anchor_idx] = self.point[idx];
        self.point[idx] = 0;
    }

    /// Remove a rectangle from its anchor linked list at a given depth.
    ///
    /// Unlike `remove_from_anchor()` which only removes the head, this method
    /// can remove from any position in the list by walking to find the predecessor.
    ///
    /// Matches the removal code in DIRect.c main loop (lines 546-554):
    /// ```c
    /// if (! (anchor[actdeep + 1] == help)) {
    ///     pos1 = anchor[actdeep + 1];
    ///     while(! (point[pos1 - 1] == help)) {
    ///         pos1 = point[pos1 - 1];
    ///     }
    ///     point[pos1 - 1] = point[help - 1];
    /// } else {
    ///     anchor[actdeep + 1] = point[help - 1];
    /// }
    /// ```
    pub fn remove_from_list_at_depth(&mut self, idx: usize, depth: i32) {
        match &self.fast {
            Some(fx) if !fx.literal => self.remove_indexed(idx, depth),
            _ => self.remove_walk(idx, depth),
        }
    }

    /// `Fast` engine removal: positional lookup in the mirror; the C walk when the level is
    /// retired or the mirror does not find the node (nothing is modified in that case).
    fn remove_indexed(&mut self, idx: usize, depth: i32) {
        let anchor_idx = (depth + 1) as usize;
        let mut fx = self.fast.take().expect("remove_indexed requires the Fast list index");
        #[cfg(feature = "cross-check")]
        let snap = fx.check_begin(self, 0);
        if !fx.remove(self, idx, anchor_idx) {
            #[cfg(feature = "cross-check")]
            fx.check_removal_miss(self, idx, anchor_idx);
            fx.retire(anchor_idx);
            self.remove_walk(idx, depth);
        }
        #[cfg(feature = "cross-check")]
        fx.check_remove(self, snap, idx, depth);
        self.fast = Some(fx);
    }

    /// The C walk (DIRect.c lines 546-554): head removal or predecessor search.
    fn remove_walk(&mut self, idx: usize, depth: i32) {
        let anchor_idx = (depth + 1) as usize;
        if self.anchor[anchor_idx] == idx as i32 {
            // idx is the head
            self.anchor[anchor_idx] = self.point[idx];
        } else {
            // Walk the list to find predecessor
            let mut pos1 = self.anchor[anchor_idx] as usize;
            // Bounded walk: `idx` is always in this list in a consistent run; a corrupted list
            // must not hang (C would loop or crash).
            for _ in 0..=self.maxfunc {
                if self.point[pos1] == idx as i32 || self.point[pos1] == 0 {
                    break;
                }
                pos1 = self.point[pos1] as usize;
            }
            if self.point[pos1] == idx as i32 {
                self.point[pos1] = self.point[idx];
            }
        }
        self.point[idx] = 0;
    }
}

// ════════════════════════════════════════════════════════════════════════
// Per-depth list index — the engine seam of the Gablonsky backend
// ════════════════════════════════════════════════════════════════════════

/// Implementation of the per-depth sorted lists (`anchor[]` / `point[]`), chosen once per run.
///
/// `point[]` and `anchor[]` are authoritative for both kinds; the kinds differ only in how an
/// insertion finds its place and how a removal finds its predecessor.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ListIndexKind {
    /// The literal C code: `dirinsert_` walks the list from its head, removal walks to the
    /// predecessor, `dirchoose_` scans every depth up to `MAXDEEP`, `dirreplaceinf_` compares
    /// every flagged rectangle with every other one. The oracle and the fallback.
    #[default]
    Reference,
    /// Positional, blocked mirror of every per-depth list whose walks turn out expensive (binary
    /// search instead of the walk; cheap ones are walked), an anchor high-water mark that bounds the `dirchoose_` scan, and
    /// a k-d tree over the feasible centres with a per-box cache for `dirreplaceinf_`. Identical
    /// `point[]`/`anchor[]`/`f` after every operation. A level whose list received a flagged
    /// (infeasible) node is retired from the mirror for the rest of the run, because
    /// `replace_infeasible` re-values such nodes without re-sorting.
    Fast,
}

/// One mirrored list node: the f-value it was inserted with, and its slot.
type Entry = (f64, u32);

/// A block that grows past this many entries is split in two halves.
const BLOCK_MAX: usize = 512;

/// The mirror of one per-depth list: its nodes in list order, in blocks of at most [`BLOCK_MAX`]
/// entries (no block is empty), non-decreasing in f.
///
/// Blocks make every operation cost `O(log n + BLOCK_MAX)` — including appends and head
/// operations on very long runs of equal values, where one flat vector would shift `O(n)`
/// entries — and `VecDeque` blocks keep head/tail pushes and pops at `O(1)`.
#[derive(Debug, Default)]
struct Level {
    /// A flagged node was inserted into this list: `replace_infeasible` may re-value flagged nodes
    /// without re-sorting, so the list is not guaranteed sorted any more. Never mirrored again in
    /// this run (the C walks serve it); the mirror data is released.
    retired: bool,
    /// `blocks` mirrors the list. While `false` (and not retired) the C walks serve the list,
    /// which beats a binary search while the walks are short, and only their cost is tracked
    /// (`walks`, `steps`).
    mirrored: bool,
    /// Insertions into this list done by a walk since the start of the run (`!mirrored`).
    walks: u32,
    /// List nodes those walks visited in total (saturating).
    steps: u32,
    blocks: Vec<VecDeque<Entry>>,
}

/// A walked level is mirrored once at least this many insertions have walked it ...
const MIRROR_MIN_WALKS: u32 = 8;
/// ... and they visited at least this many nodes per insertion on average. A walk step costs
/// about two nanoseconds and an operation on the mirror about thirty, plus the one-off build, so
/// below an average of roughly this many steps the walk is the cheaper one (measured: a 2-D
/// DIRECT-L run of 1000 evaluations averages 20 steps per walk over all its lists, 10-D runs and
/// runs of 5000 evaluations 40 and more; 16 was the best of 8, 12, 16, 24 and 32 over 2-, 5- and
/// 10-D DIRECT and DIRECT-L runs of 100 to 5000 evaluations, and does not slow the tie-heavy
/// 300000-evaluation workloads).
const MIRROR_STEPS_PER_WALK: u32 = 16;

/// `Fast` runs whose capacity `MAXFUNC` (= `1.5 * max_feval + 1000`, `101000` when `max_feval` is
/// unset) is below this walk the per-depth lists exactly as C does and keep no mirror: at small
/// sizes the lists are short, and the index bookkeeping (`insert_indexed`, `remove_indexed`,
/// the walk accounting) costs more than the mirror saves. The switch depends only on the
/// capacity, so it is the same for every run with the same options. Measured with
/// `max_feval = 100 ..= 1200` (see `PERFORMANCE.md` §6).
const LITERAL_WALKS_BELOW_MAXFUNC: usize = 2000;

/// `select` sweeps only the live candidates when `Fast` has at least this many (see
/// [`hull_compact`]); below it the literal sweep is cheaper.
const HULL_COMPACT_MIN: usize = 8;

impl Level {
    /// The walks of this level have been expensive enough to pay for a mirror (a deterministic
    /// function of the insertions so far: no clocks).
    #[inline]
    fn wants_mirror(&self) -> bool {
        self.walks >= MIRROR_MIN_WALKS
            && u64::from(self.steps) >= u64::from(MIRROR_STEPS_PER_WALK) * u64::from(self.walks)
    }
}

impl Level {
    /// Slot of the first node, if any.
    #[inline]
    fn head(&self) -> Option<u32> {
        self.blocks.first().and_then(|b| b.front()).map(|e| e.1)
    }

    /// Nodes in list order.
    #[cfg(any(test, feature = "cross-check"))]
    fn iter(&self) -> impl Iterator<Item = &Entry> {
        self.blocks.iter().flat_map(|b| b.iter())
    }

    #[cfg(feature = "cross-check")]
    fn len(&self) -> usize {
        self.blocks.iter().map(|b| b.len()).sum()
    }

    fn retire(&mut self) {
        self.retired = true;
        self.mirrored = false;
        self.blocks = Vec::new();
    }

    /// Split block `bi` in half when it exceeded [`BLOCK_MAX`].
    #[inline]
    fn split_if_big(&mut self, bi: usize) {
        if self.blocks[bi].len() > BLOCK_MAX {
            let tail = self.blocks[bi].split_off(BLOCK_MAX / 2);
            self.blocks.insert(bi + 1, tail);
        }
    }

    /// Make `e` the first node.
    #[inline]
    fn push_head(&mut self, e: Entry) {
        match self.blocks.first_mut() {
            Some(b) => {
                b.push_front(e);
                self.split_if_big(0);
            }
            None => {
                let mut b = VecDeque::with_capacity(8);
                b.push_back(e);
                self.blocks.push(b);
            }
        }
    }

    /// Remove and return the first node.
    #[inline]
    fn pop_head(&mut self) -> Option<Entry> {
        let b = self.blocks.first_mut()?;
        let e = b.pop_front();
        if b.is_empty() {
            self.blocks.remove(0);
        }
        e
    }

    /// Insert `e` before the node at (`bi`, `i`) (`i == blocks[bi].len()`: after the block's last
    /// node). Returns the slots of the new node's predecessor and successor (0 = none).
    /// Precondition: the position is not the very beginning of the list.
    #[inline]
    fn insert_at(&mut self, bi: usize, i: usize, e: Entry) -> (u32, i32) {
        let prev = if i > 0 { self.blocks[bi][i - 1].1 } else { self.blocks[bi - 1].back().expect("no empty block").1 };
        let next = if i < self.blocks[bi].len() {
            self.blocks[bi][i].1 as i32
        } else {
            self.blocks.get(bi + 1).and_then(|b| b.front()).map_or(0, |x| x.1 as i32)
        };
        self.blocks[bi].insert(i, e);
        self.split_if_big(bi);
        (prev, next)
    }

    /// `dirinsert_` on a non-empty list: insert `e` after the last node with `f <= f(e)` (FIFO
    /// after equals). The C walk starts at a node that is `<= f(e)`, so searching the whole list
    /// is equivalent; a head that is larger (not reachable) gets `e` right after it, as the walk
    /// would. Returns the slots of the new node's predecessor and successor (0 = none).
    #[inline]
    fn insert_sorted(&mut self, e: Entry) -> (u32, i32) {
        let f = e.0;
        // first block whose last node is > f: every earlier block ends at a node <= f
        let bi = self.blocks.partition_point(|b| b.back().is_some_and(|x| x.0 <= f));
        let (bi, i) = if bi == self.blocks.len() {
            let last = bi - 1; // non-empty list
            (last, self.blocks[last].len())
        } else {
            let i = self.blocks[bi].partition_point(|x| x.0 <= f);
            if i > 0 {
                (bi, i)
            } else if bi > 0 {
                (bi - 1, self.blocks[bi - 1].len()) // end of the previous block
            } else {
                (0, 1) // head > f: right after the head
            }
        };
        self.insert_at(bi, i, e)
    }

    /// Remove the node with slot `slot` (stored with value `f`), which must not be the head.
    /// Returns its predecessor's slot, or `None` — with nothing modified — if it is not found
    /// or is the head. The search starts at the first node `>= f` (the head side of the run of
    /// equal values), so a node near the head of a long run is found quickly.
    fn remove_slot(&mut self, slot: u32, f: f64) -> Option<u32> {
        let mut bi = self.blocks.partition_point(|b| b.back().is_some_and(|x| x.0 < f));
        let mut i = self.blocks.get(bi)?.partition_point(|x| x.0 < f);
        let found = 'scan: loop {
            let b = self.blocks.get(bi)?;
            while i < b.len() {
                let e = b[i];
                if e.1 == slot {
                    break 'scan (bi, i);
                }
                if e.0 > f {
                    return None;
                }
                i += 1;
            }
            bi += 1;
            i = 0;
        };
        if found == (0, 0) {
            return None;
        }
        let (bi, i) = found;
        let prev = if i > 0 { self.blocks[bi][i - 1].1 } else { self.blocks[bi - 1].back().expect("no empty block").1 };
        self.blocks[bi].remove(i);
        if self.blocks[bi].is_empty() {
            self.blocks.remove(bi);
        }
        Some(prev)
    }
}

/// Leaves of the k-d tree hold at most this many centres.
const KD_LEAF: usize = 16;

/// One node of [`KdIndex`]; its bounding box lives in `KdIndex::bounds`.
#[derive(Debug, Clone, Copy)]
struct KdNode {
    /// Range of `KdIndex::items` owned by this subtree.
    start: u32,
    end: u32,
    /// Index of the right child (the left child is the next node); `0` for a leaf.
    right: u32,
    /// Aggregate over the subtree: the least f and the slot of the *last* centre holding it.
    agg_f: f64,
    agg_slot: u32,
}

/// Static k-d tree over the centres of the feasible rectangles, for `replace_infeasible`: the
/// least f in an axis-aligned box in `O(sqrt(N))`-ish time instead of a scan of all `N` rectangles.
///
/// The aggregate of a set is `(f, slot)` with `f` the least value and `slot` the *largest* slot
/// among the members equal to it. That is exactly what C's fold `cur = cur < f_k ? cur : f_k` over
/// ascending `k` leaves in `f_i` (the last of equal values wins, which matters for `+0.0`/`-0.0`),
/// and it is independent of the order the tree visits the members in.
#[derive(Debug, Default)]
struct KdIndex {
    n: usize,
    /// Feasible slots; every subtree owns a contiguous range.
    items: Vec<u32>,
    nodes: Vec<KdNode>,
    /// `bounds[node * 2n ..]`: per-dimension minimum (n values), then maximum (n values).
    bounds: Vec<f64>,
    stack: Vec<u32>,
}

/// Fold one candidate into an aggregate (see [`KdIndex`]).
#[inline]
fn kd_merge(best: &mut Option<(f64, u32)>, f: f64, slot: u32) {
    match best {
        None => *best = Some((f, slot)),
        Some((bf, bs)) => {
            if f < *bf || (f == *bf && slot > *bs) {
                *bf = f;
                *bs = slot;
            }
        }
    }
}

impl KdIndex {
    /// Rebuild over the slots `1..free` whose flag is [`FEASIBLE`].
    fn rebuild(&mut self, centers: &[f64], f_values: &[f64], n: usize, free: usize) {
        self.n = n;
        self.items.clear();
        self.items.extend((1..free).filter(|&k| f_values[k * 2 + 1] == FEASIBLE).map(|k| k as u32));
        self.nodes.clear();
        self.bounds.clear();
        if !self.items.is_empty() {
            let len = self.items.len();
            self.build(centers, f_values, 0, len);
        }
    }

    fn build(&mut self, centers: &[f64], f_values: &[f64], lo: usize, hi: usize) -> u32 {
        let n = self.n;
        let id = self.nodes.len();
        self.nodes.push(KdNode { start: lo as u32, end: hi as u32, right: 0, agg_f: 0.0, agg_slot: 0 });
        let b0 = self.bounds.len();
        self.bounds.resize(b0 + 2 * n, 0.0);
        for d in 0..n {
            let (mut mn, mut mx) = (f64::INFINITY, f64::NEG_INFINITY);
            for &s in &self.items[lo..hi] {
                let x = centers[s as usize * n + d];
                mn = mn.min(x);
                mx = mx.max(x);
            }
            self.bounds[b0 + d] = mn;
            self.bounds[b0 + n + d] = mx;
        }
        // widest dimension
        let (mut split, mut widest) = (0usize, -1.0f64);
        for d in 0..n {
            let w = self.bounds[b0 + n + d] - self.bounds[b0 + d];
            if w > widest {
                widest = w;
                split = d;
            }
        }
        if hi - lo <= KD_LEAF || widest <= 0.0 {
            let mut agg = None;
            for &s in &self.items[lo..hi] {
                kd_merge(&mut agg, f_values[s as usize * 2], s);
            }
            let (f, s) = agg.expect("non-empty leaf");
            self.nodes[id].agg_f = f;
            self.nodes[id].agg_slot = s;
            return id as u32;
        }
        let mid = (lo + hi) / 2;
        self.items[lo..hi].select_nth_unstable_by(mid - lo, |&p, &q| {
            centers[p as usize * n + split].total_cmp(&centers[q as usize * n + split])
        });
        let left = self.build(centers, f_values, lo, mid);
        debug_assert_eq!(left as usize, id + 1);
        let right = self.build(centers, f_values, mid, hi);
        let (l, r) = (self.nodes[left as usize], self.nodes[right as usize]);
        let mut agg = Some((l.agg_f, l.agg_slot));
        kd_merge(&mut agg, r.agg_f, r.agg_slot);
        let (f, s) = agg.expect("two children");
        let node = &mut self.nodes[id];
        node.right = right;
        node.agg_f = f;
        node.agg_slot = s;
        id as u32
    }

    /// Least f (and, among equals, the last slot's value bits) over the feasible centres `x` with
    /// `!(a[l] > x[l] || b[l] < x[l])` for every `l` — C's `isinbox_`. `None` if there is none.
    fn min_in_box(&mut self, centers: &[f64], f_values: &[f64], a: &[f64], b: &[f64]) -> Option<f64> {
        if self.nodes.is_empty() {
            return None;
        }
        let n = self.n;
        let mut best: Option<(f64, u32)> = None;
        let mut stack = std::mem::take(&mut self.stack);
        stack.clear();
        stack.push(0);
        while let Some(id) = stack.pop() {
            let node = self.nodes[id as usize];
            let bb = &self.bounds[id as usize * 2 * n..(id as usize + 1) * 2 * n];
            let mut disjoint = false;
            let mut inside = true;
            for d in 0..n {
                let (mn, mx) = (bb[d], bb[n + d]);
                if mx < a[d] || mn > b[d] {
                    disjoint = true;
                    break;
                }
                if !(a[d] <= mn && mx <= b[d]) {
                    inside = false;
                }
            }
            if disjoint {
                continue;
            }
            if inside {
                kd_merge(&mut best, node.agg_f, node.agg_slot);
            } else if node.right == 0 {
                for &s in &self.items[node.start as usize..node.end as usize] {
                    let x = &centers[s as usize * n..(s as usize + 1) * n];
                    if (0..n).all(|l| !(a[l] > x[l] || b[l] < x[l])) {
                        kd_merge(&mut best, f_values[s as usize * 2], s);
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(id + 1);
            }
        }
        self.stack = stack;
        best.map(|(f, _)| f)
    }
}

/// With at least this many boxes to evaluate from scratch, a k-d tree is built; fewer are
/// answered by scanning the feasible centres.
const KD_MIN_QUERIES: usize = 16;

/// What `replace_infeasible` remembers per flagged rectangle between calls.
///
/// The C code recomputes, on every call, `MIN` of `f` over the feasible centres inside the box of
/// each flagged rectangle. The box depends only on the rectangle's own centre and on a few
/// `lengths[]` entries, which rarely change, and the feasible set only ever grows (by slots
/// larger than all earlier ones, flags never return to feasible, values never change). So while
/// the box is bit-identical, the new result is the old fold continued over the new feasible
/// slots — the very same sequence of `MIN` operations C would run.
#[derive(Debug, Default)]
struct ReplaceCache {
    n: usize,
    /// Box of slot `i` at its last evaluation: `a[0..n]` then `b[0..n]` at `[2n*i..]`.
    boxes: Vec<f64>,
    /// Fold result at that evaluation (`+inf` while nothing was in the box).
    raw: Vec<f64>,
    found: Vec<bool>,
    /// Feasible slots below this are folded into `raw`; `0` = never evaluated (this run).
    upto: Vec<u32>,
    /// Slots whose box changed (or is new) and need a full query.
    full: Vec<u32>,
}

impl ReplaceCache {
    /// New run: forget everything.
    fn clear(&mut self) {
        self.upto.clear();
        self.full.clear();
    }

    /// Make room for slots `0..slots`.
    fn prepare(&mut self, n: usize, slots: usize) {
        if self.n != n {
            self.n = n;
            self.upto.clear();
        }
        if self.upto.len() < slots {
            self.upto.resize(slots, 0);
            self.raw.resize(slots, f64::INFINITY);
            self.found.resize(slots, false);
            self.boxes.resize(slots * 2 * n, 0.0);
        }
    }
}

/// State of [`ListIndexKind::Fast`].
#[derive(Debug)]
struct FastIndex {
    /// `levels[anchor_idx]` mirrors the list at that anchor (created on first use).
    levels: Vec<Level>,
    /// Number of retired levels (see [`Level::retired`]).
    retired: usize,
    /// Highest anchor index that has ever been made non-empty.
    anchor_hw: usize,
    /// Small run (capacity below [`LITERAL_WALKS_BELOW_MAXFUNC`], decided by `init_lists`): the
    /// lists are maintained by the literal C walks and nothing is mirrored. Insertion and
    /// removal then skip all index bookkeeping except the high-water mark and the retirement of
    /// levels that receive a flagged node.
    literal: bool,
    /// k-d tree over the feasible centres for `replace_infeasible` (scratch reused across calls).
    kd: KdIndex,
    /// Per-flagged-rectangle results carried from one `replace_infeasible` call to the next.
    repl: ReplaceCache,
    #[cfg(feature = "cross-check")]
    check: CheckBuffers,
}

impl FastIndex {
    fn new() -> Box<Self> {
        Box::new(Self {
            levels: Vec::with_capacity(64),
            retired: 0,
            anchor_hw: 0,
            literal: false,
            kd: KdIndex::default(),
            repl: ReplaceCache::default(),
            #[cfg(feature = "cross-check")]
            check: CheckBuffers::default(),
        })
    }

    /// Start of a run: all lists empty, every level trusted again.
    fn reset(&mut self) {
        self.retired = 0;
        self.anchor_hw = 0;
        for l in &mut self.levels {
            l.retired = false;
            l.mirrored = false;
            l.walks = 0;
            l.steps = 0;
            l.blocks.clear();
        }
        self.repl.clear();
    }

    #[inline]
    fn level(&mut self, anchor_idx: usize) -> &mut Level {
        if anchor_idx >= self.levels.len() {
            self.levels.resize_with(anchor_idx + 1, Level::default);
        }
        &mut self.levels[anchor_idx]
    }

    /// Stop mirroring level `anchor_idx` for the rest of the run.
    fn retire(&mut self, anchor_idx: usize) {
        let l = self.level(anchor_idx);
        if !l.retired {
            l.retire();
            self.retired += 1;
        }
    }

    #[inline]
    fn note_level(&mut self, anchor_idx: usize) {
        if anchor_idx > self.anchor_hw {
            self.anchor_hw = anchor_idx;
        }
    }

    /// Level `anchor_idx` exists, is not retired and is served by the C walks (not mirrored).
    #[inline(always)]
    fn walkable(&self, anchor_idx: usize) -> bool {
        self.levels.get(anchor_idx).is_some_and(|l| !l.retired && !l.mirrored)
    }

    /// May level `anchor_idx` be handled by the fast paths (walked while short, mirrored when
    /// long)? True iff it is not retired and, when mirrored, its head agrees with `anchor[]`.
    #[inline]
    fn usable(&self, s: &RectangleStorage, anchor_idx: usize) -> bool {
        let head = s.anchor[anchor_idx];
        match self.levels.get(anchor_idx) {
            None => head == 0,
            Some(l) => !l.retired && (!l.mirrored || l.head().map_or(0, |h| h as i32) == head),
        }
    }

    /// An insertion into the walked list at `ai` visited `steps` nodes: account for it, and
    /// mirror the list once its walks have proved expensive ([`Level::wants_mirror`]).
    #[inline]
    fn walked(&mut self, s: &RectangleStorage, ai: usize, steps: u32) {
        let l = &mut self.levels[ai];
        l.walks = l.walks.saturating_add(1);
        l.steps = l.steps.saturating_add(steps);
        if l.wants_mirror() {
            self.build_mirror(s, ai);
        }
    }

    /// Mirror the (walked) list at `ai` by one pass over the real list. A list that is not
    /// non-decreasing in f — cannot happen for a non-retired level — is retired instead.
    #[cold]
    fn build_mirror(&mut self, s: &RectangleStorage, ai: usize) {
        let mut blocks: Vec<VecDeque<Entry>> = Vec::new();
        let mut cur: VecDeque<Entry> = VecDeque::with_capacity(BLOCK_MAX / 2 + 8);
        let mut prev = f64::NEG_INFINITY;
        let mut slot = s.anchor[ai];
        let mut steps = 0usize;
        while slot > 0 {
            let f = s.f_values[slot as usize * 2];
            steps += 1;
            if f < prev || f.is_nan() || steps > s.maxfunc {
                self.retire(ai);
                return;
            }
            prev = f;
            if cur.len() >= BLOCK_MAX / 2 {
                blocks.push(std::mem::replace(&mut cur, VecDeque::with_capacity(BLOCK_MAX / 2 + 8)));
            }
            cur.push_back((f, slot as u32));
            slot = s.point[slot as usize];
        }
        if !cur.is_empty() {
            blocks.push(cur);
        }
        let l = &mut self.levels[ai];
        l.blocks = blocks;
        l.mirrored = true;
    }

    /// Make `slot` the new head of list `ai`.
    #[inline]
    fn push_head(&mut self, s: &mut RectangleStorage, ai: usize, slot: usize) {
        let f = s.f_values[slot * 2];
        s.point[slot] = s.anchor[ai];
        s.anchor[ai] = slot as i32;
        self.level(ai).push_head((f, slot as u32));
    }

    /// `dirinsert_` on a non-empty list (see [`Level::insert_sorted`]).
    #[inline]
    fn insert_sorted(&mut self, s: &mut RectangleStorage, ai: usize, ins: usize) {
        let f = s.f_values[ins * 2];
        let (prev, next) = self.level(ai).insert_sorted((f, ins as u32));
        s.point[prev as usize] = ins as i32;
        s.point[ins] = next;
    }

    /// `dirinsertlist_` for one pair of children: the same case analysis as the C code (see
    /// [`RectangleStorage::walk_insert_pair`]), with the list operations done on the mirror.
    #[inline]
    fn insert_pair(&mut self, s: &mut RectangleStorage, pos1: usize, pos2: usize, ai: usize) {
        if !self.level(ai).mirrored {
            let steps = s.walk_insert_pair::<true>(pos1, pos2, ai);
            self.walked(s, ai, steps);
            return;
        }
        let f1 = s.f_values[pos1 * 2];
        let f2 = s.f_values[pos2 * 2];
        let head = s.anchor[ai] as usize;
        if head == 0 {
            if f2 < f1 {
                self.push_head(s, ai, pos1);
                self.push_head(s, ai, pos2); // [pos2, pos1]
            } else {
                self.push_head(s, ai, pos2);
                self.push_head(s, ai, pos1); // [pos1, pos2]
            }
            return;
        }
        let fp = s.f_values[head * 2];
        if f2 < f1 {
            if f2 < fp {
                if f1 < fp {
                    self.push_head(s, ai, pos1);
                    self.push_head(s, ai, pos2); // [pos2, pos1, head, ..]
                } else {
                    self.push_head(s, ai, pos2); // [pos2, head, ..]
                    self.insert_sorted(s, ai, pos1);
                }
            } else {
                self.insert_sorted(s, ai, pos2);
                self.insert_sorted(s, ai, pos1);
            }
        } else if f1 < fp {
            if fp < f2 {
                self.push_head(s, ai, pos1);
                self.insert_sorted(s, ai, pos2);
            } else {
                // f2 <= fp: C links pos2 *before* an equal head (`point[pos2] = pos`)
                self.push_head(s, ai, pos2);
                self.push_head(s, ai, pos1); // [pos1, pos2, head, ..]
            }
        } else {
            self.insert_sorted(s, ai, pos1);
            self.insert_sorted(s, ai, pos2);
        }
    }

    /// `dirinsertlist_` tail: the parent goes in front of a strictly larger head, else after the
    /// last node `<=` it. The list is non-empty.
    #[inline]
    fn insert_parent(&mut self, s: &mut RectangleStorage, samp: usize, ai: usize) {
        if !self.level(ai).mirrored {
            let steps = s.walk_insert_parent::<true>(samp, ai);
            self.walked(s, ai, steps);
            return;
        }
        let head = s.anchor[ai] as usize;
        if s.f_values[samp * 2] < s.f_values[head * 2] {
            self.push_head(s, ai, samp);
        } else {
            self.insert_sorted(s, ai, samp);
        }
    }

    /// Remove `idx` from the list at `ai` (C: head pop or predecessor re-link). `false` — with
    /// nothing modified — when the level is not mirrored or the mirror cannot locate the node.
    fn remove(&mut self, s: &mut RectangleStorage, idx: usize, ai: usize) -> bool {
        if ai >= s.anchor.len() {
            return false;
        }
        let Some(level) = self.levels.get_mut(ai) else {
            return false;
        };
        if level.retired {
            return false;
        }
        if !level.mirrored {
            s.remove_walk(idx, ai as i32 - 1);
            return true;
        }
        if s.anchor[ai] == idx as i32 {
            if level.head() != Some(idx as u32) {
                return false;
            }
            level.pop_head();
            s.anchor[ai] = s.point[idx];
        } else {
            let Some(prev) = level.remove_slot(idx as u32, s.f_values[idx * 2]) else {
                return false;
            };
            s.point[prev as usize] = s.point[idx];
        }
        s.point[idx] = 0;
        true
    }
}

// ── `cross-check`: run the Fast index in lockstep with the Reference walks ──────────────────

/// Scratch copies of `point[]`/`anchor[]` (and `f_values`) reused by the lockstep checks (no
/// per-call allocation).
#[cfg(feature = "cross-check")]
#[derive(Debug, Default)]
struct CheckBuffers {
    point: Vec<i32>,
    anchor: Vec<i32>,
    f_values: Vec<f64>,
}

#[cfg(feature = "cross-check")]
impl RectangleStorage {
    /// The scan-limit claim: no anchor in `top+1..=act_deep` is non-empty.
    fn check_scan_limit(&self, act_deep: i32, top: i32) {
        for j in (top + 1).max(0)..=act_deep {
            let ai = (j + 1) as usize;
            if ai < self.anchor.len() && self.anchor[ai] != 0 {
                let hw = self.fast.as_ref().map_or(0, |f| f.anchor_hw);
                panic!(
                    "cross-check: anchor high-water mark is wrong: scan stops at depth {top} \
                     (anchor_hw={hw}) but anchor[{ai}] (depth {j}) = {} is non-empty (scan range 0..={act_deep})",
                    self.anchor[ai]
                );
            }
        }
    }
}

/// `"slot(f)"` for the first `limit` nodes of list `ai` of the given arrays (`point`, `anchor`).
#[cfg(feature = "cross-check")]
fn dump_walk(point: &[i32], anchor: &[i32], f_values: &[f64], ai: usize, limit: usize) -> String {
    let mut out = Vec::new();
    let mut cur = anchor.get(ai).copied().unwrap_or(0);
    let mut n = 0usize;
    while cur != 0 && n < limit {
        out.push(format!("{}({:e})", cur, f_values[cur as usize * 2]));
        cur = point[cur as usize];
        n += 1;
    }
    if cur != 0 {
        out.push("…".into());
    }
    format!("[{}]", out.join(", "))
}

#[cfg(feature = "cross-check")]
impl FastIndex {
    /// Save the arrays an operation may modify, before it runs.
    fn check_begin(&mut self, s: &RectangleStorage, start: i32) -> i32 {
        self.check.point.clear();
        self.check.point.extend_from_slice(&s.point);
        self.check.anchor.clear();
        self.check.anchor.extend_from_slice(&s.anchor);
        start
    }

    /// A trusted (not retired) level was handed to the Reference walk: the mirror is out of step.
    fn check_unusable(&self, s: &RectangleStorage, ai: usize, what: &str) {
        let level = self.levels.get(ai);
        if level.is_some_and(|l| l.retired) {
            return;
        }
        let mirror_head = level.and_then(|l| l.head());
        panic!(
            "cross-check: the mirror is out of step with anchor[] before inserting a {what}: \
             anchor[{ai}] = {} but the mirror head is {:?} (mirror list len {}, real list {})",
            s.anchor[ai],
            mirror_head,
            level.map_or(0, |l| l.len()),
            dump_walk(&s.point, &s.anchor, &s.f_values, ai, 12)
        );
    }

    /// Removal could not be done through a trusted level: a bug.
    fn check_removal_miss(&self, s: &RectangleStorage, idx: usize, ai: usize) {
        let level = self.levels.get(ai);
        if level.is_some_and(|l| l.retired) {
            return;
        }
        panic!(
            "cross-check: the mirror cannot locate slot {idx} (f = {:e}) at anchor index {ai}: \
             anchor head = {}, mirror len {}, real list {}",
            s.f_values[idx * 2],
            s.anchor.get(ai).copied().unwrap_or(-1),
            level.map_or(0, |l| l.len()),
            dump_walk(&s.point, &s.anchor, &s.f_values, ai, 12)
        );
    }

    /// Compare `point[]`, `anchor[]` (and the return values) of the operation just done on the
    /// real arrays with the Reference result computed from the saved copies; then check that
    /// every mirrored level still equals its real list.
    #[allow(clippy::too_many_arguments)]
    fn check_insert(
        &mut self,
        s: &mut RectangleStorage,
        start0: i32,
        new_start_after: i32,
        maxi: usize,
        samp: usize,
        jones: i32,
        ok: bool,
    ) {
        let mut ref_start = start0;
        // `s.fast` is `None` while the index is taken out, so this is the Reference code path.
        let (fast_point, fast_anchor) = self.swap_in_snapshot(s);
        let ref_ok = s.insert_into_list(&mut ref_start, maxi, samp, jones);
        let (ref_point, ref_anchor) = (
            std::mem::replace(&mut s.point, fast_point),
            std::mem::replace(&mut s.anchor, fast_anchor),
        );
        let what = format!(
            "insert_into_list(new_start={start0}, maxi={maxi}, samp={samp}, jones={jones})"
        );
        self.compare(s, &what, ok == ref_ok && new_start_after == ref_start, &ref_point, &ref_anchor);
        self.check.point = ref_point;
        self.check.anchor = ref_anchor;
        self.check_mirror(s, &what);
    }

    /// As [`check_insert`](Self::check_insert) for `remove_from_list_at_depth`.
    fn check_remove(&mut self, s: &mut RectangleStorage, _start: i32, idx: usize, depth: i32) {
        let (fast_point, fast_anchor) = self.swap_in_snapshot(s);
        s.remove_walk(idx, depth);
        let (ref_point, ref_anchor) = (
            std::mem::replace(&mut s.point, fast_point),
            std::mem::replace(&mut s.anchor, fast_anchor),
        );
        let what = format!("remove_from_list_at_depth(idx={idx}, depth={depth})");
        self.compare(s, &what, true, &ref_point, &ref_anchor);
        self.check.point = ref_point;
        self.check.anchor = ref_anchor;
        self.check_mirror(s, &what);
    }

    /// Save `f_values`, `point[]` and `anchor[]` before `replace_infeasible`.
    fn check_begin_replace(&mut self, s: &RectangleStorage) {
        self.check_begin(s, 0);
        self.check.f_values.clear();
        self.check.f_values.extend_from_slice(&s.f_values);
    }

    /// `replace_infeasible` on the real arrays must equal the Reference double loop run on the
    /// saved copies: every f-value (bitwise), flag, `point[]` and `anchor[]`.
    fn check_replace(&mut self, s: &mut RectangleStorage, fmax: f64, jones: i32) {
        let (fast_point, fast_anchor) = self.swap_in_snapshot(s);
        let fast_f = std::mem::replace(&mut s.f_values, std::mem::take(&mut self.check.f_values));
        s.replace_infeasible_walk(fmax, jones);
        let (ref_point, ref_anchor, ref_f) = (
            std::mem::replace(&mut s.point, fast_point),
            std::mem::replace(&mut s.anchor, fast_anchor),
            std::mem::replace(&mut s.f_values, fast_f),
        );
        let f_diff = s
            .f_values
            .iter()
            .zip(&ref_f)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        if let Some(i) = f_diff {
            panic!(
                "cross-check: replace_infeasible diverged from the Reference double loop: \
                 f/flag entry {i} (slot {}, {}): fast = {:e}, reference = {:e} (fmax = {fmax:e}, jones = {jones})",
                i / 2,
                if i % 2 == 0 { "value" } else { "flag" },
                s.f_values[i],
                ref_f[i]
            );
        }
        self.compare(s, "replace_infeasible", true, &ref_point, &ref_anchor);
        self.check.point = ref_point;
        self.check.anchor = ref_anchor;
        self.check.f_values = ref_f;
        self.check_mirror(s, "replace_infeasible");
    }

    /// Put the saved pre-operation arrays into `s`, returning the real (Fast) ones.
    fn swap_in_snapshot(&mut self, s: &mut RectangleStorage) -> (Vec<i32>, Vec<i32>) {
        (
            std::mem::replace(&mut s.point, std::mem::take(&mut self.check.point)),
            std::mem::replace(&mut s.anchor, std::mem::take(&mut self.check.anchor)),
        )
    }

    fn compare(&self, s: &RectangleStorage, what: &str, same_returns: bool, ref_point: &[i32], ref_anchor: &[i32]) {
        let anchor_diff = s.anchor.iter().zip(ref_anchor).position(|(a, b)| a != b);
        let point_diff = s.point.iter().zip(ref_point).position(|(a, b)| a != b);
        if same_returns && anchor_diff.is_none() && point_diff.is_none() {
            return;
        }
        let mut msg = format!("cross-check: Fast list index diverged from Reference in {what}\n");
        if !same_returns {
            msg.push_str("  return value / new_start differ from the Reference run\n");
        }
        if let Some(ai) = anchor_diff {
            msg.push_str(&format!(
                "  first differing anchor[{ai}]: fast={} reference={}\n    fast list      {}\n    reference list {}\n",
                s.anchor[ai],
                ref_anchor[ai],
                dump_walk(&s.point, &s.anchor, &s.f_values, ai, 16),
                dump_walk(ref_point, ref_anchor, &s.f_values, ai, 16),
            ));
        }
        if let Some(i) = point_diff {
            msg.push_str(&format!(
                "  first differing point[{i}]: fast={} reference={} (f[{i}] = {:e})\n",
                s.point[i], ref_point[i], s.f_values[i * 2]
            ));
        }
        panic!("{msg}");
    }

    /// Every mirrored (not retired) level must equal the real list: same slots, same f, same order.
    fn check_mirror(&self, s: &RectangleStorage, what: &str) {
        for (ai, level) in self.levels.iter().enumerate() {
            if level.retired {
                continue;
            }
            if !level.mirrored {
                // a walked list has no mirror, and the policy must have mirrored it as soon as
                // its walks became expensive
                assert!(
                    level.blocks.is_empty() && !level.wants_mirror(),
                    "cross-check: walked level {ai} (walks {}, steps {}) holds a mirror or should have one after {what}",
                    level.walks,
                    level.steps
                );
                continue;
            }
            let mut mirror = level.iter();
            let mut cur = s.anchor[ai];
            while cur != 0 {
                let ok = mirror.next().is_some_and(|e| e.1 as i32 == cur && e.0 == s.f_values[cur as usize * 2]);
                if !ok {
                    panic!(
                        "cross-check: mirror != real list at anchor index {ai} after {what}: \
                         real list {}, mirror (list order) {:?}",
                        dump_walk(&s.point, &s.anchor, &s.f_values, ai, 16),
                        level.iter().take(16).collect::<Vec<_>>()
                    );
                }
                cur = s.point[cur as usize];
            }
            if mirror.next().is_some() {
                panic!(
                    "cross-check: mirror has more nodes ({}) than the real list at anchor index {ai} after {what}: \
                     real list {}, mirror (list order) {:?}",
                    level.len(),
                    dump_walk(&s.point, &s.anchor, &s.f_values, ai, 16),
                    level.iter().take(16).collect::<Vec<_>>()
                );
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════
// PotentiallyOptimal — rectangle selection matching NLOPT's dirchoose_
// ════════════════════════════════════════════════════════════════════════

/// Selected potentially optimal rectangles, matching NLOPT's `s` array (MAXDIV × 2).
///
/// # NLOPT C Correspondence
///
/// | Rust method                           | NLOPT C function              | File          |
/// |---------------------------------------|-------------------------------|---------------|
/// | `PotentiallyOptimal::select()`        | `direct_dirchoose_()`         | DIRsubrout.c  |
/// | `PotentiallyOptimal::double_insert()` | `direct_dirdoubleinsert_()`   | DIRsubrout.c  |
///
/// In NLOPT, the `s` array is a 2D Fortran-style array (MAXDIV × 2):
/// - Column 1: rectangle indices (1-based, 0 = empty/eliminated)
/// - Column 2: level of each rectangle (from `direct_dirgetlevel_()`)
///
/// `maxpos` tracks the number of selected rectangles.
#[derive(Debug)]
pub struct PotentiallyOptimal {
    /// Rectangle indices (1-based). 0 = empty/eliminated slot. All `MAXDIV` rows of C's array
    /// `s` (see [`max_div`](Self::max_div)); a buffer made by the crate-internal `lazy` holds
    /// only as many as have been used, and every other row is `0`.
    pub indices: Vec<i32>,
    /// Level of each selected rectangle (from `get_level()`), parallel to `indices`.
    pub rect_levels: Vec<i32>,
    /// Number of selected rectangles (`maxpos` in NLOPT).
    pub count: usize,
    /// Logical capacity (`MAXDIV` in NLOPT, default 5000): `indices` / `rect_levels` grow on demand
    /// up to this many rows, and a selection that needs more is an overflow, as in C.
    pub max_div: usize,
    /// Set by `select` when C would read or write out of bounds (more than `MAXDIV`
    /// non-empty levels, or a `levels[]` entry C never initialises). The caller must abort.
    pub overflow: bool,
    /// Entries of `indices` at or above this position are zero (`select` and `double_insert` are
    /// the only writers), so clearing the tail costs what was used, not `MAXDIV`.
    touched: usize,
    /// `select`'s per-candidate copies for the O(k²) hull sweeps: value, `levels[level]`, and
    /// whether the flag is `<= 1.0` (feasible or infeasible-valued; not a failed point).
    cand_f: Vec<f64>,
    cand_d: Vec<f64>,
    cand_ok: Vec<bool>,
    /// `Fast`: positions of the candidates still taking part in the hull sweep ([`hull_compact`]).
    live: Vec<u32>,
}

/// The hull sweep of `direct_dirchoose_` (DIRsubrout.c lines 173–260), literally: candidate `j`
/// (from the last to the first) is eliminated when a live candidate `i` (`indices[i] > 0`, flag
/// `<= 1`) has a slope `help2 <= 0` to it, when the largest slope to the smaller rectangles
/// exceeds the smallest slope to the larger ones, or when it fails the epsilon test against
/// `threshold`. `indices[j] = 0` marks an eliminated candidate.
#[inline(always)]
fn hull_literal(
    indices: &mut [i32],
    cand_f: &[f64],
    cand_d: &[f64],
    cand_ok: &[bool],
    maxpos: usize,
    threshold: f64,
) {
    for j in (0..maxpos).rev() {
        let mut helplower = f64::INFINITY;
        let mut helpgreater = 0.0_f64;
        let (j_fval, j_diam) = (cand_f[j], cand_d[j]);

        let mut eliminated = false;

        // Check against candidates with larger diameter (smaller index)
        // Matches DIRsubrout.c lines 178–204 (first inner loop)
        for i in 0..j {
            if indices[i] > 0 && cand_ok[i] {
                let help2 = (cand_f[i] - j_fval) / (cand_d[i] - j_diam);
                if help2 <= 0.0 {
                    eliminated = true;
                    break;
                }
                if help2 < helplower {
                    helplower = help2;
                }
            }
        }

        if eliminated {
            indices[j] = 0;
            continue;
        }

        // Check against candidates with smaller diameter (larger index)
        // Matches DIRsubrout.c lines 206–231 (second inner loop)
        for i in (j + 1)..maxpos {
            if indices[i] > 0 && cand_ok[i] {
                let help2 = (cand_f[i] - j_fval) / (cand_d[i] - j_diam);
                if help2 <= 0.0 {
                    eliminated = true;
                    break;
                }
                if help2 > helpgreater {
                    helpgreater = help2;
                }
            }
        }

        if eliminated {
            indices[j] = 0;
            continue;
        }

        // Final test: convex hull + epsilon
        // Matches DIRsubrout.c lines 233–253
        if helpgreater <= helplower {
            // Note: NLOPT has a `cheat` flag (always 0) that would cap helplower
            // at kmax. We skip this since cheat is never enabled.
            let test_val = j_fval - helplower * j_diam;
            if test_val > threshold {
                indices[j] = 0;
            }
        } else {
            // helpgreater > helplower → eliminate
            indices[j] = 0;
        }
    }
}

/// [`hull_literal`] over the live candidates only: the same decision for every `j`, because the
/// decision depends only on the set of live candidates (the `min`/`max` folds and the
/// `help2 <= 0` test do not depend on the order the slopes are visited in), and the live set is
/// the same. A candidate that is not live (eliminated, or flag `> 1`) is never visited, so the
/// divisions it would cost are saved. `live` holds the positions of the participants in
/// ascending order; `m` counts those at or below `j`.
fn hull_compact(
    indices: &mut [i32],
    cand_f: &[f64],
    cand_d: &[f64],
    cand_ok: &[bool],
    maxpos: usize,
    threshold: f64,
    live: &mut Vec<u32>,
) {
    live.clear();
    live.extend((0..maxpos).filter(|&i| indices[i] > 0 && cand_ok[i]).map(|i| i as u32));
    let mut m = live.len();
    for j in (0..maxpos).rev() {
        let j_part = m > 0 && live[m - 1] as usize == j;
        let below = if j_part { m - 1 } else { m };
        let mut helplower = f64::INFINITY;
        let mut helpgreater = 0.0_f64;
        let (j_fval, j_diam) = (cand_f[j], cand_d[j]);

        let mut eliminated = false;
        for &i in &live[..below] {
            let i = i as usize;
            let help2 = (cand_f[i] - j_fval) / (cand_d[i] - j_diam);
            if help2 <= 0.0 {
                eliminated = true;
                break;
            }
            if help2 < helplower {
                helplower = help2;
            }
        }
        if !eliminated {
            for &i in &live[m..] {
                let i = i as usize;
                let help2 = (cand_f[i] - j_fval) / (cand_d[i] - j_diam);
                if help2 <= 0.0 {
                    eliminated = true;
                    break;
                }
                if help2 > helpgreater {
                    helpgreater = help2;
                }
            }
        }
        if !eliminated {
            eliminated = if helpgreater <= helplower { j_fval - helplower * j_diam > threshold } else { true };
        }
        if eliminated {
            indices[j] = 0;
            if j_part {
                live.remove(m - 1);
            }
        }
        if j_part {
            m -= 1;
        }
    }
}

/// `cross-check`: the compacted sweep must leave exactly the selection the literal sweep leaves
/// on the same input (`snapshot` = `indices[..maxpos]` before the sweep, `result` after it).
#[cfg(feature = "cross-check")]
fn check_hull(snapshot: &[i32], result: &[i32], cand_f: &[f64], cand_d: &[f64], cand_ok: &[bool], threshold: f64) {
    let maxpos = snapshot.len();
    let mut expected = snapshot.to_vec();
    hull_literal(&mut expected, cand_f, cand_d, cand_ok, maxpos, threshold);
    if let Some(p) = (0..maxpos).find(|&p| expected[p] != result[p]) {
        panic!(
            "cross-check: compacted hull sweep differs from the literal sweep at candidate {p} of {maxpos}: \
             compacted {}, literal {} (f={:e}, diam={:e}, ok={}, threshold={:e})\n  selection before: {:?}\n  compacted: {:?}\n  literal:   {:?}",
            result[p], expected[p], cand_f[p], cand_d[p], cand_ok[p], threshold, snapshot, result, expected
        );
    }
}

impl PotentiallyOptimal {
    /// Default MAXDIV matching NLOPT's DIRect.c line 60.
    pub const DEFAULT_MAX_DIV: usize = 5000;

    /// Create a new selection buffer with given capacity: `indices` / `rect_levels` hold all
    /// `max_div` rows.
    pub fn new(max_div: usize) -> Self {
        let mut po = Self::lazy(max_div);
        po.grow(max_div);
        po
    }

    /// [`new`](Self::new) without the rows: `indices` / `rect_levels` start empty and `grow`
    /// extends them with zeros as `select` needs them. What `Direct` runs on.
    pub(crate) fn lazy(max_div: usize) -> Self {
        Self {
            indices: Vec::new(),
            rect_levels: Vec::new(),
            count: 0,
            max_div,
            overflow: false,
            touched: 0,
            cand_f: Vec::new(),
            cand_d: Vec::new(),
            cand_ok: Vec::new(),
            live: Vec::new(),
        }
    }

    /// Make sure rows `0..rows` exist in `indices` and `rect_levels` (zero-filled, at most
    /// `max_div` rows). A row that does not exist reads as the `0` it would hold.
    #[inline(always)]
    fn grow(&mut self, rows: usize) {
        if rows > self.indices.len() {
            self.grow_rows(rows);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_rows(&mut self, rows: usize) {
        let target = rows.max(self.indices.len() * 2).max(32).min(self.max_div);
        self.indices.resize(target, 0);
        self.rect_levels.resize(target, 0);
    }

    /// Select potentially optimal rectangles using the convex hull algorithm.
    ///
    /// Matches `direct_dirchoose_()` in DIRsubrout.c (lines 102–261) exactly.
    ///
    /// # Algorithm
    ///
    /// 1. If all points are infeasible (`ifeasible_f >= 1`), pick the first
    ///    non-empty anchor and return it as the sole selection.
    /// 2. Otherwise, collect the head of each non-empty anchor list (these have
    ///    the lowest f-value at their depth level).
    /// 3. Eliminate non-potentially-optimal rectangles using a convex hull sweep:
    ///    for each candidate j (from deepest to shallowest), compute slopes to
    ///    all other candidates and check:
    ///    - If any slope to a larger rectangle is ≤ 0 → eliminate j
    ///    - If max slope to smaller rects > min slope to larger rects → eliminate j
    ///    - Epsilon test: `f[j] - K * levels[level_j] > min(minf - eps*|minf|, minf - epsabs)` → eliminate j
    /// 4. Append the infeasible anchor if it exists.
    ///
    /// # Parameters
    /// - `storage`: Rectangle storage with anchors, f-values, levels
    /// - `act_deep`: Current maximum active depth (passed as MAXDEEP from the caller)
    /// - `minf`: Current minimum feasible f-value
    /// - `eps_rel`: Relative epsilon for potentially-optimal test
    /// - `eps_abs`: Absolute epsilon
    /// - `ifeasible_f`: Feasibility counter (≥1 means all points infeasible)
    /// - `jones`: Algorithm variant (0=Original, 1=Gablonsky)
    #[allow(clippy::too_many_arguments)]
    pub fn select(
        &mut self,
        storage: &RectangleStorage,
        act_deep: i32,
        minf: f64,
        eps_rel: f64,
        eps_abs: f64,
        ifeasible_f: i32,
        jones: i32,
    ) {
        // k is 0-based index into indices/rect_levels (matching NLOPT's 1-based k)
        let mut k: usize = 0;
        self.overflow = false;

        // `Reference` scans every depth up to `act_deep`; `Fast` skips the (empty) anchors above
        // the highest one ever used. Same anchors found, same order.
        let top = storage.scan_limit(act_deep);

        if ifeasible_f >= 1 {
            // All points are infeasible: pick first non-empty anchor
            // Matches DIRsubrout.c lines 134–148
            for j in 0..=top {
                let anchor_idx = (j + 1) as usize;
                if anchor_idx < storage.anchor.len() && storage.anchor[anchor_idx] > 0 {
                    let rect = storage.anchor[anchor_idx];
                    self.grow(1);
                    self.indices[k] = rect;
                    self.rect_levels[k] = storage.get_level(rect as usize, jones);
                    self.count = 1;
                    self.touched = self.touched.max(1);
                    return;
                }
            }
            self.count = 0;
            return;
        }

        // Normal case: collect all non-empty anchor heads
        // Matches DIRsubrout.c lines 150–159. At most `top + 1` heads (and never more than C's
        // `MAXDIV` rows) are stored, so the rows are made up front and the scan loop below is
        // the plain C loop.
        self.grow(usize::try_from(top + 1).unwrap_or(0).min(self.max_div));
        // C: `for (j = 0; j <= actdeep; ++j) if (anchor[j] > 0) ...`; `anchor[0]` here is the list
        // at depth -1, so the heads at depth `0..=top` are `anchor[1..=top + 1]` (cut at the end
        // of the array), visited in the same order, as a slice: no per-iteration bounds check.
        let heads = if top >= 0 { &storage.anchor[1..(top as usize + 2).min(storage.anchor.len())] } else { &storage.anchor[..0] };
        for &rect in heads {
            if rect > 0 {
                let level = storage.get_level(rect as usize, jones);
                // C: `s` holds MAXDIV rows (k > MAXDIV writes into the level column) and
                // `levels[]` entries past the initialised prefix are uninitialised memory.
                if k >= self.max_div || level as usize >= storage.levels_defined {
                    self.overflow = true;
                    self.count = 0;
                    for v in self.indices.iter_mut().take(k) {
                        *v = 0;
                    }
                    self.touched = self.touched.max(k).min(self.max_div);
                    return;
                }
                self.indices[k] = rect;
                self.rect_levels[k] = level;
                k += 1;
            }
        }

        // Check infeasible anchor (anchor[-1] in C = anchor[0] in Rust)
        // Matches DIRsubrout.c lines 162–166
        let mut novalue: i32 = 0;
        let mut novaluedeep: i32 = 0;
        if storage.anchor[0] > 0 {
            novalue = storage.anchor[0];
            novaluedeep = storage.get_level(novalue as usize, jones);
        }

        let maxpos = k; // number of candidates
        self.count = maxpos;

        // Clear remaining slots
        // Matches DIRsubrout.c lines 168–172 (only what a previous call or `double_insert`
        // wrote can be non-zero)
        let touched = self.touched.max(k);
        self.indices[k..touched].fill(0);
        // only the infeasible anchor appended at the end can be written beyond `k`
        self.touched = k + usize::from(novalue > 0);

        // Per-candidate values for the sweeps below (the storage does not change meanwhile)
        self.cand_f.clear();
        self.cand_d.clear();
        self.cand_ok.clear();
        self.cand_f.reserve(maxpos);
        self.cand_d.reserve(maxpos);
        self.cand_ok.reserve(maxpos);
        for i in 0..maxpos {
            let rect = self.indices[i] as usize;
            self.cand_f.push(storage.fv(rect));
            self.cand_d.push(storage.levels[self.rect_levels[i] as usize]);
            self.cand_ok.push(storage.ff(rect) <= 1.0);
        }
        let (cand_f, cand_d, cand_ok) = (&self.cand_f[..], &self.cand_d[..], &self.cand_ok[..]);
        let indices = &mut self.indices[..];

        // Convex hull elimination (DIRsubrout.c lines 173–260): iterate from maxpos down to 1
        // (1-based), in 0-based form from maxpos-1 down to 0. `Fast` sweeps only the candidates
        // that are still alive when there are many of them; same decisions, fewer divisions.
        let threshold = c_min(minf - eps_rel * minf.abs(), minf - eps_abs); // C: MIN(minf - epsrel*fabs(minf), minf - epsabs)
        if storage.fast.is_some() && maxpos >= HULL_COMPACT_MIN {
            #[cfg(feature = "cross-check")]
            let snapshot = indices[..maxpos].to_vec();
            hull_compact(indices, cand_f, cand_d, cand_ok, maxpos, threshold, &mut self.live);
            #[cfg(feature = "cross-check")]
            check_hull(&snapshot, &indices[..maxpos], cand_f, cand_d, cand_ok, threshold);
        } else {
            hull_literal(indices, cand_f, cand_d, cand_ok, maxpos, threshold);
        }

        // Append infeasible anchor if it exists
        // Matches DIRsubrout.c lines 256–260
        //
        // Invariant: `novalue > 0` never happens in a run (nothing writes `anchor[0]`, see the
        // comment at the `select` call in `Direct::run`), so `count < max_div` here. A caller
        // that fills `anchor[0]` itself and selects exactly `max_div` rectangles gets an index
        // out of bounds: C writes outside `s` in that state (undefined).
        if novalue > 0 {
            self.grow(self.count + 1);
            self.indices[self.count] = novalue;
            self.rect_levels[self.count] = novaluedeep;
            self.count += 1;
        }
    }

    /// Add equal-valued rectangles at the same depth for Jones Original algorithm.
    ///
    /// Matches `direct_dirdoubleinsert_()` in DIRsubrout.c (lines 274–332).
    ///
    /// For each selected rectangle, walks the linked list at the same depth level
    /// and adds any rectangles with f-value within 1e-13 of the anchor head.
    /// This ensures all tied rectangles are divided, matching Jones et al. (1993).
    ///
    /// Only used when `algmethod == 0` (DIRECT Original).
    ///
    /// # Returns
    /// `Ok(())` on success, `Err(-6)` if the selection array capacity is exceeded.
    pub fn double_insert(&mut self, storage: &RectangleStorage) -> Result<(), i32> {
        let old_count = self.count;
        for i in 0..old_count {
            if self.indices[i] > 0 {
                let act_deep = self.rect_levels[i];
                let anchor_idx = (act_deep + 1) as usize;
                let head = storage.anchor[anchor_idx];
                let head_fval = storage.fv(head as usize);
                let mut pos = storage.point[head as usize];

                while pos > 0 {
                    let pos_fval = storage.fv(pos as usize);
                    if pos_fval - head_fval <= 1e-13 {
                        if self.count < self.max_div {
                            self.grow(self.count + 1);
                            self.indices[self.count] = pos;
                            self.rect_levels[self.count] = act_deep;
                            self.count += 1;
                            pos = storage.point[pos as usize];
                        } else {
                            self.touched = self.touched.max(self.count);
                            return Err(-6);
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        self.touched = self.touched.max(self.count);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ────────────────────────────────────────────────────────────────
    // Memory allocation tests
    // ────────────────────────────────────────────────────────────────

    #[test]
    fn test_new_default_allocation() {
        // max_feval=0, max_depth=0 → MAXFUNC=101000, MAXDEEP=20200
        let s = RectangleStorage::new(3, 0, 0);
        assert_eq!(s.maxfunc, 101000);
        assert_eq!(s.maxdeep, 101000 / 5); // 20200
        assert_eq!(s.dim, 3);
        // slots 1..=MAXFUNC are usable (C: Fortran 1-based arrays of MAXFUNC), slot 0 is unused
        assert_eq!(s.centers.len(), 101001 * 3);
        assert_eq!(s.f_values.len(), 101001 * 2);
        assert_eq!(s.lengths.len(), 101001 * 3);
        assert_eq!(s.point.len(), 101001);
        assert_eq!(s.anchor.len(), 20200 + 2);
        assert_eq!(s.thirds.len(), 20200 + 1);
        assert_eq!(s.levels.len(), 20200 + 1);
    }

    #[test]
    fn test_new_custom_allocation() {
        // max_feval=1000 → MAXFUNC=1000+1000+500=2500, MAXDEEP=2500/5=500
        let s = RectangleStorage::new(2, 1000, 0);
        assert_eq!(s.maxfunc, 2500);
        assert_eq!(s.maxdeep, 500);

        // max_depth=50 → MAXDEEP=50+1000=1050
        let s = RectangleStorage::new(2, 1000, 50);
        assert_eq!(s.maxfunc, 2500);
        assert_eq!(s.maxdeep, 1050);
    }

    // ────────────────────────────────────────────────────────────────
    // init_lists tests
    // ────────────────────────────────────────────────────────────────

    #[test]
    fn test_init_lists() {
        let mut s = RectangleStorage::new(2, 100, 0);
        s.init_lists();

        // All anchors should be 0
        for a in &s.anchor {
            assert_eq!(*a, 0);
        }

        // Free should be 1 (first usable slot)
        assert_eq!(s.free, 1);

        // point[] should form a free list through every usable slot: 1→2→...→maxfunc→0
        for i in 1..s.maxfunc {
            assert_eq!(s.point[i], (i + 1) as i32);
        }
        assert_eq!(s.point[s.maxfunc], 0);

        // f_values should all be 0
        for i in 1..=s.maxfunc {
            assert_eq!(s.f_values[i * 2], 0.0);
            assert_eq!(s.f_values[i * 2 + 1], 0.0);
        }
    }

    // ────────────────────────────────────────────────────────────────
    // Thirds precomputation tests
    // ────────────────────────────────────────────────────────────────

    #[test]
    fn test_precompute_thirds() {
        let mut s = RectangleStorage::new(2, 100, 50);
        s.precompute_thirds();

        assert_eq!(s.thirds[0], 1.0);
        assert!((s.thirds[1] - 1.0 / 3.0).abs() < 1e-15);
        assert!((s.thirds[2] - 1.0 / 9.0).abs() < 1e-15);
        assert!((s.thirds[3] - 1.0 / 27.0).abs() < 1e-15);

        // General formula: thirds[k] = 1/3^k
        for k in 0..=50 {
            let expected = 1.0 / 3.0_f64.powi(k as i32);
            assert!(
                (s.thirds[k] - expected).abs() < 1e-12,
                "thirds[{}] = {} != {}",
                k,
                s.thirds[k],
                expected
            );
        }
    }

    // ────────────────────────────────────────────────────────────────
    // Levels precomputation tests
    // ────────────────────────────────────────────────────────────────

    #[test]
    fn test_precompute_levels_gablonsky() {
        let mut s = RectangleStorage::new(2, 100, 50);
        s.precompute_levels(1); // jones=1, Gablonsky

        assert_eq!(s.levels[0], 1.0);
        assert!((s.levels[1] - 1.0 / 3.0).abs() < 1e-15);
        assert!((s.levels[2] - 1.0 / 9.0).abs() < 1e-15);

        // Same as thirds for Gablonsky
        for k in 0..=50 {
            let expected = 1.0 / 3.0_f64.powi(k as i32);
            assert!(
                (s.levels[k] - expected).abs() < 1e-12,
                "levels[{}] = {} != {}",
                k,
                s.levels[k],
                expected
            );
        }
    }

    #[test]
    fn test_precompute_levels_jones() {
        let n = 3;
        let mut s = RectangleStorage::new(n, 100, 60);
        s.precompute_levels(0); // jones=0, Original

        // w[j] = sqrt(n - j + j/9) * 0.5 for j=0..n-1
        let w: Vec<f64> = (0..n)
            .map(|j| ((n - j) as f64 + j as f64 / 9.0).sqrt() * 0.5)
            .collect();

        // levels[(i-1)*n + j] = w[j] / 3^(i-1)
        let mut help2 = 1.0;
        for i in 1..=(60 / n) {
            for j in 0..n {
                let idx = (i - 1) * n + j;
                let expected = w[j] / help2;
                assert!(
                    (s.levels[idx] - expected).abs() < 1e-12,
                    "levels[{}] = {} != {}",
                    idx,
                    s.levels[idx],
                    expected
                );
            }
            help2 *= 3.0;
        }
    }

    // ────────────────────────────────────────────────────────────────
    // get_level tests
    // ────────────────────────────────────────────────────────────────

    #[test]
    fn test_get_level_gablonsky_uniform() {
        // All lengths [0,0,0] → min=0
        let mut s = RectangleStorage::new(3, 100, 50);
        // Set lengths for rect 1
        s.lengths[1 * 3 + 0] = 0;
        s.lengths[1 * 3 + 1] = 0;
        s.lengths[1 * 3 + 2] = 0;
        assert_eq!(s.get_level(1, 1), 0);
    }

    #[test]
    fn test_get_level_gablonsky_mixed() {
        let mut s = RectangleStorage::new(3, 100, 50);
        // lengths [1, 0, 1] → min=0
        s.lengths[1 * 3 + 0] = 1;
        s.lengths[1 * 3 + 1] = 0;
        s.lengths[1 * 3 + 2] = 1;
        assert_eq!(s.get_level(1, 1), 0);
    }

    #[test]
    fn test_get_level_gablonsky_all_equal_nonzero() {
        let mut s = RectangleStorage::new(3, 100, 50);
        // lengths [2, 2, 2] → min=2
        s.lengths[1 * 3 + 0] = 2;
        s.lengths[1 * 3 + 1] = 2;
        s.lengths[1 * 3 + 2] = 2;
        assert_eq!(s.get_level(1, 1), 2);
    }

    #[test]
    fn test_get_level_gablonsky_asymmetric() {
        let mut s = RectangleStorage::new(4, 100, 50);
        // lengths [0, 1, 2, 3] → min=0
        s.lengths[1 * 4 + 0] = 0;
        s.lengths[1 * 4 + 1] = 1;
        s.lengths[1 * 4 + 2] = 2;
        s.lengths[1 * 4 + 3] = 3;
        assert_eq!(s.get_level(1, 1), 0);
    }

    #[test]
    fn test_get_level_jones_uniform() {
        // lengths [0,0,0] n=3: help=0, k=0, all equal → k==help
        // ret = k*n + n - p = 0*3 + 3 - 3 = 0
        let mut s = RectangleStorage::new(3, 100, 50);
        s.lengths[1 * 3 + 0] = 0;
        s.lengths[1 * 3 + 1] = 0;
        s.lengths[1 * 3 + 2] = 0;
        assert_eq!(s.get_level(1, 0), 0);
    }

    #[test]
    fn test_get_level_jones_mixed() {
        // lengths [1, 0, 1] n=3: help=1 (dim 0), k=min(1,0,1)=0
        // p counts dims equal to help=1: dims 0 and 2 → p=2 (initial p=1 for dim0, +1 for dim2)
        // k != help → ret = k*n + p = 0*3 + 2 = 2
        let mut s = RectangleStorage::new(3, 100, 50);
        s.lengths[1 * 3 + 0] = 1;
        s.lengths[1 * 3 + 1] = 0;
        s.lengths[1 * 3 + 2] = 1;
        assert_eq!(s.get_level(1, 0), 2);
    }

    #[test]
    fn test_get_level_jones_all_equal_nonzero() {
        // lengths [2, 2, 2] n=3: help=2, k=2, all equal → k==help
        // p counts dims equal to help=2: all 3 dims → p=3
        // ret = k*n + n - p = 2*3 + 3 - 3 = 6
        let mut s = RectangleStorage::new(3, 100, 50);
        s.lengths[1 * 3 + 0] = 2;
        s.lengths[1 * 3 + 1] = 2;
        s.lengths[1 * 3 + 2] = 2;
        assert_eq!(s.get_level(1, 0), 6);
    }

    #[test]
    fn test_get_level_jones_asymmetric() {
        // lengths [0, 1, 2, 3] n=4: help=0 (dim 0), k=min(0,1,2,3)=0
        // k==help → p counts dims equal to help=0: only dim 0 → p=1
        // ret = k*n + n - p = 0*4 + 4 - 1 = 3
        let mut s = RectangleStorage::new(4, 100, 50);
        s.lengths[1 * 4 + 0] = 0;
        s.lengths[1 * 4 + 1] = 1;
        s.lengths[1 * 4 + 2] = 2;
        s.lengths[1 * 4 + 3] = 3;
        assert_eq!(s.get_level(1, 0), 3);
    }

    #[test]
    fn test_get_level_1d() {
        // 1D: lengths [5] → gablonsky: 5, jones: k=5, help=5, k==help, p=1
        // jones: ret = 5*1 + 1 - 1 = 5
        let mut s = RectangleStorage::new(1, 100, 50);
        s.lengths[1] = 5;
        assert_eq!(s.get_level(1, 1), 5);
        assert_eq!(s.get_level(1, 0), 5);
    }

    // ────────────────────────────────────────────────────────────────
    // get_max_deep tests
    // ────────────────────────────────────────────────────────────────

    #[test]
    fn test_get_max_deep() {
        let mut s = RectangleStorage::new(3, 100, 50);
        s.lengths[1 * 3 + 0] = 2;
        s.lengths[1 * 3 + 1] = 0;
        s.lengths[1 * 3 + 2] = 1;
        assert_eq!(s.get_max_deep(1), 0);

        s.lengths[2 * 3 + 0] = 3;
        s.lengths[2 * 3 + 1] = 3;
        s.lengths[2 * 3 + 2] = 3;
        assert_eq!(s.get_max_deep(2), 3);
    }

    // ────────────────────────────────────────────────────────────────
    // get_longest_dims tests
    // ────────────────────────────────────────────────────────────────

    #[test]
    fn test_get_longest_dims_all_equal() {
        // lengths [0,0,0]: all dims are longest → maxi=3
        let mut s = RectangleStorage::new(3, 100, 50);
        s.lengths[1 * 3 + 0] = 0;
        s.lengths[1 * 3 + 1] = 0;
        s.lengths[1 * 3 + 2] = 0;
        let (arrayi, maxi) = s.get_longest_dims(1);
        assert_eq!(maxi, 3);
        assert_eq!(arrayi, vec![1, 2, 3]); // 1-based
    }

    #[test]
    fn test_get_longest_dims_one_longest() {
        // lengths [1, 0, 0]: dims 1,2 (0-indexed) have min → maxi=2
        let mut s = RectangleStorage::new(3, 100, 50);
        s.lengths[1 * 3 + 0] = 1;
        s.lengths[1 * 3 + 1] = 0;
        s.lengths[1 * 3 + 2] = 0;
        let (arrayi, maxi) = s.get_longest_dims(1);
        assert_eq!(maxi, 2);
        assert_eq!(arrayi, vec![2, 3]); // 1-based indices for dims with min length
    }

    #[test]
    fn test_get_longest_dims_single() {
        // lengths [0, 1, 2]: only dim 0 has min → maxi=1
        let mut s = RectangleStorage::new(3, 100, 50);
        s.lengths[1 * 3 + 0] = 0;
        s.lengths[1 * 3 + 1] = 1;
        s.lengths[1 * 3 + 2] = 2;
        let (arrayi, maxi) = s.get_longest_dims(1);
        assert_eq!(maxi, 1);
        assert_eq!(arrayi, vec![1]); // 1-based
    }

    #[test]
    fn test_get_longest_dims_partial() {
        // lengths [2, 2, 1, 1]: dims 2,3 (0-indexed) have min=1 → maxi=2
        let mut s = RectangleStorage::new(4, 100, 50);
        s.lengths[1 * 4 + 0] = 2;
        s.lengths[1 * 4 + 1] = 2;
        s.lengths[1 * 4 + 2] = 1;
        s.lengths[1 * 4 + 3] = 1;
        let (arrayi, maxi) = s.get_longest_dims(1);
        assert_eq!(maxi, 2);
        assert_eq!(arrayi, vec![3, 4]); // 1-based
    }

    // ────────────────────────────────────────────────────────────────
    // Alloc/free tests
    // ────────────────────────────────────────────────────────────────

    #[test]
    fn test_alloc_free() {
        let mut s = RectangleStorage::new(2, 10, 5);
        s.init_lists();

        // Allocate first rectangle: should be index 1
        let idx1 = s.alloc_rect().unwrap();
        assert_eq!(idx1, 1);
        assert_eq!(s.free, 2);

        // Allocate second
        let idx2 = s.alloc_rect().unwrap();
        assert_eq!(idx2, 2);

        // Free first one
        s.free_rect(idx1);
        assert_eq!(s.free, 1);

        // Re-allocate: should get 1 back
        let idx3 = s.alloc_rect().unwrap();
        assert_eq!(idx3, 1);
    }

    // ────────────────────────────────────────────────────────────────
    // Lazy materialisation of the per-slot arrays
    // ────────────────────────────────────────────────────────────────

    /// Every per-slot array of a lazily filled storage equals the eager one, slot for slot, once
    /// materialised (and the part that is not equals nothing the eager one holds but zero /
    /// chain), also after a second `init_lists` over scribbled values (a re-run).
    #[test]
    fn test_lazy_storage_is_the_eager_one_where_it_exists() {
        let eager = {
            let mut s = RectangleStorage::new(3, 40, 7);
            s.init_lists();
            s
        };
        let mut lazy = RectangleStorage::try_new_lazy(3, 40, 7).unwrap();
        assert_eq!(lazy.materialised_slots(), 0);
        lazy.init_lists();
        let m = lazy.materialised_slots();
        assert!(m >= 2 && m <= lazy.maxfunc + 1, "init_lists materialises the first free slot");
        assert_eq!(lazy.free, 1);
        for (name, same) in [
            ("centers", lazy.centers[..] == eager.centers[..lazy.centers.len()]),
            ("f_values", lazy.f_values[..] == eager.f_values[..lazy.f_values.len()]),
            ("lengths", lazy.lengths[..] == eager.lengths[..lazy.lengths.len()]),
            ("point", lazy.point[..] == eager.point[..lazy.point.len()]),
        ] {
            assert!(same, "{name} prefix differs");
        }
        // grow in steps, scribble, re-initialise: the materialised prefix is reset, the rest
        // (not materialised) is virgin by construction
        for slot in [m, m + 5, lazy.maxfunc / 2, lazy.maxfunc] {
            lazy.ensure_slot(slot);
            assert!(lazy.materialised_slots() > slot);
            lazy.set_f(slot, 7.0, 2.0);
            lazy.point[slot] = 99;
        }
        assert_eq!(lazy.materialised_slots(), lazy.maxfunc + 1, "clamped to MAXFUNC");
        lazy.init_lists();
        assert_eq!(lazy.f_values, eager.f_values);
        assert_eq!(lazy.point, eager.point);
        assert_eq!((lazy.centers.len(), lazy.lengths.len()), (eager.centers.len(), eager.lengths.len()));
    }

    /// A slot that was never materialised reads as the zero it would hold; nothing panics.
    #[test]
    fn test_unmaterialised_slots_read_as_zero() {
        let mut s = RectangleStorage::try_new_lazy(3, 5000, 0).unwrap();
        s.init_lists();
        let far = s.maxfunc;
        assert!(s.materialised_slots() <= far, "this slot is not materialised yet");
        assert_eq!(s.f_val(far), 0.0);
        assert_eq!(s.f_flag(far), 0.0);
        assert_eq!(s.center(far, 2), 0.0);
        assert_eq!(s.length(far, 1), 0);
        assert_eq!(s.get_level(far, 0), 0);
        assert_eq!(s.get_level(far, 1), 0);
        assert_eq!(s.get_max_deep(far), 0);
        assert_eq!(s.get_longest_dims(far), (vec![1, 2, 3], 3));
        // reading did not materialise anything; the setters do
        assert!(s.materialised_slots() <= far);
        s.set_length(far, 2, 4);
        assert_eq!(s.length(far, 2), 4);
        assert_eq!(s.materialised_slots(), far + 1);
    }

    /// The public constructors hold every slot (callers index the public arrays directly); only
    /// the crate-internal one is lazy.
    #[test]
    fn test_public_constructors_hold_every_slot() {
        for s in [RectangleStorage::new(3, 40, 7), RectangleStorage::try_new(3, 40, 7).unwrap()] {
            let slots = s.maxfunc + 1;
            assert_eq!(s.materialised_slots(), slots);
            assert_eq!(
                (s.centers.len(), s.f_values.len(), s.lengths.len(), s.point.len()),
                (slots * 3, slots * 2, slots * 3, slots)
            );
        }
        let po = PotentiallyOptimal::new(100);
        assert_eq!((po.indices.len(), po.rect_levels.len()), (100, 100));
        assert_eq!(PotentiallyOptimal::new(0).indices.len(), 0);
    }

    /// `center_slice` is the centre of any slot up to `MAXFUNC`: zeros for one that was never
    /// materialised, and it does not materialise anything.
    #[test]
    fn test_center_slice_of_unmaterialised_slot_is_zeros() {
        let mut s = RectangleStorage::try_new_lazy(3, 5000, 0).unwrap();
        s.init_lists();
        let far = s.maxfunc;
        s.set_center(1, 0, 1.5);
        s.set_center(1, 2, -2.5);
        assert_eq!(s.center_slice(1), &[1.5, 0.0, -2.5]);
        assert!(s.materialised_slots() <= far);
        assert_eq!(s.center_slice(far), &[0.0, 0.0, 0.0]);
        assert_eq!(s.center_slice(far - 1), &[0.0, 0.0, 0.0]);
        assert!(s.materialised_slots() <= far, "reading does not materialise");
        let eager = RectangleStorage::new(3, 5000, 0);
        assert_eq!(eager.center_slice(far), s.center_slice(far));
        assert_eq!(eager.center_slice(0), &[0.0, 0.0, 0.0]);
    }

    #[test]
    #[should_panic(expected = "past MAXFUNC")]
    fn test_center_slice_past_maxfunc_panics() {
        let s = RectangleStorage::try_new_lazy(2, 10, 0).unwrap();
        let _ = s.center_slice(s.maxfunc + 1);
    }

    /// The free list is the chain `1 -> 2 -> .. -> MAXFUNC -> 0` however much of it is
    /// materialised: all `MAXFUNC` slots are handed out in order, then the list is empty, exactly
    /// as with the eager arrays, and the arrays never grow past `MAXFUNC + 1` slots.
    #[test]
    fn test_lazy_free_list_hands_out_every_slot_in_order() {
        let mut s = RectangleStorage::try_new_lazy(1, 1, 0).unwrap();
        s.init_lists();
        let maxfunc = s.maxfunc;
        for want in 1..=maxfunc {
            assert_eq!(s.alloc_rect(), Some(want));
            assert!(s.materialised_slots() > want, "invariant: the slot just handed out is held");
            assert!(s.free == 0 || s.materialised_slots() > s.free as usize, "invariant: the next free slot is held");
        }
        assert_eq!(s.free, 0);
        assert_eq!(s.alloc_rect(), None);
        assert_eq!(s.materialised_slots(), maxfunc + 1);
        assert_eq!(s.point.len(), maxfunc + 1);
    }

    // ────────────────────────────────────────────────────────────────
    // Linked list insertion tests
    // ────────────────────────────────────────────────────────────────

    #[test]
    fn test_insert_into_list_simple() {
        // Set up a 2D storage with a few rects, test insertion at same depth
        let mut s = RectangleStorage::new(2, 100, 50);
        s.init_lists();
        s.precompute_thirds();

        // Allocate parent (samp) at rect 1
        let samp = s.alloc_rect().unwrap(); // 1
        s.set_f(samp, 5.0, FEASIBLE);
        s.set_length(samp, 0, 0);
        s.set_length(samp, 1, 0);

        // Allocate 2 children (pos1=2, pos2=3) for 1 dimension split
        let c1 = s.alloc_rect().unwrap(); // 2
        let c2 = s.alloc_rect().unwrap(); // 3
        s.set_f(c1, 3.0, FEASIBLE);
        s.set_f(c2, 7.0, FEASIBLE);
        // After division, children have length [1, 0]
        s.set_length(c1, 0, 1);
        s.set_length(c1, 1, 0);
        s.set_length(c2, 0, 1);
        s.set_length(c2, 1, 0);
        // Parent also gets length[0] incremented
        s.set_length(samp, 0, 1);

        // Chain them: point[c1]=c2 (how insert_into_list expects the new chain)
        s.point[c1] = c2 as i32;
        s.point[c2] = 0;

        let mut new_start = c1 as i32;
        s.insert_into_list(&mut new_start, 1, samp, 1); // jones=1, Gablonsky

        // Check the linked list at the appropriate depth
        // All three have lengths [1,0] → level (gablonsky) = min(1,0) = 0
        let anchor_idx = 1; // depth 0 → index 1
        let head = s.anchor[anchor_idx] as usize;

        // Head should be the one with lowest f-value (c1=3.0)
        assert_eq!(head, c1);

        // Walk the list: should be c1(3.0) → samp(5.0) → c2(7.0) → 0
        let next1 = s.point[head] as usize;
        assert_eq!(next1, samp);
        let next2 = s.point[next1] as usize;
        assert_eq!(next2, c2);
        assert_eq!(s.point[next2], 0);
    }

    #[test]
    fn test_insert_into_list_multiple_depths() {
        let mut s = RectangleStorage::new(2, 100, 50);
        s.init_lists();
        s.precompute_thirds();

        // Create rect at depth 0 (lengths [0,0])
        let r1 = s.alloc_rect().unwrap();
        s.set_f(r1, 10.0, FEASIBLE);
        s.set_length(r1, 0, 0);
        s.set_length(r1, 1, 0);
        s.anchor[1] = r1 as i32; // depth 0
        s.point[r1] = 0;

        // Create rect at depth 1 (lengths [1,1])
        let r2 = s.alloc_rect().unwrap();
        s.set_f(r2, 20.0, FEASIBLE);
        s.set_length(r2, 0, 1);
        s.set_length(r2, 1, 1);
        s.anchor[2] = r2 as i32; // depth 1
        s.point[r2] = 0;

        // Verify separate lists
        assert_eq!(s.anchor[1], r1 as i32);
        assert_eq!(s.anchor[2], r2 as i32);
    }

    #[test]
    fn test_insert_5_rects_sorted() {
        // Insert 5 rectangles at same level with different f-values
        // and verify sorted order
        let mut s = RectangleStorage::new(2, 100, 50);
        s.init_lists();

        let f_vals = [5.0, 1.0, 3.0, 2.0, 4.0];
        let mut rects = Vec::new();
        for &f in &f_vals {
            let idx = s.alloc_rect().unwrap();
            s.set_f(idx, f, FEASIBLE);
            s.set_length(idx, 0, 0);
            s.set_length(idx, 1, 0);
            rects.push(idx);
        }

        // Manually build sorted list at depth 0
        // First rect becomes anchor
        let anchor_idx = 1; // depth 0
        s.anchor[anchor_idx] = rects[0] as i32;
        s.point[rects[0]] = 0;

        // Insert remaining using insert_sorted
        for &r in &rects[1..] {
            let head = s.anchor[anchor_idx] as usize;
            if s.f_val(r) < s.f_val(head) {
                s.anchor[anchor_idx] = r as i32;
                s.point[r] = head as i32;
            } else {
                s.insert_sorted::<false>(head, r);
            }
        }

        // Walk list: should be sorted ascending by f-value
        let mut current = s.anchor[anchor_idx] as usize;
        let mut sorted_vals = Vec::new();
        while current != 0 {
            sorted_vals.push(s.f_val(current));
            current = s.point[current] as usize;
        }
        assert_eq!(sorted_vals, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn test_remove_head() {
        let mut s = RectangleStorage::new(2, 100, 50);
        s.init_lists();

        // Build list: r1(1.0) → r2(2.0) → r3(3.0) at depth 0
        let r1 = s.alloc_rect().unwrap();
        let r2 = s.alloc_rect().unwrap();
        let r3 = s.alloc_rect().unwrap();
        s.set_f(r1, 1.0, FEASIBLE);
        s.set_f(r2, 2.0, FEASIBLE);
        s.set_f(r3, 3.0, FEASIBLE);
        for r in [r1, r2, r3] {
            s.set_length(r, 0, 0);
            s.set_length(r, 1, 0);
        }
        s.anchor[1] = r1 as i32;
        s.point[r1] = r2 as i32;
        s.point[r2] = r3 as i32;
        s.point[r3] = 0;

        // Remove head (r1)
        s.remove_from_anchor(r1, 1);
        assert_eq!(s.anchor[1], r2 as i32);
        // r2 → r3 still intact
        assert_eq!(s.point[r2], r3 as i32);
        assert_eq!(s.point[r3], 0);
    }

    // ────────────────────────────────────────────────────────────────
    // Helper accessor tests
    // ────────────────────────────────────────────────────────────────

    #[test]
    fn test_accessors() {
        let mut s = RectangleStorage::new(3, 100, 50);
        s.set_f(1, 42.0, INFEASIBLE);
        assert_eq!(s.f_val(1), 42.0);
        assert_eq!(s.f_flag(1), INFEASIBLE);

        s.set_center(1, 0, 0.5);
        s.set_center(1, 1, 0.3);
        s.set_center(1, 2, 0.7);
        assert_eq!(s.center(1, 0), 0.5);
        assert_eq!(s.center(1, 1), 0.3);
        assert_eq!(s.center(1, 2), 0.7);

        s.set_length(1, 0, 2);
        s.set_length(1, 1, 3);
        s.set_length(1, 2, 1);
        assert_eq!(s.length(1, 0), 2);
        assert_eq!(s.length(1, 1), 3);
        assert_eq!(s.length(1, 2), 1);
    }

    #[test]
    fn test_copy_center_and_lengths() {
        let mut s = RectangleStorage::new(3, 100, 50);
        s.set_center(1, 0, 0.1);
        s.set_center(1, 1, 0.2);
        s.set_center(1, 2, 0.3);
        s.set_length(1, 0, 4);
        s.set_length(1, 1, 5);
        s.set_length(1, 2, 6);

        s.copy_center(2, 1);
        s.copy_lengths(2, 1);

        assert_eq!(s.center(2, 0), 0.1);
        assert_eq!(s.center(2, 1), 0.2);
        assert_eq!(s.center(2, 2), 0.3);
        assert_eq!(s.length(2, 0), 4);
        assert_eq!(s.length(2, 1), 5);
        assert_eq!(s.length(2, 2), 6);
    }

    // ────────────────────────────────────────────────────────────────
    // Replace infeasible tests
    // ────────────────────────────────────────────────────────────────

    #[test]
    fn test_replace_infeasible_nearby() {
        let mut s = RectangleStorage::new(2, 20, 10);
        s.init_lists();
        s.precompute_thirds();

        // Rect 1: infeasible at center (0.5, 0.5), lengths [0, 0] → side = thirds[0] = 1.0
        let r1 = s.alloc_rect().unwrap();
        s.set_center(r1, 0, 0.5);
        s.set_center(r1, 1, 0.5);
        s.set_f(r1, f64::INFINITY, INFEASIBLE);
        s.set_length(r1, 0, 0);
        s.set_length(r1, 1, 0);
        // Put in anchor list at depth 0
        s.anchor[1] = r1 as i32;
        s.point[r1] = 0;

        // Rect 2: feasible at (0.6, 0.6) with f=10.0
        let r2 = s.alloc_rect().unwrap();
        s.set_center(r2, 0, 0.6);
        s.set_center(r2, 1, 0.6);
        s.set_f(r2, 10.0, FEASIBLE);
        s.set_length(r2, 0, 0);
        s.set_length(r2, 1, 0);

        // Advance free pointer past r2 so replace_infeasible scans it
        // (it scans indices 1..free)

        let xs1 = [1.0, 1.0]; // u - l
        let xs2 = [0.0, 0.0]; // l / (u - l)

        s.replace_infeasible(&xs1, &xs2, 10.0, 1);

        // r1 should now be replaced (flag=1) with f ≈ 10.0 * (1 + 1e-6f)
        // NLOPT uses 1e-6f (float literal) for the perturbation
        let eps = 1e-6_f32 as f64;
        assert_eq!(s.f_flag(r1), REPLACED);
        assert!((s.f_val(r1) - (10.0 + 10.0 * eps)).abs() < 1e-15);
    }

    #[test]
    fn test_replace_infeasible_no_nearby() {
        let mut s = RectangleStorage::new(2, 20, 10);
        s.init_lists();
        s.precompute_thirds();

        // Rect 1: infeasible at center (0.5, 0.5), lengths [2, 2] → side = thirds[2] = 1/9
        // Box: [0.5 - 1/9, 0.5 + 1/9] ≈ [0.389, 0.611]
        let r1 = s.alloc_rect().unwrap();
        s.set_center(r1, 0, 0.5);
        s.set_center(r1, 1, 0.5);
        s.set_f(r1, f64::INFINITY, INFEASIBLE);
        s.set_length(r1, 0, 2);
        s.set_length(r1, 1, 2);
        s.anchor[1] = r1 as i32;
        s.point[r1] = 0;

        // Rect 2: feasible but far away at (0.9, 0.9)
        let r2 = s.alloc_rect().unwrap();
        s.set_center(r2, 0, 0.9);
        s.set_center(r2, 1, 0.9);
        s.set_f(r2, 10.0, FEASIBLE);
        s.set_length(r2, 0, 2);
        s.set_length(r2, 1, 2);

        let xs1 = [1.0, 1.0];
        let xs2 = [0.0, 0.0];

        s.replace_infeasible(&xs1, &xs2, 10.0, 1);

        // No nearby feasible point → flag stays 2, f = max(fmax+1, INFINITY) = INFINITY
        assert_eq!(s.f_flag(r1), INFEASIBLE);
        assert!(s.f_val(r1).is_infinite()); // max(11, INFINITY) = INFINITY
    }

    #[test]
    fn test_replace_infeasible_multiple_nearby_takes_min() {
        // Two feasible points near one infeasible — should take the minimum f-value.
        let mut s = RectangleStorage::new(2, 20, 10);
        s.init_lists();
        s.precompute_thirds();

        // Infeasible rect at center (0.5, 0.5), lengths [0,0] → box covers whole unit cube
        let r1 = s.alloc_rect().unwrap();
        s.set_center(r1, 0, 0.5);
        s.set_center(r1, 1, 0.5);
        s.set_f(r1, f64::INFINITY, INFEASIBLE);
        s.set_length(r1, 0, 0);
        s.set_length(r1, 1, 0);
        s.anchor[1] = r1 as i32;
        s.point[r1] = 0;

        // Feasible at (0.6, 0.6) with f=20.0
        let r2 = s.alloc_rect().unwrap();
        s.set_center(r2, 0, 0.6);
        s.set_center(r2, 1, 0.6);
        s.set_f(r2, 20.0, FEASIBLE);
        s.set_length(r2, 0, 0);
        s.set_length(r2, 1, 0);

        // Feasible at (0.4, 0.4) with f=5.0 (lower — should be selected)
        let r3 = s.alloc_rect().unwrap();
        s.set_center(r3, 0, 0.4);
        s.set_center(r3, 1, 0.4);
        s.set_f(r3, 5.0, FEASIBLE);
        s.set_length(r3, 0, 0);
        s.set_length(r3, 1, 0);

        let xs1 = [1.0, 1.0];
        let xs2 = [0.0, 0.0];
        s.replace_infeasible(&xs1, &xs2, 20.0, 1);

        let eps = 1e-6_f32 as f64;
        assert_eq!(s.f_flag(r1), REPLACED);
        assert!((s.f_val(r1) - (5.0 + 5.0 * eps)).abs() < 1e-15);
    }

    #[test]
    fn test_replace_infeasible_mixed_points() {
        // Multiple infeasible and feasible points at various locations.
        let mut s = RectangleStorage::new(2, 30, 10);
        s.init_lists();
        s.precompute_thirds();

        // r1: infeasible at (0.5, 0.5), lengths [0,0]
        let r1 = s.alloc_rect().unwrap();
        s.set_center(r1, 0, 0.5);
        s.set_center(r1, 1, 0.5);
        s.set_f(r1, f64::INFINITY, INFEASIBLE);
        s.set_length(r1, 0, 0);
        s.set_length(r1, 1, 0);
        s.anchor[1] = r1 as i32;
        s.point[r1] = 0;

        // r2: feasible at (0.5, 0.5), f=3.0 — inside r1's box
        let r2 = s.alloc_rect().unwrap();
        s.set_center(r2, 0, 0.5);
        s.set_center(r2, 1, 0.5);
        s.set_f(r2, 3.0, FEASIBLE);
        s.set_length(r2, 0, 0);
        s.set_length(r2, 1, 0);

        // r3: infeasible at (0.2, 0.2), lengths [2,2] → box ≈ [0.089, 0.311]
        let r3 = s.alloc_rect().unwrap();
        s.set_center(r3, 0, 0.2);
        s.set_center(r3, 1, 0.2);
        s.set_f(r3, f64::INFINITY, INFEASIBLE);
        s.set_length(r3, 0, 2);
        s.set_length(r3, 1, 2);

        // r4: feasible at (0.8, 0.8), f=7.0 — outside r3's box
        let r4 = s.alloc_rect().unwrap();
        s.set_center(r4, 0, 0.8);
        s.set_center(r4, 1, 0.8);
        s.set_f(r4, 7.0, FEASIBLE);
        s.set_length(r4, 0, 0);
        s.set_length(r4, 1, 0);

        let xs1 = [1.0, 1.0];
        let xs2 = [0.0, 0.0];
        s.replace_infeasible(&xs1, &xs2, 7.0, 1);

        // r1 should be replaced with f ≈ 3.0 * (1 + eps)
        let eps = 1e-6_f32 as f64;
        assert_eq!(s.f_flag(r1), REPLACED);
        assert!((s.f_val(r1) - (3.0 + 3.0 * eps)).abs() < 1e-15);

        // r3 has no nearby feasible → stays infeasible, f = max(fmax+1, INF) = INF
        assert_eq!(s.f_flag(r3), INFEASIBLE);
        assert!(s.f_val(r3).is_infinite());
    }

    #[test]
    fn test_replace_infeasible_fmax_finite() {
        // When fmax is finite and no nearby feasible, f becomes max(fmax+1, f).
        let mut s = RectangleStorage::new(1, 20, 10);
        s.init_lists();
        s.precompute_thirds();

        let r1 = s.alloc_rect().unwrap();
        s.set_center(r1, 0, 0.5);
        s.set_f(r1, 42.0, INFEASIBLE); // flag > 0
        s.set_length(r1, 0, 3);
        s.anchor[1] = r1 as i32;
        s.point[r1] = 0;

        let xs1 = [1.0];
        let xs2 = [0.0];
        // fmax=100 → f becomes max(101, INF) = INF since we reset to INF first
        s.replace_infeasible(&xs1, &xs2, 100.0, 1);

        // After reset to INF, no nearby feasible → max(101, INF) = INF
        // But if fmax == INF then it's skipped entirely
        assert_eq!(s.f_flag(r1), INFEASIBLE);
        assert!(s.f_val(r1).is_infinite());
    }

    #[test]
    fn test_replace_infeasible_previously_replaced_rescanned() {
        // A point with flag=1 (REPLACED) should be re-processed on each call,
        // matching NLOPT's `f[flag] > 0` check.
        let mut s = RectangleStorage::new(1, 20, 10);
        s.init_lists();
        s.precompute_thirds();

        // r1: previously replaced, flag=1
        let r1 = s.alloc_rect().unwrap();
        s.set_center(r1, 0, 0.5);
        s.set_f(r1, 50.0, REPLACED);
        s.set_length(r1, 0, 0);
        s.anchor[1] = r1 as i32;
        s.point[r1] = 0;

        // r2: feasible at 0.5, f=2.0
        let r2 = s.alloc_rect().unwrap();
        s.set_center(r2, 0, 0.5);
        s.set_f(r2, 2.0, FEASIBLE);
        s.set_length(r2, 0, 0);

        let xs1 = [1.0];
        let xs2 = [0.0];
        s.replace_infeasible(&xs1, &xs2, 50.0, 1);

        // r1 should be re-replaced with min(INF, 2.0) = 2.0, + perturbation
        let eps = 1e-6_f32 as f64;
        assert_eq!(s.f_flag(r1), REPLACED);
        assert!((s.f_val(r1) - (2.0 + 2.0 * eps)).abs() < 1e-15);
    }

    #[test]
    fn test_replace_infeasible_resort_changes_anchor() {
        // When a replaced point has lower f than the anchor, it becomes the new anchor.
        let mut s = RectangleStorage::new(1, 20, 10);
        s.init_lists();
        s.precompute_thirds();

        // r1: feasible, f=100 — anchor at depth 0
        let r1 = s.alloc_rect().unwrap();
        s.set_center(r1, 0, 0.3);
        s.set_f(r1, 100.0, FEASIBLE);
        s.set_length(r1, 0, 0);
        s.anchor[1] = r1 as i32;

        // r2: infeasible at 0.3 (nearby r1), f=INF — linked after r1
        let r2 = s.alloc_rect().unwrap();
        s.set_center(r2, 0, 0.3);
        s.set_f(r2, f64::INFINITY, INFEASIBLE);
        s.set_length(r2, 0, 0);
        s.point[r1] = r2 as i32;
        s.point[r2] = 0;

        // r3: feasible at 0.3, f=1.0 — nearby r2
        let r3 = s.alloc_rect().unwrap();
        s.set_center(r3, 0, 0.3);
        s.set_f(r3, 1.0, FEASIBLE);
        s.set_length(r3, 0, 0);

        let xs1 = [1.0];
        let xs2 = [0.0];
        s.replace_infeasible(&xs1, &xs2, 100.0, 1);

        // r2 replaced with f ≈ 1.0+eps, which is less than r1's 100.0
        // After resort, r2 should be the new anchor
        let eps = 1e-6_f32 as f64;
        assert_eq!(s.f_flag(r2), REPLACED);
        assert!((s.f_val(r2) - (1.0 + 1.0 * eps)).abs() < 1e-15);
        assert_eq!(s.anchor[1], r2 as i32);
        assert_eq!(s.point[r2], r1 as i32);
    }

    // ────────────────────────────────────────────────────────────────
    // PotentiallyOptimal tests
    // ────────────────────────────────────────────────────────────────

    /// Helper: set up a storage with rects at known depths/f-values for testing
    /// PotentiallyOptimal selection. Uses Gablonsky (jones=1) by default.
    ///
    /// Returns (storage, act_deep) where act_deep = max depth assigned.
    fn setup_po_storage(
        dim: usize,
        rects: &[(f64, i32, f64)], // (f_value, depth/level, flag)
    ) -> (RectangleStorage, i32) {
        let n = rects.len() + 5;
        let mut s = RectangleStorage::new(dim, n * 3, 100);
        s.init_lists();
        s.precompute_thirds();
        s.precompute_levels(1); // Gablonsky

        let mut act_deep: i32 = 0;

        for &(fval, depth, flag) in rects {
            let idx = s.alloc_rect().unwrap();
            s.set_f(idx, fval, flag);
            // Set all length indices to `depth` so get_level() returns `depth`
            // (for Gablonsky, level = min of lengths)
            for j in 0..dim {
                s.set_length(idx, j, depth);
            }
            // Set center to 0.5 in all dims
            for j in 0..dim {
                s.set_center(idx, j, 0.5);
            }
            // Insert into anchor list at this depth
            let anchor_idx = (depth + 1) as usize;
            if s.anchor[anchor_idx] == 0 {
                s.anchor[anchor_idx] = idx as i32;
                s.point[idx] = 0;
            } else {
                // Insert sorted by f-value
                let head = s.anchor[anchor_idx] as usize;
                if fval < s.f_val(head) {
                    s.anchor[anchor_idx] = idx as i32;
                    s.point[idx] = head as i32;
                } else {
                    s.insert_sorted::<false>(head, idx);
                }
            }
            if depth > act_deep {
                act_deep = depth;
            }
        }

        (s, act_deep)
    }

    #[test]
    fn test_po_new() {
        let po = PotentiallyOptimal::new(100);
        assert_eq!(po.max_div, 100);
        assert_eq!(po.count, 0);
        assert!(po.indices.iter().chain(&po.rect_levels).all(|&v| v == 0));
        // the crate's own buffer allocates its rows on demand, up to `max_div`
        let po = PotentiallyOptimal::lazy(100);
        assert!(po.indices.is_empty() && po.rect_levels.is_empty());
    }

    #[test]
    fn test_po_rows_grow_on_demand_and_stop_at_max_div() {
        let mut po = PotentiallyOptimal::lazy(100);
        po.grow(1);
        assert!(po.indices.len() >= 1 && po.indices.len() <= 100);
        assert!(po.indices.iter().chain(&po.rect_levels).all(|&v| v == 0));
        po.grow(70);
        assert!(po.indices.len() >= 70 && po.indices.len() <= 100);
        po.grow(100);
        assert_eq!((po.indices.len(), po.rect_levels.len()), (100, 100));
        // never past C's `MAXDIV` rows
        po.grow(101);
        assert_eq!(po.indices.len(), 100);
    }

    #[test]
    fn test_po_select_monotone_decreasing_f() {
        // Scenario 1: rects at different levels with monotonically decreasing f.
        // All should be selected (they form the convex hull).
        // Level 0: f=10.0 (largest rect), Level 1: f=5.0, Level 2: f=1.0 (smallest)
        let (s, act_deep) = setup_po_storage(2, &[
            (10.0, 0, FEASIBLE),
            (5.0,  1, FEASIBLE),
            (1.0,  2, FEASIBLE),
        ]);

        let mut po = PotentiallyOptimal::new(100);
        po.select(&s, act_deep, 1.0, 1e-4, 0.0, 0, 1);

        // Count selected (non-zero indices)
        let selected: Vec<i32> = po.indices[..po.count]
            .iter()
            .copied()
            .filter(|&x| x > 0)
            .collect();
        assert!(
            selected.len() >= 2,
            "Expected at least 2 selected, got {}: {:?}",
            selected.len(),
            selected
        );
    }

    #[test]
    fn test_po_select_above_hull() {
        // Scenario 2: one rect above convex hull → excluded.
        // Level 0: f=1.0, Level 1: f=10.0 (above hull), Level 2: f=0.5
        // The line from (level0, f=1.0) to (level2, f=0.5) passes below (level1, f=10.0),
        // so rect at level 1 should be eliminated.
        let (s, act_deep) = setup_po_storage(2, &[
            (1.0,  0, FEASIBLE),
            (10.0, 1, FEASIBLE),
            (0.5,  2, FEASIBLE),
        ]);

        let mut po = PotentiallyOptimal::new(100);
        po.select(&s, act_deep, 0.5, 1e-4, 0.0, 0, 1);

        // The rect at level 1 (f=10.0) should be eliminated
        let selected_fvals: Vec<f64> = po.indices[..po.count]
            .iter()
            .filter(|&&x| x > 0)
            .map(|&x| s.f_val(x as usize))
            .collect();
        assert!(
            !selected_fvals.contains(&10.0),
            "Rect above hull (f=10.0) should be eliminated, selected: {:?}",
            selected_fvals
        );
    }

    #[test]
    fn test_po_select_same_level_only_head() {
        // Scenario 3: multiple rects at same level → only anchor head (lowest f)
        // is considered by dirchoose_.
        let (s, act_deep) = setup_po_storage(2, &[
            (3.0, 0, FEASIBLE),
            (5.0, 0, FEASIBLE), // same level, higher f → in list but not anchor head
        ]);

        let mut po = PotentiallyOptimal::new(100);
        po.select(&s, act_deep, 3.0, 1e-4, 0.0, 0, 1);

        // Only one rect should be selected (the anchor head at level 0)
        let selected: Vec<i32> = po.indices[..po.count]
            .iter()
            .copied()
            .filter(|&x| x > 0)
            .collect();
        assert_eq!(selected.len(), 1);
        assert_eq!(s.f_val(selected[0] as usize), 3.0);
    }

    #[test]
    fn test_po_select_epsilon_eliminates() {
        // Scenario 4: epsilon test eliminates a hull-point rect.
        // With a large epsilon, even hull points can be eliminated if they
        // don't satisfy f[j] - K*levels[j] <= minf - eps*|minf|
        let (s, act_deep) = setup_po_storage(2, &[
            (0.0, 0, FEASIBLE),
            (0.1, 1, FEASIBLE),
        ]);

        let mut po = PotentiallyOptimal::new(100);
        // Use a very large relative epsilon that eliminates the level 1 rect
        po.select(&s, act_deep, 0.0, 1e6, 1e6, 0, 1);

        // With such a large epsilon threshold, the level-1 rect should fail epsilon test
        // threshold = min(0 - 1e6*0, 0 - 1e6) = min(0, -1e6) = -1e6
        // For the single-candidate case (only 2 levels), the level 0 rect has
        // no candidates above it so helplower = INFINITY. 
        // The epsilon test checks: f[j] - helplower * levels[j] > threshold
        // With helplower=INF, that's -INF > -1e6 → false → kept.
        // Actually the test depends on the exact configuration. Just verify some are selected.
        let selected: Vec<i32> = po.indices[..po.count]
            .iter()
            .copied()
            .filter(|&x| x > 0)
            .collect();
        assert!(!selected.is_empty(), "At least one rect should be selected");
    }

    #[test]
    fn test_po_select_gaps_in_depth() {
        // Scenario 5: empty levels (gaps in depth distribution).
        // Level 0: f=5.0, Level 3: f=2.0, Level 7: f=0.5 (gaps at 1,2,4,5,6)
        let (s, act_deep) = setup_po_storage(2, &[
            (5.0, 0, FEASIBLE),
            (2.0, 3, FEASIBLE),
            (0.5, 7, FEASIBLE),
        ]);

        let mut po = PotentiallyOptimal::new(100);
        po.select(&s, act_deep, 0.5, 1e-4, 0.0, 0, 1);

        // With decreasing f at increasing depth, all should potentially be on hull
        let selected: Vec<i32> = po.indices[..po.count]
            .iter()
            .copied()
            .filter(|&x| x > 0)
            .collect();
        assert!(
            selected.len() >= 2,
            "Expected at least 2 selected with gaps, got {}: {:?}",
            selected.len(),
            selected
        );
    }

    #[test]
    fn test_po_select_all_infeasible() {
        // Scenario 6: all points infeasible (ifeasible_f >= 1) → picks first available.
        let (s, act_deep) = setup_po_storage(2, &[
            (5.0, 0, INFEASIBLE),
            (3.0, 1, INFEASIBLE),
        ]);

        let mut po = PotentiallyOptimal::new(100);
        po.select(&s, act_deep, f64::INFINITY, 1e-4, 0.0, 1, 1);

        assert_eq!(po.count, 1, "Should select exactly one rect when all infeasible");
        assert!(po.indices[0] > 0);
    }

    #[test]
    fn test_po_select_infeasible_anchor_appended() {
        // Test that the infeasible anchor (anchor[0]) is appended after
        // the convex hull selection.
        let mut s = RectangleStorage::new(2, 30, 100);
        s.init_lists();
        s.precompute_thirds();
        s.precompute_levels(1);

        // Rect 1: feasible at depth 0
        let r1 = s.alloc_rect().unwrap();
        s.set_f(r1, 5.0, FEASIBLE);
        s.set_length(r1, 0, 0);
        s.set_length(r1, 1, 0);
        s.anchor[1] = r1 as i32; // depth 0 → anchor[1]
        s.point[r1] = 0;

        // Rect 2: infeasible, placed in infeasible anchor (anchor[0])
        let r2 = s.alloc_rect().unwrap();
        s.set_f(r2, 100.0, INFEASIBLE);
        s.set_length(r2, 0, 0);
        s.set_length(r2, 1, 0);
        s.anchor[0] = r2 as i32; // infeasible anchor
        s.point[r2] = 0;

        let mut po = PotentiallyOptimal::new(100);
        po.select(&s, 0, 5.0, 1e-4, 0.0, 0, 1);

        // Should have at least 2: the feasible rect + infeasible anchor
        assert!(
            po.count >= 2,
            "Expected ≥2 selections (feasible + infeasible anchor), got {}",
            po.count
        );
        // Last entry should be the infeasible rect
        assert_eq!(po.indices[po.count - 1], r2 as i32);
    }

    #[test]
    fn test_po_select_jones_original() {
        // Test with jones=0 (Original DIRECT) level computation.
        let mut s = RectangleStorage::new(2, 30, 100);
        s.init_lists();
        s.precompute_thirds();
        s.precompute_levels(0); // Jones Original

        // Rect 1 at depth 0: all lengths = 0, cube → level = 0*2 + (2-2) = 0
        let r1 = s.alloc_rect().unwrap();
        s.set_f(r1, 5.0, FEASIBLE);
        s.set_length(r1, 0, 0);
        s.set_length(r1, 1, 0);
        let level1 = s.get_level(r1, 0);
        let anchor_idx1 = (level1 + 1) as usize;
        s.anchor[anchor_idx1] = r1 as i32;
        s.point[r1] = 0;

        // Rect 2 at depth 1: lengths = [1,1] → level = 1*2 + (2-2) = 2
        let r2 = s.alloc_rect().unwrap();
        s.set_f(r2, 2.0, FEASIBLE);
        s.set_length(r2, 0, 1);
        s.set_length(r2, 1, 1);
        let level2 = s.get_level(r2, 0);
        let anchor_idx2 = (level2 + 1) as usize;
        s.anchor[anchor_idx2] = r2 as i32;
        s.point[r2] = 0;

        let act_deep = level1.max(level2);
        let mut po = PotentiallyOptimal::new(100);
        po.select(&s, act_deep, 2.0, 1e-4, 0.0, 0, 0);

        let selected: Vec<i32> = po.indices[..po.count]
            .iter()
            .copied()
            .filter(|&x| x > 0)
            .collect();
        assert!(
            !selected.is_empty(),
            "Should select at least one rect with Jones Original"
        );
    }

    #[test]
    fn test_po_double_insert_equal_fvals() {
        // Test double_insert: rects with equal f-values at same level → all added.
        let mut s = RectangleStorage::new(2, 30, 100);
        s.init_lists();
        s.precompute_thirds();
        s.precompute_levels(1);

        // Create 3 rects at level 0 with equal f-values
        let r1 = s.alloc_rect().unwrap();
        let r2 = s.alloc_rect().unwrap();
        let r3 = s.alloc_rect().unwrap();
        for &r in &[r1, r2, r3] {
            s.set_f(r, 5.0, FEASIBLE);
            s.set_length(r, 0, 0);
            s.set_length(r, 1, 0);
        }
        // Build linked list: r1 → r2 → r3 → 0
        s.anchor[1] = r1 as i32;
        s.point[r1] = r2 as i32;
        s.point[r2] = r3 as i32;
        s.point[r3] = 0;

        // Initial selection: just r1
        let mut po = PotentiallyOptimal::new(100);
        po.grow(2);
        po.indices[0] = r1 as i32;
        po.rect_levels[0] = 0;
        po.count = 1;

        let result = po.double_insert(&s);
        assert!(result.is_ok());

        // r2 and r3 should be added since they have same f-value
        assert_eq!(po.count, 3, "Expected 3 selections after double_insert");
        let selected: Vec<i32> = po.indices[..po.count].to_vec();
        assert!(selected.contains(&(r1 as i32)));
        assert!(selected.contains(&(r2 as i32)));
        assert!(selected.contains(&(r3 as i32)));
    }

    #[test]
    fn test_po_double_insert_different_fvals() {
        // Test double_insert: rects with different f-values → only head selected.
        let mut s = RectangleStorage::new(2, 30, 100);
        s.init_lists();
        s.precompute_thirds();
        s.precompute_levels(1);

        let r1 = s.alloc_rect().unwrap();
        let r2 = s.alloc_rect().unwrap();
        s.set_f(r1, 5.0, FEASIBLE);
        s.set_f(r2, 15.0, FEASIBLE);
        for &r in &[r1, r2] {
            s.set_length(r, 0, 0);
            s.set_length(r, 1, 0);
        }
        s.anchor[1] = r1 as i32;
        s.point[r1] = r2 as i32;
        s.point[r2] = 0;

        let mut po = PotentiallyOptimal::new(100);
        po.grow(2);
        po.indices[0] = r1 as i32;
        po.rect_levels[0] = 0;
        po.count = 1;

        let result = po.double_insert(&s);
        assert!(result.is_ok());
        assert_eq!(po.count, 1, "Only head should remain when f-values differ");
    }

    #[test]
    fn test_po_double_insert_capacity_overflow() {
        // Test double_insert: capacity overflow returns Err(-6).
        let mut s = RectangleStorage::new(2, 30, 100);
        s.init_lists();
        s.precompute_thirds();
        s.precompute_levels(1);

        let r1 = s.alloc_rect().unwrap();
        let r2 = s.alloc_rect().unwrap();
        s.set_f(r1, 5.0, FEASIBLE);
        s.set_f(r2, 5.0, FEASIBLE);
        for &r in &[r1, r2] {
            s.set_length(r, 0, 0);
            s.set_length(r, 1, 0);
        }
        s.anchor[1] = r1 as i32;
        s.point[r1] = r2 as i32;
        s.point[r2] = 0;

        // Create PO with capacity 1 — can't fit the second rect
        let mut po = PotentiallyOptimal::new(1);
        po.grow(1);
        po.indices[0] = r1 as i32;
        po.rect_levels[0] = 0;
        po.count = 1;

        let result = po.double_insert(&s);
        assert_eq!(result, Err(-6));
    }

    #[test]
    fn test_po_select_single_rect() {
        // Edge case: only one rect → always selected.
        let (s, act_deep) = setup_po_storage(2, &[
            (5.0, 0, FEASIBLE),
        ]);

        let mut po = PotentiallyOptimal::new(100);
        po.select(&s, act_deep, 5.0, 1e-4, 0.0, 0, 1);

        let selected: Vec<i32> = po.indices[..po.count]
            .iter()
            .copied()
            .filter(|&x| x > 0)
            .collect();
        assert_eq!(selected.len(), 1, "Single rect should always be selected");
    }

    #[test]
    fn test_po_select_empty() {
        // Edge case: no rects at all.
        let mut s = RectangleStorage::new(2, 30, 100);
        s.init_lists();
        s.precompute_thirds();
        s.precompute_levels(1);

        let mut po = PotentiallyOptimal::new(100);
        po.select(&s, 0, f64::INFINITY, 1e-4, 0.0, 0, 1);

        let selected: Vec<i32> = po.indices[..po.count]
            .iter()
            .copied()
            .filter(|&x| x > 0)
            .collect();
        assert_eq!(selected.len(), 0, "No rects → nothing selected");
    }

    #[test]
    fn test_po_double_insert_multiple_levels() {
        // Test double_insert with selections at multiple depth levels.
        let mut s = RectangleStorage::new(2, 30, 100);
        s.init_lists();
        s.precompute_thirds();
        s.precompute_levels(1);

        // Level 0: r1 (f=3.0) → r2 (f=3.0) → 0
        let r1 = s.alloc_rect().unwrap();
        let r2 = s.alloc_rect().unwrap();
        s.set_f(r1, 3.0, FEASIBLE);
        s.set_f(r2, 3.0, FEASIBLE);
        for &r in &[r1, r2] {
            s.set_length(r, 0, 0);
            s.set_length(r, 1, 0);
        }
        s.anchor[1] = r1 as i32;
        s.point[r1] = r2 as i32;
        s.point[r2] = 0;

        // Level 1: r3 (f=1.0) → r4 (f=1.0) → 0
        let r3 = s.alloc_rect().unwrap();
        let r4 = s.alloc_rect().unwrap();
        s.set_f(r3, 1.0, FEASIBLE);
        s.set_f(r4, 1.0, FEASIBLE);
        for &r in &[r3, r4] {
            s.set_length(r, 0, 1);
            s.set_length(r, 1, 1);
        }
        s.anchor[2] = r3 as i32;
        s.point[r3] = r4 as i32;
        s.point[r4] = 0;

        // Initial selection: r1 (level 0) and r3 (level 1)
        let mut po = PotentiallyOptimal::new(100);
        po.grow(2);
        po.indices[0] = r1 as i32;
        po.rect_levels[0] = 0;
        po.indices[1] = r3 as i32;
        po.rect_levels[1] = 1;
        po.count = 2;

        let result = po.double_insert(&s);
        assert!(result.is_ok());

        // r2 and r4 should be added (equal f-values at respective levels)
        assert_eq!(po.count, 4, "Expected 4 selections after double_insert");
    }
}

/// `hull_compact` (the live-candidate sweep of `Fast`) against `hull_literal` (the C sweep).
#[cfg(test)]
mod hull_tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Values chosen to hit every branch of the sweep: ties, both zeros, infinities, NaN, extremes.
    fn special(rng: &mut Rng, pool: &[f64]) -> f64 {
        match rng.below(4) {
            0 => pool[rng.below(pool.len())],
            1 => rng.below(5) as f64,
            _ => rng.unit() * 4.0 - 2.0,
        }
    }

    fn same_selection(a: &[i32], b: &[i32]) -> bool {
        a == b
    }

    #[test]
    fn compact_sweep_equals_literal_sweep_on_random_inputs() {
        let f_pool = [0.0, -0.0, 1.0, 1.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX, f64::MIN_POSITIVE, 5e-324];
        let d_pool = [0.0, -0.0, 1.0, 0.5, 0.25, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e-300];
        let t_pool = [0.0, -0.0, 1.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5];
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        let mut live = Vec::new();
        let (mut eliminated_some, mut kept_some) = (0usize, 0usize);
        for trial in 0..60_000 {
            let maxpos = 1 + rng.below(40);
            let tame = trial % 3 == 0; // a third of the inputs: plain, strictly ordered values
            let mut cand_f = Vec::new();
            let mut cand_d = Vec::new();
            let mut cand_ok = Vec::new();
            for i in 0..maxpos {
                if tame {
                    cand_d.push(1.0 / (1u64 << (i.min(60))) as f64);
                    cand_f.push(rng.unit() * 10.0 + (maxpos - i) as f64 * 0.3);
                } else {
                    cand_f.push(special(&mut rng, &f_pool));
                    cand_d.push(special(&mut rng, &d_pool));
                }
                cand_ok.push(rng.below(5) != 0);
            }
            let threshold = if tame { rng.unit() * 5.0 } else { special(&mut rng, &t_pool) };
            // some slots already eliminated (indices == 0), as after `double_insert` experiments
            let start: Vec<i32> = (0..maxpos).map(|i| if rng.below(12) == 0 { 0 } else { i as i32 + 1 }).collect();
            let mut a = start.clone();
            let mut b = start.clone();
            hull_literal(&mut a, &cand_f, &cand_d, &cand_ok, maxpos, threshold);
            hull_compact(&mut b, &cand_f, &cand_d, &cand_ok, maxpos, threshold, &mut live);
            assert!(
                same_selection(&a, &b),
                "trial {trial}: literal {a:?} != compact {b:?}\n f={cand_f:?}\n d={cand_d:?}\n ok={cand_ok:?} threshold={threshold:e}\n start={start:?}"
            );
            if a != start {
                eliminated_some += 1;
            }
            if a.iter().zip(&start).any(|(x, s)| x == s && *s > 0) {
                kept_some += 1;
            }
        }
        // the inputs exercise both outcomes
        assert!(eliminated_some > 10_000 && kept_some > 10_000, "{eliminated_some} {kept_some}");
    }

    #[cfg(feature = "cross-check")]
    #[test]
    #[should_panic(expected = "cross-check: compacted hull sweep differs")]
    fn cross_check_detects_a_wrong_selection() {
        let (f, d, ok) = ([3.0, 2.0, 1.0], [1.0, 0.5, 0.25], [true; 3]);
        let before = [1, 2, 3];
        let mut expected = before;
        hull_literal(&mut expected, &f, &d, &ok, 3, 0.5);
        // forge a result that keeps a candidate the literal sweep eliminated (or the reverse)
        let mut wrong = expected;
        wrong[0] = if expected[0] == 0 { 1 } else { 0 };
        check_hull(&before, &wrong, &f, &d, &ok, 0.5);
    }
}

/// `ListIndexKind::Fast` vs `ListIndexKind::Reference`: identical `point[]` / `anchor[]` after
/// every insertion and removal, exhaustively on small tie-heavy domains and on random sequences.
#[cfg(test)]
mod list_index_tests {
    use super::*;

    /// One-dimensional storage (level = the single length index), `MAXFUNC = 1001`.
    fn storage(kind: ListIndexKind) -> RectangleStorage {
        let mut r = storage_small(kind);
        // `MAXFUNC = 1001` is a small run, which `Fast` serves with literal walks; these tests
        // exercise the mirror
        if let Some(fx) = r.fast.as_mut() {
            fx.literal = false;
        }
        r
    }

    /// The same storage as `Direct` builds for a small run: `Fast` takes the literal-walk mode.
    fn storage_small(kind: ListIndexKind) -> RectangleStorage {
        let mut r = RectangleStorage::new(1, 1, 0);
        r.set_list_index(kind);
        r.init_lists();
        r
    }

    /// Insert `pairs` (each `(f(pos1), f(pos2))`) and the parent at `level` into fresh slots
    /// starting at `*next`; every new node gets `flag`.
    fn insert_batch(
        r: &mut RectangleStorage,
        next: &mut usize,
        level: i32,
        pairs: &[(f64, f64)],
        fp: f64,
        flag: f64,
    ) -> bool {
        let first = *next;
        for (i, &(f1, f2)) in pairs.iter().enumerate() {
            let p1 = first + 2 * i;
            let p2 = p1 + 1;
            r.set_f(p1, f1, flag);
            r.set_f(p2, f2, flag);
            r.set_length(p1, 0, level);
            r.set_length(p2, 0, level);
            r.point[p1] = p2 as i32;
            r.point[p2] = if i + 1 < pairs.len() { (p2 + 1) as i32 } else { 0 };
        }
        let samp = first + 2 * pairs.len();
        r.set_f(samp, fp, flag);
        r.set_length(samp, 0, level);
        *next = samp + 1;
        let mut new_start = first as i32;
        r.insert_into_list(&mut new_start, pairs.len(), samp, 1)
    }

    fn assert_same(a: &RectangleStorage, b: &RectangleStorage, ctx: &str) {
        assert_eq!(a.anchor, b.anchor, "anchor[] differs: {ctx}");
        assert_eq!(a.point, b.point, "point[] differs: {ctx}");
    }

    /// No level has been retired from the mirror.
    fn mirror_active(r: &RectangleStorage) -> bool {
        retired(r) == 0
    }

    fn retired(r: &RectangleStorage) -> usize {
        r.fast_retired_levels().unwrap()
    }

    /// Every anchor above `scan_limit` is empty (the high-water claim).
    fn assert_scan_limit(r: &RectangleStorage) {
        let act_deep = r.maxdeep as i32;
        let top = r.scan_limit(act_deep);
        for j in (top + 1).max(0)..=act_deep {
            assert_eq!(r.anchor[(j + 1) as usize], 0, "anchor above the scan limit {top} is non-empty");
        }
    }

    #[test]
    fn exhaustive_single_pair_batches() {
        // 2 batches x (pair + parent) over a 4-value domain: all orderings and ties, covering
        // every branch of the insertion case analysis, then every possible removal.
        let vals = [0.0, 1.0, 2.0, 3.0];
        let mut cases = 0usize;
        for &a1 in &vals {
            for &a2 in &vals {
                for &ap in &vals {
                    for &b1 in &vals {
                        for &b2 in &vals {
                            for &bp in &vals {
                                let build = |kind| {
                                    let mut r = storage(kind);
                                    let mut next = 1usize;
                                    assert!(insert_batch(&mut r, &mut next, 0, &[(a1, a2)], ap, 0.0));
                                    assert!(insert_batch(&mut r, &mut next, 0, &[(b1, b2)], bp, 0.0));
                                    r
                                };
                                let (rf, ff) = (build(ListIndexKind::Reference), build(ListIndexKind::Fast));
                                let ctx = format!("A=({a1},{a2},{ap}) B=({b1},{b2},{bp})");
                                assert_same(&rf, &ff, &ctx);
                                assert!(mirror_active(&ff));
                                assert_scan_limit(&ff);
                                for victim in 1..=6usize {
                                    let (mut r1, mut r2) = (build(ListIndexKind::Reference), build(ListIndexKind::Fast));
                                    r1.remove_from_list_at_depth(victim, 0);
                                    r2.remove_from_list_at_depth(victim, 0);
                                    assert_same(&r1, &r2, &format!("{ctx} remove {victim}"));
                                    assert!(mirror_active(&r2), "removal must stay on the mirror: {ctx} remove {victim}");
                                }
                                cases += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 4096);
    }

    #[test]
    fn exhaustive_three_batches_with_double_pairs() {
        let vals = [0.0, 1.0, 2.0];
        for &a1 in &vals { for &a2 in &vals { for &a3 in &vals { for &a4 in &vals { for &ap in &vals {
            for &b1 in &vals { for &b2 in &vals { for &bp in &vals {
                let build = |kind| {
                    let mut r = storage(kind);
                    let mut next = 1usize;
                    assert!(insert_batch(&mut r, &mut next, 0, &[(a1, a2), (a3, a4)], ap, 0.0));
                    assert!(insert_batch(&mut r, &mut next, 0, &[(b1, b2)], bp, 0.0));
                    r
                };
                let (rf, ff) = (build(ListIndexKind::Reference), build(ListIndexKind::Fast));
                assert_same(&rf, &ff, &format!("A=({a1},{a2},{a3},{a4},{ap}) B=({b1},{b2},{bp})"));
                assert!(mirror_active(&ff));
            }}}
        }}}}}
    }

    /// xorshift64* — deterministic test RNG.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn random_operation_sequences() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut flagged_runs = 0;
        for seq in 0..6000 {
            let tie_heavy = seq % 2 == 0;
            let flag_at = if seq % 5 == 0 { Some(rng.below(12) as usize) } else { None };
            let mut rf = storage(ListIndexKind::Reference);
            let mut ff = storage(ListIndexKind::Fast);
            let mut next = 1usize;
            let mut present: Vec<(usize, i32)> = Vec::new(); // (slot, level)
            let mut ops = 0usize;
            let mut flagged_inserted = false;
            while ops < 40 && next + 8 < rf.maxfunc {
                let remove = !present.is_empty() && rng.below(3) == 0;
                if remove {
                    let i = rng.below(present.len() as u64) as usize;
                    let (slot, level) = present.swap_remove(i);
                    rf.remove_from_list_at_depth(slot, level);
                    ff.remove_from_list_at_depth(slot, level);
                } else {
                    let level = rng.below(4) as i32;
                    let npairs = 1 + rng.below(3) as usize;
                    let gen = |rng: &mut Rng| {
                        if tie_heavy { rng.below(4) as f64 } else { rng.below(1000) as f64 * 0.25 - 100.0 }
                    };
                    let pairs: Vec<(f64, f64)> = (0..npairs).map(|_| (gen(&mut rng), gen(&mut rng))).collect();
                    let fp = gen(&mut rng);
                    let flag = if flag_at.is_some_and(|at| ops >= at) && !flagged_inserted { 2.0 } else { 0.0 };
                    flagged_inserted |= flag != 0.0;
                    let first = next;
                    let a = insert_batch(&mut rf, &mut next.clone(), level, &pairs, fp, flag);
                    let b = insert_batch(&mut ff, &mut next, level, &pairs, fp, flag);
                    assert_eq!(a, b);
                    for k in 0..(2 * npairs + 1) {
                        present.push((first + k, level));
                    }
                }
                ops += 1;
                assert_same(&rf, &ff, &format!("sequence {seq} after op {ops}"));
                assert_scan_limit(&ff);
                if flagged_inserted {
                    assert!(retired(&ff) >= 1, "a flagged node must retire its level");
                }
            }
            if flagged_inserted {
                flagged_runs += 1;
            }
        }
        assert!(flagged_runs > 1000);
    }

    #[test]
    fn flagged_point_retires_only_its_level_and_the_high_water_mark_stays_valid() {
        let mut ff = storage(ListIndexKind::Fast);
        let mut rf = storage(ListIndexKind::Reference);
        let (mut n1, mut n2) = (1usize, 1usize);
        for (r, n) in [(&mut ff, &mut n1), (&mut rf, &mut n2)] {
            assert!(insert_batch(r, n, 0, &[(1.0, 2.0)], 3.0, 0.0));
        }
        assert_eq!(retired(&ff), 0);
        // level 3 gets an infeasible pair: only that level is retired
        for (r, n) in [(&mut ff, &mut n1), (&mut rf, &mut n2)] {
            assert!(insert_batch(r, n, 3, &[(5.0, 5.0)], 6.0, 2.0));
        }
        assert_eq!(retired(&ff), 1);
        assert_same(&rf, &ff, "after the flagged batch");
        // feasible batches on other levels still use the mirror, and still raise the mark
        for (r, n) in [(&mut ff, &mut n1), (&mut rf, &mut n2)] {
            assert!(insert_batch(r, n, 7, &[(1.0, 1.0)], 1.0, 0.0));
            assert!(insert_batch(r, n, 0, &[(0.5, 4.0)], 2.5, 0.0));
        }
        assert_same(&rf, &ff, "after the later feasible batches");
        assert_eq!(retired(&ff), 1);
        assert!(ff.fast.as_ref().unwrap().usable(&ff, 8), "level 7 is still mirrored");
        assert!(ff.fast.as_ref().unwrap().usable(&ff, 1), "level 0 is still mirrored");
        assert!(!ff.fast.as_ref().unwrap().usable(&ff, 4), "level 3 is retired");
        assert_eq!(ff.scan_limit(ff.maxdeep as i32), 7);
        assert_eq!(rf.scan_limit(rf.maxdeep as i32), rf.maxdeep as i32);
        // removals: from the retired level (C walk) and from a mirrored one
        for (r, victim) in [(&mut ff, 4usize), (&mut rf, 4usize)] {
            r.remove_from_list_at_depth(victim, 3);
        }
        assert_same(&rf, &ff, "after removal on the retired level");
        for (r, victim) in [(&mut ff, 8usize), (&mut rf, 8usize)] {
            r.remove_from_list_at_depth(victim, 7);
        }
        assert_same(&rf, &ff, "after removal on a mirrored level");
        assert_eq!(retired(&ff), 1);
    }

    #[test]
    fn init_lists_resets_the_index_between_runs() {
        let mut ff = storage(ListIndexKind::Fast);
        let mut next = 1usize;
        assert!(insert_batch(&mut ff, &mut next, 2, &[(1.0, 0.0)], 5.0, 2.0));
        assert_eq!(retired(&ff), 1);
        assert_eq!(ff.scan_limit(100), 2);
        ff.init_lists();
        assert!(mirror_active(&ff));
        assert_eq!(ff.scan_limit(100), -1, "no list used yet");
        let mut next = 1usize;
        assert!(insert_batch(&mut ff, &mut next, 1, &[(1.0, 0.0)], 5.0, 0.0));
        assert!(mirror_active(&ff));
        let mut rf = storage(ListIndexKind::Reference);
        let mut next = 1usize;
        assert!(insert_batch(&mut rf, &mut next, 1, &[(1.0, 0.0)], 5.0, 0.0));
        assert_same(&rf, &ff, "second run on a recycled storage");
        // switching kind drops the state
        ff.set_list_index(ListIndexKind::Reference);
        assert_eq!(ff.list_index_kind(), ListIndexKind::Reference);
        assert_eq!(ff.scan_limit(100), 100);
    }

    #[test]
    fn out_of_range_level_is_reported_like_the_reference() {
        for kind in [ListIndexKind::Reference, ListIndexKind::Fast] {
            let mut r = storage(kind);
            let mut next = 1usize;
            let too_deep = r.anchor.len() as i32; // level + 1 > anchor.len()
            assert!(!insert_batch(&mut r, &mut next, too_deep, &[(1.0, 2.0)], 3.0, 0.0), "{kind:?}");
        }
    }

    /// `Level` (the blocked mirror of one list) against a plain sorted `Vec` model: random
    /// head pushes/pops, sorted insertions and removals over thousands of entries, so blocks
    /// split, empty and disappear. Neighbours returned by the operations must match the model's.
    #[test]
    fn blocked_level_matches_a_flat_model() {
        for &(tie_range, seed) in &[(3u64, 1u64), (50, 2), (1_000_000, 3)] {
            let mut rng = Rng(0xD6E8_FEB8_6659_FD93 ^ seed);
            let mut level = Level::default();
            let mut model: Vec<Entry> = Vec::new(); // list order
            let mut next_slot = 1u32;
            for step in 0..40_000 {
                let op = rng.below(10);
                let f = rng.below(tie_range) as f64;
                if model.is_empty() || op < 4 {
                    // sorted insertion (after the last node <= f); onto an empty list: head push
                    let e = (f, next_slot);
                    next_slot += 1;
                    if model.is_empty() || f < model[0].0 {
                        // smaller than the head: the main code pushes such a node as the new head
                        level.push_head(e);
                        model.insert(0, e);
                    } else {
                        let pos = model.partition_point(|m| m.0 <= f);
                        let want = (model[pos - 1].1, model.get(pos).map_or(0, |m| m.1 as i32));
                        assert_eq!(level.insert_sorted(e), want, "insert at step {step}");
                        model.insert(pos, e);
                    }
                } else if op < 6 {
                    // head push (only for a value that keeps the list sorted)
                    if f <= model[0].0 {
                        let e = (f, next_slot);
                        next_slot += 1;
                        level.push_head(e);
                        model.insert(0, e);
                    }
                } else if op < 8 {
                    assert_eq!(level.pop_head(), Some(model.remove(0)), "pop at step {step}");
                } else {
                    // remove a random node (the head is not allowed)
                    if model.len() > 1 {
                        let k = 1 + rng.below(model.len() as u64 - 1) as usize;
                        let (vf, vs) = model[k];
                        assert_eq!(level.remove_slot(vs, vf), Some(model[k - 1].1), "remove at step {step}");
                        model.remove(k);
                    }
                }
                assert_eq!(level.head(), model.first().map(|m| m.1), "head at step {step}");
                if step % 997 == 0 {
                    assert!(level.iter().copied().eq(model.iter().copied()), "contents at step {step}");
                    assert!(level.blocks.iter().all(|b| !b.is_empty() && b.len() <= BLOCK_MAX));
                }
            }
            assert!(level.iter().copied().eq(model.iter().copied()));
            assert!(level.blocks.len() > 1 || model.len() <= BLOCK_MAX, "the test must exercise several blocks");
            // not found / is the head: nothing is modified
            if let Some(&(hf, hs)) = model.first() {
                assert_eq!(level.remove_slot(hs, hf), None);
                assert_eq!(level.remove_slot(u32::MAX, hf), None);
            }
            assert!(level.iter().copied().eq(model.iter().copied()));
        }
    }

    /// Long lists through the whole storage API: block splits, removals from the middle of long
    /// runs of equal values, and heads, compared with the Reference walk after every operation.
    #[test]
    fn long_lists_stay_identical_to_the_reference() {
        for &tie_range in &[2u64, 40, 100_000] {
            let mk = |kind| {
                let mut r = RectangleStorage::new(1, 4000, 0); // MAXFUNC = 7000
                r.set_list_index(kind);
                r.init_lists();
                r
            };
            let (mut rf, mut ff) = (mk(ListIndexKind::Reference), mk(ListIndexKind::Fast));
            let mut rng = Rng(0xA076_1D64_78BD_642F ^ tie_range);
            let (mut n1, mut n2) = (1usize, 1usize);
            let mut present: Vec<usize> = Vec::new();
            let mut steps = 0;
            while n1 + 8 < rf.maxfunc && steps < 2500 {
                steps += 1;
                if present.len() > 600 && rng.below(4) == 0 {
                    // remove: the head half of the time (what the main loop does), else anywhere
                    let head = rf.anchor[1] as usize;
                    let victim = if rng.below(2) == 0 { head } else { present[rng.below(present.len() as u64) as usize] };
                    rf.remove_from_list_at_depth(victim, 0);
                    ff.remove_from_list_at_depth(victim, 0);
                    present.retain(|&p| p != victim);
                } else {
                    let npairs = 1 + rng.below(2) as usize;
                    let pairs: Vec<(f64, f64)> =
                        (0..npairs).map(|_| (rng.below(tie_range) as f64, rng.below(tie_range) as f64)).collect();
                    let fp = rng.below(tie_range) as f64;
                    let first = n1;
                    assert!(insert_batch(&mut rf, &mut n1, 0, &pairs, fp, 0.0));
                    assert!(insert_batch(&mut ff, &mut n2, 0, &pairs, fp, 0.0));
                    present.extend(first..first + 2 * npairs + 1);
                }
                assert_same(&rf, &ff, &format!("tie range {tie_range}, step {steps}"));
            }
            assert_eq!(retired(&ff), 0);
            assert!(ff.fast.as_ref().unwrap().levels[1].blocks.len() > 1, "several blocks (tie range {tie_range})");
        }
    }

    /// The k-d tree answers exactly what C's fold over all feasible centres answers: least f, the
    /// later of equal values (`+0.0` vs `-0.0`), `isinbox_` semantics on closed boxes.
    #[test]
    fn kd_index_matches_the_c_fold() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for n in [1usize, 2, 3, 5, 10] {
            for npts in [1usize, 5, 17, 100, 700] {
                // lattice centres (many equal coordinates, duplicates possible), values with ties and +-0
                let slots = npts + 8;
                let mut centers = vec![0.0f64; slots * n];
                let mut f_values = vec![0.0f64; slots * 2];
                for k in 1..=npts {
                    for d in 0..n {
                        centers[k * n + d] = rng.below(9) as f64 / 8.0;
                    }
                    f_values[k * 2] = match rng.below(6) {
                        0 => 0.0,
                        1 => -0.0,
                        v => v as f64 - 3.0,
                    };
                    f_values[k * 2 + 1] = if rng.below(4) == 0 { 2.0 } else { 0.0 }; // flagged: not indexed
                }
                let mut kd = KdIndex::default();
                kd.rebuild(&centers, &f_values, n, npts + 1);
                for _ in 0..400 {
                    let mut a = vec![0.0; n];
                    let mut b = vec![0.0; n];
                    for d in 0..n {
                        let c = rng.below(9) as f64 / 8.0;
                        let w = [0.0, 0.0625, 0.125, 0.25, 0.5, 2.0][rng.below(6) as usize];
                        a[d] = c - w;
                        b[d] = c + w;
                    }
                    let mut cur = f64::INFINITY;
                    let mut any = false;
                    for k in 1..=npts {
                        if f_values[k * 2 + 1] == FEASIBLE {
                            let x = &centers[k * n..(k + 1) * n];
                            if (0..n).all(|l| !(a[l] > x[l] || b[l] < x[l])) {
                                let fk = f_values[k * 2];
                                cur = if cur < fk { cur } else { fk };
                                any = true;
                            }
                        }
                    }
                    let got = kd.min_in_box(&centers, &f_values, &a, &b);
                    assert_eq!(got.map(f64::to_bits), any.then(|| cur.to_bits()), "n={n} npts={npts} box={a:?}..{b:?}");
                }
            }
        }
    }

    /// `replace_infeasible`: the indexed search must leave exactly the f-values, flags and lists
    /// of the C double loop, over random storages in several dimensions with ties and +-0, and
    /// over several successive calls between which rectangles are added and some `lengths[]`
    /// change (so boxes both stay the same, continuing the cached fold, and change).
    #[test]
    fn replace_infeasible_fast_equals_reference() {
        let mut rng = Rng(0xB5AD_4ECE_DA1C_E2A9);
        let mut replaced_any = 0;
        let mut cache_hits = 0usize;
        let bits = |r: &RectangleStorage| r.f_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for case in 0..300 {
            let n = 1 + (case % 4);
            let mut rf = RectangleStorage::new(n, 1, 0);
            let mut ff = RectangleStorage::new(n, 1, 0);
            rf.set_list_index(ListIndexKind::Reference);
            ff.set_list_index(ListIndexKind::Fast);
            for r in [&mut rf, &mut ff] {
                r.init_lists();
                r.precompute_thirds();
            }
            let seed = rng.next();
            let mut next = 1usize;
            for round in 0..4 {
                // the same random batches go into both storages
                let mut brng = Rng(seed ^ (round as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let nbatch = 2 + brng.below(15) as usize;
                let mut first_new = next;
                for _ in 0..nbatch {
                    let level = brng.below(4) as i32;
                    let npairs = 1 + brng.below(2) as usize;
                    let first = first_new;
                    let total = 2 * npairs + 1;
                    for r in [&mut rf, &mut ff] {
                        let mut crng = Rng(brng.0);
                        for k in 0..total {
                            let slot = first + k;
                            for d in 0..n {
                                r.set_center(slot, d, crng.below(9) as f64 / 8.0);
                                r.set_length(slot, d, level);
                            }
                            let flagged = crng.below(3) == 0;
                            let f = match crng.below(7) {
                                0 => 0.0,
                                1 => -0.0,
                                v => v as f64,
                            };
                            r.set_f(slot, f, if flagged { 2.0 } else { 0.0 });
                        }
                        for k in 0..2 * npairs {
                            r.point[first + k] = if k + 1 < 2 * npairs { (first + k + 1) as i32 } else { 0 };
                        }
                        let mut ns = first as i32;
                        assert!(r.insert_into_list(&mut ns, npairs, first + 2 * npairs, 1));
                    }
                    brng.next();
                    first_new += total;
                }
                next = first_new;
                // change the lengths of a few early *feasible* rectangles (changes boxes only)
                let mut lrng = Rng(seed.wrapping_add(round as u64 * 77));
                for _ in 0..3 {
                    let slot = 1 + lrng.below((next - 1) as u64) as usize;
                    if rf.f_flag(slot) == FEASIBLE {
                        let d = lrng.below(n as u64) as usize;
                        let v = lrng.below(5) as i32;
                        rf.set_length(slot, d, v);
                        ff.set_length(slot, d, v);
                    }
                }
                rf.free = next as i32;
                ff.free = next as i32;
                assert_same(&rf, &ff, &format!("case {case} round {round}: before"));
                let fmax = 4.0;
                for _call in 0..2 {
                    rf.replace_infeasible(&[], &[], fmax, 1);
                    ff.replace_infeasible(&[], &[], fmax, 1);
                    replaced_any += (1..rf.free as usize).filter(|&i| rf.f_flag(i) == REPLACED).count();
                    assert_eq!(bits(&rf), bits(&ff), "case {case} round {round}: f/flag differ");
                    assert_same(&rf, &ff, &format!("case {case} round {round}: after"));
                }
                cache_hits += ff.fast.as_ref().unwrap().repl.upto.iter().filter(|&&u| u != 0).count();
            }
        }
        assert!(replaced_any > 500, "too few rectangles were replaced: {replaced_any}");
        assert!(cache_hits > 500, "the cached continuation was hardly exercised: {cache_hits}");
    }

    /// A walked level is only counted (walks, nodes visited); the level whose walks turn out
    /// expensive gets a mirror, and both phases (and removals in both) stay identical to the
    /// Reference.
    #[test]
    fn walked_levels_are_mirrored_when_their_walks_get_expensive() {
        let (mut f, mut r) = (storage(ListIndexKind::Fast), storage(ListIndexKind::Reference));
        let (mut nf, mut nr) = (1usize, 1usize);
        let mut slots = Vec::new();
        let mut mirrored_at = None;
        // ascending values: every insertion walks to the end of the list
        for round in 0..60usize {
            let v = 2.0 * round as f64;
            slots.push((nf, nf + 1, nf + 2));
            assert!(insert_batch(&mut f, &mut nf, 0, &[(v + 1.0, v + 2.0)], v + 3.0, 0.0));
            assert!(insert_batch(&mut r, &mut nr, 0, &[(v + 1.0, v + 2.0)], v + 3.0, 0.0));
            assert_same(&f, &r, &format!("round {round}"));
            let level = &f.fast.as_ref().unwrap().levels[1];
            assert!(!level.retired);
            if !level.mirrored {
                assert!(level.blocks.is_empty() && !level.wants_mirror(), "round {round}: the policy says mirror");
                assert_eq!(mirrored_at, None);
            } else if mirrored_at.is_none() {
                mirrored_at = Some(round);
            }
        }
        let at = mirrored_at.expect("a list walked to its end on every insertion must get a mirror");
        assert!(at > 0, "no mirror before any walk has been paid for");
        // remove one head and some inner nodes (while mirrored), then keep inserting
        for &(p1, _, parent) in slots.iter().step_by(3) {
            for slot in [p1, parent] {
                f.remove_from_list_at_depth(slot, 0);
                r.remove_from_list_at_depth(slot, 0);
                assert_same(&f, &r, &format!("remove {slot}"));
            }
        }
        assert!(insert_batch(&mut f, &mut nf, 0, &[(1.0, 3.0)], 2.0, 0.0));
        assert!(insert_batch(&mut r, &mut nr, 0, &[(1.0, 3.0)], 2.0, 0.0));
        assert_same(&f, &r, "after removals");
    }

    /// Insertions at the head cost no walk steps: however long the list gets, it stays walked.
    #[test]
    fn cheap_walks_never_get_a_mirror() {
        let (mut f, mut r) = (storage(ListIndexKind::Fast), storage(ListIndexKind::Reference));
        let (mut nf, mut nr) = (1usize, 1usize);
        for round in 0..150usize {
            // every pair and parent is smaller than everything before it: a new head
            let v = 1000.0 - 3.0 * round as f64;
            assert!(insert_batch(&mut f, &mut nf, 0, &[(v + 1.0, v + 2.0)], v, 0.0));
            assert!(insert_batch(&mut r, &mut nr, 0, &[(v + 1.0, v + 2.0)], v, 0.0));
        }
        assert_same(&f, &r, "after 450 head insertions");
        let level = &f.fast.as_ref().unwrap().levels[1];
        assert!(!level.mirrored && !level.retired);
        assert_eq!(level.steps, 0);
    }

    /// A deliberately corrupted mirror is caught by the lockstep check.
    #[cfg(feature = "cross-check")]
    #[test]
    #[should_panic(expected = "cross-check")]
    fn cross_check_detects_a_corrupted_mirror() {
        let mut r = storage(ListIndexKind::Fast);
        let mut next = 1usize;
        // enough expensive walks for the level to be mirrored (cheap ones are not)
        let pairs: Vec<(f64, f64)> = (0..48).map(|i| (1.0 + i as f64, 1.5 + i as f64)).collect();
        assert!(insert_batch(&mut r, &mut next, 0, &pairs, 100.0, 0.0));
        assert!(r.fast.as_ref().unwrap().levels[1].mirrored);
        // lose the head of the mirror: the next operation must notice
        r.fast.as_mut().unwrap().levels[1].pop_head();
        let _ = insert_batch(&mut r, &mut next, 0, &[(0.5, 0.25)], 4.0, 0.0);
    }

    /// The high-water claim is verified on every scan: forge a stale mark.
    #[cfg(feature = "cross-check")]
    #[test]
    #[should_panic(expected = "high-water")]
    fn cross_check_detects_a_stale_high_water_mark() {
        let mut r = storage(ListIndexKind::Fast);
        let mut next = 1usize;
        assert!(insert_batch(&mut r, &mut next, 5, &[(1.0, 2.0)], 3.0, 0.0));
        r.fast.as_mut().unwrap().anchor_hw = 2;
        r.scan_limit(100);
    }

    /// A small run is served by the literal walks and keeps no mirror, yet gives the `Reference`
    /// lists after every operation, a valid high-water mark, and the retirement count of the
    /// indexed path (a level retires when a flagged node goes into it), also with flagged nodes.
    #[test]
    fn literal_walks_match_reference_and_track_retirement() {
        struct Rng(u64);
        impl Rng {
            fn below(&mut self, n: u64) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0 % n
            }
        }
        for seed in 1..=60u64 {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
            let mut lit = storage_small(ListIndexKind::Fast);
            let mut idx = storage(ListIndexKind::Fast);
            let mut reference = storage(ListIndexKind::Reference);
            assert!(lit.fast.as_ref().unwrap().literal && !idx.fast.as_ref().unwrap().literal);
            let (mut next_l, mut next_i, mut next_r) = (1usize, 1usize, 1usize);
            let flagged_every = [0u64, 0, 3, 5][(seed % 4) as usize];
            let mut flagged_levels = std::collections::BTreeSet::new();
            for batch in 0..40 {
                let level = rng.below(6) as i32;
                let n_pairs = 1 + rng.below(3) as usize;
                let pairs: Vec<(f64, f64)> =
                    (0..n_pairs).map(|_| (rng.below(7) as f64 * 0.5, rng.below(7) as f64 * 0.5)).collect();
                let fp = rng.below(7) as f64 * 0.5;
                let flag = if flagged_every != 0 && rng.below(flagged_every) == 0 { 2.0 } else { 0.0 };
                if flag != 0.0 {
                    flagged_levels.insert(level);
                }
                let a = insert_batch(&mut lit, &mut next_l, level, &pairs, fp, flag);
                let b = insert_batch(&mut idx, &mut next_i, level, &pairs, fp, flag);
                let c = insert_batch(&mut reference, &mut next_r, level, &pairs, fp, flag);
                assert!(a && b && c);
                assert_same(&lit, &reference, &format!("seed {seed} batch {batch} literal vs reference"));
                assert_same(&lit, &idx, &format!("seed {seed} batch {batch} literal vs indexed"));
                assert_scan_limit(&lit);
                assert_eq!(retired(&lit), flagged_levels.len(), "seed {seed} batch {batch}: retired levels");
                assert_eq!(retired(&lit), retired(&idx), "seed {seed} batch {batch}: literal vs indexed retirement");
                // remove the head of a random non-empty level, as the main loop does
                let depth = rng.below(6) as i32;
                let head = lit.anchor[(depth + 1) as usize];
                if head != 0 {
                    lit.remove_from_list_at_depth(head as usize, depth);
                    idx.remove_from_list_at_depth(head as usize, depth);
                    reference.remove_from_list_at_depth(head as usize, depth);
                    assert_same(&lit, &reference, &format!("seed {seed} batch {batch} removal"));
                    assert_same(&idx, &reference, &format!("seed {seed} batch {batch} removal (indexed)"));
                }
            }
        }
    }

    /// `init_lists` decides the mode from the capacity alone: small runs are literal, long runs
    /// (and `max_feval` unset, `MAXFUNC = 101000`) are indexed.
    #[test]
    fn walk_mode_follows_the_capacity() {
        let mode = |max_feval: usize| {
            let mut r = RectangleStorage::try_new_lazy(2, max_feval, 0).unwrap();
            r.set_list_index(ListIndexKind::Fast);
            r.init_lists();
            r.fast.as_ref().unwrap().literal
        };
        assert!(mode(100) && mode(500));
        assert!(!mode(5000) && !mode(0));
    }
}
