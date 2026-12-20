//! Rectangle stores for the CDirect search: the engine seam.
//!
//! `Search` (in `cdirect.rs`) is generic over [`RectStore`], chosen once per run from
//! `DirectOptions::engine` and monomorphized, so there is no per-operation dynamic dispatch.
//! A store owns the rectangles and answers the only questions the algorithm asks:
//!
//! * insert / remove a rectangle by its `(d, f, age)` key,
//! * the **hull candidate sequence**: the points `convex_hull()` of `cdirect.c` returns, in
//!   order, as [`HullPt`]s (the caller mutates their `d` to mirror C's live hull array),
//! * a few rare queries (first node of the largest column, NaN placeholder scans).
//!
//! Rectangles cross the interface by value ([`Rect`] with a `[center(n), widths(n)]` payload
//! `Vec`), so a store is free to keep them in any layout. `insert` hands the payload buffer back
//! and `remove` accepts one, so a store that copies payloads into its own storage lets `Search`
//! recycle the buffers instead of allocating one per rectangle.
//!
//! * [`ReferenceStore`]: the literal port. One `BTreeMap<RectKey, Rect>`, hull = copy every key
//!   into a `Vec` and run [`port::convex_hull`] (a transcription of `convex_hull()`), O(N) per
//!   iteration. It is the oracle and the fallback.
//! * [`FastStore`]: rectangles in a slab (no per-rectangle allocation), ordered per diameter
//!   column; the hull is a walk over the columns' cached first nodes, O(#columns + ties) per
//!   iteration, see [`FastStore::walk`]. With the `cross-check` feature every call also runs the
//!   reference hull and panics on any difference.

use std::collections::BTreeMap;

use super::{port, HullPt, Rect, RectKey, State};

/// Read-only view of a stored rectangle (NaN-substitution scan).
pub(super) struct RectView<'a> {
    pub f: f64,
    pub state: State,
    /// `[center(n), widths(n)]`
    data: &'a [f64],
}

impl RectView<'_> {
    #[inline]
    pub fn center(&self, n: usize) -> &[f64] {
        &self.data[..n]
    }
    #[inline]
    pub fn widths(&self, n: usize) -> &[f64] {
        &self.data[n..2 * n]
    }
}

/// Key fields and state of a rectangle (everything but the payload).
#[derive(Clone, Copy)]
pub(super) struct RectMeta {
    pub d: f64,
    pub f: f64,
    pub age: f64,
    pub state: State,
}

/// The rectangle store + hull source needed by `Search`.
pub(super) trait RectStore: Sized {
    /// Whether `Search` keeps its temporary division buffers (`fv`, `isort`, plans, hull, payload
    /// buffers ...) between divisions. `Reference` allocates them per use, like the original port.
    const REUSE_SCRATCH: bool;

    /// An empty store for `n`-dimensional rectangles (payload = `2 * n` doubles).
    fn new(n: usize) -> Self;

    /// Insert a rectangle under `rect.key()`. Returns a payload buffer the caller may reuse
    /// (empty if the store kept the allocation).
    fn insert(&mut self, rect: Rect) -> Vec<f64>;

    /// Insert a rectangle that is a copy of `parent` (payload `[center, widths]`) with
    /// `center[dim] += delta`, and the given key fields and state. Equivalent to building the
    /// payload and calling [`RectStore::insert`], without the intermediate buffer.
    fn insert_child(&mut self, parent: &[f64], dim: usize, delta: f64, meta: RectMeta);

    /// Remove and return the rectangle with this key. `spare` is a buffer the store may use for
    /// the returned payload.
    fn remove(&mut self, key: &RectKey, spare: Vec<f64>) -> Option<Rect>;

    /// Read-only access to the rectangle with this key.
    fn get(&mut self, key: &RectKey) -> Option<RectView<'_>>;

    /// Replace `out` with the hull candidate sequence of the stored rectangles
    /// (`convex_hull(tree, hull, allow_dups)` of `cdirect.c`), in C's order.
    fn hull(&mut self, allow_dups: bool, out: &mut Vec<HullPt>);

    /// First node (smallest f, then oldest) of the largest-diameter column: the rectangle the
    /// "WTF" fallback of `divide_good_rects()` divides.
    fn largest_column_first(&self) -> Option<RectKey>;

    /// Keys of all rectangles in `State::Pending`, in key order.
    fn pending_keys(&self) -> Vec<RectKey>;

    /// Visit every stored rectangle (NaN substitution scan).
    fn for_each<F: FnMut(RectView<'_>)>(&self, f: F);
}

// ──────────────────────────────────────────────────────────────────────────────
// Shared helpers
// ──────────────────────────────────────────────────────────────────────────────

#[inline]
fn hull_pt(k: RectKey) -> HullPt {
    HullPt { key: k, d: k.d, f: k.f }
}

/// `convex_hull()` the reference way: run the transcription over all keys in key order.
fn reference_hull_keys(keys: &[RectKey], allow_dups: bool, out: &mut Vec<HullPt>) {
    out.clear();
    let idx = port::convex_hull(keys.len(), &|i| (keys[i].d, keys[i].f), allow_dups);
    out.extend(idx.into_iter().map(|i| hull_pt(keys[i])));
}

/// Push a hull point, tracking the start of the run of equal points at the top of the hull.
#[inline]
fn push_pt(out: &mut Vec<HullPt>, run: &mut Vec<usize>, p: HullPt) {
    let i = out.len();
    let start = match out.last() {
        Some(t) if t.d == p.d && t.f == p.f => run[i - 1],
        _ => i,
    };
    out.push(p);
    run.push(start);
}

// ──────────────────────────────────────────────────────────────────────────────
// Reference store
// ──────────────────────────────────────────────────────────────────────────────

/// The literal port: an ordered map and the O(N) hull transcription.
pub(super) struct ReferenceStore {
    tree: BTreeMap<RectKey, Rect>,
}

impl RectStore for ReferenceStore {
    const REUSE_SCRATCH: bool = false;

    fn new(_n: usize) -> Self {
        ReferenceStore { tree: BTreeMap::new() }
    }

    fn insert(&mut self, rect: Rect) -> Vec<f64> {
        self.tree.insert(rect.key(), rect);
        Vec::new()
    }

    fn insert_child(&mut self, parent: &[f64], dim: usize, delta: f64, m: RectMeta) {
        let mut data = parent.to_vec();
        data[dim] += delta;
        self.insert(Rect { d: m.d, f: m.f, age: m.age, data, state: m.state });
    }

    fn remove(&mut self, key: &RectKey, _spare: Vec<f64>) -> Option<Rect> {
        self.tree.remove(key)
    }

    fn get(&mut self, key: &RectKey) -> Option<RectView<'_>> {
        self.tree.get(key).map(|r| RectView { f: r.f, state: r.state, data: &r.data })
    }

    fn hull(&mut self, allow_dups: bool, out: &mut Vec<HullPt>) {
        let keys: Vec<RectKey> = self.tree.keys().copied().collect();
        reference_hull_keys(&keys, allow_dups, out);
    }

    fn largest_column_first(&self) -> Option<RectKey> {
        let wmax = self.tree.keys().next_back()?.d;
        let lo = RectKey { d: wmax, f: f64::NEG_INFINITY, age: f64::NEG_INFINITY };
        self.tree.range(lo..).next().map(|(k, _)| *k)
    }

    fn pending_keys(&self) -> Vec<RectKey> {
        self.tree.iter().filter(|(_, r)| r.state == State::Pending).map(|(k, _)| *k).collect()
    }

    fn for_each<F: FnMut(RectView<'_>)>(&self, mut f: F) {
        for r in self.tree.values() {
            f(RectView { f: r.f, state: r.state, data: &r.data });
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Fast store
// ──────────────────────────────────────────────────────────────────────────────

/// Order inside a diameter column: C's `(f, age)` comparison (`<` / `>` on doubles, so
/// `-0.0 == +0.0`, then the unique age), packed into one integer: the order-preserving bits of
/// `f` (with `-0.0` folded into `+0.0`) above the bits of `age` (non-negative, so its raw bits
/// order like its value). NaN never occurs in keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct FKey(u128);

impl FKey {
    #[inline]
    fn new(f: f64, age: f64) -> FKey {
        let f = if f == 0.0 { 0.0 } else { f };
        let b = f.to_bits();
        let ord = if b >> 63 == 1 { !b } else { b | (1 << 63) };
        FKey(((ord as u128) << 64) | age.to_bits() as u128)
    }
    /// Same `f` (C's `==`)?
    #[inline]
    fn same_f(self, other: FKey) -> bool {
        (self.0 >> 64) == (other.0 >> 64)
    }
    #[inline]
    fn age(self) -> f64 {
        f64::from_bits(self.0 as u64)
    }
}

/// Ordered `key -> slot` sequence kept as sorted chunks of at most [`CHUNK`] entries (keys and
/// slots in parallel arrays), with the last key of each chunk in `maxes`. An insert is two small
/// binary searches and a memmove of at most a chunk; there is no per-entry allocation.
struct SortedList {
    chunks: Vec<Chunk>,
    maxes: Vec<FKey>,
    len: usize,
}

struct Chunk {
    keys: Vec<FKey>,
    slots: Vec<u32>,
}

const CHUNK: usize = 256;

impl SortedList {
    fn new() -> Self {
        SortedList { chunks: Vec::new(), maxes: Vec::new(), len: 0 }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn first(&self) -> Option<(FKey, u32)> {
        self.chunks.first().map(|c| (c.keys[0], c.slots[0]))
    }

    fn insert(&mut self, key: FKey, slot: u32) {
        self.len += 1;
        if self.chunks.is_empty() {
            let mut c = Chunk { keys: Vec::with_capacity(16), slots: Vec::with_capacity(16) };
            c.keys.push(key);
            c.slots.push(slot);
            self.chunks.push(c);
            self.maxes.push(key);
            return;
        }
        let mut ci = self.maxes.partition_point(|m| *m < key);
        if ci == self.chunks.len() {
            ci -= 1; // beyond every key: append to the last chunk
        }
        let c = &mut self.chunks[ci];
        let pos = c.keys.partition_point(|k| *k < key);
        c.keys.insert(pos, key);
        c.slots.insert(pos, slot);
        if pos + 1 == c.keys.len() {
            self.maxes[ci] = key;
        }
        if c.keys.len() > CHUNK {
            let mid = c.keys.len() / 2;
            let mut tail = Chunk { keys: Vec::with_capacity(CHUNK + 1), slots: Vec::with_capacity(CHUNK + 1) };
            tail.keys.extend_from_slice(&c.keys[mid..]);
            tail.slots.extend_from_slice(&c.slots[mid..]);
            c.keys.truncate(mid);
            c.slots.truncate(mid);
            self.maxes[ci] = c.keys[mid - 1];
            let tail_max = *tail.keys.last().unwrap();
            self.chunks.insert(ci + 1, tail);
            self.maxes.insert(ci + 1, tail_max);
        }
    }

    fn find(&self, key: &FKey) -> Option<u32> {
        let ci = self.maxes.partition_point(|m| m < key);
        let c = self.chunks.get(ci)?;
        let pos = c.keys.partition_point(|k| k < key);
        (pos < c.keys.len() && c.keys[pos] == *key).then(|| c.slots[pos])
    }

    fn remove_entry(&mut self, key: &FKey) -> Option<(FKey, u32)> {
        let ci = self.maxes.partition_point(|m| m < key);
        let c = self.chunks.get_mut(ci)?;
        let pos = c.keys.partition_point(|k| k < key);
        if pos == c.keys.len() || c.keys[pos] != *key {
            return None;
        }
        let k = c.keys.remove(pos);
        let s = c.slots.remove(pos);
        self.len -= 1;
        if c.keys.is_empty() {
            self.chunks.remove(ci);
            self.maxes.remove(ci);
        } else if pos == c.keys.len() {
            self.maxes[ci] = c.keys[pos - 1];
        }
        Some((k, s))
    }

    /// All entries in key order.
    fn iter(&self) -> impl Iterator<Item = (FKey, u32)> + '_ {
        self.chunks.iter().flat_map(|c| c.keys.iter().copied().zip(c.slots.iter().copied()))
    }
}

/// All rectangles of one diameter, ordered by `(f, age)`, with the first key cached.
struct Column {
    d: f64,
    /// `(f, age)` -> slot
    map: SortedList,
    /// First key of `map` (valid iff `map` is not empty) and the exact `f` of that rectangle.
    min: FKey,
    min_f: f64,
}

impl Column {
    #[inline]
    fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
    #[inline]
    fn min_key(&self) -> RectKey {
        RectKey { d: self.d, f: self.min_f, age: self.min.age() }
    }
}

/// Slab storage + per-diameter columns.
///
/// * Payloads (`[center, widths]`, `2n` doubles) and states live in slabs indexed by a `u32` slot;
///   freed slots are reused, so there is no per-rectangle allocation.
/// * Columns are kept sorted by diameter and are never removed (an emptied column is skipped), so
///   `Vec` shifts happen only when a new diameter first appears.
/// * Everything the hull needs is the first node of each column and, with `allow_dups`, the nodes
///   tied with it; both are O(1) / sequential reads.
///
/// If a precondition of [`FastStore::walk`] is ever violated the store switches to the reference
/// hull permanently.
pub(super) struct FastStore {
    stride: usize,
    cols: Vec<Column>,
    data: Vec<f64>,
    states: Vec<State>,
    /// Exact `f` (sign of zero included) of each slot.
    fs: Vec<f64>,
    free: Vec<u32>,
    /// Column index of the last lookup (see `find_col`).
    hint: usize,
    /// Set when the walk's invariants broke; the reference hull is used from then on.
    degraded: bool,
    /// Scratch for [`FastStore::walk`]: start of the equal-point run ending at each hull entry.
    run: Vec<usize>,
}

impl FastStore {
    /// Index of the column with diameter exactly `d`, or where it would be inserted.
    #[inline]
    fn find_col(&mut self, d: f64) -> Result<usize, usize> {
        // consecutive operations mostly hit the same or a neighbouring column
        let h = self.hint;
        for j in [h, h.wrapping_sub(1), h + 1] {
            if j < self.cols.len() && self.cols[j].d == d {
                self.hint = j;
                return Ok(j);
            }
        }
        let j = self.cols.partition_point(|c| c.d < d);
        if j < self.cols.len() && self.cols[j].d == d {
            self.hint = j;
            Ok(j)
        } else {
            Err(j)
        }
    }

    /// A slot holding a copy of `payload`.
    #[inline]
    fn alloc_slot(&mut self, payload: &[f64], f: f64, state: State) -> u32 {
        match self.free.pop() {
            Some(s) => {
                let at = s as usize * self.stride;
                self.data[at..at + self.stride].copy_from_slice(payload);
                self.states[s as usize] = state;
                self.fs[s as usize] = f;
                s
            }
            None => {
                let s = self.states.len() as u32;
                self.data.extend_from_slice(payload);
                self.states.push(state);
                self.fs.push(f);
                s
            }
        }
    }

    /// Put `slot` into the column of `m.d`.
    #[inline]
    fn link(&mut self, slot: u32, m: RectMeta) {
        let key = FKey::new(m.f, m.age);
        let j = match self.find_col(m.d) {
            Ok(j) => j,
            Err(j) => {
                self.cols.insert(j, Column { d: m.d, map: SortedList::new(), min: key, min_f: m.f });
                j
            }
        };
        let col = &mut self.cols[j];
        if col.map.is_empty() || key < col.min {
            col.min = key;
            col.min_f = m.f;
        }
        col.map.insert(key, slot);
    }

    /// Keys of all rectangles in key order.
    fn all_keys(&self) -> Vec<RectKey> {
        let mut keys = Vec::new();
        for c in &self.cols {
            keys.extend(c.map.iter().map(|(k, slot)| RectKey { d: c.d, f: self.fs[slot as usize], age: k.age() }));
        }
        keys
    }

    /// `nlopt_rb_tree_find_gt(t, {thr, -inf})` restricted to what the walk can handle: the first
    /// non-empty column whose nodes are all `> (thr, -inf)` (so its first node is the answer).
    /// `None` if there is none or the answer would be a non-first node of a column (a column with
    /// `d == thr` whose first node has `f == -inf`).
    fn find_gt(&self, thr: f64) -> Option<usize> {
        let mut j = self.cols.partition_point(|c| c.d < thr);
        while j < self.cols.len() {
            let c = &self.cols[j];
            if !c.is_empty() {
                if c.d > thr || c.min_f > f64::NEG_INFINITY {
                    return Some(j);
                }
                return None;
            }
            j += 1;
        }
        None
    }

    /// Next non-empty column after `j`.
    #[inline]
    fn next_col(&self, j: usize) -> Option<usize> {
        (j + 1..self.cols.len()).find(|&i| !self.cols[i].is_empty())
    }

    /// Push the nodes tied with the first node of column `c` (same `f`), in age order.
    fn push_ties(&self, c: &Column, out: &mut Vec<HullPt>, run: &mut Vec<usize>) {
        for (k, slot) in c.map.iter().skip(1) {
            if k.same_f(c.min) {
                push_pt(out, run, hull_pt(RectKey { d: c.d, f: self.fs[slot as usize], age: k.age() }));
            } else {
                break;
            }
        }
    }

    /// The hull candidate sequence of `cdirect.c`'s `convex_hull()`, computed from the first node
    /// of each column. Returns `false` (leaving `out` unspecified) if a precondition of the
    /// equivalence argument does not hold, in which case the caller must use the reference hull.
    ///
    /// C walks the tree node by node (`n = succ(n)`), with two "performance hacks" that jump over
    /// the rest of a vertical line. Write `k` for the first node of a column:
    ///
    /// 1. If `k` fails the line test `k.f > yminmin + (k.d - xmin) * minslope`, C does `continue`.
    ///    Every later node `k'` of the column has `k'.f >= k.f` and the same right-hand side, so
    ///    it fails too: C passes over the whole column without any state change and arrives at
    ///    the first node of the next column.
    /// 2. If `k` passes and is not on the hull's vertical line, C runs the pop loop and pushes
    ///    `k`. Every later node `k'` of the column then has `k'.d == top.d` (it passes through the
    ///    line test or fails it, both ending at the next column): `k'.f > top.f` jumps to
    ///    `find_gt(k.d * (1 + 1e-13), -inf)`, which is the first node of the next column (a
    ///    column's `d` differs from its successor's by far more than `1e-13` relative, since
    ///    diameters are rounded to `f32`; `d == 0` is excluded below); `k'.f == top.f` (ties) is
    ///    pushed with `allow_dups`, else skipped. So the column contributes `k` plus, with
    ///    `allow_dups`, its tie group, and nothing else.
    /// 3. The pop loop is literal, with the backward search for `t2 != t1` (C: `t2 =
    ///    hull[it2--]; if (it2 < 0) break;`) answered in O(1) from `run`, the start of the run of
    ///    points equal to the top: `t2 = hull[run[top] - 1]`, and `break` when `run[top] < 2`
    ///    (C's scan then reaches hull index 0).
    ///
    /// `xmin == 0` happens in deep searches (`d` is rounded to `f32`, so widths below ~1e-45
    /// give a zero diameter). There C's `find_gt(0 * (1 + 1e-13), -inf)` returns the first node of
    /// the `d == 0` column itself, so C starts *on* it (re-pushing the minimum and its ties with
    /// `allow_dups`) and then passes over the rest of that column, since every other node has a
    /// larger `f` than the line's value there (`yminmin + 0 * minslope`); this needs a finite
    /// `minslope` (`0 * inf` is NaN and C itself then never terminates).
    ///
    /// Preconditions (true for DIRECT rectangles): `xmin >= 0`, `xmax` finite, no NaN keys, every
    /// `find_gt` answer is the first node of a column, and the walk advances strictly from column
    /// to column. Any violation returns `false`.
    fn walk(&self, allow_dups: bool, out: &mut Vec<HullPt>, run: &mut Vec<usize>) -> bool {
        out.clear();
        run.clear();
        let cols = &self.cols;
        let Some(jmin) = cols.iter().position(|c| !c.is_empty()) else {
            return true;
        };
        let jmax = cols.iter().rposition(|c| !c.is_empty()).unwrap_or(jmin);
        let c0 = &cols[jmin];
        let (xmin, yminmin, xmax) = (c0.d, c0.min_f, cols[jmax].d);
        if !(xmin >= 0.0 && xmax.is_finite() && !yminmin.is_nan()) {
            return false;
        }

        push_pt(out, run, hull_pt(c0.min_key()));
        if allow_dups {
            // include any duplicate points at (xmin, yminmin)
            self.push_ties(c0, out, run);
        }
        if jmin == jmax {
            return true;
        }

        // nmax = first node with d > xmax * (1 - 1e-13)
        let Some(jm) = self.find_gt(xmax * (1.0 - 1e-13)) else {
            return false;
        };
        let nmax = cols[jm].min_key();
        let ymaxmin = nmax.f;
        let minslope = (ymaxmin - yminmin) / (xmax - xmin);
        if xmin == 0.0 && !minslope.is_finite() {
            return false;
        }

        // first node with d > xmin * (1 + 1e-13)
        let Some(mut j) = self.find_gt(xmin * (1.0 + 1e-13)) else {
            return false;
        };
        let mut prev: Option<usize> = None;
        while j != jm {
            if j > jm || prev.is_some_and(|p| j <= p) {
                return false; // no forward progress
            }
            prev = Some(j);
            let c = &cols[j];
            let k = c.min_key();
            let next = match self.next_col(j) {
                Some(n) => n,
                None => return false,
            };

            if k.f > yminmin + (k.d - xmin) * minslope {
                j = next; // (1)
                continue;
            }

            // performance hack of convex_hull(): points along vertical lines
            if let Some(top) = out.last() {
                if k.d == top.d {
                    if k.f > top.f {
                        return false; // unreachable for column minima; C would jump here
                    }
                    if allow_dups {
                        // equal y values, add to hull
                        push_pt(out, run, hull_pt(k));
                        self.push_ties(c, out, run);
                    }
                    j = next;
                    continue;
                }
            }

            // remove points until we are making a "left turn" to k. C looks backwards for the
            // first t2 != t1 with `t2 = hull[it2--]` and then `if (it2 < 0) break;`, i.e. it
            // breaks when t2 is the first hull point; with `run[top]` = start of the run of
            // points equal to t1 at the top, t2 is `hull[run[top] - 1]` and that scan is O(1)
            // (C's is O(run length), quadratic when a whole tie group is popped).
            while out.len() > 1 {
                let top = out.len() - 1;
                let g = run[top];
                if g < 2 {
                    break;
                }
                let (t1, t2) = (out[top], out[g - 1]);
                if (t1.d - t2.d) * (k.f - t2.f) - (t1.f - t2.f) * (k.d - t2.d) >= 0.0 {
                    break;
                }
                out.pop();
                run.pop();
            }
            push_pt(out, run, hull_pt(k));
            if allow_dups {
                self.push_ties(c, out, run);
            }
            j = next;
        }

        // nmax and, with allow_dups, its ties at (xmax, ymaxmin)
        push_pt(out, run, hull_pt(nmax));
        if allow_dups && cols[jm].d == xmax {
            self.push_ties(&cols[jm], out, run);
        }
        true
    }

    /// `cross-check`: the column walk must equal the reference hull, key for key.
    #[cfg(feature = "cross-check")]
    fn cross_check(&self, allow_dups: bool, fast: &[HullPt]) {
        let keys = self.all_keys();
        let mut reference = Vec::new();
        reference_hull_keys(&keys, allow_dups, &mut reference);
        let same = fast.len() == reference.len()
            && fast.iter().zip(&reference).all(|(a, b)| {
                a.key.d.to_bits() == b.key.d.to_bits()
                    && a.key.f.to_bits() == b.key.f.to_bits()
                    && a.key.age.to_bits() == b.key.age.to_bits()
            });
        if !same {
            let at = fast
                .iter()
                .zip(&reference)
                .position(|(a, b)| a.key.age.to_bits() != b.key.age.to_bits())
                .unwrap_or_else(|| fast.len().min(reference.len()));
            panic!(
                "cdirect cross-check: fast hull differs from the reference hull \
                 (allow_dups={allow_dups}, N={}): lengths fast={} reference={}, first difference at index {at}: \
                 fast={:?} reference={:?}",
                keys.len(),
                fast.len(),
                reference.len(),
                fast.get(at).map(|h| h.key),
                reference.get(at).map(|h| h.key),
            );
        }
    }
}

impl RectStore for FastStore {
    const REUSE_SCRATCH: bool = true;

    fn new(n: usize) -> Self {
        FastStore {
            stride: 2 * n,
            cols: Vec::new(),
            data: Vec::new(),
            states: Vec::new(),
            fs: Vec::new(),
            free: Vec::new(),
            hint: 0,
            degraded: false,
            run: Vec::new(),
        }
    }

    fn insert(&mut self, rect: Rect) -> Vec<f64> {
        debug_assert_eq!(rect.data.len(), self.stride);
        let slot = self.alloc_slot(&rect.data, rect.f, rect.state);
        self.link(slot, RectMeta { d: rect.d, f: rect.f, age: rect.age, state: rect.state });
        rect.data
    }

    fn insert_child(&mut self, parent: &[f64], dim: usize, delta: f64, m: RectMeta) {
        let slot = self.alloc_slot(parent, m.f, m.state);
        self.data[slot as usize * self.stride + dim] += delta;
        self.link(slot, m);
    }

    fn remove(&mut self, key: &RectKey, mut spare: Vec<f64>) -> Option<Rect> {
        let j = self.find_col(key.d).ok()?;
        let col = &mut self.cols[j];
        let (fk, slot) = col.map.remove_entry(&FKey::new(key.f, key.age))?;
        if fk == col.min {
            if let Some((k, s)) = col.map.first() {
                col.min = k;
                col.min_f = self.fs[s as usize];
            }
        }
        let at = slot as usize * self.stride;
        spare.clear();
        spare.extend_from_slice(&self.data[at..at + self.stride]);
        self.free.push(slot);
        Some(Rect { d: col.d, f: self.fs[slot as usize], age: fk.age(), data: spare, state: self.states[slot as usize] })
    }

    fn get(&mut self, key: &RectKey) -> Option<RectView<'_>> {
        let j = self.find_col(key.d).ok()?;
        let slot = self.cols[j].map.find(&FKey::new(key.f, key.age))? as usize;
        let at = slot * self.stride;
        Some(RectView { f: self.fs[slot], state: self.states[slot], data: &self.data[at..at + self.stride] })
    }

    fn hull(&mut self, allow_dups: bool, out: &mut Vec<HullPt>) {
        if !self.degraded {
            let mut run = std::mem::take(&mut self.run);
            let ok = self.walk(allow_dups, out, &mut run);
            self.run = run;
            if ok {
                #[cfg(feature = "cross-check")]
                self.cross_check(allow_dups, out);
                return;
            }
            self.degraded = true;
        }
        reference_hull_keys(&self.all_keys(), allow_dups, out);
    }

    fn largest_column_first(&self) -> Option<RectKey> {
        self.cols.iter().rev().find(|c| !c.is_empty()).map(Column::min_key)
    }

    fn pending_keys(&self) -> Vec<RectKey> {
        let mut keys = Vec::new();
        for c in &self.cols {
            for (k, slot) in c.map.iter() {
                if self.states[slot as usize] == State::Pending {
                    keys.push(RectKey { d: c.d, f: self.fs[slot as usize], age: k.age() });
                }
            }
        }
        keys
    }

    fn for_each<F: FnMut(RectView<'_>)>(&self, mut f: F) {
        for c in &self.cols {
            for (_, slot) in c.map.iter() {
                let at = slot as usize * self.stride;
                f(RectView { f: self.fs[slot as usize], state: self.states[slot as usize], data: &self.data[at..at + self.stride] });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(d: f64, f: f64, age: usize) -> Rect {
        Rect { d, f, age: age as f64, data: vec![age as f64, d, f, 0.5], state: State::Feasible }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    /// Random column structure: a few diameters (optionally including 0), clumps of equal f.
    fn random_store<S: RectStore>(rng: &mut Rng, zero_column: bool) -> S {
        let mut s = S::new(2);
        let ncols = 1 + rng.next() % 12;
        let mut age = 0;
        for c in 0..ncols {
            let d = if zero_column && c == 0 { 0.0 } else { (1.0 + c as f64) * 0.25 + (rng.next() % 3) as f64 * 1e-3 };
            let cnt = 1 + rng.next() % 30;
            for _ in 0..cnt {
                // few distinct values => lots of exact ties; includes +-0 and negative values
                let f = [-2.0, -0.0, 0.0, 0.5, 1.0, 3.0, 7.0][(rng.next() % 7) as usize] + (rng.next() % 4) as f64 * 0.125 * c as f64;
                s.insert(rect(d, f, age));
                age += 1;
            }
        }
        s
    }

    fn bits(h: &[HullPt]) -> Vec<(u64, u64, u64)> {
        h.iter().map(|h| (h.key.d.to_bits(), h.key.f.to_bits(), h.key.age.to_bits())).collect()
    }

    /// The column walk equals the reference hull, key for key, and never needs the fallback
    /// (in particular with a zero-diameter column, which is what deep LocallyBiased runs produce).
    #[test]
    fn walk_equals_reference_hull() {
        let mut rng = Rng(12345);
        for round in 0..20_000 {
            let zero = round % 3 == 0;
            let dups = round % 2 == 0;
            let s: FastStore = random_store(&mut rng, zero);
            let mut fast = Vec::new();
            assert!(s.walk(dups, &mut fast, &mut Vec::new()), "round {round}: walk gave up (zero_column={zero})");
            let mut reference = Vec::new();
            reference_hull_keys(&s.all_keys(), dups, &mut reference);
            assert_eq!(bits(&fast), bits(&reference), "round {round}: zero_column={zero} allow_dups={dups}");
        }
    }

    /// The chunked sorted list behaves like an ordered map under inserts and removals that
    /// split and empty chunks (thousands of keys, ties in `f`, `+-0`, infinities).
    #[test]
    fn sorted_list_matches_btreemap_model() {
        let mut rng = Rng(4242);
        for round in 0..30 {
            let mut list = SortedList::new();
            let mut model: BTreeMap<FKey, u32> = BTreeMap::new();
            let mut age = 0u32;
            let steps = 3000 + round * 400;
            for step in 0..steps {
                let insert_bias = if step < steps / 2 { 3 } else { 1 }; // grow, then drain
                if model.is_empty() || rng.next() % 4 < insert_bias {
                    let f = [-f64::INFINITY, -3.0, -0.0, 0.0, 0.5, 0.5, 2.0, f64::INFINITY][(rng.next() % 8) as usize]
                        + (rng.next() % 50) as f64 * 0.25 * (round % 3) as f64;
                    let key = FKey::new(f, age as f64);
                    age += 1;
                    list.insert(key, age);
                    model.insert(key, age);
                } else if rng.next() % 3 < 1 {
                    // remove the minimum (what a division does)
                    let (k, v) = model.pop_first().unwrap();
                    assert_eq!(list.remove_entry(&k), Some((k, v)));
                } else {
                    let i = (rng.next() as usize) % model.len();
                    let k = *model.keys().nth(i).unwrap();
                    let v = model.remove(&k).unwrap();
                    assert_eq!(list.find(&k), Some(v));
                    assert_eq!(list.remove_entry(&k), Some((k, v)));
                    assert_eq!(list.find(&k), None);
                    assert_eq!(list.remove_entry(&k), None);
                }
                assert_eq!(list.is_empty(), model.is_empty());
                assert_eq!(list.first(), model.first_key_value().map(|(k, v)| (*k, *v)));
            }
            assert!(list.iter().eq(model.iter().map(|(k, v)| (*k, *v))), "round {round}");
        }
    }

    /// A non-finite slope with a zero-diameter minimum makes C re-visit nodes (`0 * inf = NaN`
    /// passes the line test and the same-x jump lands behind the current node: C never
    /// terminates on this input). The walk reports it instead of looping.
    #[test]
    fn walk_gives_up_when_c_would_revisit_nodes() {
        let mut s = FastStore::new(2);
        s.insert(rect(0.0, 1.0, 0));
        s.insert(rect(0.0, 2.0, 1));
        s.insert(rect(1.0, f64::INFINITY, 2));
        let mut out = Vec::new();
        assert!(!s.walk(false, &mut out, &mut Vec::new()));
    }

    /// Both stores give the same answers (hull, largest column, pending keys, payloads, states,
    /// stored key bits) under a random mix of inserts and removals.
    #[test]
    fn stores_agree_under_random_operations() {
        let mut rng = Rng(777);
        for round in 0..400 {
            let mut a = ReferenceStore::new(2);
            let mut b = FastStore::new(2);
            let mut live: Vec<RectKey> = Vec::new();
            let mut age = 0usize;
            let dups = round % 2 == 0;
            for step in 0..300 {
                let roll = rng.next() % 3;
                if live.is_empty() || roll != 0 {
                    let d = [0.0, 0.1, 0.25, 0.5, 1.0][(rng.next() % 5) as usize] * if round % 5 == 0 { 0.0 } else { 1.0 }
                        + (rng.next() % 4) as f64;
                    let f = [-1.0, -0.0, 0.0, 1.0, 2.0][(rng.next() % 5) as usize];
                    let mut r = rect(d, f, age);
                    r.state = [State::Feasible, State::Pending, State::Replaced][(rng.next() % 3) as usize];
                    live.push(r.key());
                    if step % 3 == 0 {
                        // as a child of a random payload (the stores must agree on the result)
                        let parent = [0.25 * age as f64, -1.5, 0.125, 7.0];
                        let delta = 0.0625 * (rng.next() % 5) as f64;
                        let m = RectMeta { d: r.d, f: r.f, age: r.age, state: r.state };
                        a.insert_child(&parent, 1, delta, m);
                        b.insert_child(&parent, 1, delta, m);
                    } else {
                        a.insert(r.clone());
                        b.insert(r);
                    }
                    age += 1;
                } else {
                    let i = (rng.next() as usize) % live.len();
                    let key = live.swap_remove(i);
                    let (ra, rb) = (a.remove(&key, Vec::new()).unwrap(), b.remove(&key, Vec::new()).unwrap());
                    assert_eq!((ra.d.to_bits(), ra.f.to_bits(), ra.age.to_bits(), ra.state), (rb.d.to_bits(), rb.f.to_bits(), rb.age.to_bits(), rb.state));
                    assert_eq!(ra.data, rb.data);
                    assert!(b.remove(&key, Vec::new()).is_none() && a.remove(&key, Vec::new()).is_none());
                }
                if step % 7 == 0 {
                    let (mut ha, mut hb) = (Vec::new(), Vec::new());
                    a.hull(dups, &mut ha);
                    b.hull(dups, &mut hb);
                    assert_eq!(bits(&ha), bits(&hb), "round {round} step {step}");
                    assert_eq!(a.largest_column_first().map(|k| (k.d.to_bits(), k.f.to_bits(), k.age.to_bits())), b.largest_column_first().map(|k| (k.d.to_bits(), k.f.to_bits(), k.age.to_bits())));
                    let pk = |v: Vec<RectKey>| v.iter().map(|k| (k.d.to_bits(), k.f.to_bits(), k.age.to_bits())).collect::<Vec<_>>();
                    assert_eq!(pk(a.pending_keys()), pk(b.pending_keys()));
                    let (mut va, mut vb) = (Vec::new(), Vec::new());
                    a.for_each(|r| va.push((r.f.to_bits(), r.state, r.center(2).to_vec())));
                    b.for_each(|r| vb.push((r.f.to_bits(), r.state, r.center(2).to_vec())));
                    va.sort_by(|x, y| x.2.partial_cmp(&y.2).unwrap());
                    vb.sort_by(|x, y| x.2.partial_cmp(&y.2).unwrap());
                    assert_eq!(va, vb);
                }
            }
        }
    }
}
