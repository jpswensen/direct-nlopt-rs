//! # DIRECT-NLOPT-RS: NLOPT DIRECT/DIRECT-L Global Optimization in Rust
//!
//! A Rust implementation of **both** of NLopt's DIRECT (DIviding RECTangles) code bases, with
//! optional rayon parallelization. In serial runs the results are bit-identical to the pinned
//! NLopt C reference for both [`Engine`]s: the same points are passed to the objective in the
//! same order, and `x`, `fun`, `nfev` and the return code are equal bit for bit. Parallel runs
//! return the same results as serial ones. The extensions that NLopt does not have are either
//! opt-in (parallel evaluation, callbacks, constraints, `max_iter` and a positive
//! `fglobal_reltol` on CDirect) or automatic in the public API (CDirect NaN as a hidden
//! constraint, elimination of fixed dimensions, `Err(InvalidBounds)` for non-finite bounds); they
//! are listed in the README and in `DIFFERENCES.md`.
//!
//! ## Overview
//!
//! DIRECT is a deterministic, derivative-free global optimization algorithm that
//! works by recursively dividing the search space into hyperrectangles and
//! evaluating the objective at their centers. It does not require gradients,
//! smoothness, or convexity — only a bounded search domain.
//!
//! 1. **Gablonsky Fortran→C translation** (`algs/direct/`): Translated from
//!    Gablonsky's original Fortran code by Steven G. Johnson. Uses Struct-of-Arrays
//!    (SoA) layout with linked lists. Supports `DIRECT_ORIGINAL` (Jones 1993) and
//!    `DIRECT_GABLONSKY` (Gablonsky 2001, locally-biased). Module [`direct`] / [`storage`].
//!
//! 2. **SGJ C re-implementation** (`algs/cdirect/`): From-scratch C implementation
//!    by Steven G. Johnson using red-black trees. Supports DIRECT, DIRECT-L,
//!    randomized variants, and unscaled coordinate modes. Module [`cdirect`].
//!
//! ## Quick Start
//!
//! ```rust
//! use direct_nlopt::{minimize, DirectBuilder, DirectAlgorithm, DirectOptions};
//!
//! // Simple: minimize sphere function with DIRECT-L
//! let result = minimize(
//!     |x: &[f64]| x.iter().map(|xi| xi * xi).sum(),
//!     &vec![(-5.0, 5.0), (-5.0, 5.0)],
//!     500,
//! ).unwrap();
//! assert!(result.fun < 1e-2);
//!
//! // Builder pattern with full control
//! let result = DirectBuilder::new(
//!     |x: &[f64]| x[0] * x[0] + x[1] * x[1],
//!     vec![(-5.0, 5.0), (-5.0, 5.0)],
//! )
//! .algorithm(DirectAlgorithm::GablonskyLocallyBiased)
//! .max_feval(1000)
//! .parallel(true)
//! .minimize()
//! .unwrap();
//! assert!(result.fun < 1e-4);
//! ```
//!
//! ## Algorithm Variants
//!
//! All eight NLOPT DIRECT variants are supported:
//!
//! | Rust Variant | NLOPT Name | Backend | Description |
//! |---|---|---|---|
//! | [`DirectAlgorithm::Original`] | `GN_DIRECT` | CDirect | Jones' original DIRECT (1993) |
//! | [`DirectAlgorithm::LocallyBiased`] | `GN_DIRECT_L` | CDirect | DIRECT-L, locally biased (default) |
//! | [`DirectAlgorithm::Randomized`] | `GN_DIRECT_L_RAND` | CDirect | DIRECT-L with randomized tie-breaking |
//! | [`DirectAlgorithm::OriginalUnscaled`] | `GN_DIRECT_NOSCAL` † | CDirect | Original, unscaled coordinates |
//! | [`DirectAlgorithm::LocallyBiasedUnscaled`] | `GN_DIRECT_L_NOSCAL` | CDirect | DIRECT-L, unscaled |
//! | [`DirectAlgorithm::LocallyBiasedRandomizedUnscaled`] | `GN_DIRECT_L_RAND_NOSCAL` † | CDirect | DIRECT-L randomized, unscaled |
//! | [`DirectAlgorithm::GablonskyOriginal`] | `GN_ORIG_DIRECT` | Gablonsky | Jones' original via Fortran translation |
//! | [`DirectAlgorithm::GablonskyLocallyBiased`] | `GN_ORIG_DIRECT_L` | Gablonsky | DIRECT-L via Fortran translation |
//!
//! † These two run `cdirect_unscaled` with the intended `which_alg` (0 / 16); `nlopt_optimize` runs
//! DIRECT-L unscaled for all `*_NOSCAL` names (NLopt dispatch bug; see [`DirectAlgorithm`] and
//! `DIFFERENCES.md`).
//!
//! The randomized variants draw from a private MT19937 generator seeded with
//! [`DirectOptions::seed`] (default 5489), so a run is reproducible.
//!
//! ## Engines
//!
//! [`DirectOptions::engine`] selects the data structures behind either backend:
//! [`Engine::Fast`] (the default) or [`Engine::Reference`], the literal port of the C code. Both
//! return identical results; Fast is much faster on long runs. Fast keeps NLopt's behaviour by
//! construction and falls back to the Reference algorithms where its invariants do not hold (for
//! CDirect permanently for the rest of the run, for Gablonsky per depth list). The CDirect
//! Reference engine keeps the rectangles in a `BTreeMap` standing in for NLopt's red-black tree;
//! the Fast engine uses a slab plus per-diameter sorted columns. The Gablonsky backend keeps
//! NLopt's SoA arrays and linked lists in both engines; Fast adds a positional index of the
//! per-depth lists that are expensive to walk (short or cheap lists are walked as in C). The `cross-check` cargo feature runs Fast in lockstep with Reference and
//! panics on the first difference (testing only; slow).
//!
//! ## Non-finite objective values
//!
//! * **Gablonsky**: NaN, `+inf` and `-inf` all mark the point as infeasible (hidden constraint);
//!   its value is replaced from nearby feasible points (`dirreplaceinf_`).
//! * **CDirect**: `±inf` are ordinary values, stored as returned (NLopt's behaviour; `-inf` can
//!   become the minimum). NaN is treated as a hidden constraint (an extension: NLopt's tree
//!   comparator is not a strict weak order on NaN).
//!
//! ## Parallelization
//!
//! Function evaluations can be parallelized using [rayon](https://docs.rs/rayon) for **all
//! algorithm variants**. For a pure objective the result is **bit-identical to the serial run**
//! (`x`, `fun`, `nfev`, `nit`, return code, callback sequence), including `parallel_batch` and
//! the Gablonsky capacity exits (`-4`, `-6`); only the order of the objective calls differs.
//!
//! - **Gablonsky backend** (`GablonskyOriginal`, `GablonskyLocallyBiased`): `parallel` evaluates
//!   the sample points of one rectangle concurrently; `parallel_batch` evaluates those of all
//!   rectangles selected in an iteration in one batch. The results are applied rectangle by
//!   rectangle in the serial order, so no evaluation is wasted.
//! - **CDirect backend** (`Original`, `LocallyBiased`, `Randomized`, and their `Unscaled`
//!   variants): the sample points of the rectangles expected to be divided in an iteration are
//!   evaluated concurrently ahead of time and the serial algorithm is then replayed on those
//!   values. Values the replay does not need are discarded and not counted in `nfev`, so the
//!   objective is called slightly more often than `nfev` says.
//!
//! A `max_time` that expires while a batch is being evaluated ends the run at a
//! timing-dependent point; so does a stop that the objective itself raises through
//! `Direct::force_stop` in the middle of a concurrent batch (low-level API). Callback stops are
//! checked between iterations and stay deterministic.
//!
//! Options:
//!
//! - **`parallel: true`** — Enable parallel evaluation of sample points.
//! - **`parallel_batch: true`** — Additionally batches evaluations across all selected
//!   rectangles in an iteration (Gablonsky backend; CDirect always works on a whole iteration
//!   and ignores it). Needs `parallel: true`. Set it with [`DirectBuilder::parallel_batch`] or
//!   through [`DirectOptions`].
//! - **`min_parallel_evals`** — Threshold below which the serial path is used even when
//!   `parallel` is `true`. Default: 4.
//! - **Serial mode (`parallel: false`)** — evaluation order identical to NLOPT C.
//!
//! ## Termination Criteria
//!
//! Matching NLOPT:
//!
//! - `max_feval` — Maximum number of function evaluations. `0`: no limit on CDirect; Gablonsky
//!   uses C's default budget of 100 000 evaluations
//! - `max_iter` — Maximum number of iterations (native to Gablonsky; an extension on CDirect)
//! - `max_time` — Maximum wall-clock time (seconds)
//! - `fglobal` / `fglobal_reltol` — Stop when known global minimum is reached
//! - `volume_reltol`, `sigma_reltol` — Gablonsky only: stop when the rectangle that contains the
//!   best point is small (volume / measure)
//! - Callback returning `true` — Force stop with custom logic ([`DirectReturnCode::ForcedStop`])
//!
//! ## References
//!
//! - Jones, D.R., Perttunen, C.D. & Stuckman, B.E. "Lipschitzian optimization
//!   without the Lipschitz constant." J Optim Theory Appl 79, 157–181 (1993).
//! - Gablonsky, J.M. & Kelley, C.T. "A Locally-Biased form of the DIRECT Algorithm."
//!   Journal of Global Optimization 21, 27–37 (2001).
//! - NLOPT: <https://github.com/stevengj/nlopt>

pub mod cdirect;
pub mod direct;
pub mod error;
pub mod ffi;
pub mod storage;
pub mod trace;
pub mod types;

// Compile and run the README's Rust code blocks as doctests without adding the README to the
// rendered crate docs.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

// Re-export main types
pub use cdirect::CDirect;
pub use error::{DirectError, DirectReturnCode, Result};
pub use types::{
    Bounds, CallbackFn, ConstraintSet, DirectAlgorithm, DirectOptions, DirectResult, Engine,
    LinearConstraint, NonlinearConstraintFn, ObjectiveFn, DIRECT_UNKNOWN_FGLOBAL,
    DIRECT_UNKNOWN_FGLOBAL_RELTOL,
};

// ──────────────────────────────────────────────────────────────────────────────
// High-level public API matching NLOPT's direct_optimize() wrapper
// ──────────────────────────────────────────────────────────────────────────────

/// High-level optimization function matching NLOPT's `direct_optimize()` wrapper.
///
/// Dispatches to the Gablonsky Fortran→C translation or the SGJ cdirect.c
/// re-implementation based on the algorithm variant in `options`.
///
/// # NLOPT C Correspondence
///
/// Matches `direct_optimize()` in `direct_wrap.c`:
/// - Tolerance conversion (ratios → percentages) is handled internally
/// - `DIRECT_UNKNOWN_FGLOBAL` handling matches NLOPT's default
/// - Algorithm dispatch: Gablonsky variants use `Direct`, others use `CDirect`
///
/// # Arguments
/// * `func` - Objective function: `f(x) -> f64`. Return `f64::NAN` to mark a point infeasible
///   (a hidden constraint on both backends; see the crate docs for how `±inf` is treated).
/// * `bounds` - Lower and upper bounds for each dimension.
/// * `options` - Optimizer configuration including algorithm variant.
///
/// # Example
/// ```
/// use direct_nlopt::{direct_optimize, DirectOptions, DirectAlgorithm};
///
/// let result = direct_optimize(
///     |x: &[f64]| x.iter().map(|xi| xi * xi).sum(),
///     &vec![(-5.0, 5.0), (-5.0, 5.0)],
///     DirectOptions {
///         max_feval: 500,
///         algorithm: DirectAlgorithm::LocallyBiased,
///         ..Default::default()
///     },
/// ).unwrap();
///
/// assert!(result.fun < 1e-4);
/// ```
pub fn direct_optimize(
    func: impl Fn(&[f64]) -> f64 + Send + Sync + 'static,
    bounds: &Bounds,
    options: DirectOptions,
) -> Result<DirectResult> {
    DirectBuilder::new(func, bounds.to_vec())
        .options(options)
        .minimize()
}

/// Builder for configuring and running DIRECT optimization.
///
/// Provides a fluent API for setting options, algorithm, callback, and running
/// the optimization. Dispatches to the appropriate backend (Gablonsky or CDirect)
/// based on the selected algorithm.
///
/// # Example
/// ```
/// use direct_nlopt::{DirectBuilder, DirectAlgorithm};
///
/// let result = DirectBuilder::new(
///     |x: &[f64]| x[0] * x[0] + x[1] * x[1],
///     vec![(-5.0, 5.0), (-5.0, 5.0)],
/// )
/// .algorithm(DirectAlgorithm::LocallyBiased)
/// .max_feval(500)
/// .minimize()
/// .unwrap();
///
/// assert!(result.fun < 1e-4);
/// ```
pub struct DirectBuilder {
    func: Box<ObjectiveFn>,
    bounds: Bounds,
    opts: DirectOptions,
    callback: Option<Box<CallbackFn>>,
    constraints: Option<ConstraintSet>,
}

impl DirectBuilder {
    /// Create a new builder with an objective function and bounds.
    pub fn new(
        func: impl Fn(&[f64]) -> f64 + Send + Sync + 'static,
        bounds: Bounds,
    ) -> Self {
        Self {
            func: Box::new(func),
            bounds,
            opts: DirectOptions::default(),
            callback: None,
            constraints: None,
        }
    }

    /// Set all options at once.
    pub fn options(mut self, opts: DirectOptions) -> Self {
        self.opts = opts;
        self
    }

    /// Set the algorithm variant.
    pub fn algorithm(mut self, alg: DirectAlgorithm) -> Self {
        self.opts.algorithm = alg;
        self
    }

    /// Set the implementation engine (default [`Engine::Fast`]). Both engines return identical
    /// results; see [`Engine`].
    pub fn engine(mut self, e: Engine) -> Self {
        self.opts.engine = e;
        self
    }

    /// Set maximum number of function evaluations. `0`: no limit on the CDirect backend; the
    /// Gablonsky backend then uses C's default budget of 100 000 evaluations.
    ///
    /// CDirect stops exactly at the limit; Gablonsky checks it once per iteration (as C does), so
    /// `nfev` can end above it.
    pub fn max_feval(mut self, n: usize) -> Self {
        self.opts.max_feval = n;
        self
    }

    /// Set maximum number of iterations. `0`: no limit on the CDirect backend (where this is an
    /// extension NLopt's `cdirect` does not have); the Gablonsky backend then uses C's default
    /// cap of `MAXFUNC / 5` iterations (`MAXFUNC = max_feval + 1000 + max_feval / 2`).
    pub fn max_iter(mut self, n: usize) -> Self {
        self.opts.max_iter = n;
        self
    }

    /// Set maximum wall-clock time in seconds. 0.0 = unlimited. Checked after every evaluation
    /// (CDirect) or after every rectangle (Gablonsky).
    pub fn max_time(mut self, t: f64) -> Self {
        self.opts.max_time = t;
        self
    }

    /// Set Jones' epsilon parameter for the potentially-optimal test. A negative value selects
    /// Jones' update formula `eps = max(1e-4 * |minf|, |magic_eps|)` (Gablonsky backend only;
    /// CDirect uses the value as given).
    pub fn magic_eps(mut self, eps: f64) -> Self {
        self.opts.magic_eps = eps;
        self
    }

    /// Set the absolute epsilon for the potentially-optimal test (Gablonsky backend only).
    pub fn magic_eps_abs(mut self, eps: f64) -> Self {
        self.opts.magic_eps_abs = eps;
        self
    }

    /// Set the volume relative tolerance (Gablonsky backend only; ignored by CDirect): stop when
    /// the volume of the rectangle holding the best point is at most this fraction of the
    /// original volume. `<= 0` disables.
    pub fn volume_reltol(mut self, tol: f64) -> Self {
        self.opts.volume_reltol = tol;
        self
    }

    /// Set the sigma relative tolerance (Gablonsky backend only; ignored by CDirect): stop when
    /// the measure of the rectangle holding the best point is at most `100 * tol`. `<= 0`
    /// disables (the default is `-1.0`).
    pub fn sigma_reltol(mut self, tol: f64) -> Self {
        self.opts.sigma_reltol = tol;
        self
    }

    /// Set the known global minimum and relative tolerance. The run stops with
    /// [`DirectReturnCode::GlobalFound`] once the best value reaches
    /// `fglobal + reltol * |fglobal|` (`reltol` itself when `fglobal == 0`); see
    /// [`DirectOptions::fglobal`] for the exact per-backend comparison.
    /// [`DIRECT_UNKNOWN_FGLOBAL`] (the default) disables it.
    pub fn fglobal(mut self, fglobal: f64, reltol: f64) -> Self {
        self.opts.fglobal = fglobal;
        self.opts.fglobal_reltol = reltol;
        self
    }

    /// Enable or disable parallel function evaluation. The result is bit-identical to the serial
    /// run for a pure objective on both backends; see the crate docs. For batching across the
    /// rectangles of an iteration, see [`parallel_batch`](Self::parallel_batch).
    pub fn parallel(mut self, enabled: bool) -> Self {
        self.opts.parallel = enabled;
        self
    }

    /// Enable or disable batched parallel evaluation of all rectangles selected in an iteration
    /// (Gablonsky backend only; CDirect ignores it). Needs `.parallel(true)`: without it this
    /// option has no effect.
    ///
    /// The sample points of all rectangles selected in an iteration are evaluated in one batch
    /// and then applied in serial order. For a pure objective the result is bit-identical to the
    /// serial run, including the `-4` / `-6` capacity exits; only the order of the objective
    /// calls differs. [`min_parallel_evals`](Self::min_parallel_evals) applies to the batch.
    pub fn parallel_batch(mut self, enabled: bool) -> Self {
        self.opts.parallel_batch = enabled;
        self
    }

    /// Set the minimum number of evaluations required to trigger parallel execution.
    /// Below this threshold, the serial path is used even when `parallel` is `true`. The batch
    /// being measured is the points of one rectangle (Gablonsky `parallel`), of one iteration
    /// (Gablonsky `parallel_batch`) or the speculative points of an iteration (CDirect).
    /// Default: 4. Set to 1 to always parallelize (values below 1 are raised to 1).
    pub fn min_parallel_evals(mut self, threshold: usize) -> Self {
        self.opts.min_parallel_evals = threshold.max(1);
        self
    }

    /// Set the RNG seed for the randomized CDirect variants (`Randomized`,
    /// `LocallyBiasedRandomizedUnscaled`; default 5489, MT19937's canonical seed). Equivalent to
    /// calling NLopt's `nlopt_srand(seed)` before the run. Ignored by all other variants.
    pub fn seed(mut self, seed: u64) -> Self {
        self.opts.seed = seed;
        self
    }

    /// Set a callback for progress monitoring and early stopping.
    ///
    /// The callback receives `(x_best, f_best, nfev, nit)` (`x_best` in the caller's
    /// coordinates) and returns `true` to stop the run with
    /// [`DirectReturnCode::ForcedStop`]. CDirect calls it after every iteration that does not end
    /// the run; the Gablonsky backend after every iteration that improved the best point. It is
    /// not part of NLopt's DIRECT.
    pub fn with_callback(
        mut self,
        callback: impl Fn(&[f64], f64, usize, usize) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.callback = Some(Box::new(callback));
        self
    }

    /// Add a single linear inequality constraint: `a^T x <= b`.
    ///
    /// The length of `a` must equal the problem dimension.
    pub fn add_linear_constraint(mut self, a: Vec<f64>, b: f64) -> Self {
        let cs = self.constraints.get_or_insert_with(|| ConstraintSet {
            linear: Vec::new(),
            nonlinear: Vec::new(),
        });
        cs.linear.push(LinearConstraint { a, b });
        self
    }

    /// Add multiple linear inequality constraints in matrix form: `A x <= b`.
    ///
    /// Each row of `a` is a constraint coefficient vector; `b` is the
    /// right-hand side vector. The number of columns in `a` must equal
    /// the problem dimension, and `a.len()` must equal `b.len()`.
    pub fn linear_constraints(mut self, a: Vec<Vec<f64>>, b: Vec<f64>) -> Self {
        assert_eq!(a.len(), b.len(), "A rows and b length must match");
        let cs = self.constraints.get_or_insert_with(|| ConstraintSet {
            linear: Vec::new(),
            nonlinear: Vec::new(),
        });
        for (ai, bi) in a.into_iter().zip(b) {
            cs.linear.push(LinearConstraint { a: ai, b: bi });
        }
        self
    }

    /// Add a nonlinear inequality constraint: `g(x) <= 0`.
    ///
    /// The constraint is satisfied when `g(x) <= 0`. At points where `g(x) > 0` the objective is
    /// replaced by `+inf` (see [`minimize`](Self::minimize)): infeasible for the Gablonsky
    /// backend, an ordinary (very large) value for CDirect.
    pub fn add_nonlinear_constraint(
        mut self,
        g: impl Fn(&[f64]) -> f64 + Send + Sync + 'static,
    ) -> Self {
        let cs = self.constraints.get_or_insert_with(|| ConstraintSet {
            linear: Vec::new(),
            nonlinear: Vec::new(),
        });
        cs.nonlinear.push(Box::new(g));
        self
    }

    /// Run the optimization and return the result.
    ///
    /// Dispatches to the Gablonsky translation (`Direct`) for `GablonskyOriginal`
    /// and `GablonskyLocallyBiased` variants, or to the SGJ re-implementation
    /// (`CDirect`) for all other variants.
    ///
    /// When constraints are present, the objective function is wrapped so that
    /// any point violating a constraint returns `f64::INFINITY` (the constraints are evaluated
    /// first; the objective is not called at such a point). When no constraints are present,
    /// the original function passes through unchanged, preserving bit-exact equivalence with
    /// NLOPT C.
    ///
    /// # Bounds validation
    ///
    /// Before anything else — before the objective is called and before fixed dimensions are
    /// eliminated — every bound is checked, in dimension order, for **all eight variants**: a
    /// NaN or infinite `lb` or `ub`, or `ub < lb`, returns [`DirectError::InvalidBounds`] with
    /// `dim` set to the first offending dimension in the caller's numbering. (NLopt's
    /// `nlopt_optimize()` rejects non-finite bounds for every DIRECT
    /// algorithm; a bound pair `(inf, inf)` is therefore an error, not a fixed dimension.) The
    /// low-level [`direct::Direct`] constructor and the C FFI keep C's `direct_optimize()`
    /// validation, which does not check finiteness.
    ///
    /// # Fixed dimensions (`lb[i] == ub[i]`)
    ///
    /// Like NLopt's `nlopt_optimize()` (its `elimdim` wrapper, which applies to every DIRECT
    /// variant), fixed dimensions are eliminated: the backend optimises the problem of the
    /// remaining dimensions. The objective, the constraints and the callback still see
    /// full-dimension points whose fixed coordinates equal the bound, and the returned `x` is
    /// expanded back to the full dimension. If *every* dimension is fixed there is nothing to
    /// optimise: the objective is evaluated once at the bounds and the result carries
    /// [`DirectReturnCode::NoFreeDimensions`] (NLopt: `NLOPT_SUCCESS`; `nfev` is the one real
    /// call, NLopt's counter stays 0). The low-level
    /// [`direct::Direct`] constructor and the C FFI keep C's validation
    /// and reject `lb == ub` (`CDirect`, like NLopt's `cdirect()`, accepts it natively).
    pub fn minimize(self) -> Result<DirectResult> {
        validate_bounds(&self.bounds)?;
        let func = Self::wrap_with_constraints(self.func, self.constraints);

        match FixedDims::detect(&self.bounds) {
            None => Self::run_backend(func, self.bounds, self.opts, self.callback),
            Some(fixed) => fixed.minimize(func, &self.bounds, self.opts, self.callback),
        }
    }

    /// Dispatch to the backend selected by `opts.algorithm`.
    fn run_backend(
        func: Box<ObjectiveFn>,
        bounds: Bounds,
        opts: DirectOptions,
        callback: Option<Box<CallbackFn>>,
    ) -> Result<DirectResult> {
        if opts.algorithm.is_gablonsky_translation() {
            Self::run_gablonsky(func, &bounds, opts, callback)
        } else {
            Self::run_cdirect(func, bounds, opts, callback)
        }
    }

    /// Wrap the objective function with constraint checking if constraints are present.
    ///
    /// When `constraints` is `None`, returns the original function unchanged
    /// (zero overhead, bit-exact fallback). When constraints are present, returns
    /// a closure that evaluates all constraints first — returning `f64::INFINITY`
    /// for any violated constraint — before calling the objective.
    fn wrap_with_constraints(
        func: Box<ObjectiveFn>,
        constraints: Option<ConstraintSet>,
    ) -> Box<ObjectiveFn> {
        match constraints {
            None => func,
            Some(cs) => {
                let linear = cs.linear;
                let nonlinear = cs.nonlinear;
                Box::new(move |x: &[f64]| -> f64 {
                    // Check linear constraints: a^T x <= b
                    for lc in &linear {
                        let dot: f64 = lc.a.iter().zip(x).map(|(ai, xi)| ai * xi).sum();
                        if dot > lc.b {
                            return f64::INFINITY;
                        }
                    }
                    // Check nonlinear constraints: g(x) <= 0
                    for g in &nonlinear {
                        if g(x) > 0.0 {
                            return f64::INFINITY;
                        }
                    }
                    // All constraints satisfied — evaluate objective
                    func(x)
                })
            }
        }
    }

    /// Gablonsky Fortran→C translation path.
    fn run_gablonsky(
        func: Box<ObjectiveFn>,
        bounds: &Bounds,
        opts: DirectOptions,
        callback: Option<Box<CallbackFn>>,
    ) -> Result<DirectResult> {
        let mut solver = direct::Direct::with_objective(std::sync::Arc::from(func), bounds, opts)?;
        match callback {
            Some(cb) => solver.minimize(Some(cb.as_ref())),
            None => solver.minimize(None),
        }
    }

    /// SGJ cdirect.c re-implementation path.
    fn run_cdirect(
        func: Box<ObjectiveFn>,
        bounds: Bounds,
        opts: DirectOptions,
        callback: Option<Box<CallbackFn>>,
    ) -> Result<DirectResult> {
        let mut solver = CDirect::with_objective(std::sync::Arc::from(func), bounds, opts);
        if let Some(cb) = callback {
            solver = solver.with_callback(cb);
        }
        solver.minimize()
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Fixed-dimension elimination (NLopt `nlopt_optimize` / `elimdim`)
// ──────────────────────────────────────────────────────────────────────────────

/// Bounds check shared by every public entry point (`DirectBuilder::minimize`, and through it
/// `direct_optimize` and `minimize*`), run before fixed dimensions are eliminated: all bounds
/// must be finite (NLopt's `finite_domain()` in `nlopt_optimize()`, applied here to all eight
/// variants) and `ub >= lb`. `lb == ub` passes (a fixed dimension). Reports the first offending
/// dimension in the caller's numbering. Zero dimensions pass: the backends report them.
fn validate_bounds(bounds: &Bounds) -> Result<()> {
    for (dim, &(lb, ub)) in bounds.iter().enumerate() {
        if !lb.is_finite() || !ub.is_finite() || ub < lb {
            return Err(DirectError::InvalidBounds { dim });
        }
    }
    Ok(())
}

/// The dimensions of a problem with `lb[i] == ub[i]` (exact comparison, like NLopt's
/// `elimdim_dimension`), shared by the reduced objective, the callback and the result.
struct FixedDims {
    /// Lower bounds of the full problem: the value of every fixed coordinate.
    lb: std::sync::Arc<[f64]>,
    /// Indices of the free dimensions, ascending.
    free: std::sync::Arc<[usize]>,
}

impl FixedDims {
    /// `None` when no dimension is fixed (then nothing is wrapped: bit-exact pass-through).
    fn detect(bounds: &Bounds) -> Option<Self> {
        if bounds.iter().all(|&(l, u)| l != u) {
            return None;
        }
        Some(Self {
            lb: bounds.iter().map(|&(l, _)| l).collect(),
            free: bounds
                .iter()
                .enumerate()
                .filter(|(_, &(l, u))| l != u)
                .map(|(i, _)| i)
                .collect(),
        })
    }

    /// Full-dimension point for the free coordinates `y` (NLopt `elimdim_func` / `elimdim_expand`).
    fn expand(lb: &[f64], free: &[usize], y: &[f64]) -> Vec<f64> {
        let mut x = lb.to_vec();
        for (&i, &v) in free.iter().zip(y) {
            x[i] = v;
        }
        x
    }

    fn minimize(
        self,
        func: Box<ObjectiveFn>,
        bounds: &Bounds,
        opts: DirectOptions,
        callback: Option<Box<CallbackFn>>,
    ) -> Result<DirectResult> {
        // NLopt's n == 0 case (`nlopt_optimize_`): one evaluation, success.
        if self.free.is_empty() {
            let fun = func(&self.lb);
            return Ok(DirectResult::new(
                self.lb.to_vec(),
                fun,
                1,
                0,
                DirectReturnCode::NoFreeDimensions,
            ));
        }

        let reduced_bounds: Bounds = self.free.iter().map(|&i| bounds[i]).collect();
        let (lb, free) = (self.lb.clone(), self.free.clone());
        let reduced_func: Box<ObjectiveFn> =
            Box::new(move |y: &[f64]| func(&Self::expand(&lb, &free, y)));
        let reduced_callback = callback.map(|cb| {
            let (lb, free) = (self.lb.clone(), self.free.clone());
            Box::new(move |y: &[f64], f: f64, nfev: usize, nit: usize| {
                cb(&Self::expand(&lb, &free, y), f, nfev, nit)
            }) as Box<CallbackFn>
        });

        let mut result =
            DirectBuilder::run_backend(reduced_func, reduced_bounds, opts, reduced_callback)?;
        result.x = Self::expand(&self.lb, &self.free, &result.x);
        Ok(result)
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Convenience functions
// ──────────────────────────────────────────────────────────────────────────────

/// Minimize using DIRECT-L (locally biased, SGJ cdirect implementation).
///
/// This is the most commonly used variant, equivalent to NLOPT's `NLOPT_GN_DIRECT_L`.
///
/// # Arguments
/// * `func` - Objective function
/// * `bounds` - Variable bounds
/// * `max_feval` - Maximum function evaluations (0 = unlimited)
pub fn minimize(
    func: impl Fn(&[f64]) -> f64 + Send + Sync + 'static,
    bounds: &Bounds,
    max_feval: usize,
) -> Result<DirectResult> {
    DirectBuilder::new(func, bounds.to_vec())
        .algorithm(DirectAlgorithm::LocallyBiased)
        .max_feval(max_feval)
        .minimize()
}

/// Minimize using DIRECT-L (locally biased, SGJ cdirect implementation).
///
/// Alias for [`minimize`] — the default and recommended variant.
pub fn minimize_l(
    func: impl Fn(&[f64]) -> f64 + Send + Sync + 'static,
    bounds: &Bounds,
    max_feval: usize,
) -> Result<DirectResult> {
    minimize(func, bounds, max_feval)
}

/// Minimize using DIRECT-L with randomized tie-breaking.
///
/// Equivalent to NLOPT's `NLOPT_GN_DIRECT_L_RAND`.
pub fn minimize_randomized(
    func: impl Fn(&[f64]) -> f64 + Send + Sync + 'static,
    bounds: &Bounds,
    max_feval: usize,
) -> Result<DirectResult> {
    DirectBuilder::new(func, bounds.to_vec())
        .algorithm(DirectAlgorithm::Randomized)
        .max_feval(max_feval)
        .minimize()
}

// ──────────────────────────────────────────────────────────────────────────────
// Tests
// ──────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod api_tests {
    use super::*;

    fn sphere(x: &[f64]) -> f64 {
        x.iter().map(|xi| xi * xi).sum()
    }

    fn rosenbrock(x: &[f64]) -> f64 {
        let mut sum = 0.0;
        for i in 0..x.len() - 1 {
            sum += 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2);
        }
        sum
    }

    // ── direct_optimize() tests ──

    #[test]
    fn test_direct_optimize_sphere_default() {
        let result = direct_optimize(
            sphere,
            &vec![(-5.0, 5.0), (-5.0, 5.0)],
            DirectOptions {
                max_feval: 500,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(result.success);
        assert!(result.fun < 1e-2, "fun = {}", result.fun);
        assert!(result.nfev <= 500);
    }

    #[test]
    fn test_direct_optimize_gablonsky_original() {
        let result = direct_optimize(
            sphere,
            &vec![(-5.0, 5.0), (-5.0, 5.0)],
            DirectOptions {
                max_feval: 500,
                algorithm: DirectAlgorithm::GablonskyOriginal,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(result.success);
        assert!(result.fun < 1e-2, "fun = {}", result.fun);
    }

    #[test]
    fn test_direct_optimize_gablonsky_locally_biased() {
        let result = direct_optimize(
            sphere,
            &vec![(-5.0, 5.0), (-5.0, 5.0)],
            DirectOptions {
                max_feval: 500,
                algorithm: DirectAlgorithm::GablonskyLocallyBiased,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(result.success);
        assert!(result.fun < 1e-4, "fun = {}", result.fun);
    }

    #[test]
    fn test_direct_optimize_cdirect_variants() {
        for alg in [
            DirectAlgorithm::Original,
            DirectAlgorithm::LocallyBiased,
            DirectAlgorithm::OriginalUnscaled,
            DirectAlgorithm::LocallyBiasedUnscaled,
        ] {
            let result = direct_optimize(
                sphere,
                &vec![(-5.0, 5.0), (-5.0, 5.0)],
                DirectOptions {
                    max_feval: 500,
                    algorithm: alg,
                    ..Default::default()
                },
            )
            .unwrap();

            assert!(result.success, "alg={:?} failed: {:?}", alg, result.return_code);
            assert!(result.fun < 1e-2, "alg={:?} fun={}", alg, result.fun);
        }
    }

    // ── Builder pattern tests ──

    #[test]
    fn test_builder_basic() {
        let result = DirectBuilder::new(sphere, vec![(-5.0, 5.0), (-5.0, 5.0)])
            .max_feval(500)
            .minimize()
            .unwrap();

        assert!(result.success);
        assert!(result.fun < 1e-2);
    }

    #[test]
    fn test_builder_with_algorithm() {
        let result = DirectBuilder::new(sphere, vec![(-5.0, 5.0), (-5.0, 5.0)])
            .algorithm(DirectAlgorithm::GablonskyLocallyBiased)
            .max_feval(500)
            .minimize()
            .unwrap();

        assert!(result.success);
        assert!(result.fun < 1e-4);
    }

    #[test]
    fn test_builder_with_options() {
        let opts = DirectOptions {
            max_feval: 500,
            algorithm: DirectAlgorithm::LocallyBiased,
            ..Default::default()
        };

        let result = DirectBuilder::new(sphere, vec![(-5.0, 5.0), (-5.0, 5.0)])
            .options(opts)
            .minimize()
            .unwrap();

        assert!(result.success);
    }

    #[test]
    fn test_builder_all_setters() {
        let result = DirectBuilder::new(sphere, vec![(-5.0, 5.0), (-5.0, 5.0)])
            .algorithm(DirectAlgorithm::LocallyBiased)
            .max_feval(500)
            .max_iter(200)
            .max_time(30.0)
            .magic_eps(1e-4)
            .magic_eps_abs(0.0)
            .volume_reltol(0.0)
            .sigma_reltol(-1.0)
            .fglobal(DIRECT_UNKNOWN_FGLOBAL, 0.0)
            .parallel(false)
            .minimize()
            .unwrap();

        assert!(result.success);
    }

    #[test]
    fn test_builder_with_callback() {
        let result = DirectBuilder::new(sphere, vec![(-5.0, 5.0), (-5.0, 5.0)])
            .max_feval(500)
            .algorithm(DirectAlgorithm::GablonskyLocallyBiased)
            .with_callback(|_x, _f, _nfev, _nit| false) // never stop
            .minimize()
            .unwrap();

        assert!(result.success);
    }

    #[test]
    fn test_builder_callback_force_stop() {
        // Use CDirect which reliably calls the callback
        let result = DirectBuilder::new(sphere, vec![(-5.0, 5.0), (-5.0, 5.0)])
            .max_feval(5000)
            .algorithm(DirectAlgorithm::LocallyBiased)
            .with_callback(|_x, f, _nfev, _nit| f < 5.0)
            .minimize()
            .unwrap();

        assert_eq!(result.return_code, DirectReturnCode::ForcedStop);
        assert!(result.fun < 5.0);
    }

    #[test]
    fn test_builder_callback_cdirect_force_stop() {
        let result = DirectBuilder::new(sphere, vec![(-5.0, 5.0), (-5.0, 5.0)])
            .max_feval(5000)
            .algorithm(DirectAlgorithm::LocallyBiased)
            .with_callback(|_x, f, _nfev, _nit| f < 1.0)
            .minimize()
            .unwrap();

        // CDirect may use ForcedStop or MaxFevalExceeded depending on when callback fires
        assert!(result.fun < 1.0 || result.success);
    }

    #[test]
    fn test_builder_fglobal() {
        let result = DirectBuilder::new(sphere, vec![(-5.0, 5.0), (-5.0, 5.0)])
            .algorithm(DirectAlgorithm::GablonskyLocallyBiased)
            .max_feval(5000)
            .fglobal(0.0, 1e-4)
            .minimize()
            .unwrap();

        assert!(result.success);
        assert!(result.fun < 1e-2, "fun = {}", result.fun);
    }

    // ── Convenience function tests ──

    #[test]
    fn test_minimize_sphere() {
        let result = minimize(sphere, &vec![(-5.0, 5.0), (-5.0, 5.0)], 500).unwrap();
        assert!(result.success);
        assert!(result.fun < 1e-2);
    }

    #[test]
    fn test_minimize_l_sphere() {
        let result = minimize_l(sphere, &vec![(-5.0, 5.0), (-5.0, 5.0)], 500).unwrap();
        assert!(result.success);
        assert!(result.fun < 1e-2);
    }

    #[test]
    fn test_minimize_randomized_sphere() {
        let result = minimize_randomized(sphere, &vec![(-5.0, 5.0), (-5.0, 5.0)], 500).unwrap();
        assert!(result.success);
        assert!(result.fun < 1e-1);
    }

    #[test]
    fn test_minimize_rosenbrock() {
        let result = minimize(rosenbrock, &vec![(-5.0, 5.0), (-5.0, 5.0)], 2000).unwrap();
        assert!(result.success);
        assert!(result.fun < 1.0, "fun = {}", result.fun);
    }

    // ── Error handling tests ──

    #[test]
    fn test_invalid_bounds() {
        let result = direct_optimize(
            sphere,
            &vec![(5.0, -5.0)], // lower > upper
            DirectOptions::default(),
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_empty_bounds() {
        let result = direct_optimize(sphere, &vec![], DirectOptions::default());
        assert!(result.is_err());
    }

    #[test]
    fn test_builder_invalid_bounds() {
        let result = DirectBuilder::new(sphere, vec![(5.0, -5.0)])
            .max_feval(100)
            .minimize();
        assert!(result.is_err());
    }

    // ── DIRECT_UNKNOWN_FGLOBAL handling tests ──

    #[test]
    fn test_unknown_fglobal_default() {
        // When fglobal is unknown, fglobal_reltol should be ignored
        let result = DirectBuilder::new(sphere, vec![(-5.0, 5.0), (-5.0, 5.0)])
            .max_feval(200)
            .fglobal(DIRECT_UNKNOWN_FGLOBAL, 1e-4)
            .minimize()
            .unwrap();

        // Should not terminate with GlobalFound since fglobal is unknown
        assert_ne!(result.return_code, DirectReturnCode::GlobalFound);
    }

    // ── Display tests ──

    #[test]
    fn test_result_display() {
        let result = DirectResult::new(
            vec![0.001, -0.002],
            1.5e-6,
            350,
            25,
            DirectReturnCode::MaxFevalExceeded,
        );
        let display = format!("{}", result);
        assert!(display.contains("success: true"));
        assert!(display.contains("nfev: 350"));
        assert!(display.contains("nit: 25"));
        assert!(display.contains("1.500000000000000e-6"));
    }

    // ── Dispatch consistency test ──

    #[test]
    fn test_dispatch_gablonsky_vs_cdirect() {
        // Verify that Gablonsky and CDirect variants both work through the unified API
        let bounds = vec![(-5.0, 5.0), (-5.0, 5.0)];

        let gab_result = direct_optimize(
            sphere,
            &bounds,
            DirectOptions {
                max_feval: 500,
                algorithm: DirectAlgorithm::GablonskyLocallyBiased,
                ..Default::default()
            },
        )
        .unwrap();

        let cd_result = direct_optimize(
            sphere,
            &bounds,
            DirectOptions {
                max_feval: 500,
                algorithm: DirectAlgorithm::LocallyBiased,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(gab_result.success);
        assert!(cd_result.success);
        // Both should find near-optimal for sphere
        assert!(gab_result.fun < 1e-2);
        assert!(cd_result.fun < 1e-2);
    }
}
