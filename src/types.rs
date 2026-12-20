//! Core type definitions for the DIRECT-NLOPT-RS implementation.
//!
//! Maps to NLOPT's API types, algorithm variants, options, and result structures.

use std::fmt;

use crate::error::DirectReturnCode;

// ──────────────────────────────────────────────────────────────────────────────
// Algorithm Variants
// ──────────────────────────────────────────────────────────────────────────────

/// DIRECT algorithm variant selection.
///
/// NLOPT provides two separate DIRECT implementations:
/// - **ORIG_DIRECT / ORIG_DIRECT_L**: Gablonsky Fortran→C translation using SoA + linked lists
/// - **DIRECT / DIRECT_L / DIRECT_L_RAND (+ NOSCAL)**: SGJ C re-implementation using red-black trees
///
/// Each variant corresponds to a specific NLOPT algorithm enum value and internal
/// configuration (algmethod for Gablonsky, which_alg for SGJ).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DirectAlgorithm {
    /// Jones' original DIRECT (1993) via SGJ cdirect.c.
    /// NLOPT: `NLOPT_GN_DIRECT`, cdirect `which_alg=0`.
    Original,

    /// DIRECT-L (Gablonsky 2001, locally-biased) via SGJ cdirect.c.
    /// NLOPT: `NLOPT_GN_DIRECT_L`, cdirect `which_alg=13`.
    #[default]
    LocallyBiased,

    /// DIRECT-L Randomized via SGJ cdirect.c.
    /// NLOPT: `NLOPT_GN_DIRECT_L_RAND`, cdirect `which_alg=16`.
    Randomized,

    /// Jones' original DIRECT, unscaled via SGJ cdirect.c: runs `cdirect_unscaled()` with
    /// `which_alg=0`, the algorithm the name `NLOPT_GN_DIRECT_NOSCAL` intends.
    ///
    /// **`nlopt_optimize(NLOPT_GN_DIRECT_NOSCAL)` does not run this.** In NLopt 2.10.1
    /// (`src/api/optimize.c`) the `*_NOSCAL` case computes `which_alg` by comparing against the
    /// *scaled* enum values, so for all three `*_NOSCAL` names NLopt actually runs DIRECT-L
    /// unscaled (`which_alg=13`). This variant keeps the intended mapping; to reproduce
    /// NLopt's behaviour use [`DirectAlgorithm::LocallyBiasedUnscaled`]. See `DIFFERENCES.md`.
    OriginalUnscaled,

    /// DIRECT-L, unscaled via SGJ cdirect.c.
    /// NLOPT: `NLOPT_GN_DIRECT_L_NOSCAL`, cdirect_unscaled `which_alg=13`. This is also what
    /// `nlopt_optimize` runs for `NLOPT_GN_DIRECT_NOSCAL` and `NLOPT_GN_DIRECT_L_RAND_NOSCAL`
    /// (see [`DirectAlgorithm::OriginalUnscaled`]).
    LocallyBiasedUnscaled,

    /// DIRECT-L Randomized, unscaled via SGJ cdirect.c: runs `cdirect_unscaled()` with
    /// `which_alg=16`, the algorithm the name `NLOPT_GN_DIRECT_L_RAND_NOSCAL` intends.
    ///
    /// **`nlopt_optimize(NLOPT_GN_DIRECT_L_RAND_NOSCAL)` does not run this**: because of the same
    /// `which_alg` dispatch in NLopt 2.10.1's `src/api/optimize.c` it runs DIRECT-L unscaled
    /// (`which_alg=13`, not randomized). To reproduce NLopt's behaviour use
    /// [`DirectAlgorithm::LocallyBiasedUnscaled`]. See `DIFFERENCES.md`.
    LocallyBiasedRandomizedUnscaled,

    /// Jones' original DIRECT via Gablonsky Fortran→C translation.
    /// NLOPT: `NLOPT_GN_ORIG_DIRECT`, `algmethod=0` (DIRECT_ORIGINAL).
    GablonskyOriginal,

    /// DIRECT-L via Gablonsky Fortran→C translation.
    /// NLOPT: `NLOPT_GN_ORIG_DIRECT_L`, `algmethod=1` (DIRECT_GABLONSKY).
    GablonskyLocallyBiased,
}

impl DirectAlgorithm {
    /// Returns the `which_alg` integer used by NLOPT's cdirect.c implementation.
    ///
    /// Encoding: `which_alg = which_diam + 3*which_div + 9*which_opt`
    /// - `which_diam`: 0=Jones Euclidean, 1=Gablonsky max-side
    /// - `which_div`: 0=Jones all longest, 1=Gablonsky, 2=random
    /// - `which_opt`: 0=all hull pts, 1=one per diameter, 2=randomized
    ///
    /// Returns `None` for Gablonsky translation variants (they use `algmethod` instead).
    pub fn which_alg(&self) -> Option<i32> {
        match self {
            Self::Original | Self::OriginalUnscaled => Some(0),
            Self::LocallyBiased | Self::LocallyBiasedUnscaled => Some(13),
            Self::Randomized | Self::LocallyBiasedRandomizedUnscaled => Some(16),
            Self::GablonskyOriginal | Self::GablonskyLocallyBiased => None,
        }
    }

    /// Returns the `algmethod` flag used by NLOPT's Gablonsky translation (DIRect.c).
    ///
    /// - `0` = DIRECT_ORIGINAL (Jones 1993)
    /// - `1` = DIRECT_GABLONSKY (Gablonsky 2001)
    ///
    /// Returns `None` for SGJ cdirect variants (they use `which_alg` instead).
    pub fn algmethod(&self) -> Option<i32> {
        match self {
            Self::GablonskyOriginal => Some(0),
            Self::GablonskyLocallyBiased => Some(1),
            _ => None,
        }
    }

    /// Returns true if this variant uses the Gablonsky Fortran→C translation.
    pub fn is_gablonsky_translation(&self) -> bool {
        matches!(self, Self::GablonskyOriginal | Self::GablonskyLocallyBiased)
    }

    /// Returns true if this variant uses the SGJ cdirect.c re-implementation.
    pub fn is_cdirect(&self) -> bool {
        !self.is_gablonsky_translation()
    }

    /// Returns true if this variant uses unscaled coordinates (cdirect_unscaled).
    pub fn is_unscaled(&self) -> bool {
        matches!(
            self,
            Self::OriginalUnscaled
                | Self::LocallyBiasedUnscaled
                | Self::LocallyBiasedRandomizedUnscaled
        )
    }

    /// Returns the NLOPT algorithm name string.
    pub fn nlopt_name(&self) -> &'static str {
        match self {
            Self::Original => "GN_DIRECT",
            Self::LocallyBiased => "GN_DIRECT_L",
            Self::Randomized => "GN_DIRECT_L_RAND",
            Self::OriginalUnscaled => "GN_DIRECT_NOSCAL",
            Self::LocallyBiasedUnscaled => "GN_DIRECT_L_NOSCAL",
            Self::LocallyBiasedRandomizedUnscaled => "GN_DIRECT_L_RAND_NOSCAL",
            Self::GablonskyOriginal => "GN_ORIG_DIRECT",
            Self::GablonskyLocallyBiased => "GN_ORIG_DIRECT_L",
        }
    }
}

impl fmt::Display for DirectAlgorithm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.nlopt_name())
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Type Aliases
// ──────────────────────────────────────────────────────────────────────────────

/// Bounds for each dimension: `Vec<(lower, upper)>`.
pub type Bounds = Vec<(f64, f64)>;

/// Objective function signature.
///
/// Matches NLOPT's `direct_objective_func`:
/// - `x`: current point (dimension n)
/// - Returns: function value. Non-finite values: the Gablonsky backend treats NaN, `+inf` and
///   `-inf` as infeasible (hidden constraint); the CDirect backend treats NaN as a hidden
///   constraint (an extension) and stores `±inf` as ordinary values, like NLopt.
///
/// With `DirectOptions::parallel` the function is called from several threads at once, so it
/// must be thread-safe and should be a pure function of `x`: the results are then identical to
/// a serial run.
pub type ObjectiveFn = dyn Fn(&[f64]) -> f64 + Send + Sync;

/// Callback function for progress monitoring and early stopping.
///
/// Called with the current best point and value: by CDirect after every iteration that does not
/// end the run, by the Gablonsky backend after every iteration that improved the best point.
/// - `x`: current best point
/// - `fun`: current best function value
/// - `nfev`: total function evaluations so far
/// - `nit`: total iterations so far
/// - Returns: `true` to force stop, `false` to continue
pub type CallbackFn = dyn Fn(&[f64], f64, usize, usize) -> bool + Send + Sync;

/// Nonlinear inequality constraint function signature.
///
/// Convention: `g(x) <= 0` means the constraint is satisfied (feasible).
/// If `g(x) > 0`, the point is infeasible.
pub type NonlinearConstraintFn = dyn Fn(&[f64]) -> f64 + Send + Sync;

// ──────────────────────────────────────────────────────────────────────────────
// Constraints
// ──────────────────────────────────────────────────────────────────────────────

/// A single linear inequality constraint: `a^T x <= b`.
///
/// The constraint is satisfied (feasible) when `sum_i(a[i] * x[i]) <= b`.
#[derive(Debug, Clone)]
pub struct LinearConstraint {
    /// Coefficient vector (length must equal the problem dimension).
    pub a: Vec<f64>,
    /// Right-hand side bound.
    pub b: f64,
}

/// A set of inequality constraints for the DIRECT optimizer.
///
/// Constraints are converted into an infeasibility wrapper around the objective function: any
/// point violating a constraint returns `f64::INFINITY` (the objective is not called there),
/// which the Gablonsky backend handles via `replace_infeasible()` and the CDirect backend stores
/// as an ordinary `+inf` value (that rectangle is never preferred over a finite one).
///
/// When no constraints are present, the objective function passes through
/// unchanged, preserving bit-exact equivalence with NLOPT C.
pub struct ConstraintSet {
    /// Linear inequality constraints: `a_i^T x <= b_i`.
    pub linear: Vec<LinearConstraint>,
    /// Nonlinear inequality constraints: `g_i(x) <= 0`.
    pub nonlinear: Vec<Box<NonlinearConstraintFn>>,
}

// ──────────────────────────────────────────────────────────────────────────────
// Options
// ──────────────────────────────────────────────────────────────────────────────

/// The NLOPT sentinel value for unknown global minimum: `-HUGE_VAL` in C.
pub const DIRECT_UNKNOWN_FGLOBAL: f64 = f64::NEG_INFINITY;

/// Default relative tolerance for fglobal (0.0 means exact match required).
pub const DIRECT_UNKNOWN_FGLOBAL_RELTOL: f64 = 0.0;

/// Implementation engine of either backend.
///
/// Both engines produce identical results: the same objective-call sequence and bit-identical
/// `x`, `fun`, `nfev`, `nit` and return code. They differ only in the data structures behind the
/// per-depth lists (Gablonsky) or the rectangle tree (CDirect), and therefore in speed. The
/// choice is made at the start of every run.
///
/// Fast falls back to the Reference algorithms where its invariants do not hold: CDirect
/// permanently for the rest of the run, Gablonsky per depth list (a list that receives an
/// infeasible, replaced or force-stopped node is served by C's linear walks from then on).
/// The `cross-check` cargo feature runs Fast in lockstep with Reference and panics on the first
/// difference (testing only; slow).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Engine {
    /// The literal port of the C code: the oracle for [`Engine::Fast`] and the fallback.
    Reference,
    /// Optimised data structures (the default); results identical to [`Engine::Reference`].
    #[default]
    Fast,
}

/// Configuration options for the DIRECT optimizer.
///
/// Matches the parameters accepted by NLOPT's `direct_optimize()` and `cdirect()`.
#[derive(Debug, Clone)]
pub struct DirectOptions {
    /// Maximum number of function evaluations.
    ///
    /// `0` means no limit for the CDirect backend (which stops exactly at the limit); the
    /// Gablonsky backend then uses C's default budget of 100 000 evaluations (`MAXFUNC - 1000`)
    /// and, like C, checks the limit once per iteration, so `nfev` can end above it. The
    /// Gablonsky backend also sizes its rectangle storage from this value
    /// (`MAXFUNC = max_feval + 1000 + max_feval / 2`).
    pub max_feval: usize,

    /// Maximum number of iterations.
    ///
    /// `0` means no limit for the CDirect backend, where this is an extension (NLopt's `cdirect`
    /// has no iteration limit). For the Gablonsky backend `0` selects C's default cap of
    /// `MAXFUNC / 5` iterations; a positive value also sets the depth capacity
    /// (`MAXDEEP = max_iter + 1000`).
    pub max_iter: usize,

    /// Maximum wall-clock time in seconds. 0.0 means no limit.
    pub max_time: f64,

    /// Jones' epsilon parameter for the potentially-optimal test.
    /// Controls the balance between global and local search.
    /// Default: 0.0 (from `nlopt_get_param(opt, "magic_eps", 0.0)`).
    ///
    /// Gablonsky backend: a negative value selects Jones' update formula (`eps` becomes
    /// `max(1e-4 * |minf|, |magic_eps|)` after every iteration). CDirect backend: used as given
    /// (NLopt's `cdirect` has no update formula).
    pub magic_eps: f64,

    /// Absolute epsilon for the potentially-optimal test (Gablonsky backend only; CDirect
    /// ignores it, as NLopt's `cdirect` has no such parameter).
    /// Default: 0.0 (from `nlopt_get_param(opt, "magic_eps_abs", 0.0)`).
    pub magic_eps_abs: f64,

    /// Volume relative tolerance (Gablonsky backend only; CDirect ignores it). Optimization
    /// stops when the volume of the rectangle whose centre is the best point so far is at most
    /// this fraction of the original volume.
    /// Default: 0.0 (disabled). Internally mapped to -1.0 when <= 0 by NLOPT.
    pub volume_reltol: f64,

    /// Sigma relative tolerance (Gablonsky backend only; CDirect ignores it). Optimization
    /// stops when the measure of the rectangle whose centre is the best point so far is at most
    /// `100 * sigma_reltol`.
    /// Default: -1.0 (disabled), matching `nlopt_get_param(opt, "sigma_reltol", -1.0)`.
    pub sigma_reltol: f64,

    /// Known global minimum value. Set to `DIRECT_UNKNOWN_FGLOBAL` if unknown.
    ///
    /// Gablonsky backend: at the end of an iteration the run stops (`GlobalFound`) when
    /// `minf <= fglobal + fglobal_reltol * |fglobal|` (`minf <= fglobal_reltol` when
    /// `fglobal == 0`); with `fglobal_reltol == 0` that is `minf <= fglobal`.
    ///
    /// CDirect backend: with `fglobal_reltol == 0` this is exactly NLopt's `stopval`
    /// (`minf_max`): the run stops as soon as an evaluation yields `minf < fglobal`
    /// (strict), or at the end of an iteration that improved `minf` to `minf <= fglobal`.
    /// A positive `fglobal_reltol` is an extension (NLopt's `cdirect` has no such
    /// parameter): the threshold becomes `fglobal + fglobal_reltol * |fglobal|`
    /// (`fglobal_reltol` itself when `fglobal == 0`), with the same strict comparison.
    pub fglobal: f64,

    /// Relative tolerance for the global minimum test.
    /// Default: 0.0 (from `nlopt_get_param(opt, "fglobal_reltol", 0.0)`).
    pub fglobal_reltol: f64,

    /// Algorithm variant to use.
    pub algorithm: DirectAlgorithm,

    /// Enable parallel function evaluation using rayon.
    /// When `false`, evaluation order is identical to NLOPT C (bit-exact results).
    /// On both backends `true` returns the same results as `false` for a pure objective
    /// (`x`, `fun`, `nfev`, `nit`, return code): only the order in which the objective is
    /// called changes. CDirect additionally makes a few speculative calls that the serial
    /// algorithm would not make; they are discarded and not counted in `nfev`. A `max_time`
    /// that expires while a batch is being evaluated ends the run at a timing-dependent point;
    /// so does a stop that the objective itself raises through `Direct::force_stop` in the
    /// middle of a concurrent batch (low-level API). Callback stops stay deterministic.
    pub parallel: bool,

    /// Enable batch parallelization across multiple selected rectangles (Gablonsky backend; the
    /// CDirect backend always works on a whole iteration and ignores this).
    /// When `true` (and `parallel` is also `true`), ALL sample points from
    /// ALL selected rectangles in an iteration are collected and evaluated
    /// in a single parallel batch, rather than per-rectangle. The results are then applied
    /// rectangle by rectangle in the serial order.
    /// This can improve throughput when the objective function is expensive.
    /// For a pure objective the results are identical to sequential mode (also at the `-4` /
    /// `-6` capacity exits); only the order of the objective calls differs. Builder:
    /// `.parallel_batch(true)`.
    pub parallel_batch: bool,

    /// Minimum number of function evaluations required to use parallel evaluation.
    /// When the number of points to evaluate is below this threshold, the serial
    /// path is used even if `parallel` is `true`. This avoids rayon thread-pool
    /// overhead for small batches where parallelism doesn't pay off. The batch is the points of
    /// one rectangle (Gablonsky `parallel`), of one iteration (Gablonsky `parallel_batch`) or
    /// the speculative points of an iteration (CDirect).
    ///
    /// Rayon's per-task overhead dominates for objective functions that take only a few
    /// microseconds, so small batches are better run serially. With the default of 4, the
    /// 2-point batches of a one-dimensional problem stay serial.
    ///
    /// Set to 1 to always parallelize when `parallel` is `true`.
    /// Default: 4.
    pub min_parallel_evals: usize,

    /// Seed for the randomized CDirect variants (`Randomized`,
    /// `LocallyBiasedRandomizedUnscaled`). The run owns a private MT19937 generator
    /// (NLopt's `mt19937ar.c`), initialised exactly like `nlopt_srand(seed)` /
    /// `nlopt_init_genrand(seed)` (only the low 32 bits of `seed` matter), so a seeded run
    /// reproduces NLopt's randomized `cdirect.c` bit for bit. Ignored by all other variants.
    ///
    /// Default: 5489, the canonical MT19937 default seed. (NLopt itself seeds from the
    /// clock unless the caller invokes `nlopt_srand`; a fixed default keeps runs
    /// reproducible.)
    pub seed: u64,

    /// Implementation engine. See [`Engine`]. Default: `Fast`; `Reference` is the literal C port,
    /// selectable as the fallback. The results are identical.
    pub engine: Engine,
}

impl Default for DirectOptions {
    /// Default options matching NLOPT's defaults.
    fn default() -> Self {
        Self {
            max_feval: 0,
            max_iter: 0,
            max_time: 0.0,
            magic_eps: 0.0,
            magic_eps_abs: 0.0,
            volume_reltol: 0.0,
            sigma_reltol: -1.0,
            fglobal: DIRECT_UNKNOWN_FGLOBAL,
            fglobal_reltol: DIRECT_UNKNOWN_FGLOBAL_RELTOL,
            algorithm: DirectAlgorithm::default(),
            parallel: false,
            parallel_batch: false,
            min_parallel_evals: 4,
            seed: 5489,
            engine: Engine::Fast,
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Result
// ──────────────────────────────────────────────────────────────────────────────

/// Result of a DIRECT optimization run.
#[derive(Debug, Clone)]
pub struct DirectResult {
    /// Best point found (dimension n).
    pub x: Vec<f64>,

    /// Best function value found.
    pub fun: f64,

    /// Total number of function evaluations: C's `numfunc` for the Gablonsky backend, the number
    /// of counted objective calls for CDirect (speculative calls of `parallel` runs are not
    /// counted).
    pub nfev: usize,

    /// Total number of iterations.
    pub nit: usize,

    /// Whether the optimization terminated successfully.
    pub success: bool,

    /// The return code indicating why optimization stopped.
    pub return_code: DirectReturnCode,

    /// Human-readable message describing the termination reason.
    pub message: String,
}

impl DirectResult {
    /// Create a new result from optimization output.
    pub fn new(
        x: Vec<f64>,
        fun: f64,
        nfev: usize,
        nit: usize,
        return_code: DirectReturnCode,
    ) -> Self {
        let success = return_code.is_success();
        let message = format!("{}", return_code);
        Self {
            x,
            fun,
            nfev,
            nit,
            success,
            return_code,
            message,
        }
    }
}

impl fmt::Display for DirectResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "DirectResult {{")?;
        writeln!(f, "  success: {}", self.success)?;
        writeln!(f, "  message: {}", self.message)?;
        writeln!(f, "  fun: {:.15e}", self.fun)?;
        write!(f, "  x: [")?;
        for (i, xi) in self.x.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{:.15e}", xi)?;
        }
        writeln!(f, "]")?;
        writeln!(f, "  nfev: {}", self.nfev)?;
        writeln!(f, "  nit: {}", self.nit)?;
        writeln!(f, "  return_code: {:?}", self.return_code)?;
        write!(f, "}}")
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Display for DirectReturnCode
// ──────────────────────────────────────────────────────────────────────────────

impl fmt::Display for DirectReturnCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBounds => write!(f, "Invalid bounds: lower >= upper"),
            Self::MaxFevalTooBig => write!(f, "Maximum evaluations too large for memory"),
            Self::InitFailed => write!(f, "Initialization failed"),
            Self::SamplePointsFailed => write!(f, "Sample points creation failed"),
            Self::SampleFailed => write!(f, "Function evaluation failed"),
            Self::CapacityExceeded => {
                write!(f, "Depth or selection capacity exceeded (DIRECT code -6)")
            }
            Self::OutOfMemory => write!(f, "Out of memory"),
            Self::InvalidArgs => write!(f, "Invalid arguments"),
            Self::ForcedStop => write!(f, "Optimization forced to stop"),
            Self::MaxFevalExceeded => write!(f, "Maximum function evaluations reached"),
            Self::MaxIterExceeded => write!(f, "Maximum iterations reached"),
            Self::GlobalFound => write!(f, "Global minimum found within tolerance"),
            Self::VolTol => write!(f, "Volume tolerance reached"),
            Self::SigmaTol => write!(f, "Sigma tolerance reached"),
            Self::MaxTimeExceeded => write!(f, "Maximum time exceeded"),
            Self::NoFreeDimensions => write!(f, "All dimensions fixed (lb == ub): objective evaluated once"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_algorithm_which_alg() {
        // NLOPT_GN_DIRECT → which_alg=0
        assert_eq!(DirectAlgorithm::Original.which_alg(), Some(0));
        // NLOPT_GN_DIRECT_L → which_alg=13 (1+3*1+9*1)
        assert_eq!(DirectAlgorithm::LocallyBiased.which_alg(), Some(13));
        // NLOPT_GN_DIRECT_L_RAND → which_alg=16 (1+3*2+9*1)
        assert_eq!(DirectAlgorithm::Randomized.which_alg(), Some(16));
        // Unscaled variants use same which_alg
        assert_eq!(DirectAlgorithm::OriginalUnscaled.which_alg(), Some(0));
        assert_eq!(DirectAlgorithm::LocallyBiasedUnscaled.which_alg(), Some(13));
        assert_eq!(
            DirectAlgorithm::LocallyBiasedRandomizedUnscaled.which_alg(),
            Some(16)
        );
        // Gablonsky variants don't use which_alg
        assert_eq!(DirectAlgorithm::GablonskyOriginal.which_alg(), None);
        assert_eq!(DirectAlgorithm::GablonskyLocallyBiased.which_alg(), None);
    }

    #[test]
    fn test_algorithm_algmethod() {
        assert_eq!(DirectAlgorithm::GablonskyOriginal.algmethod(), Some(0));
        assert_eq!(DirectAlgorithm::GablonskyLocallyBiased.algmethod(), Some(1));
        // cdirect variants don't use algmethod
        assert_eq!(DirectAlgorithm::Original.algmethod(), None);
        assert_eq!(DirectAlgorithm::LocallyBiased.algmethod(), None);
    }

    #[test]
    fn test_algorithm_classification() {
        assert!(DirectAlgorithm::GablonskyOriginal.is_gablonsky_translation());
        assert!(DirectAlgorithm::GablonskyLocallyBiased.is_gablonsky_translation());
        assert!(!DirectAlgorithm::Original.is_gablonsky_translation());

        assert!(DirectAlgorithm::Original.is_cdirect());
        assert!(DirectAlgorithm::LocallyBiased.is_cdirect());
        assert!(DirectAlgorithm::Randomized.is_cdirect());
        assert!(!DirectAlgorithm::GablonskyOriginal.is_cdirect());

        assert!(DirectAlgorithm::OriginalUnscaled.is_unscaled());
        assert!(DirectAlgorithm::LocallyBiasedUnscaled.is_unscaled());
        assert!(DirectAlgorithm::LocallyBiasedRandomizedUnscaled.is_unscaled());
        assert!(!DirectAlgorithm::Original.is_unscaled());
        assert!(!DirectAlgorithm::LocallyBiased.is_unscaled());
    }

    #[test]
    fn test_which_alg_decomposition() {
        // Verify the base-3 encoding: which_alg = which_diam + 3*which_div + 9*which_opt
        for alg in [
            DirectAlgorithm::Original,
            DirectAlgorithm::LocallyBiased,
            DirectAlgorithm::Randomized,
            DirectAlgorithm::OriginalUnscaled,
            DirectAlgorithm::LocallyBiasedUnscaled,
            DirectAlgorithm::LocallyBiasedRandomizedUnscaled,
        ] {
            let wa = alg.which_alg().unwrap();
            let which_diam = wa % 3;
            let which_div = (wa / 3) % 3;
            let which_opt = (wa / 9) % 3;

            match alg {
                DirectAlgorithm::Original | DirectAlgorithm::OriginalUnscaled => {
                    assert_eq!(which_diam, 0, "Jones Euclidean diameter");
                    assert_eq!(which_div, 0, "Jones division");
                    assert_eq!(which_opt, 0, "All hull points");
                }
                DirectAlgorithm::LocallyBiased | DirectAlgorithm::LocallyBiasedUnscaled => {
                    assert_eq!(which_diam, 1, "Gablonsky max-side diameter");
                    assert_eq!(which_div, 1, "Gablonsky division");
                    assert_eq!(which_opt, 1, "One per diameter");
                }
                DirectAlgorithm::Randomized
                | DirectAlgorithm::LocallyBiasedRandomizedUnscaled => {
                    assert_eq!(which_diam, 1, "Gablonsky max-side diameter");
                    assert_eq!(which_div, 2, "Random division");
                    assert_eq!(which_opt, 1, "One per diameter");
                }
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn test_algorithm_nlopt_names() {
        assert_eq!(DirectAlgorithm::Original.nlopt_name(), "GN_DIRECT");
        assert_eq!(DirectAlgorithm::LocallyBiased.nlopt_name(), "GN_DIRECT_L");
        assert_eq!(
            DirectAlgorithm::Randomized.nlopt_name(),
            "GN_DIRECT_L_RAND"
        );
        assert_eq!(
            DirectAlgorithm::OriginalUnscaled.nlopt_name(),
            "GN_DIRECT_NOSCAL"
        );
        assert_eq!(
            DirectAlgorithm::LocallyBiasedUnscaled.nlopt_name(),
            "GN_DIRECT_L_NOSCAL"
        );
        assert_eq!(
            DirectAlgorithm::LocallyBiasedRandomizedUnscaled.nlopt_name(),
            "GN_DIRECT_L_RAND_NOSCAL"
        );
        assert_eq!(
            DirectAlgorithm::GablonskyOriginal.nlopt_name(),
            "GN_ORIG_DIRECT"
        );
        assert_eq!(
            DirectAlgorithm::GablonskyLocallyBiased.nlopt_name(),
            "GN_ORIG_DIRECT_L"
        );
    }

    #[test]
    fn test_default_options() {
        let opts = DirectOptions::default();
        assert_eq!(opts.max_feval, 0);
        assert_eq!(opts.max_iter, 0);
        assert_eq!(opts.max_time, 0.0);
        assert_eq!(opts.magic_eps, 0.0);
        assert_eq!(opts.magic_eps_abs, 0.0);
        assert_eq!(opts.volume_reltol, 0.0);
        assert_eq!(opts.sigma_reltol, -1.0);
        assert_eq!(opts.fglobal, DIRECT_UNKNOWN_FGLOBAL);
        assert!(opts.fglobal.is_infinite() && opts.fglobal.is_sign_negative());
        assert_eq!(opts.fglobal_reltol, DIRECT_UNKNOWN_FGLOBAL_RELTOL);
        assert_eq!(opts.algorithm, DirectAlgorithm::LocallyBiased);
        assert!(!opts.parallel);
        assert!(!opts.parallel_batch);
        assert_eq!(opts.min_parallel_evals, 4);
        assert_eq!(opts.seed, 5489);
    }

    #[test]
    fn test_direct_unknown_fglobal() {
        // DIRECT_UNKNOWN_FGLOBAL = -HUGE_VAL in C = f64::NEG_INFINITY in Rust
        assert_eq!(DIRECT_UNKNOWN_FGLOBAL, f64::NEG_INFINITY);
        assert_eq!(DIRECT_UNKNOWN_FGLOBAL_RELTOL, 0.0);
    }

    #[test]
    fn test_return_code_display() {
        assert_eq!(
            format!("{}", DirectReturnCode::GlobalFound),
            "Global minimum found within tolerance"
        );
        assert_eq!(
            format!("{}", DirectReturnCode::MaxFevalExceeded),
            "Maximum function evaluations reached"
        );
        assert_eq!(
            format!("{}", DirectReturnCode::ForcedStop),
            "Optimization forced to stop"
        );
    }

    #[test]
    fn test_direct_result_new() {
        let result = DirectResult::new(
            vec![1.0, 2.0],
            42.0,
            100,
            10,
            DirectReturnCode::MaxFevalExceeded,
        );
        assert_eq!(result.x, vec![1.0, 2.0]);
        assert_eq!(result.fun, 42.0);
        assert_eq!(result.nfev, 100);
        assert_eq!(result.nit, 10);
        assert!(result.success);
        assert_eq!(result.return_code, DirectReturnCode::MaxFevalExceeded);
    }

    #[test]
    fn test_direct_result_error() {
        let result = DirectResult::new(
            vec![0.0],
            f64::INFINITY,
            0,
            0,
            DirectReturnCode::InvalidBounds,
        );
        assert!(!result.success);
        assert_eq!(result.return_code, DirectReturnCode::InvalidBounds);
    }

    #[test]
    fn test_direct_result_display() {
        let result = DirectResult::new(
            vec![1.0, 2.0],
            3.0,
            50,
            5,
            DirectReturnCode::GlobalFound,
        );
        let display = format!("{}", result);
        assert!(display.contains("success: true"));
        assert!(display.contains("nfev: 50"));
        assert!(display.contains("nit: 5"));
    }

    #[test]
    fn test_algorithm_default() {
        assert_eq!(DirectAlgorithm::default(), DirectAlgorithm::LocallyBiased);
    }

    #[test]
    fn test_algorithm_display() {
        assert_eq!(format!("{}", DirectAlgorithm::Original), "GN_DIRECT");
        assert_eq!(
            format!("{}", DirectAlgorithm::GablonskyLocallyBiased),
            "GN_ORIG_DIRECT_L"
        );
    }
}
