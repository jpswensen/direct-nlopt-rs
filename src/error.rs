//! Error types for the DIRECT-NLOPT-RS implementation.
//!
//! Maps to NLOPT's `direct_return_code` enum and provides Rust-idiomatic error handling.

use thiserror::Error;

/// Return codes matching NLOPT's `direct_return_code` enum.
///
/// Positive values are successful terminations ([`DirectResult::success`](crate::DirectResult)
/// is `true`), negative values are failures.
///
/// The public API reports `-1`, `-2`, `-100` and `-101` as `Err`
/// ([`DirectError::InvalidBounds`], `MaxFevalTooBig`, `OutOfMemory`, `InvalidArgs`). The other
/// negative codes that C's `direct_optimize()` can return (`-3` … `-6`, `-102`) are returned
/// as `Ok(DirectResult)` with that `return_code` and C's `x`/`fun`/`nfev` semantics, like the C
/// function does; check [`DirectResult::success`](crate::DirectResult).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectReturnCode {
    /// Invalid bounds: for the public API (`DirectBuilder`, `direct_optimize`, `minimize*`) a
    /// bound that is NaN or infinite, or `ub < lb`, on any of the eight variants. The low-level
    /// `Direct` constructor and the C FFI follow C's `direct_optimize()`: `ub <= lb`, with no
    /// finiteness check.
    InvalidBounds = -1,
    /// `max_feval` / `max_iter` large enough to overflow C's `int` capacity arithmetic
    /// (`MAXFUNC`, `MAXDEEP`). Returned as `Err`.
    MaxFevalTooBig = -2,
    /// Initialization failed. Exists for completeness: C's serial code and the Rust core never
    /// produce it.
    InitFailed = -3,
    /// Sample points creation failed: the rectangle storage (`MAXFUNC` slots) is exhausted.
    /// The Gablonsky backend returns this as an `Ok` result whose `x` is C's scratch buffer: the
    /// last point handed to the objective in *normalised* `[0,1]^n` coordinates, not scaled to
    /// the bounds (`fun` is the best value found).
    SamplePointsFailed = -4,
    /// Function evaluation failed. Exists for completeness: C's serial code and the Rust core
    /// never produce it; the C FFI returns it for a caught internal panic.
    SampleFailed = -5,
    /// C returns `-6` (no name in `direct.h`) when the depth arrays are exhausted
    /// (`actdeep + 1 >= MAXDEEP`, "Increase maxdeep") or when `dirdoubleinsert_` overflows
    /// `MAXDIV` ("Increase maxdiv"). Also used where C would read or write out of bounds.
    /// As in C, the `dirdoubleinsert_` overflow leaves the scratch `x` (see
    /// [`SamplePointsFailed`](Self::SamplePointsFailed)); the other causes return the best point.
    CapacityExceeded = -6,
    /// Out of memory
    OutOfMemory = -100,
    /// Invalid arguments
    InvalidArgs = -101,
    /// Forced stop: the callback returned `true`, or a stop request was raised through
    /// `Direct::force_stop` / the C FFI's `force_stop` pointer. `fun` and `x` are the best point
    /// found so far.
    ForcedStop = -102,

    /// Maximum function evaluations exceeded
    MaxFevalExceeded = 1,
    /// Maximum iterations exceeded
    MaxIterExceeded = 2,
    /// Global minimum found (within tolerance)
    GlobalFound = 3,
    /// Volume tolerance reached (Gablonsky backend; see `DirectOptions::volume_reltol`)
    VolTol = 4,
    /// Sigma tolerance reached (Gablonsky backend; see `DirectOptions::sigma_reltol`)
    SigmaTol = 5,
    /// Maximum time exceeded
    MaxTimeExceeded = 6,
    /// Every dimension is fixed (`lb == ub`): nothing was optimised, the objective was
    /// evaluated once at the fixed point (NLopt: `NLOPT_SUCCESS` for a zero-dimensional
    /// problem). Only produced by the public builder API, never by C or the C FFI.
    NoFreeDimensions = 7,
}

impl DirectReturnCode {
    /// Returns true if this is a successful termination (positive code).
    pub fn is_success(&self) -> bool {
        (*self as i32) > 0
    }

    /// Returns true if this is an error (negative code).
    pub fn is_error(&self) -> bool {
        (*self as i32) < 0
    }

    /// Convert from integer error code (matching NLOPT convention).
    pub fn from_i32(code: i32) -> Option<Self> {
        match code {
            -1 => Some(Self::InvalidBounds),
            -2 => Some(Self::MaxFevalTooBig),
            -3 => Some(Self::InitFailed),
            -4 => Some(Self::SamplePointsFailed),
            -5 => Some(Self::SampleFailed),
            -6 => Some(Self::CapacityExceeded),
            -100 => Some(Self::OutOfMemory),
            -101 => Some(Self::InvalidArgs),
            -102 => Some(Self::ForcedStop),
            1 => Some(Self::MaxFevalExceeded),
            2 => Some(Self::MaxIterExceeded),
            3 => Some(Self::GlobalFound),
            4 => Some(Self::VolTol),
            5 => Some(Self::SigmaTol),
            6 => Some(Self::MaxTimeExceeded),
            7 => Some(Self::NoFreeDimensions),
            _ => None,
        }
    }
}

/// Errors that can occur during DIRECT optimization.
#[derive(Error, Debug)]
pub enum DirectError {
    /// A bound is invalid; `dim` is the first offending dimension. The public API
    /// (`DirectBuilder::minimize` and the functions built on it) rejects NaN and infinite bounds
    /// and `ub < lb`, for all eight algorithm variants, before fixed dimensions
    /// (`lb == ub`) are eliminated and before the objective is called.
    #[error("invalid bounds for dimension {dim}: bounds must be finite with lb < ub (lb == ub is allowed in the builder API)")]
    InvalidBounds { dim: usize },

    #[error("Maximum function evaluations ({0}) too large for available memory")]
    MaxFevalTooBig(usize),

    #[error("Initialization failed: {0}")]
    InitFailed(String),

    #[error("Sample points creation failed: {0}")]
    SamplePointsFailed(String),

    #[error("Function evaluation failed: {0}")]
    SampleFailed(String),

    #[error("Out of memory")]
    OutOfMemory,

    #[error("Invalid arguments: {0}")]
    InvalidArgs(String),

    #[error("Optimization forced to stop")]
    ForcedStop,

    #[error("DIRECT error code {0}: {1}")]
    DirectCode(i32, String),
}

impl From<DirectReturnCode> for DirectError {
    fn from(code: DirectReturnCode) -> Self {
        match code {
            DirectReturnCode::InvalidBounds => DirectError::InvalidBounds { dim: 0 },
            DirectReturnCode::MaxFevalTooBig => DirectError::MaxFevalTooBig(0),
            DirectReturnCode::InitFailed => DirectError::InitFailed("unknown".into()),
            DirectReturnCode::SamplePointsFailed => DirectError::SamplePointsFailed("unknown".into()),
            DirectReturnCode::SampleFailed => DirectError::SampleFailed("unknown".into()),
            DirectReturnCode::OutOfMemory => DirectError::OutOfMemory,
            DirectReturnCode::InvalidArgs => DirectError::InvalidArgs("unknown".into()),
            DirectReturnCode::ForcedStop => DirectError::ForcedStop,
            _ => DirectError::DirectCode(code as i32, format!("{:?}", code)),
        }
    }
}

/// Result type alias for DIRECT operations.
pub type Result<T> = std::result::Result<T, DirectError>;
