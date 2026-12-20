//! C FFI bindings for the DIRECT-NLOPT-RS library.
//!
//! Provides C-compatible function signatures matching NLOPT's `direct_optimize()`,
//! enabling external C/C++ programs to call the Rust DIRECT implementation (Gablonsky backend
//! only: `direct_algorithm` selects `GN_ORIG_DIRECT` or `GN_ORIG_DIRECT_L`). The crate builds a
//! static and a dynamic library for this purpose; the hand-maintained header is
//! `include/direct_nlopt.h`.
//!
//! # NLOPT C Correspondence
//!
//! | C function (NLOPT)       | Rust FFI function            |
//! |--------------------------|------------------------------|
//! | `direct_optimize()`      | `direct_nlopt_optimize()`    |
//! | `nlopt_seconds()`        | `direct_nlopt_seconds()`     |
//!
//! The FFI layer mirrors NLOPT's `direct.h`:
//! - `direct_objective_func` → C function pointer `(n, x, undefined_flag, data) -> f64`
//! - `direct_algorithm` → `int` (`0` = `DIRECT_ORIGINAL`, `1` = `DIRECT_GABLONSKY`)
//! - `direct_return_code` → the same integer values, including `-3..-6` (which are results
//!   with `x`/`minf` written, exactly like C) and `-102`.
//!
//! # Behaviour contract
//!
//! * The run is serial (no rayon) and uses the library's default engine (`Engine::Fast`); the
//!   objective-call sequence, `x`, `minf` and return code are identical to C's
//!   `direct_optimize()` (and to `Engine::Reference`).
//! * `x` / `minf` are written exactly when C writes them: for every return code except the
//!   argument errors (`-1`, `-2`, `-100`, `-101`), where they are left untouched. After `-4` and
//!   after the `dirdoubleinsert_` flavour of `-6`, `x` is C's scratch buffer: the last point
//!   passed to the objective in *normalised* `[0,1]^n` coordinates, not scaled to the bounds.
//! * `force_stop` (an `int *`, may be NULL) is polled before and after every objective call,
//!   like C, so an objective that sets it stops the run at once.
//! * `start`/`maxtime` follow C: the run stops (`6`) once `maxtime > 0` and
//!   `direct_nlopt_seconds() - start >= maxtime`. **`start` must be a value of
//!   [`direct_nlopt_seconds`]** (NLopt's own `nlopt_seconds()` has a different origin).
//! * An infeasible point is reported by setting `*undefined_flag != 0` *or* by returning
//!   NaN/±Inf (what NLopt's `f_direct` wrapper does; raw `direct_optimize()` would store the
//!   non-finite value as an ordinary number).
//! * No panic ever crosses the FFI boundary: an internal panic returns `-5`.

use std::os::raw::{c_double, c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::Arc;

use crate::direct::Direct;
use crate::error::{DirectError, DirectReturnCode};
use crate::types::{DirectAlgorithm, DirectOptions};

// ──────────────────────────────────────────────────────────────────────────────
// C-compatible types
// ──────────────────────────────────────────────────────────────────────────────

/// C-compatible objective function pointer, matching NLOPT's `direct_objective_func`.
///
/// ```c
/// typedef double (*direct_objective_func)(int n, const double *x,
///                                         int *undefined_flag,
///                                         void *data);
/// ```
pub type DirectObjectiveFuncC = unsafe extern "C" fn(
    n: c_int,
    x: *const c_double,
    undefined_flag: *mut c_int,
    data: *mut c_void,
) -> c_double;

/// Algorithm selector values, matching NLOPT's `direct_algorithm`. The FFI functions take the
/// algorithm as a plain `c_int` (any other value is rejected with `-101`, never UB).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectAlgorithmC {
    /// Jones' original DIRECT (1993)
    Original = 0,
    /// Gablonsky's locally-biased DIRECT-L (2001)
    Gablonsky = 1,
}

/// C-compatible result struct for `direct_nlopt_optimize_full`.
#[repr(C)]
pub struct DirectResultC {
    /// Return code (matches NLOPT's `direct_return_code` integer values)
    pub return_code: c_int,
    /// Number of function evaluations (C's `numfunc`), saturated to `INT_MAX`
    pub nfev: c_int,
    /// Number of iterations performed, saturated to `INT_MAX`
    pub nit: c_int,
}

// ──────────────────────────────────────────────────────────────────────────────
// Shared implementation
// ──────────────────────────────────────────────────────────────────────────────

/// Internal failure code returned if a panic is caught (maps to NLOPT_FAILURE in NLopt).
const RC_INTERNAL: c_int = DirectReturnCode::SampleFailed as c_int;

fn sat(v: usize) -> c_int {
    c_int::try_from(v).unwrap_or(c_int::MAX)
}

fn error_code(e: &DirectError) -> c_int {
    match e {
        DirectError::InvalidBounds { .. } => DirectReturnCode::InvalidBounds as c_int,
        DirectError::MaxFevalTooBig(_) => DirectReturnCode::MaxFevalTooBig as c_int,
        DirectError::InitFailed(_) => DirectReturnCode::InitFailed as c_int,
        DirectError::SamplePointsFailed(_) => DirectReturnCode::SamplePointsFailed as c_int,
        DirectError::SampleFailed(_) => DirectReturnCode::SampleFailed as c_int,
        DirectError::OutOfMemory => DirectReturnCode::OutOfMemory as c_int,
        DirectError::InvalidArgs(_) => DirectReturnCode::InvalidArgs as c_int,
        DirectError::ForcedStop => DirectReturnCode::ForcedStop as c_int,
        DirectError::DirectCode(c, _) => *c,
    }
}

/// All arguments of `direct_optimize()`; `f` is nullable so a NULL pointer can be rejected.
struct Args {
    f: Option<DirectObjectiveFuncC>,
    f_data: *mut c_void,
    dimension: c_int,
    lower_bounds: *const c_double,
    upper_bounds: *const c_double,
    x: *mut c_double,
    minf: *mut c_double,
    max_feval: c_int,
    max_iter: c_int,
    start: c_double,
    maxtime: c_double,
    magic_eps: c_double,
    magic_eps_abs: c_double,
    volume_reltol: c_double,
    sigma_reltol: c_double,
    force_stop: *mut c_int,
    fglobal: c_double,
    fglobal_reltol: c_double,
    algorithm: c_int,
}

/// Returns `(return_code, nfev, nit)`.
///
/// # Safety
/// Pointers must satisfy the contract documented on `direct_nlopt_optimize`.
unsafe fn run(a: Args) -> (c_int, usize, usize) {
    let invalid = (DirectReturnCode::InvalidArgs as c_int, 0, 0);

    let f_fn = match a.f {
        Some(f) => f,
        None => return invalid,
    };
    if a.dimension < 1
        || a.lower_bounds.is_null()
        || a.upper_bounds.is_null()
        || a.x.is_null()
        || a.minf.is_null()
    {
        return invalid;
    }
    let algorithm = match a.algorithm {
        x if x == DirectAlgorithmC::Original as c_int => DirectAlgorithm::GablonskyOriginal,
        x if x == DirectAlgorithmC::Gablonsky as c_int => DirectAlgorithm::GablonskyLocallyBiased,
        _ => return invalid,
    };
    let n = a.dimension as usize;

    // Read bounds from C arrays
    let lb = slice::from_raw_parts(a.lower_bounds, n);
    let ub = slice::from_raw_parts(a.upper_bounds, n);
    let bounds: Vec<(f64, f64)> = lb.iter().zip(ub.iter()).map(|(&l, &u)| (l, u)).collect();

    // Build options matching NLOPT's direct_optimize() parameter handling
    // (C: `max_feval <= 0` / `max_iter <= 0` mean "unset"; `maxtime <= 0` means no limit).
    let options = DirectOptions {
        max_feval: if a.max_feval > 0 { a.max_feval as usize } else { 0 },
        max_iter: if a.max_iter > 0 { a.max_iter as usize } else { 0 },
        max_time: if a.maxtime > 0.0 { a.maxtime } else { 0.0 },
        magic_eps: a.magic_eps,
        magic_eps_abs: a.magic_eps_abs,
        volume_reltol: a.volume_reltol,
        sigma_reltol: a.sigma_reltol,
        fglobal: a.fglobal,
        fglobal_reltol: a.fglobal_reltol,
        algorithm,
        parallel: false,
        parallel_batch: false,
        ..Default::default()
    };

    // Wrap C function pointer + data into a Rust closure (the pointer travels as an integer
    // because the serial path never shares it between threads).
    let f_data_ptr = a.f_data as usize;
    let objective = move |x_slice: &[f64]| -> f64 {
        let mut undefined_flag: c_int = 0;
        let val = unsafe {
            f_fn(
                x_slice.len() as c_int,
                x_slice.as_ptr(),
                &mut undefined_flag,
                f_data_ptr as *mut c_void,
            )
        };
        if undefined_flag != 0 {
            f64::NAN
        } else {
            val
        }
    };

    let mut solver = match Direct::new(objective, &bounds, options) {
        Ok(s) => s,
        Err(e) => return (error_code(&e), 0, 0),
    };

    // C polls `*force_stop` itself; the objective may write it through its own pointer.
    if !a.force_stop.is_null() {
        let fs = a.force_stop as usize;
        solver.stop_probe = Some(Arc::new(move || unsafe {
            std::ptr::read_volatile(fs as *const c_int) != 0
        }));
    }
    solver.start_seconds = Some(a.start);

    match solver.minimize(None) {
        Ok(r) => {
            // C writes x (at L100 or as scratch) and *minf for every code that reaches here
            slice::from_raw_parts_mut(a.x, n).copy_from_slice(&r.x);
            *a.minf = r.fun;
            (r.return_code as c_int, r.nfev, r.nit)
        }
        Err(e) => (error_code(&e), 0, 0),
    }
}

/// `run` behind a panic barrier.
///
/// # Safety
/// See [`run`].
unsafe fn run_guarded(a: Args) -> (c_int, usize, usize) {
    catch_unwind(AssertUnwindSafe(|| run(a))).unwrap_or((RC_INTERNAL, 0, 0))
}

// ──────────────────────────────────────────────────────────────────────────────
// FFI entry points matching NLOPT's direct_optimize()
// ──────────────────────────────────────────────────────────────────────────────

/// Seconds on the clock used for `start` / `maxtime` (origin = first call in the process).
/// Take `start = direct_nlopt_seconds()` immediately before the optimisation call.
#[no_mangle]
pub extern "C" fn direct_nlopt_seconds() -> c_double {
    crate::direct::seconds()
}

/// Perform global minimization using the Rust DIRECT algorithm implementation.
///
/// This function has a C-compatible signature matching NLOPT's `direct_optimize()`,
/// enabling drop-in replacement from C/C++ code.
///
/// # Safety
///
/// - `f` must be a valid function pointer (NULL is rejected with `-101`).
/// - `lower_bounds` and `upper_bounds` must point to arrays of length `dimension`.
/// - `x` must point to a writable array of length `dimension`.
/// - `minf` must point to a writable `double`.
/// - `force_stop` may be NULL; if non-NULL, must point to a valid `int` that stays valid for
///   the duration of the call (it may be written by the objective).
/// - `f_data` is passed through to `f` and must remain valid for the call duration.
///
/// # Returns
///
/// A `direct_return_code` integer matching NLOPT's convention:
/// - Positive values indicate successful termination
/// - Negative values indicate errors (`-1`/`-2`/`-100`/`-101`: nothing written;
///   `-3..-6`, `-102`: `x` and `minf` written as in C)
#[no_mangle]
pub unsafe extern "C" fn direct_nlopt_optimize(
    f: Option<DirectObjectiveFuncC>,
    f_data: *mut c_void,
    dimension: c_int,
    lower_bounds: *const c_double,
    upper_bounds: *const c_double,
    x: *mut c_double,
    minf: *mut c_double,
    max_feval: c_int,
    max_iter: c_int,
    start: c_double,
    maxtime: c_double,
    magic_eps: c_double,
    magic_eps_abs: c_double,
    volume_reltol: c_double,
    sigma_reltol: c_double,
    force_stop: *mut c_int,
    fglobal: c_double,
    fglobal_reltol: c_double,
    _logfile: *mut c_void,
    algorithm: c_int,
) -> c_int {
    run_guarded(Args {
        f,
        f_data,
        dimension,
        lower_bounds,
        upper_bounds,
        x,
        minf,
        max_feval,
        max_iter,
        start,
        maxtime,
        magic_eps,
        magic_eps_abs,
        volume_reltol,
        sigma_reltol,
        force_stop,
        fglobal,
        fglobal_reltol,
        algorithm,
    })
    .0
}

/// Extended optimization function that also returns nfev and nit.
///
/// Same as `direct_nlopt_optimize` (minus the unused `logfile`) but returns a
/// `DirectResultC` struct with additional statistics.
///
/// # Safety
///
/// Same safety requirements as `direct_nlopt_optimize`.
#[no_mangle]
pub unsafe extern "C" fn direct_nlopt_optimize_full(
    f: Option<DirectObjectiveFuncC>,
    f_data: *mut c_void,
    dimension: c_int,
    lower_bounds: *const c_double,
    upper_bounds: *const c_double,
    x: *mut c_double,
    minf: *mut c_double,
    max_feval: c_int,
    max_iter: c_int,
    start: c_double,
    maxtime: c_double,
    magic_eps: c_double,
    magic_eps_abs: c_double,
    volume_reltol: c_double,
    sigma_reltol: c_double,
    force_stop: *mut c_int,
    fglobal: c_double,
    fglobal_reltol: c_double,
    algorithm: c_int,
) -> DirectResultC {
    let (rc, nfev, nit) = run_guarded(Args {
        f,
        f_data,
        dimension,
        lower_bounds,
        upper_bounds,
        x,
        minf,
        max_feval,
        max_iter,
        start,
        maxtime,
        magic_eps,
        magic_eps_abs,
        volume_reltol,
        sigma_reltol,
        force_stop,
        fglobal,
        fglobal_reltol,
        algorithm,
    });
    DirectResultC {
        return_code: rc,
        nfev: sat(nfev),
        nit: sat(nit),
    }
}

/// Get the version string of the direct-nlopt-rs library.
///
/// Returns a pointer to a null-terminated static string.
/// The caller must NOT free the returned pointer.
#[no_mangle]
pub extern "C" fn direct_nlopt_version() -> *const std::os::raw::c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const std::os::raw::c_char
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DIRECT_UNKNOWN_FGLOBAL;
    use std::ptr;

    // Simple sphere function for testing
    unsafe extern "C" fn sphere_c(
        n: c_int,
        x: *const c_double,
        _undefined_flag: *mut c_int,
        _data: *mut c_void,
    ) -> c_double {
        let x = slice::from_raw_parts(x, n as usize);
        x.iter().map(|xi| xi * xi).sum()
    }

    #[test]
    fn test_ffi_optimize_sphere_gablonsky() {
        unsafe {
            let lb = [-5.0, -5.0];
            let ub = [5.0, 5.0];
            let mut x = [0.0; 2];
            let mut minf = f64::MAX;

            let ret = direct_nlopt_optimize(
                Some(sphere_c),
                ptr::null_mut(),
                2,
                lb.as_ptr(),
                ub.as_ptr(),
                x.as_mut_ptr(),
                &mut minf,
                500,
                0,
                0.0,
                0.0,
                1e-4,
                0.0,
                0.0,
                -1.0,
                ptr::null_mut(),
                DIRECT_UNKNOWN_FGLOBAL,
                0.0,
                ptr::null_mut(),
                DirectAlgorithmC::Gablonsky as c_int,
            );

            assert!(ret > 0, "ret = {}", ret);
            assert!(minf < 1e-4, "minf = {}", minf);
            assert!(x[0].abs() < 0.1, "x[0] = {}", x[0]);
            assert!(x[1].abs() < 0.1, "x[1] = {}", x[1]);
        }
    }

    #[test]
    fn test_ffi_optimize_sphere_original() {
        unsafe {
            let lb = [-5.0, -5.0];
            let ub = [5.0, 5.0];
            let mut x = [0.0; 2];
            let mut minf = f64::MAX;

            let ret = direct_nlopt_optimize(
                Some(sphere_c),
                ptr::null_mut(),
                2,
                lb.as_ptr(),
                ub.as_ptr(),
                x.as_mut_ptr(),
                &mut minf,
                500,
                0,
                0.0,
                0.0,
                1e-4,
                0.0,
                0.0,
                -1.0,
                ptr::null_mut(),
                DIRECT_UNKNOWN_FGLOBAL,
                0.0,
                ptr::null_mut(),
                DirectAlgorithmC::Original as c_int,
            );

            assert!(ret > 0, "ret = {}", ret);
            assert!(minf < 1e-2, "minf = {}", minf);
        }
    }

    #[test]
    fn test_ffi_optimize_full() {
        unsafe {
            let lb = [-5.0, -5.0];
            let ub = [5.0, 5.0];
            let mut x = [0.0; 2];
            let mut minf = f64::MAX;

            let result = direct_nlopt_optimize_full(
                Some(sphere_c),
                ptr::null_mut(),
                2,
                lb.as_ptr(),
                ub.as_ptr(),
                x.as_mut_ptr(),
                &mut minf,
                500,
                0,
                0.0,
                0.0,
                1e-4,
                0.0,
                0.0,
                -1.0,
                ptr::null_mut(),
                DIRECT_UNKNOWN_FGLOBAL,
                0.0,
                DirectAlgorithmC::Gablonsky as c_int,
            );

            assert!(result.return_code > 0, "return_code = {}", result.return_code);
            assert!(result.nfev > 0, "nfev = {}", result.nfev);
            assert!(result.nit > 0, "nit = {}", result.nit);
            assert!(minf < 1e-4, "minf = {}", minf);
        }
    }

    #[test]
    fn test_ffi_invalid_dimension() {
        unsafe {
            let lb = [-5.0];
            let ub = [5.0];
            let mut x = [0.0];
            let mut minf = f64::MAX;

            let ret = direct_nlopt_optimize(
                Some(sphere_c),
                ptr::null_mut(),
                0, // invalid
                lb.as_ptr(),
                ub.as_ptr(),
                x.as_mut_ptr(),
                &mut minf,
                500,
                0,
                0.0,
                0.0,
                1e-4,
                0.0,
                0.0,
                -1.0,
                ptr::null_mut(),
                DIRECT_UNKNOWN_FGLOBAL,
                0.0,
                ptr::null_mut(),
                DirectAlgorithmC::Gablonsky as c_int,
            );

            assert!(ret < 0, "expected error, got ret = {}", ret);
        }
    }

    #[test]
    fn test_ffi_force_stop() {
        unsafe {
            let lb = [-5.0, -5.0];
            let ub = [5.0, 5.0];
            let mut x = [0.0; 2];
            let mut minf = f64::MAX;
            let mut force_stop: c_int = 1; // immediately stop

            let ret = direct_nlopt_optimize(
                Some(sphere_c),
                ptr::null_mut(),
                2,
                lb.as_ptr(),
                ub.as_ptr(),
                x.as_mut_ptr(),
                &mut minf,
                5000,
                0,
                0.0,
                0.0,
                1e-4,
                0.0,
                0.0,
                -1.0,
                &mut force_stop as *mut c_int,
                DIRECT_UNKNOWN_FGLOBAL,
                0.0,
                ptr::null_mut(),
                DirectAlgorithmC::Gablonsky as c_int,
            );

            // C evaluates the centre once, sees `*force_stop` and returns FORCED_STOP
            // before any value is stored (minf is still HUGE_VAL); x is the centre.
            assert_eq!(ret, DirectReturnCode::ForcedStop as c_int);
            assert_eq!(minf, f64::INFINITY);
            assert_eq!(x, [0.0, 0.0]);
        }
    }

    #[test]
    fn test_ffi_rejects_bad_arguments_without_touching_outputs() {
        unsafe {
            let lb = [-5.0, -5.0];
            let ub = [5.0, 5.0];
            let mut x = [7.0; 2];
            let mut minf = 9.0;
            let call = |f: Option<DirectObjectiveFuncC>,
                        lbp: *const f64,
                        xp: *mut f64,
                        minfp: *mut f64,
                        algorithm: c_int| {
                direct_nlopt_optimize(
                    f,
                    ptr::null_mut(),
                    2,
                    lbp,
                    ub.as_ptr(),
                    xp,
                    minfp,
                    500,
                    0,
                    0.0,
                    0.0,
                    1e-4,
                    0.0,
                    0.0,
                    -1.0,
                    ptr::null_mut(),
                    DIRECT_UNKNOWN_FGLOBAL,
                    0.0,
                    ptr::null_mut(),
                    algorithm,
                )
            };
            let inv = DirectReturnCode::InvalidArgs as c_int;
            let g = DirectAlgorithmC::Gablonsky as c_int;
            assert_eq!(call(None, lb.as_ptr(), x.as_mut_ptr(), &mut minf, g), inv);
            assert_eq!(call(Some(sphere_c), ptr::null(), x.as_mut_ptr(), &mut minf, g), inv);
            assert_eq!(call(Some(sphere_c), lb.as_ptr(), ptr::null_mut(), &mut minf, g), inv);
            assert_eq!(call(Some(sphere_c), lb.as_ptr(), x.as_mut_ptr(), ptr::null_mut(), g), inv);
            assert_eq!(call(Some(sphere_c), lb.as_ptr(), x.as_mut_ptr(), &mut minf, 2), inv);
            assert_eq!(call(Some(sphere_c), lb.as_ptr(), x.as_mut_ptr(), &mut minf, -1), inv);
            assert_eq!((x, minf), ([7.0; 2], 9.0));

            // lb == ub is C's -1, again without writing outputs
            let bad = [5.0, -5.0];
            assert_eq!(
                call(Some(sphere_c), bad.as_ptr(), x.as_mut_ptr(), &mut minf, g),
                DirectReturnCode::InvalidBounds as c_int
            );
            assert_eq!((x, minf), ([7.0; 2], 9.0));
        }
    }

    #[test]
    fn test_ffi_seconds_is_monotonic() {
        let a = direct_nlopt_seconds();
        let b = direct_nlopt_seconds();
        assert!(b >= a && a >= 0.0);
    }

    #[test]
    fn test_ffi_version() {
        let ver = direct_nlopt_version();
        assert!(!ver.is_null());
        let c_str = unsafe { std::ffi::CStr::from_ptr(ver) };
        let version = c_str.to_str().unwrap();
        assert!(!version.is_empty());
    }
}
