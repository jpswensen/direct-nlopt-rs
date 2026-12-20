//! Fixed dimensions (`lb[i] == ub[i]`) at the public API: eliminated like NLopt's
//! `nlopt_optimize()` (`elimdim` wrapper), with C-faithful validation kept at the low level.
//!
//! * `DirectBuilder::minimize` / `direct_optimize` / `minimize*` run the reduced problem; the
//!   objective, constraints and callback see full-dimension points with fixed coordinates equal
//!   to the bound; the returned `x` is expanded.
//! * All dimensions fixed: one objective call at the bounds, `NoFreeDimensions`.
//! * `Direct::new` (C's `direct_optimize`) keeps rejecting `ub <= lb`; `CDirect` (C's `cdirect()`)
//!   accepts `lb == ub` natively and rejects `ub < lb`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use direct_nlopt::direct::Direct;
use direct_nlopt::{
    direct_optimize, minimize, CDirect, DirectAlgorithm, DirectBuilder, DirectError, DirectOptions,
    DirectReturnCode,
};

const ALGORITHMS: &[DirectAlgorithm] = &[
    DirectAlgorithm::GablonskyOriginal,
    DirectAlgorithm::GablonskyLocallyBiased,
    DirectAlgorithm::Original,
    DirectAlgorithm::LocallyBiased,
    DirectAlgorithm::Randomized,
    DirectAlgorithm::OriginalUnscaled,
    DirectAlgorithm::LocallyBiasedUnscaled,
    DirectAlgorithm::LocallyBiasedRandomizedUnscaled,
];

/// Smooth, asymmetric, couples all coordinates (so a wrong embedding changes the values).
fn objective(x: &[f64]) -> f64 {
    let mut s = 0.0;
    for (i, &xi) in x.iter().enumerate() {
        let t = xi - 0.3 * (i as f64 + 1.0);
        s += t * t * (1.0 + i as f64);
    }
    s + 0.25 * x[0] * x[x.len() - 1] + (x.iter().sum::<f64>()).sin()
}

type Seen = Arc<Mutex<Vec<Vec<u64>>>>;

fn recording(f: fn(&[f64]) -> f64, seen: &Seen) -> impl Fn(&[f64]) -> f64 + Send + Sync + 'static {
    let seen = Arc::clone(seen);
    move |x: &[f64]| {
        seen.lock().unwrap().push(x.iter().map(|v| v.to_bits()).collect());
        f(x)
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn opts(algorithm: DirectAlgorithm) -> DirectOptions {
    DirectOptions { max_feval: 400, algorithm, magic_eps: 1e-4, seed: 7, ..Default::default() }
}

/// Builder with fixed dimensions == the reduced problem, bit for bit, for every backend.
#[test]
fn builder_with_fixed_dims_equals_reduced_problem() {
    // fixed at positions 0, 2 and last of 6
    let full: Vec<(f64, f64)> = vec![(1.5, 1.5), (-5.0, 5.0), (-0.25, -0.25), (-4.0, 6.0), (-5.0, 5.0), (2.0, 2.0)];
    let free: Vec<usize> = vec![1, 3, 4];
    let lb: Vec<f64> = full.iter().map(|b| b.0).collect();
    let reduced: Vec<(f64, f64)> = free.iter().map(|&i| full[i]).collect();

    for &algorithm in ALGORITHMS {
        // the problem as the user states it
        let seen_full: Seen = Arc::default();
        let a = DirectBuilder::new(recording(objective, &seen_full), full.clone())
            .options(opts(algorithm))
            .minimize()
            .unwrap();

        // the reduced problem, embedded by hand
        let seen_reduced: Seen = Arc::default();
        let g = {
            let inner = recording(objective, &seen_reduced);
            let lb = lb.clone();
            let free = free.clone();
            move |y: &[f64]| {
                let mut x = lb.clone();
                for (k, &i) in free.iter().enumerate() {
                    x[i] = y[k];
                }
                inner(&x)
            }
        };
        let b = DirectBuilder::new(g, reduced.clone()).options(opts(algorithm)).minimize().unwrap();

        let label = format!("{:?}", algorithm);
        assert_eq!(a.fun.to_bits(), b.fun.to_bits(), "{label}: fun");
        assert_eq!((a.nfev, a.nit, a.return_code), (b.nfev, b.nit, b.return_code), "{label}: counters/rc");
        assert_eq!(a.x.len(), full.len(), "{label}: x is full-dimension");
        let mut expanded = lb.clone();
        for (k, &i) in free.iter().enumerate() {
            expanded[i] = b.x[k];
        }
        assert_eq!(bits(&a.x), bits(&expanded), "{label}: x");
        for &i in &[0usize, 2, 5] {
            assert_eq!(a.x[i].to_bits(), lb[i].to_bits(), "{label}: fixed coordinate {i}");
        }

        // the objective saw exactly the same full-dimension points in the same order
        let (sa, sb) = (seen_full.lock().unwrap(), seen_reduced.lock().unwrap());
        assert!(!sa.is_empty());
        assert_eq!(*sa, *sb, "{label}: evaluation sequence");
        for p in sa.iter() {
            assert_eq!(p.len(), full.len());
            for &i in &[0usize, 2, 5] {
                assert_eq!(p[i], lb[i].to_bits(), "{label}: fixed coordinate {i} seen by the objective");
            }
        }
    }
}

/// Same through the free functions (they delegate to the builder).
#[test]
fn free_functions_eliminate_fixed_dims() {
    let bounds = vec![(-5.0, 5.0), (1.0, 1.0), (-5.0, 5.0)];
    let r = direct_optimize(objective, &bounds, opts(DirectAlgorithm::GablonskyLocallyBiased)).unwrap();
    assert_eq!(r.x.len(), 3);
    assert_eq!(r.x[1], 1.0);

    let r = minimize(objective, &bounds, 300).unwrap();
    assert_eq!(r.x.len(), 3);
    assert_eq!(r.x[1], 1.0);
    assert!(r.fun.is_finite());
}

/// Constraints and the callback see full-dimension points.
#[test]
fn constraints_and_callback_see_full_points() {
    let bounds = vec![(-5.0, 5.0), (3.0, 3.0), (-5.0, 5.0)];
    let callback_len = Arc::new(Mutex::new(Vec::<(usize, u64)>::new()));
    let seen_cb = Arc::clone(&callback_len);
    for &algorithm in &[DirectAlgorithm::GablonskyLocallyBiased, DirectAlgorithm::LocallyBiased] {
        callback_len.lock().unwrap().clear();
        let cb = Arc::clone(&seen_cb);
        let r = DirectBuilder::new(
            |x: &[f64]| {
                assert_eq!(x.len(), 3);
                (x[0] - 1.0).powi(2) + (x[2] + 2.0).powi(2) + x[1]
            },
            bounds.clone(),
        )
        .options(opts(algorithm))
        // a^T x <= b over the FULL dimension: x0 + x1 <= 3.5 (x1 == 3 -> x0 <= 0.5)
        .add_linear_constraint(vec![1.0, 1.0, 0.0], 3.5)
        .add_nonlinear_constraint(|x: &[f64]| {
            assert_eq!(x.len(), 3);
            x[2] - 4.0
        })
        .with_callback(move |x: &[f64], _f, _nfev, _nit| {
            cb.lock().unwrap().push((x.len(), x[1].to_bits()));
            false
        })
        .minimize()
        .unwrap();
        assert_eq!(r.x.len(), 3);
        assert!(r.x[0] <= 0.5 + 1e-12, "{:?}: linear constraint over the full vector: {:?}", algorithm, r.x);
        for &(len, fixed) in callback_len.lock().unwrap().iter() {
            assert_eq!(len, 3);
            assert_eq!(fixed, 3.0f64.to_bits());
        }
    }
}

/// Every dimension fixed: one evaluation at the bounds (NLopt's n == 0 case).
#[test]
fn all_dimensions_fixed() {
    let bounds = vec![(0.5, 0.5), (-2.0, -2.0), (7.0, 7.0)];
    for &algorithm in ALGORITHMS {
        let seen: Seen = Arc::default();
        let r = DirectBuilder::new(recording(objective, &seen), bounds.clone())
            .options(opts(algorithm))
            .minimize()
            .unwrap();
        assert_eq!(bits(&r.x), bits(&[0.5, -2.0, 7.0]));
        assert_eq!(r.fun.to_bits(), objective(&[0.5, -2.0, 7.0]).to_bits());
        assert_eq!(r.return_code, DirectReturnCode::NoFreeDimensions);
        assert!(r.success);
        assert_eq!((r.nfev, r.nit), (1, 0));
        let seen = seen.lock().unwrap();
        assert_eq!(*seen, vec![bits(&[0.5, -2.0, 7.0])], "exactly one call, at the bounds");
    }
}

/// `ub < lb` is still an error, also next to fixed dimensions.
#[test]
fn reversed_bounds_are_still_rejected() {
    for &algorithm in ALGORITHMS {
        let r = DirectBuilder::new(objective, vec![(1.0, 1.0), (2.0, -2.0)]).options(opts(algorithm)).minimize();
        assert!(matches!(r, Err(DirectError::InvalidBounds { .. })), "{:?}: {:?}", algorithm, r.map(|r| r.x));
    }
}

/// The public API rejects non-finite bounds (`+inf`, `-inf`, NaN, in `lb` and in `ub`) with
/// `InvalidBounds { dim }` (first offending dimension, caller's numbering) on every backend,
/// *before* fixed dimensions are eliminated — `(inf, inf)` is an error, not a fixed dimension —
/// and before the objective is called. One Gablonsky and one CDirect variant; the other public
/// entry points share the check.
#[test]
fn non_finite_bounds_are_rejected_before_elimination() {
    const INF: f64 = f64::INFINITY;
    const NINF: f64 = f64::NEG_INFINITY;
    const NAN: f64 = f64::NAN;
    // (bounds, expected `dim`)
    let cases: Vec<(Vec<(f64, f64)>, usize)> = vec![
        (vec![(-1.0, 1.0), (INF, 2.0)], 1),   // lb = +inf
        (vec![(NINF, 1.0), (-1.0, 1.0)], 0),  // lb = -inf
        (vec![(-1.0, 1.0), (NAN, 1.0)], 1),   // lb = NaN
        (vec![(-1.0, INF), (-1.0, 1.0)], 0),  // ub = +inf
        (vec![(-1.0, 1.0), (0.0, NINF)], 1),  // ub = -inf
        (vec![(-1.0, 1.0), (0.0, NAN)], 1),   // ub = NaN
        // fixed dimensions at a non-finite value: not eliminated, rejected
        (vec![(0.5, 0.5), (INF, INF), (-1.0, 1.0)], 1),
        (vec![(NINF, NINF), (-1.0, 1.0)], 0),
        (vec![(-1.0, 1.0), (NAN, NAN)], 1),
        (vec![(INF, INF)], 0), // every dimension "fixed": an error, not `NoFreeDimensions`
        // `ub < lb` is reported in the caller's numbering, not the reduced problem's
        (vec![(1.0, 1.0), (2.0, -2.0)], 1),
    ];
    for algorithm in [DirectAlgorithm::GablonskyLocallyBiased, DirectAlgorithm::LocallyBiased] {
        for (bounds, dim) in &cases {
            let calls = Arc::new(AtomicUsize::new(0));
            let counter = Arc::clone(&calls);
            let r = DirectBuilder::new(
                move |x: &[f64]| {
                    counter.fetch_add(1, Ordering::SeqCst);
                    objective(x)
                },
                bounds.clone(),
            )
            .options(opts(algorithm))
            .minimize();
            match r {
                Err(DirectError::InvalidBounds { dim: d }) => {
                    assert_eq!(d, *dim, "{:?} {:?}: wrong dimension", algorithm, bounds)
                }
                other => panic!("{:?} {:?}: expected InvalidBounds, got {:?}", algorithm, bounds, other),
            }
            assert_eq!(calls.load(Ordering::SeqCst), 0, "{:?} {:?}: the objective was called", algorithm, bounds);
        }
    }

    // `direct_optimize` and `minimize` (a CDirect variant) go through the same check
    let bounds = vec![(-1.0, 1.0), (0.0, INF)];
    assert!(matches!(
        direct_optimize(objective, &bounds, opts(DirectAlgorithm::GablonskyOriginal)),
        Err(DirectError::InvalidBounds { dim: 1 })
    ));
    assert!(matches!(minimize(objective, &bounds, 100), Err(DirectError::InvalidBounds { dim: 1 })));
}

/// Low-level cores keep C's validation: `Direct` (Gablonsky `direct_optimize`) rejects
/// `ub <= lb`; `CDirect` (SGJ `cdirect()`) accepts `lb == ub` natively and rejects `ub < lb`.
#[test]
fn low_level_apis_keep_c_validation() {
    let bounds = vec![(-1.0, 1.0), (0.5, 0.5)];
    assert!(matches!(
        Direct::new(objective, &bounds, opts(DirectAlgorithm::GablonskyLocallyBiased)),
        Err(DirectError::InvalidBounds { dim: 1 })
    ));
    assert!(CDirect::new(objective, bounds, opts(DirectAlgorithm::LocallyBiased)).minimize().is_ok());
    assert!(matches!(
        CDirect::new(objective, vec![(-1.0, 1.0), (0.5, 0.25)], opts(DirectAlgorithm::LocallyBiased)).minimize(),
        Err(DirectError::InvalidBounds { dim: 1 })
    ));
}

/// No fixed dimension: the builder is a plain pass-through (bit-identical to the backend).
#[test]
fn no_fixed_dimension_is_a_passthrough() {
    let bounds = vec![(-5.0, 5.0), (-4.0, 6.0)];
    let o = opts(DirectAlgorithm::GablonskyLocallyBiased);
    let via_builder = DirectBuilder::new(objective, bounds.clone()).options(o.clone()).minimize().unwrap();
    let direct = Direct::new(objective, &bounds, o).unwrap().minimize(None).unwrap();
    assert_eq!(bits(&via_builder.x), bits(&direct.x));
    assert_eq!(via_builder.fun.to_bits(), direct.fun.to_bits());
    assert_eq!(via_builder.nfev, direct.nfev);
}
