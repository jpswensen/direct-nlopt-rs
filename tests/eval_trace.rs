//! Shared evaluation-trace harness for differential tests (C reference vs Rust).
//!
//! Use from an integration test with `mod eval_trace;`.
//!
//! A [`Trace`] is an order-sensitive digest of every objective evaluation of one run:
//! FNV-1a 64 over, per call in call order, the little-endian bytes of every
//! `x[i].to_bits()` followed by `f.to_bits()`. Two runs have identical traces iff they
//! evaluated the same points, in the same order, and got the same values (bitwise).
//!
//! The same objective function pointer (see [`objectives`]) must be used for the C callback
//! and for the Rust run so floating-point behaviour is identical on both sides.
//!
//! Return-code convention for [`Outcome::rc`]: callers normalise both sides into one code
//! space before comparing (the C `nlopt_result` values are the canonical space:
//! 2 = stopval/minf_max reached, 3 = ftol, 4 = xtol, 5 = maxeval, 6 = maxtime, -5 = forced stop).

#![allow(dead_code)]

use std::sync::{Arc, Mutex};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Order-sensitive digest of the evaluations of one optimisation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trace {
    /// Number of objective calls recorded.
    pub calls: u64,
    /// FNV-1a 64 over `x[i].to_bits()` (LE bytes) for every i, then `f.to_bits()`, per call.
    pub hash: u64,
}

impl Trace {
    pub fn new() -> Self {
        Trace { calls: 0, hash: FNV_OFFSET }
    }

    #[inline]
    fn mix(&mut self, bits: u64) {
        let mut h = self.hash;
        for b in bits.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
        self.hash = h;
    }

    /// Record one objective call.
    #[inline]
    pub fn push(&mut self, x: &[f64], f: f64) {
        for &xi in x {
            self.mix(xi.to_bits());
        }
        self.mix(f.to_bits());
        self.calls += 1;
    }
}

impl Default for Trace {
    fn default() -> Self {
        Trace::new()
    }
}

/// Shared handle to a trace (the objective closure/callback owns one clone, the test another).
pub type SharedTrace = Arc<Mutex<Trace>>;

/// Wrap an objective so that every call is recorded. Returns the wrapped objective and the
/// trace handle to read after the run.
pub fn record<F>(f: F) -> (impl Fn(&[f64]) -> f64 + Send + Sync + 'static, SharedTrace)
where
    F: Fn(&[f64]) -> f64 + Send + Sync + 'static,
{
    let trace: SharedTrace = Arc::new(Mutex::new(Trace::new()));
    let t = Arc::clone(&trace);
    let wrapped = move |x: &[f64]| -> f64 {
        let v = f(x);
        t.lock().unwrap().push(x, v);
        v
    };
    (wrapped, trace)
}

/// Record a call made outside of [`record`] (e.g. from an `extern "C"` callback).
pub fn record_raw(t: &SharedTrace, x: &[f64], f: f64) {
    t.lock().unwrap().push(x, f);
}

/// Snapshot of a trace.
pub fn snapshot(t: &SharedTrace) -> Trace {
    *t.lock().unwrap()
}

/// Everything compared between the C reference and the Rust implementation.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// Returned minimiser, as raw bits.
    pub x_bits: Vec<u64>,
    /// Returned minimum value, as raw bits.
    pub f_bits: u64,
    /// Function evaluation count reported by the implementation.
    pub nfev: i64,
    /// Normalised return code (see module docs).
    pub rc: i32,
    /// Number of objective calls seen by the trace.
    pub calls: u64,
    /// FNV-1a trace digest.
    pub hash: u64,
}

impl Outcome {
    pub fn new(x: &[f64], f: f64, nfev: i64, rc: i32, trace: Trace) -> Self {
        Outcome {
            x_bits: x.iter().map(|v| v.to_bits()).collect(),
            f_bits: f.to_bits(),
            nfev,
            rc,
            calls: trace.calls,
            hash: trace.hash,
        }
    }
}

fn fmt_x(bits: &[u64]) -> String {
    let v: Vec<String> = bits.iter().map(|b| format!("{:e}", f64::from_bits(*b))).collect();
    format!("[{}]", v.join(","))
}

/// `None` if `c` and `rust` are identical in every field; otherwise a description naming
/// every differing field with the C value first and the Rust value second.
pub fn compare(c: &Outcome, rust: &Outcome) -> Option<String> {
    let mut d: Vec<String> = Vec::new();
    if c.calls != rust.calls {
        d.push(format!("calls C={} Rust={}", c.calls, rust.calls));
    }
    if c.hash != rust.hash {
        d.push(format!("trace-hash C={:016x} Rust={:016x}", c.hash, rust.hash));
    }
    if c.nfev != rust.nfev {
        d.push(format!("nfev C={} Rust={}", c.nfev, rust.nfev));
    }
    if c.rc != rust.rc {
        d.push(format!("rc C={} Rust={}", c.rc, rust.rc));
    }
    if c.f_bits != rust.f_bits {
        d.push(format!(
            "f C={:e} (0x{:016x}) Rust={:e} (0x{:016x})",
            f64::from_bits(c.f_bits),
            c.f_bits,
            f64::from_bits(rust.f_bits),
            rust.f_bits
        ));
    }
    if c.x_bits != rust.x_bits {
        d.push(format!("x C={} Rust={}", fmt_x(&c.x_bits), fmt_x(&rust.x_bits)));
    }
    if d.is_empty() {
        None
    } else {
        Some(d.join("; "))
    }
}

/// Test objectives. Plain `fn` pointers so the identical code runs on the C and Rust sides.
pub mod objectives {
    use std::f64::consts::{E, PI};

    pub fn sphere0(x: &[f64]) -> f64 {
        x.iter().map(|v| v * v).sum()
    }

    /// sum((x - 0.3)^2)
    pub fn sphere_shift(x: &[f64]) -> f64 {
        x.iter().map(|v| (v - 0.3) * (v - 0.3)).sum()
    }

    pub fn rosenbrock(x: &[f64]) -> f64 {
        let n = x.len();
        if n < 2 {
            return (1.0 - x[0]) * (1.0 - x[0]);
        }
        (0..n - 1).map(|i| 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2)).sum()
    }

    pub fn rastrigin(x: &[f64]) -> f64 {
        10.0 * x.len() as f64 + x.iter().map(|v| v * v - 10.0 * (2.0 * PI * v).cos()).sum::<f64>()
    }

    pub fn ackley(x: &[f64]) -> f64 {
        let n = x.len() as f64;
        let s1: f64 = x.iter().map(|v| v * v).sum::<f64>() / n;
        let s2: f64 = x.iter().map(|v| (2.0 * PI * v).cos()).sum::<f64>() / n;
        -20.0 * (-0.2 * s1.sqrt()).exp() - s2.exp() + 20.0 + E
    }

    /// sum(|x - 0.1|): ties from the symmetric kink structure.
    pub fn abs_shift(x: &[f64]) -> f64 {
        x.iter().map(|v| (v - 0.1).abs()).sum()
    }

    /// sum(floor(3x)^2): piecewise-constant, heavy exact ties.
    pub fn plateau(x: &[f64]) -> f64 {
        x.iter().map(|v| ((v * 3.0).floor()).powi(2)).sum()
    }

    /// x0*x1 + sum_{i>=2} x_i^2 (x0^3 in 1-D). Produces both +0.0 and -0.0 objective values.
    pub fn xy_product(x: &[f64]) -> f64 {
        if x.len() < 2 {
            x[0] * x[0] * x[0]
        } else {
            x[0] * x[1] + x.iter().skip(2).map(|v| v * v).sum::<f64>()
        }
    }

    /// Constant 1.0: every rectangle ties.
    pub fn constant(_x: &[f64]) -> f64 {
        1.0
    }

    /// NaN when x[0] > 0.3, shifted sphere otherwise.
    pub fn nan_region(x: &[f64]) -> f64 {
        if x[0] > 0.3 {
            f64::NAN
        } else {
            sphere_shift(x)
        }
    }

    /// +inf when x[0] > 0.3, shifted sphere otherwise.
    pub fn pos_inf_region(x: &[f64]) -> f64 {
        if x[0] > 0.3 {
            f64::INFINITY
        } else {
            sphere_shift(x)
        }
    }

    /// -inf when x[0] < -0.5 && x[n-1] < -0.5, shifted sphere otherwise.
    pub fn neg_inf_region(x: &[f64]) -> f64 {
        if x[0] < -0.5 && x[x.len() - 1] < -0.5 {
            f64::NEG_INFINITY
        } else {
            sphere_shift(x)
        }
    }

    /// Both infinities: +inf where x[0] > 0.3, -inf where x[0] < -0.5, shifted sphere between.
    /// Not part of [`ALL`] (see [`NAN_SLOPE`]).
    pub fn mixed_inf(x: &[f64]) -> f64 {
        if x[0] > 0.3 {
            f64::INFINITY
        } else if x[0] < -0.5 {
            f64::NEG_INFINITY
        } else {
            sphere_shift(x)
        }
    }

    /// +inf in the band -0.2 < x[0] < 0.05 (finite on both sides), shifted sphere elsewhere.
    /// Not part of [`ALL`] (see [`NAN_SLOPE`]).
    pub fn pos_inf_band(x: &[f64]) -> f64 {
        if x[0] > -0.2 && x[0] < 0.05 {
            f64::INFINITY
        } else {
            sphere_shift(x)
        }
    }

    /// NaN everywhere. Not part of [`ALL`] (see [`HANG_PRONE`]). CDirect stops at `max_feval`
    /// with the box centre, as C does; the Gablonsky backend follows C's budget-extension rule.
    pub fn all_nan(_x: &[f64]) -> f64 {
        f64::NAN
    }

    /// +inf everywhere. Not part of [`ALL`] (same reason as [`all_nan`]). CDirect never lowers
    /// the minimum, stops at `max_feval` and returns the box centre, as C does.
    pub fn all_pos_inf(_x: &[f64]) -> f64 {
        f64::INFINITY
    }

    /// Objectives with finite values everywhere on any finite box.
    pub const FINITE: &[&str] = &[
        "sphere0",
        "sphere_shift",
        "rosenbrock",
        "rastrigin",
        "ackley",
        "abs_shift",
        "plateau",
        "xy_product",
    ];

    /// Objectives that return NaN/±inf in part of the domain (finite at the centre of any
    /// box symmetric about 0).
    pub const NONFINITE: &[&str] = &["nan_region", "pos_inf_region", "neg_inf_region"];

    /// Objectives whose hull points can have equal infinite values, so that `convex_hull`
    /// slopes `(inf - inf) / dd` are NaN (the cases where C's `MAX(K1, K2)` and `fmax` differ).
    /// Not part of [`ALL`], so the existing matrices keep their totals.
    pub const NAN_SLOPE: &[&str] = &["pos_inf_region", "neg_inf_region", "mixed_inf", "pos_inf_band"];

    /// Objectives that return a non-finite value at every point. Every backend terminates on
    /// them (CDirect at `max_feval`, like C; Gablonsky by C's budget-extension rule, which ends
    /// at C's iteration or storage cap). They are kept out of [`ALL`] so that its length (the
    /// Gablonsky shared sweep indexes a wrapper table by it) and the existing matrix totals stay
    /// fixed; the CDirect inf/NaN matrices and the engine-equivalence suites list them
    /// explicitly. The constant's name is kept for the tests that reference it.
    pub const HANG_PRONE: &[&str] = &["all_nan", "all_pos_inf"];

    /// Every objective except [`HANG_PRONE`].
    pub const ALL: &[&str] = &[
        "sphere0",
        "sphere_shift",
        "rosenbrock",
        "rastrigin",
        "ackley",
        "abs_shift",
        "plateau",
        "xy_product",
        "constant",
        "nan_region",
        "pos_inf_region",
        "neg_inf_region",
    ];

    /// Look up an objective by name (accepts everything in [`ALL`] and [`HANG_PRONE`], plus
    /// the alias `step` = `plateau`). Panics on an unknown name.
    pub fn by_name(name: &str) -> fn(&[f64]) -> f64 {
        match name {
            "sphere0" => sphere0,
            "sphere_shift" => sphere_shift,
            "rosenbrock" => rosenbrock,
            "rastrigin" => rastrigin,
            "ackley" => ackley,
            "abs_shift" => abs_shift,
            "plateau" | "step" => plateau,
            "xy_product" => xy_product,
            "constant" => constant,
            "nan_region" => nan_region,
            "pos_inf_region" => pos_inf_region,
            "neg_inf_region" => neg_inf_region,
            "mixed_inf" => mixed_inf,
            "pos_inf_band" => pos_inf_band,
            "all_nan" => all_nan,
            "all_pos_inf" => all_pos_inf,
            other => panic!("eval_trace::objectives::by_name: unknown objective {other:?}"),
        }
    }
}
