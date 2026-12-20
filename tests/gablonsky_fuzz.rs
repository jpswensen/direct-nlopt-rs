//! Shared fuzz configurations of the Gablonsky test suites: the objective table (`OBJS`), the
//! configuration record (`Cfg`) and the deterministic generator (`gen_configs`).
//!
//! Used by `test_differential_gablonsky.rs` (against the NLopt C reference) and by
//! `test_engine_equivalence_gablonsky.rs` (Fast vs Reference engine, no C compiler needed).
//! Objectives return `(value, user_flag)`; `user_flag` models the C `*undefined_flag`
//! (hidden constraint), non-finite values are flagged by the callers the way NLopt's
//! `f_direct` does.

#![allow(dead_code)]

// ─────────────────────────────────────────────────────────────────────────────
// Objectives: (value, user_flag). `user_flag` models the C `*undefined_flag` (hidden
// constraint); non-finite values are flagged by the callback the way NLopt's f_direct does.
// ─────────────────────────────────────────────────────────────────────────────

pub type ObjFn = fn(&[f64]) -> (f64, bool);

fn seq_sum(x: &[f64], g: impl Fn(usize, f64) -> f64) -> f64 {
    let mut s = 0.0;
    for (i, &v) in x.iter().enumerate() {
        s += g(i, v);
    }
    s
}

fn o_sphere0(x: &[f64]) -> (f64, bool) {
    (seq_sum(x, |_, v| v * v), false)
}
/// Off-centre optimum: per-dimension offsets 0.37 + 0.11 i.
fn o_sphere_off(x: &[f64]) -> (f64, bool) {
    (seq_sum(x, |i, v| (v - (0.37 + 0.11 * i as f64)) * (v - (0.37 + 0.11 * i as f64))), false)
}
fn o_rastrigin(x: &[f64]) -> (f64, bool) {
    let mut s = 10.0 * x.len() as f64;
    for &v in x {
        s += v * v - 10.0 * (2.0 * std::f64::consts::PI * v).cos();
    }
    (s, false)
}
fn o_rosenbrock(x: &[f64]) -> (f64, bool) {
    if x.len() < 2 {
        return ((1.0 - x[0]) * (1.0 - x[0]), false);
    }
    let mut s = 0.0;
    for i in 0..x.len() - 1 {
        s += 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2);
    }
    (s, false)
}
/// round(3|x|) summed: dense exact ties, symmetric about 0.
fn o_plateau3(x: &[f64]) -> (f64, bool) {
    (seq_sum(x, |_, v| (3.0 * v).round().abs()), false)
}
fn o_step2(x: &[f64]) -> (f64, bool) {
    (seq_sum(x, |_, v| (v * 2.0).floor()), false)
}
fn o_const(_x: &[f64]) -> (f64, bool) {
    (1.0, false)
}
fn o_symplateau(x: &[f64]) -> (f64, bool) {
    (seq_sum(x, |_, v| (v.abs() * 4.0).floor()), false)
}
fn o_fewvalues(x: &[f64]) -> (f64, bool) {
    let mut m = 0.0f64;
    for &v in x {
        m = m.max(v.abs());
    }
    (m.floor(), false)
}
/// Signed-zero plateau: +0.0 / -0.0 objective values.
fn o_negzero(x: &[f64]) -> (f64, bool) {
    if x[0] > 0.3 {
        (0.0, false)
    } else {
        (-0.0, false)
    }
}
/// Another -0.0 producer: -(x0^2) * 0.0 = -0.0 for x0 != 0, +0.0 at 0.
fn o_negzero2(x: &[f64]) -> (f64, bool) {
    (-(x[0] * x[0]) * 0.0 + seq_sum(&x[1..], |_, v| (v * 3.0).floor().abs() * 0.0), false)
}
fn o_abs_off(x: &[f64]) -> (f64, bool) {
    (seq_sum(x, |_, v| (v - 0.7).abs()), false)
}
fn o_xy(x: &[f64]) -> (f64, bool) {
    if x.len() < 2 {
        (x[0] * x[0] * x[0], false)
    } else {
        let mut s = x[0] * x[1];
        for &v in &x[2..] {
            s += v * v;
        }
        (s, false)
    }
}
fn o_ackley(x: &[f64]) -> (f64, bool) {
    let n = x.len() as f64;
    let (mut sq, mut co) = (0.0, 0.0);
    for &v in x {
        sq += v * v;
        co += (2.0 * std::f64::consts::PI * v).cos();
    }
    (-20.0 * (-0.2 * (sq / n).sqrt()).exp() - (co / n).exp() + 20.0 + std::f64::consts::E, false)
}
fn sph_sum(x: &[f64]) -> f64 {
    let mut s = 0.0;
    for &v in x {
        s += v * v;
    }
    s
}
// ── hidden constraints through the C `undefined` flag ──
fn o_flag_halfspace(x: &[f64]) -> (f64, bool) {
    let s = sph_sum(x);
    if x[0] + x[x.len() - 1] > 0.5 {
        (0.0, true)
    } else {
        ((x[0] - 0.7).powi(2) + s, false)
    }
}
fn o_flag_annulus(x: &[f64]) -> (f64, bool) {
    let mut s = 0.0;
    for &v in x {
        s += (v - 0.3) * (v - 0.3);
    }
    let r = s.sqrt();
    if r < 0.8 && r > 0.4 {
        (0.0, true)
    } else {
        (s, false)
    }
}
fn o_flag_stripes(x: &[f64]) -> (f64, bool) {
    let mut s = 0.0;
    for &v in x {
        s += (v - 1.0) * (v - 1.0);
    }
    if ((x[0] * 3.0).floor() as i64) % 2 == 0 {
        (0.0, true)
    } else {
        (s, false)
    }
}
fn o_flag_all(_x: &[f64]) -> (f64, bool) {
    (0.0, true)
}
/// Flag only at (numerically) the centre of a symmetric box: infeasible centre, feasible rest.
fn o_flag_center(x: &[f64]) -> (f64, bool) {
    if x.iter().all(|v| v.abs() < 1e-9) {
        (0.0, true)
    } else {
        (sph_sum(x), false)
    }
}
// ── non-finite values (flagged by the callback like NLopt's f_direct) ──
fn o_nan_region(x: &[f64]) -> (f64, bool) {
    if x[0] > 0.8 {
        (f64::NAN, false)
    } else {
        (sph_sum(x), false)
    }
}
fn o_inf_hole(x: &[f64]) -> (f64, bool) {
    let s = sph_sum(x);
    if s < 0.5 {
        (f64::INFINITY, false) // centre of symmetric boxes is infeasible
    } else {
        (s, false)
    }
}
fn o_neginf_region(x: &[f64]) -> (f64, bool) {
    if x[0] < -0.5 && x[x.len() - 1] < -0.5 {
        (f64::NEG_INFINITY, false)
    } else {
        (sph_sum(x), false)
    }
}
fn o_overflow(x: &[f64]) -> (f64, bool) {
    (sph_sum(x) * 1e305, false) // +inf for larger radii
}
fn o_tiny(x: &[f64]) -> (f64, bool) {
    (sph_sum(x) * 1e-300, false) // denormal/underflow ties
}

pub struct Obj {
    pub name: &'static str,
    pub f: ObjFn,
    /// A plausible known minimum (for fglobal configs).
    pub fmin: f64,
}

/// Objectives with infeasible regions: `dirreplaceinf_` is O(infeasible x rects) per iteration,
/// so their budgets are capped to keep the suites fast.
pub fn has_infeasible(name: &str) -> bool {
    name.starts_with("flag_")
        || matches!(name, "nan_region" | "inf_hole" | "neginf_region" | "overflow")
}

pub const OBJS: &[Obj] = &[
    Obj { name: "sphere0", f: o_sphere0, fmin: 0.0 },
    Obj { name: "sphere_off", f: o_sphere_off, fmin: 0.0 },
    Obj { name: "rastrigin", f: o_rastrigin, fmin: 0.0 },
    Obj { name: "rosenbrock", f: o_rosenbrock, fmin: 0.0 },
    Obj { name: "plateau3", f: o_plateau3, fmin: 0.0 },
    Obj { name: "step2", f: o_step2, fmin: -1.0 },
    Obj { name: "const", f: o_const, fmin: 1.0 },
    Obj { name: "symplateau", f: o_symplateau, fmin: 0.0 },
    Obj { name: "fewvalues", f: o_fewvalues, fmin: 0.0 },
    Obj { name: "negzero", f: o_negzero, fmin: 0.0 },
    Obj { name: "negzero2", f: o_negzero2, fmin: 0.0 },
    Obj { name: "abs_off", f: o_abs_off, fmin: 0.0 },
    Obj { name: "xy", f: o_xy, fmin: -1.0 },
    Obj { name: "ackley", f: o_ackley, fmin: 0.0 },
    Obj { name: "flag_halfspace", f: o_flag_halfspace, fmin: 0.0 },
    Obj { name: "flag_annulus", f: o_flag_annulus, fmin: 0.0 },
    Obj { name: "flag_stripes", f: o_flag_stripes, fmin: 0.0 },
    Obj { name: "flag_all", f: o_flag_all, fmin: 0.0 },
    Obj { name: "flag_center", f: o_flag_center, fmin: 0.0 },
    Obj { name: "nan_region", f: o_nan_region, fmin: 0.0 },
    Obj { name: "inf_hole", f: o_inf_hole, fmin: 0.5 },
    Obj { name: "neginf_region", f: o_neginf_region, fmin: 0.0 },
    Obj { name: "overflow", f: o_overflow, fmin: 0.0 },
    Obj { name: "tiny", f: o_tiny, fmin: 0.0 },
];

// ─────────────────────────────────────────────────────────────────────────────
// Configurations
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct Cfg {
    pub id: usize,
    pub n: usize,
    pub orig: bool,
    pub f: ObjFn,
    pub name: String,
    pub lb: Vec<f64>,
    pub ub: Vec<f64>,
    pub maxf: i32,
    pub maxt: i32,
    pub eps: f64,
    pub epsabs: f64,
    pub vol: f64,
    pub sig: f64,
    pub fglobal: f64,
    pub fgrel: f64,
}

impl Cfg {
    pub fn short(&self) -> String {
        format!(
            "#{} n={} {} {} maxf={} maxt={} eps={:e} epsabs={:e} vol={:e} sig={:e} fglobal={:e}/{:e} b0=[{:e},{:e}]",
            self.id,
            self.n,
            if self.orig { "ORIG" } else { "L" },
            self.name,
            self.maxf,
            self.maxt,
            self.eps,
            self.epsabs,
            self.vol,
            self.sig,
            self.fglobal,
            self.fgrel,
            self.lb[0],
            self.ub[0]
        )
    }
}

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn uni(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn pick(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

pub fn gen_bounds(r: &mut Rng, n: usize) -> (Vec<f64>, Vec<f64>) {
    match r.pick(12) {
        // symmetric about 0 (centre at the optimum of the centred objectives)
        0..=3 => (vec![-2.0; n], vec![2.0; n]),
        // off-centre random boxes
        4..=6 => {
            let lb: Vec<f64> = (0..n).map(|_| -3.0 * r.uni() - 0.1).collect();
            let ub: Vec<f64> = lb.iter().map(|l| l + 0.5 + 6.0 * r.uni()).collect();
            (lb, ub)
        }
        // strictly positive box (optimum outside / on the boundary)
        7 => (vec![0.5; n], vec![3.5; n]),
        // signed-zero bounds
        8 => (vec![-0.0; n], vec![1.0; n]),
        9 => (vec![-1.0; n], vec![0.0; n]),
        // tiny and huge boxes
        10 => (vec![0.0; n], vec![1e-8; n]),
        _ => (vec![-1e6; n], vec![1e6; n]),
    }
}

pub fn gen_configs(seed: u64, count: usize, full: bool) -> Vec<Cfg> {
    let mut r = Rng(seed);
    let mut out = Vec::with_capacity(count);
    for id in 0..count {
        let n = 1 + r.pick(10);
        let oi = r.pick(OBJS.len());
        let obj = &OBJS[oi];
        let orig = r.pick(2) == 0;
        let (lb, mut ub) = gen_bounds(&mut r, n);
        // ~1.5 %: invalid bounds (lb == ub or lb > ub in one dimension)
        if r.pick(64) == 0 {
            let d = r.pick(n);
            if r.pick(2) == 0 {
                ub[d] = lb[d];
            } else {
                ub[d] = lb[d] - 1.0;
            }
        }
        let maxf_pool: &[i32] = if full {
            &[1, 2, 7, 20, 50, 100, 300, 1000, 3000, 10000, 30000, 0]
        } else {
            &[1, 2, 7, 20, 20, 50, 100, 300, 300, 1000, 3000]
        };
        let mut maxf = maxf_pool[r.pick(maxf_pool.len())];
        // big budgets only for small n so the full suite stays bounded
        if maxf >= 10000 && n > 4 {
            maxf = 3000;
        }
        if maxf == 0 && n > 2 {
            maxf = 1000; // maxf=0 means "C default 100000": keep that case for tiny n only
        }
        if has_infeasible(obj.name) {
            let cap = if full { 1000 } else { 300 };
            if maxf == 0 || maxf > cap {
                maxf = cap;
            }
        }
        let eps = [0.0, 1e-4, -1e-4, 1e-2][r.pick(4)];
        let epsabs = [0.0, 0.0, 1e-3][r.pick(3)];
        let vol = [0.0, 0.0, 0.0, 1e-3, 1e-6][r.pick(5)];
        let sig = [-1.0, -1.0, -1.0, 1e-2, 1e-3][r.pick(5)];
        let maxt = [-1, -1, -1, 1, 2, 5, 20, 100][r.pick(8)];
        let (fglobal, fgrel) = match r.pick(8) {
            0 => (obj.fmin, 0.0),
            1 => (obj.fmin, 1e-4),
            2 => (obj.fmin + 1.0, 0.0),
            3 => (obj.fmin, 1e-2),
            _ => (f64::NEG_INFINITY, 0.0),
        };
        out.push(Cfg {
            id,
            n,
            orig,
            f: obj.f,
            name: obj.name.to_string(),
            lb,
            ub,
            maxf,
            maxt,
            eps,
            epsabs,
            vol,
            sig,
            fglobal,
            fgrel,
        });
    }
    out
}

