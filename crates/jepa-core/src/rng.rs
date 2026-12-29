//! Deterministic PCG32 generator (no external crates, no OS entropy, no libm).
#![allow(clippy::approx_constant, clippy::excessive_precision)]
//! Same seed => identical IEEE-754 f32 stream on every platform: the backbone of all
//! reproducibility claims in this repository.

pub struct Pcg32 {
    state: u64,
    inc: u64,
    spare: Option<f32>,
}

impl Pcg32 {
    pub fn new(seed: u64) -> Self {
        let mut g = Pcg32 { state: 0, inc: (seed << 1) | 1, spare: None };
        g.next_u32();
        g.state = g.state.wrapping_add(0x853c49e6748fea9b);
        g.next_u32();
        g
    }

    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(6364136223846793005).wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Uniform in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0);
        ((self.next_f32() * n as f32) as usize).min(n - 1)
    }

    /// Standard normal via arithmetic-only Box-Muller (cached spare).
    /// Elementary helpers below use only f32 `+,-,*,/` and integer ops, so no
    /// platform `libm` routine can perturb a single bit of the stream.
    pub fn next_gauss(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let mut u1 = self.next_f32();
        if u1 < 1e-12 { u1 = 1e-12; }
        let u2 = self.next_f32();
        let r = newton_root(-2.0 * log_unit(u1));
        let t = 2.0 * std::f32::consts::PI * u2;
        let (s, c) = angle_pair(t);
        self.spare = Some(r * s);
        r * c
    }

    pub fn fill_gauss(&mut self, out: &mut [f32], scale: f32) {
        for v in out.iter_mut() { *v = self.next_gauss() * scale; }
    }

    pub fn gaussian_vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        self.fill_gauss(&mut v, scale);
        v
    }
}

/// ln(x) for x in (0, 1], via exact binary exponent extraction + atanh series.
/// With s = (mantissa - 1)/(mantissa + 1) in [0, 1/3), truncating after s^11/11
/// gives |error| < 3e-8 for the series alone; with f32 rounding and exp * ln(2),
/// measured max abs err vs f64::ln on [1e-12, 1] is ~2.0e-6 (relative error grows
/// as u1 -> 1 due to cancellation between exp=-1 and the series).
fn log_unit(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) as i32) - 127;
    let mant = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let s = (mant - 1.0) / (mant + 1.0);
    let s2 = s * s;
    let series = s * (1.0 + s2 * (1.0 / 3.0 + s2 * (1.0 / 5.0
        + s2 * (1.0 / 7.0 + s2 * (1.0 / 9.0 + s2 * (1.0 / 11.0))))));
    (exp as f32) * 0.6931471805599453 + 2.0 * series
}

/// Positive square root via bit-pattern seed + two Newton iterations.
/// No `libm`, no `sqrt` intrinsic; IEEE-754 f32 division is exact per spec.
fn newton_root(x: f32) -> f32 {
    let seed = f32::from_bits((x.to_bits() >> 1) + 0x1fc0_0000);
    let y = 0.5 * (seed + x / seed);
    0.5 * (y + x / y)
}

/// (sin(t), cos(t)) for t in [0, 2*pi], by quadrant reduction + Taylor polynomials.
/// Degree 11/12 approximations keep absolute error below 3e-7 on [0, pi/2].
fn angle_pair(t: f32) -> (f32, f32) {
    const PI: f32 = std::f32::consts::PI;
    const HALF_PI: f32 = PI * 0.5;
    let quad = (t * (2.0 / PI)) as i32;
    let x = t - (quad as f32) * HALF_PI;
    let x2 = x * x;
    let sn = x * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0
        + x2 * (-1.0 / 5040.0 + x2 * (1.0 / 362880.0 - x2 / 39916800.0)))));
    let cs = 1.0 + x2 * (-0.5 + x2 * (1.0 / 24.0 + x2 * (-1.0 / 720.0
        + x2 * (1.0 / 40320.0 + x2 * (-1.0 / 3628800.0 + x2 / 479001600.0)))));
    match quad & 3 {
        0 => (sn, cs),
        1 => (cs, -sn),
        2 => (-sn, -cs),
        _ => (-cs, sn),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_gauss_moments() {
        let mut a = Pcg32::new(42);
        let mut b = Pcg32::new(42);
        for _ in 0..1000 { assert_eq!(a.next_u32(), b.next_u32()); }
        let mut g = Pcg32::new(7);
        let xs: Vec<f32> = (0..20000).map(|_| g.next_gauss()).collect();
        let mean: f32 = xs.iter().sum::<f32>() / xs.len() as f32;
        let var: f32 = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / xs.len() as f32;
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((var - 1.0).abs() < 0.05, "var {var}");
    }

    /// Independent arithmetic-only reference for the first Gaussian pair of a seed.
    /// Deliberately duplicates the math without calling `Pcg32::next_gauss` or
    /// any helper in this module, so a libm regression cannot pass unnoticed.
    fn reference_pair(seed: u64) -> [u32; 2] {
        let inc = (seed << 1) | 1;
        let mut state: u64 = 0;
        // Three PCG32 steps and two uniforms, written out explicitly.
        state = state.wrapping_mul(6364136223846793005).wrapping_add(inc);
        state = state.wrapping_add(0x853c49e6748fea9b);
        state = state.wrapping_mul(6364136223846793005).wrapping_add(inc);
        let old = state;
        state = state.wrapping_mul(6364136223846793005).wrapping_add(inc);
        let u1_raw = ((((old >> 18) ^ old) >> 27) as u32).rotate_right((old >> 59) as u32);
        let old = state;
        let u2_raw = ((((old >> 18) ^ old) >> 27) as u32).rotate_right((old >> 59) as u32);
        let u1 = (u1_raw >> 8) as f32 / 16777216.0f32;
        let u2 = (u2_raw >> 8) as f32 / 16777216.0f32;
        let u1 = if u1 < 1e-12 { 1e-12 } else { u1 };
        let bits = u1.to_bits();
        let exp = ((bits >> 23) as i32 - 127) as f32;
        let mant = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
        let s = (mant - 1.0) / (mant + 1.0);
        let s2 = s * s;
        let log_u1 = exp * 0.6931471805599453 + 2.0 * s * (1.0 + s2 * (1.0 / 3.0
            + s2 * (1.0 / 5.0 + s2 * (1.0 / 7.0 + s2 * (1.0 / 9.0 + s2 / 11.0)))));
        let arg = -2.0 * log_u1;
        let seed_r = f32::from_bits((arg.to_bits() >> 1) + 0x1fc0_0000);
        let y = 0.5 * (seed_r + arg / seed_r);
        let r = 0.5 * (y + arg / y);
        let pi = 3.1415927410125732f32;
        let t = 2.0 * pi * u2;
        let q = (t * (2.0 / pi)) as i32;
        let x = t - (q as f32) * (pi * 0.5);
        let x2 = x * x;
        let sx = x * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0
            + x2 * (-1.0 / 5040.0 + x2 * (1.0 / 362880.0 - x2 / 39916800.0)))));
        let cx = 1.0 + x2 * (-0.5 + x2 * (1.0 / 24.0 + x2 * (-1.0 / 720.0
            + x2 * (1.0 / 40320.0 + x2 * (-1.0 / 3628800.0 + x2 / 479001600.0)))));
        let (sn, cs) = match q & 3 {
            0 => (sx, cx), 1 => (cx, -sx), 2 => (-sx, -cx), _ => (-cx, sx),
        };
        [(r * cs).to_bits(), (r * sn).to_bits()]
    }

    #[test]
    fn determinism_no_libm() {
        // (a) same seed => bit-identical stream across independent instances and repeats
        let n = 4096;
        let run = || {
            let mut g = Pcg32::new(0x2026_1224);
            (0..n).map(|_| g.next_gauss().to_bits()).collect::<Vec<u32>>()
        };
        let first = run();
        assert_eq!(first, run());
        assert_eq!(first, run());

        // (b) next_gauss and its arithmetic helpers contain no libm calls, and match
        //     the independent arithmetic-only reference pair bit-for-bit (regression lock)
        let src = include_str!("rng.rs");
        let regions = [
            ("next_gauss", "pub fn next_gauss", "\n    }"),
            ("log_unit", "fn log_unit", "\n}"),
            ("newton_root", "fn newton_root", "\n}"),
            ("angle_pair", "fn angle_pair", "\n}"),
        ];
        for (name, start_pat, end_pat) in regions {
            let start = src.find(start_pat).unwrap_or_else(|| panic!("{name} not found"));
            let rel_end = src[start..].find(end_pat).unwrap_or_else(|| panic!("{name} end not found"));
            let body = &src[start..start + rel_end];
            for forbidden in [".ln(", ".sqrt(", ".sin(", ".cos(", ".exp(", ".powf("] {
                assert!(!body.contains(forbidden), "libm call {forbidden} in {name}");
            }
        }
        let mut g = Pcg32::new(0x2026_1224);
        assert_eq!([g.next_gauss().to_bits(), g.next_gauss().to_bits()], reference_pair(0x2026_1224));

        // (c) byte-level determinism: golden to_bits() sequence (platform independent)
        let golden: [u32; 8] = [
            3209080662, 1065997456, 1066436618, 3211565149,
            1050682129, 3222790898, 3214097020, 1031628560,
        ];
        assert_eq!(&first[..8], &golden);
        for seed in [0u64, 1, 7, 42, 999_983, u64::MAX] {
            let mut x = Pcg32::new(seed);
            let mut y = Pcg32::new(seed);
            for _ in 0..256 { assert_eq!(x.next_gauss().to_bits(), y.next_gauss().to_bits()); }
        }
    }
}
