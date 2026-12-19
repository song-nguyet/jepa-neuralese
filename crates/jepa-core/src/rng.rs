//! Deterministic PCG32 generator (no external crates, no OS entropy).
//! Same seed => identical stream on every platform: the backbone of all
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

    /// Standard normal via Box-Muller (cached spare).
    pub fn next_gauss(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let mut u1 = self.next_f32();
        if u1 < 1e-12 { u1 = 1e-12; }
        let u2 = self.next_f32();
        let r = (-2.0f32 * u1.ln()).sqrt();
        let t = 2.0 * std::f32::consts::PI * u2;
        self.spare = Some(r * t.sin());
        r * t.cos()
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
        assert!((var - 1.0).abs() < 0.08, "var {var}");
    }
}
