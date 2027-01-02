//! Temporal-difference energy head for SJ-6 (LR-JEPA-style).
//! Operates on frozen EDMD-lifted representations z in R^d (d = 10 for pendulum).
//! Energy F(z,z_g) = -V(z,z_g) >= 0; V <= 0 via `-relu` and goal-centred so
//! F(z_g,z_g) = 0 exactly.

use jepa_core::autodiff::{relu, scale, sub, Var};
use jepa_core::layers::Linear;
use jepa_core::rng::Pcg32;
use jepa_core::tensor::Tensor;

#[derive(Clone)]
pub struct EnergyMlp {
    pub l1: Linear,
    pub l2: Linear,
    pub l3: Linear,
}

impl EnergyMlp {
    pub fn new(rng: &mut Pcg32, d: usize, hidden: usize) -> Self {
        EnergyMlp {
            l1: Linear::new(rng, 3 * d, hidden),
            l2: Linear::new(rng, hidden, hidden),
            l3: Linear::new(rng, hidden, 1),
        }
    }
    pub fn params(&self) -> Vec<Var> {
        let mut p = self.l1.params();
        p.extend(self.l2.params());
        p.extend(self.l3.params());
        p
    }
    pub fn forward_var(&self, x: &Var) -> Var {
        let h1 = relu(&self.l1.forward(x));
        let h2 = relu(&self.l2.forward(&h1));
        self.l3.forward(&h2)
    }
}

#[derive(Clone)]
pub struct TargetMlp {
    pub w1: Tensor, pub b1: Tensor,
    pub w2: Tensor, pub b2: Tensor,
    pub w3: Tensor, pub b3: Tensor,
}

impl TargetMlp {
    fn from_mlp(m: &EnergyMlp) -> Self {
        TargetMlp {
            w1: m.l1.w.value(), b1: m.l1.b.value(),
            w2: m.l2.w.value(), b2: m.l2.b.value(),
            w3: m.l3.w.value(), b3: m.l3.b.value(),
        }
    }
    fn raw_eval(&self, x: &Tensor) -> Tensor {
        let h1 = x.matmul(&self.w1).add_bias_row(&self.b1).map(|v| v.max(0.0));
        let h2 = h1.matmul(&self.w2).add_bias_row(&self.b2).map(|v| v.max(0.0));
        h2.matmul(&self.w3).add_bias_row(&self.b3)
    }
    fn eval(&self, z: &Tensor, z_g: &Tensor) -> Tensor {
        let x = td_features(z, z_g);
        let xg = goal_features(z_g);
        let raw = self.raw_eval(&x);
        let base = self.raw_eval(&xg);
        let mut out = Vec::with_capacity(raw.data.len());
        for i in 0..raw.data.len() {
            out.push((raw.data[i] - base.data[i]).max(0.0));
        }
        Tensor::from_vec(raw.rows, raw.cols, out)
    }
}

impl EnergyMlp {
    pub fn raw_tensor(&self, x: &Tensor) -> Tensor {
        let h1 = x.matmul(&self.l1.w.value()).add_bias_row(&self.l1.b.value()).map(|v| v.max(0.0));
        let h2 = h1.matmul(&self.l2.w.value()).add_bias_row(&self.l2.b.value()).map(|v| v.max(0.0));
        h2.matmul(&self.l3.w.value()).add_bias_row(&self.l3.b.value())
    }
}

/// Feature vector x = [z, z_g, z - z_g] for a batch of states/goals.
pub fn td_features(z: &Tensor, z_g: &Tensor) -> Tensor {
    let n = z.rows.min(z_g.rows);
    let d = z.cols.min(z_g.cols);
    let mut out = Vec::with_capacity(n * 3 * d);
    for i in 0..n {
        let zr = z.row(i);
        let gr = z_g.row(i);
        out.extend_from_slice(&zr[..d]);
        out.extend_from_slice(&gr[..d]);
        for k in 0..d { out.push(zr[k] - gr[k]); }
    }
    Tensor::from_vec(n, 3 * d, out)
}

/// Goal-feature batch: 3d vector [z_g, z_g, 0] for every row of `z_g`.
pub fn goal_features(z_g: &Tensor) -> Tensor {
    let n = z_g.rows;
    let d = z_g.cols;
    let mut out = Vec::with_capacity(n * 3 * d);
    for i in 0..n {
        let gr = z_g.row(i);
        out.extend_from_slice(&gr[..d]);
        out.extend_from_slice(&gr[..d]);
        out.extend(std::iter::repeat_n(0.0f32, d));
    }
    Tensor::from_vec(n, 3 * d, out)
}

#[derive(Clone)]
pub struct TdEnergyHead {
    pub online: EnergyMlp,
    pub target: TargetMlp,
    pub d: usize,
    pub hidden: usize,
    pub updates: u32,
}

impl TdEnergyHead {
    pub fn new(d: usize, seed: u64) -> Self {
        let mut rng = Pcg32::new(seed);
        let online = EnergyMlp::new(&mut rng, d, 64);
        let target = TargetMlp::from_mlp(&online);
        TdEnergyHead { online, target, d, hidden: 64, updates: 0 }
    }

    pub fn online_params(&self) -> Vec<Var> { self.online.params() }

    /// Polyak EMA target update: target <- tau * target + (1 - tau) * online.
    pub fn polyak_update(&mut self, tau: f32) {
        jepa_core::optim::ema_update(&mut self.target.w1, &self.online.l1.w.value(), tau);
        jepa_core::optim::ema_update(&mut self.target.b1, &self.online.l1.b.value(), tau);
        jepa_core::optim::ema_update(&mut self.target.w2, &self.online.l2.w.value(), tau);
        jepa_core::optim::ema_update(&mut self.target.b2, &self.online.l2.b.value(), tau);
        jepa_core::optim::ema_update(&mut self.target.w3, &self.online.l3.w.value(), tau);
        jepa_core::optim::ema_update(&mut self.target.b3, &self.online.l3.b.value(), tau);
        self.updates += 1;
    }

    /// Hard target sync (alternative to Polyak EMA).
    pub fn hard_sync(&mut self) {
        self.target = TargetMlp::from_mlp(&self.online);
        self.updates += 1;
    }

    /// Online energy F_psi(z, z_g) >= 0; exactly 0 when z == z_g.
    pub fn energy_tensor(&self, z: &Tensor, z_g: &Tensor) -> f32 {
        let x = td_features(z, z_g);
        let xg = goal_features(z_g);
        let raw = self.online.raw_tensor(&x);
        let base = self.online.raw_tensor(&xg);
        (raw.data[0] - base.data[0]).max(0.0)
    }

    /// Target-network F_{\bar psi}(z, z_g) >= 0.
    pub fn target_energy_tensor(&self, z: &Tensor, z_g: &Tensor) -> f32 {
        let out = self.target.eval(z, z_g);
        out.data[0].max(0.0)
    }

    /// Batch target-network energy values.
    pub fn target_energy_batch(&self, z: &Tensor, z_g: &Tensor) -> Tensor {
        self.target.eval(z, z_g)
    }

    /// Online value V = -F (batch, via autodiff Var for training), V <= 0.
    pub fn value_var(&self, z: &Tensor, z_g: &Tensor) -> Var {
        let f = self.energy_var(z, z_g);
        scale(&f, -1.0)
    }

    /// Online energy F (batch, via autodiff Var for training), goal-centred.
    pub fn energy_var(&self, z: &Tensor, z_g: &Tensor) -> Var {
        let x = Var::new(td_features(z, z_g));
        let xg = Var::new(goal_features(z_g));
        let raw = self.online.forward_var(&x);
        let base = self.online.forward_var(&xg);
        relu(&sub(&raw, &base))
    }
}
