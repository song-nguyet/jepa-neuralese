//! Tiny composable layers on top of `autodiff`.

use crate::autodiff::{bias_add, gelu_var, layernorm_row, matmul, Var};
use crate::rng::Pcg32;
use crate::tensor::Tensor;

/// Dense layer: y = x W + b with W: (fan_in x fan_out), b: (1 x fan_out).
#[derive(Clone)]
pub struct Linear {
    pub w: Var,
    pub b: Var,
}

impl Linear {
    pub fn new(rng: &mut Pcg32, fan_in: usize, fan_out: usize) -> Self {
        let scale = (2.0 / fan_in as f32).sqrt(); // He init
        Linear { w: Var::leaf(rng, fan_in, fan_out, scale), b: Var::new(Tensor::zeros(1, fan_out)) }
    }

    pub fn forward(&self, x: &Var) -> Var {
        bias_add(&matmul(x, &self.w), &self.b)
    }

    pub fn params(&self) -> Vec<Var> { vec![self.w.clone(), self.b.clone()] }
}

/// Pre-norm MLP block: x -> LN -> Linear -> GELU -> Linear (residual outside).
pub struct MlpBlock {
    pub l1: Linear,
    pub l2: Linear,
}

impl MlpBlock {
    pub fn new(rng: &mut Pcg32, d_in: usize, d_hidden: usize, d_out: usize) -> Self {
        MlpBlock { l1: Linear::new(rng, d_in, d_hidden), l2: Linear::new(rng, d_hidden, d_out) }
    }

    pub fn forward(&self, x: &Var) -> Var {
        let h = gelu_var(&self.l1.forward(&layernorm_row(x, 1e-5)));
        self.l2.forward(&h)
    }

    pub fn params(&self) -> Vec<Var> {
        let mut p = self.l1.params();
        p.extend(self.l2.params());
        p
    }
}
