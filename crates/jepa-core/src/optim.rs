//! Optimizers and EMA. Parameters are leaf `Var`s; `step` replaces each with a
//! new leaf holding the updated value (functional update, no aliasing).

use crate::autodiff::Var;
use crate::tensor::Tensor;

pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    t: u32,
    m: Vec<Option<Tensor>>,
    v: Vec<Option<Tensor>>,
}

impl AdamW {
    pub fn new(lr: f32, weight_decay: f32) -> Self {
        AdamW { lr, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay, t: 0, m: vec![], v: vec![] }
    }

    pub fn step(&mut self, params: &mut [Var]) {
        self.t += 1;
        let bc1 = 1.0 - self.beta1.powi(self.t as i32);
        let bc2 = 1.0 - self.beta2.powi(self.t as i32);
        while self.m.len() < params.len() {
            self.m.push(None);
            self.v.push(None);
        }
        for (i, p) in params.iter_mut().enumerate() {
            let g = match p.grad() { Some(g) => g, None => continue };
            if !g.is_finite() { continue; }
            let m = match &self.m[i] {
                Some(m) => m.scale(self.beta1).add(&g.scale(1.0 - self.beta1)),
                None => g.scale(1.0 - self.beta1),
            };
            let g2 = g.map(|x| x * x);
            let v = match &self.v[i] {
                Some(v) => v.scale(self.beta2).add(&g2.scale(1.0 - self.beta2)),
                None => g2.scale(1.0 - self.beta2),
            };
            let old = p.value().clone();
            let update = Tensor::from_vec(
                old.rows,
                old.cols,
                (0..old.data.len())
                    .map(|j| {
                        let mh = m.data[j] / bc1;
                        let vh = v.data[j] / bc2;
                        self.lr * (mh / (vh.sqrt() + self.eps) + self.weight_decay * old.data[j])
                    })
                    .collect(),
            );
            // Update through the Rc handle so every clone (the layer that owns
            // this parameter) observes the new value. Replacing the Vec entry
            // would silently leave the model unchanged.
            p.set_value(old.sub(&update));
            self.m[i] = Some(m);
            self.v[i] = Some(v);
        }
    }
}

/// In-place EMA: target <- momentum * target + (1 - momentum) * online.
pub fn ema_update(target: &mut Tensor, online: &Tensor, momentum: f32) {
    assert_eq!(target.data.len(), online.data.len(), "EMA shape mismatch");
    for (t, o) in target.data.iter_mut().zip(&online.data) {
        *t = momentum * *t + (1.0 - momentum) * o;
    }
}
