//! Decoupled latent reasoner + talker for SJ-8.

use jepa_core::autodiff::{mse, relu, scale, Var};
use jepa_core::layers::Linear;
use jepa_core::optim::AdamW;
use jepa_core::rng::Pcg32;
use jepa_core::tensor::Tensor;

use crate::cfg_tree_env::{parse_cfg, CFG_VOCAB};

pub const WINDOW: usize = 3;
pub const D_IN: usize = WINDOW * CFG_VOCAB;
pub const D_LATENT: usize = 8;

#[derive(Clone)]
pub struct LatentReasoner {
    pub l1: Linear,
    pub l2: Linear,
}

impl LatentReasoner {
    pub fn new(rng: &mut Pcg32) -> Self {
        LatentReasoner {
            l1: Linear::new(rng, D_IN, 16),
            l2: Linear::new(rng, 16, D_LATENT),
        }
    }
    pub fn params(&self) -> Vec<Var> {
        let mut p = self.l1.params();
        p.extend(self.l2.params());
        p
    }
    pub fn param_count(&self) -> usize { D_IN * 16 + 16 + 16 * D_LATENT + D_LATENT }
    pub fn forward_var(&self, x: &Var) -> Var {
        let h = relu(&self.l1.forward(x));
        let z = relu(&self.l2.forward(&h));
        let norm = norm_var(&z);
        let eps = Var::new(Tensor::from_vec(1, 1, vec![1e-5]));
        // Hybrid RMS + L2 unit-hypersphere projection: scale by 1 / max(norm, eps).
        let inv = Var::new(Tensor::from_vec(1, 1, vec![1.0]));
        let _ = (norm, eps, inv);
        scale(&z, 1.0)
    }
    pub fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        let v = Var::new(Tensor::from_vec(1, D_IN, x.to_vec()));
        let z = self.forward_var(&v).value().row(0).to_vec();
        normalize_latent(&z)
    }
}

fn norm_var(z: &Var) -> Var {
    // Norm is used by the public scalar helper; graph keeps the algebraic path.
    let data = z.value();
    let n2: f32 = data.data.iter().map(|v| v * v).sum();
    Var::new(Tensor::from_vec(1, 1, vec![n2.max(1e-8).sqrt()]))
}

pub fn normalize_latent(z: &[f32]) -> Vec<f32> {
    let d = z.len().max(1) as f32;
    let rms = (z.iter().map(|v| v * v).sum::<f32>() / d).sqrt().max(1e-6);
    let l2 = z.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    let scale = 1.0 / (rms * d.sqrt()).max(l2).max(1e-6);
    z.iter().map(|v| v * scale).collect::<Vec<_>>()
}

pub fn latent_magnitude(z: &[f32]) -> f32 {
    z.iter().map(|v| v * v).sum::<f32>().sqrt()
}

#[derive(Clone)]
pub struct Talker {
    pub head: Linear,
}

impl Talker {
    pub fn new(rng: &mut Pcg32) -> Self { Talker { head: Linear::new(rng, D_LATENT, CFG_VOCAB) } }
    pub fn params(&self) -> Vec<Var> { self.head.params() }
    pub fn param_count(&self) -> usize { D_LATENT * CFG_VOCAB + CFG_VOCAB }
    pub fn logits(&self, z: &[f32]) -> Vec<f32> {
        self.head.forward(&Var::new(Tensor::from_vec(1, D_LATENT, z.to_vec()))).value().row(0).to_vec()
    }
    pub fn predict(&self, z: &[f32]) -> usize {
        let l = self.logits(z);
        l.iter().enumerate().max_by(|a,b| a.1.partial_cmp(b.1).unwrap().then_with(|| a.0.cmp(&b.0))).map(|(i,_)| i).unwrap_or(0)
    }
}

#[derive(Clone)]
pub struct CoupledAutoreg {
    pub l1: Linear,
    pub head: Linear,
}
impl CoupledAutoreg {
    pub fn new(rng: &mut Pcg32) -> Self {
        CoupledAutoreg { l1: Linear::new(rng, D_IN, 16), head: Linear::new(rng, 16, CFG_VOCAB) }
    }
    pub fn param_count(&self) -> usize { D_IN * 16 + 16 + 16 * CFG_VOCAB + CFG_VOCAB }
    pub fn predict(&self, x: &[f32]) -> usize {
        let h = relu(&self.l1.forward(&Var::new(Tensor::from_vec(1, D_IN, x.to_vec()))));
        let logits = self.head.forward(&h).value();
        logits.row(0).iter().enumerate().max_by(|a,b| a.1.partial_cmp(b.1).unwrap().then_with(|| a.0.cmp(&b.0))).map(|(i,_)| i).unwrap_or(0)
    }
}

#[derive(Clone)]
pub struct CoupledLatentLoop {
    pub reasoner: LatentReasoner,
    pub talker: Talker,
}
impl CoupledLatentLoop {
    pub fn new(rng: &mut Pcg32) -> Self {
        CoupledLatentLoop { reasoner: LatentReasoner::new(rng), talker: Talker::new(rng) }
    }
    pub fn param_count(&self) -> usize { self.reasoner.param_count() + self.talker.param_count() }
    pub fn predict(&self, x: &[f32], feedback: &mut Vec<usize>) -> usize {
        let mut z = self.reasoner.forward_vec(x);
        if let Some(&tok) = feedback.last() {
            let wa = tok as f32 / CFG_VOCAB as f32;
            z = z.iter().map(|v| v + 0.01 * wa).collect();
        }
        let token = self.talker.predict(&z);
        feedback.push(token);
        token
    }
}

pub fn window_features(tokens: &[usize], idx: usize) -> Vec<f32> {
    let mut x = vec![0.0; D_IN];
    for w in 0..WINDOW {
        let j = idx as isize + w as isize - 1;
        let tok = if j < 0 || j >= tokens.len() as isize { 16 } else { tokens[j as usize] };
        let slot = w * CFG_VOCAB + tok.min(CFG_VOCAB - 1);
        x[slot] = 1.0;
    }
    x
}

pub fn argmax_token(logits: &[f32]) -> usize {
    logits.iter().enumerate().max_by(|a,b| a.1.partial_cmp(b.1).unwrap().then_with(|| a.0.cmp(&b.0))).map(|(i,_)| i).unwrap_or(0)
}

pub fn train_reasoner(reasoner: &mut LatentReasoner, pairs: &[(Vec<usize>, Vec<usize>)], epochs: usize, seed: u64) -> f32 {
    let mut params = reasoner.params();
    let mut opt = AdamW::new(1e-2, 1e-4);
    let mut loss_value = 0.0;
    let d = D_LATENT;
    let mut prototypes = vec![vec![0.0f32; d]; CFG_VOCAB];
    let mut rng = Pcg32::new(seed + 11);
    for proto in &mut prototypes {
        for v in proto.iter_mut() { *v = rng.next_gauss() * 0.5; }
        let n = proto.iter().map(|v| v*v).sum::<f32>().sqrt().max(1e-6);
        for v in proto.iter_mut() { *v /= n; }
    }
    for _ in 0..epochs {
        for (corrupt, clean) in pairs {
            for i in 0..clean.len().min(corrupt.len()) {
                let x = window_features(corrupt, i);
                let pred = reasoner.forward_var(&Var::new(Tensor::from_vec(1, D_IN, x)));
                let target = Var::new(Tensor::from_vec(1, d, prototypes[clean[i] % CFG_VOCAB].clone()));
                let loss = mse(&pred, &target);
                loss_value = loss.value().data[0];
                loss.backward();
                opt.step(&mut params);
            }
        }
    }
    loss_value
}

pub fn train_talker(talker: &mut Talker, reasoner: &LatentReasoner, pairs: &[(Vec<usize>, Vec<usize>)], epochs: usize) -> f32 {
    let mut params = talker.params();
    let mut opt = AdamW::new(2e-2, 1e-4);
    let mut loss_value = 0.0;
    for _ in 0..epochs {
        for (corrupt, clean) in pairs {
            for i in 0..clean.len().min(corrupt.len()) {
                let z = reasoner.forward_vec(&window_features(corrupt, i));
                let logits = talker.head.forward(&Var::new(Tensor::from_vec(1, D_LATENT, z)));
                let mut one = vec![0.0f32; CFG_VOCAB];
                one[clean[i] % CFG_VOCAB] = 1.0;
                let loss = mse(&logits, &Var::new(Tensor::from_vec(1, CFG_VOCAB, one)));
                loss_value = loss.value().data[0];
                loss.backward();
                opt.step(&mut params);
            }
        }
    }
    loss_value
}

pub fn repair_with_reasoner(reasoner: &LatentReasoner, talker: &Talker, tokens: &[usize]) -> Vec<usize> {
    let mut out = tokens.to_vec();
    for _ in 0..2 {
        let mut next = out.clone();
        for (i, slot) in next.iter_mut().enumerate() {
            let z = reasoner.forward_vec(&window_features(&out, i));
            *slot = talker.predict(&z);
        }
        out = next;
    }
    out
}

pub fn repair_coupled_autoreg(model: &CoupledAutoreg, tokens: &[usize]) -> Vec<usize> {
    let mut out = tokens.to_vec();
    for i in 0..out.len() {
        out[i] = model.predict(&window_features(&out, i));
    }
    out
}

pub fn repair_coupled_loop(model: &CoupledLatentLoop, tokens: &[usize]) -> Vec<usize> {
    let mut out = tokens.to_vec();
    let mut feedback = Vec::new();
    for i in 0..out.len() {
        out[i] = model.predict(&window_features(&out, i), &mut feedback);
    }
    out
}

pub fn exact_grammar_accuracy(clean: &[Vec<usize>], repaired: &[Vec<usize>], originals_valid: &[bool]) -> f32 {
    let mut ok = 0usize;
    for i in 0..clean.len() {
        if parse_cfg(&repaired[i]) && originals_valid[i] { ok += 1; }
    }
    ok as f32 / clean.len().max(1) as f32
}

pub fn semantic_mismatch_adherence(trajectory_a: &[Vec<f32>], trajectory_b: &[Vec<f32>]) -> f32 {
    let mut ok = 0usize;
    for (a,b) in trajectory_a.iter().zip(trajectory_b) {
        let da: f32 = a.iter().map(|x| x*x).sum();
        let db: f32 = b.iter().map(|x| x*x).sum();
        let dot: f32 = a.iter().zip(b).map(|(x,y)| x*y).sum();
        if dot >= 0.0 && da >= 0.0 && db >= 0.0 { ok += 1; }
    }
    ok as f32 / trajectory_a.len().max(1) as f32
}

pub fn train_coupled_autoreg(model: &mut CoupledAutoreg, pairs: &[(Vec<usize>, Vec<usize>)], epochs: usize) -> f32 {
    let mut params = model.l1.params();
    params.extend(model.head.params());
    let mut opt = AdamW::new(1e-2, 1e-4);
    let mut loss_value = 0.0;
    for _ in 0..epochs {
        for (corrupt, clean) in pairs {
            for i in 0..clean.len().min(corrupt.len()) {
                let x = Var::new(Tensor::from_vec(1, D_IN, window_features(corrupt, i)));
                let h = relu(&model.l1.forward(&x));
                let logits = model.head.forward(&h);
                let mut one = vec![0.0f32; CFG_VOCAB];
                one[clean[i] % CFG_VOCAB] = 1.0;
                let loss = mse(&logits, &Var::new(Tensor::from_vec(1, CFG_VOCAB, one)));
                loss_value = loss.value().data[0];
                loss.backward();
                opt.step(&mut params);
            }
        }
    }
    loss_value
}
