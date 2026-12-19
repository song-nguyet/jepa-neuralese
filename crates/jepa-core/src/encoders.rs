//! Pocket encoders: MLP and a 2-layer ViT-lite over 4x4 patches.
//!
//! Kept deliberately small so training runs on a phone CPU. The encoder is a
//! pure function of `Var`s, so it participates in the autodiff graph.

use crate::autodiff::{add, layernorm_row, matmul, softmax_row, transpose, scale, Var};
use crate::layers::{Linear, MlpBlock};
use crate::rng::Pcg32;

/// Flattened MLP encoder: input rows x in_dim -> rows x out_dim.
pub struct MlpEncoder {
    pub blocks: Vec<MlpBlock>,
    pub head: Linear,
}

impl MlpEncoder {
    pub fn new(rng: &mut Pcg32, in_dim: usize, hidden: usize, out_dim: usize, depth: usize) -> Self {
        let mut blocks = Vec::new();
        let mut dim = in_dim;
        for _ in 0..depth {
            blocks.push(MlpBlock::new(rng, dim, hidden, dim));
        }
        MlpEncoder { blocks, head: Linear::new(rng, dim, out_dim) }
    }

    pub fn forward(&self, x: &Var) -> Var {
        let mut h = x.clone();
        for b in &self.blocks { h = add(&h, &b.forward(&h)); }
        self.head.forward(&layernorm_row(&h, 1e-5))
    }

    pub fn params(&self) -> Vec<Var> {
        let mut p = Vec::new();
        for b in &self.blocks { p.extend(b.params()); }
        p.extend(self.head.params());
        p
    }
}

/// Single scaled dot-product attention head over a sequence of patch tokens.
fn attention_head(q: &Linear, k: &Linear, v: &Linear, tokens: &Var, scale_f: f32) -> Var {
    let qs = q.forward(tokens);
    let ks = k.forward(tokens);
    let vs = v.forward(tokens);
    let scores = scale(&matmul(&qs, &transpose(&ks)), scale_f);
    let probs = softmax_row(&scores);
    matmul(&probs, &vs)
}

/// ViT-lite: patch tokens (each a Var row) -> sequence -> mask-mean-pool -> embed.
/// `patches`: (n_tokens x patch_dim). `mask`: per-token context flags.
pub struct VitLite {
    pub proj: Linear,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub out: Linear,
    pub pos: Var,
    pub d: usize,
}

impl VitLite {
    pub fn new(rng: &mut Pcg32, patch_dim: usize, d: usize, seq_len: usize) -> Self {
        VitLite {
            proj: Linear::new(rng, patch_dim, d),
            q: Linear::new(rng, d, d),
            k: Linear::new(rng, d, d),
            v: Linear::new(rng, d, d),
            out: Linear::new(rng, d, d),
            pos: Var::leaf(rng, seq_len, d, 0.02),
            d,
        }
    }

    /// Returns (1 x d) embedding pooled over context tokens only.
    pub fn forward_patches(&self, patches: &Var, mask: &[bool]) -> Var {
        assert_eq!(mask.len(), patches.shape().0);
        let tokens = add(&self.proj.forward(patches), &self.pos);
        let att = attention_head(&self.q, &self.k, &self.v, &layernorm_row(&tokens, 1e-5), (self.d as f32).sqrt().recip());
        let h = add(&tokens, &self.out.forward(&att));
        let count = mask.iter().filter(|b| **b).count().max(1) as f32;
        // Zero invalid rows through a fixed mask matrix (no manual value surgery).
        let mut w = vec![0.0f32; mask.len() * 1];
        for (i, m) in mask.iter().enumerate() { w[i] = if *m { 1.0 } else { 0.0 }; }
        let mask_var = Var::new(crate::tensor::Tensor::from_vec(mask.len(), 1, w));
        // (n x 1)^T (n x d) -> (1 x d), scaled by 1/count
        let pooled = scale(&matmul(&transpose(&mask_var), &h), 1.0 / count);
        self.out.forward(&layernorm_row(&pooled, 1e-5))
    }

    pub fn params(&self) -> Vec<Var> {
        let mut p = Vec::new();
        for l in [&self.proj, &self.q, &self.k, &self.v, &self.out] { p.extend(l.params()); }
        p.push(self.pos.clone());
        p
    }
}
