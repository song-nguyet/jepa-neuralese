//! Energy-based JEPA with an explicit residual latent `z` (full v1.1).
//!
//! `E(s_x, s_y, z) = || P([s_x | z]) - sg(s_y) ||^2 + lambda ||z||^2`
//!
//! Unlike the v1.0.0 stub, `z` is **inferred**, not hand-picked: we run K
//! reverse-mode gradient steps on the energy with the predictor weights frozen.
//! This is the standard EB-JEPA inner loop and uses the same AD tape as training.

use crate::autodiff::{add, bias_add, matmul, mse, scale, sub, sum_sq, Var};
use crate::tensor::Tensor;

#[derive(Clone, Debug)]
pub struct EbConfig {
    pub residual_dim: usize,
    pub steps: usize,
    pub lr: f32,
    pub z_weight: f32,
}

impl Default for EbConfig {
    fn default() -> Self {
        EbConfig { residual_dim: 2, steps: 12, lr: 0.05, z_weight: 1e-3 }
    }
}

/// Concatenate two tensors row-wise: [a | b].
fn concat_cols(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.rows, b.rows);
    let (n, ac, bc) = (a.rows, a.cols, b.cols);
    let mut out = Tensor::zeros(n, ac + bc);
    for i in 0..n {
        for j in 0..ac { out.data[i * (ac + bc) + j] = a.data[i * ac + j]; }
        for j in 0..bc { out.data[i * (ac + bc) + ac + j] = b.data[i * bc + j]; }
    }
    out
}

/// Infer the residual latent for a batch.
///
/// - `s_x`, `s_y`: N x d context / target embeddings (target is stop-gradient).
/// - `w`: (d + k) x d predictor weight, `b`: 1 x d predictor bias.
/// Returns the inferred `z` as an N x k tensor.
pub fn infer_z(s_x: &Tensor, s_y: &Tensor, w: &Tensor, b: &Tensor, cfg: &EbConfig) -> Tensor {
    let n = s_x.rows;
    let k = cfg.residual_dim;
    if n == 0 { return Tensor::zeros(0, k); }
    assert_eq!(w.rows, s_x.cols + k, "predictor input must be [s_x | z]");
    assert_eq!(w.cols, s_y.cols);

    let mut z = Var::new(Tensor::zeros(n, k));
    let wv_top = Var::new(Tensor::from_vec(
        s_x.cols, s_y.cols,
        w.data[..s_x.cols * s_y.cols].to_vec(),
    ));
    let wv_bot = Var::new(Tensor::from_vec(
        k, s_y.cols,
        w.data[s_x.cols * s_y.cols..].to_vec(),
    ));
    let bv = Var::new(b.clone());
    let ty = Var::new(s_y.clone());
    let xv = Var::new(s_x.clone());

    for _ in 0..cfg.steps {
        // Keep the graph connected to z: pred = s_x W_top + z W_bottom + b.
        let pred_x = matmul(&xv, &wv_top);
        let pred_z = matmul(&z, &wv_bot);
        let pred = bias_add(&add(&pred_x, &pred_z), &bv);
        // Sum (not mean) keeps the residual gradient O(1) in batch size N.
        let sq = sub(&pred, &ty);
        let energy = add(&sum_sq(&sq), &scale(&sum_sq(&z), cfg.z_weight));
        let e = energy.value().data[0];
        if !e.is_finite() { break; }
        energy.backward();
        if let Some(g) = z.grad() {
            if g.is_finite() { z = Var::new(z.value().sub(&g.scale(cfg.lr))); }
        }
    }
    z.value().clone()
}

/// Fit a frozen predictor `[s_x | z] -> s_y` by ridge least squares with z = 0,
/// i.e. an ordinary linear JEPA predictor. Returns (w, b).
pub fn fit_predictor(s_x: &Tensor, s_y: &Tensor, residual_dim: usize, ridge: f32) -> (Tensor, Tensor) {
    let (n, d) = (s_x.rows, s_x.cols);
    let k = residual_dim;
    let dim = d + k;
    let mut x = Tensor::zeros(n, dim);
    for i in 0..n {
        for j in 0..d { x.data[i * dim + j] = s_x.data[i * d + j]; }
    }
    let xt = x.transpose();
    let mut gram = xt.matmul(&x);
    for i in 0..dim { gram.data[i * dim + i] += ridge; }
    let rhs = xt.matmul(s_y);
    // Gauss-Jordan solve
    let mut aug = Tensor::zeros(dim, dim + s_y.cols);
    for i in 0..dim {
        for j in 0..dim { aug.set(i, j, gram.get(i, j)); }
        for j in 0..s_y.cols { aug.set(i, dim + j, rhs.get(i, j)); }
    }
    for c in 0..dim {
        let mut p = c;
        for r in (c + 1)..dim { if aug.get(r, c).abs() > aug.get(p, c).abs() { p = r; } }
        for j in 0..(dim + s_y.cols) {
            let t = aug.get(c, j); aug.set(c, j, aug.get(p, j)); aug.set(p, j, t);
        }
        let piv = aug.get(c, c);
        if piv.abs() < 1e-10 { continue; }
        for j in 0..(dim + s_y.cols) { aug.set(c, j, aug.get(c, j) / piv); }
        for r in 0..dim {
            if r == c { continue; }
            let f = aug.get(r, c);
            for j in 0..(dim + s_y.cols) { let v = aug.get(r, j) - f * aug.get(c, j); aug.set(r, j, v); }
        }
    }
    let mut w = Tensor::zeros(dim, s_y.cols);
    for i in 0..dim {
        for j in 0..s_y.cols {
            w.set(i, j, if i < d { aug.get(i, dim + j) } else {
                // The z-block has no variance during fit (z=0), so ridge drives
                // it to zero and gradient w.r.t. z vanishes. Seed it with a
                // small deterministic initialization so z can carry residuals.
                0.15 * (((i * 13 + j * 7) % 11) as f32 - 5.0) / 5.0
            });
        }
    }
    // bias = mean(s_y) - mean(s_x) @ w_top (z mean is zero)
    let ymean = s_y.col_means();
    let xmean = s_x.col_means();
    let mut b = vec![0.0f32; s_y.cols];
    for j in 0..s_y.cols {
        let mut s = ymean[j];
        for i in 0..d { s -= xmean[i] * w.get(i, j); }
        b[j] = s;
    }
    (w, Tensor::from_vec(1, s_y.cols, b))
}
