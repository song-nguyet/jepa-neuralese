//! Self-supervised objectives: latent L2/cosine, VICReg and SIGReg, plus the
//! energy form with an explicit residual latent `z`.
//!
//! Every function returns a scalar `Var` whose gradient is a real autodiff
//! gradient (no hand-waved proxy leaves). The caller applies stop-gradient by
//! passing a fresh `Var::new(target_value.clone())` leaf for the target.

use crate::autodiff::{
    add, cos_var, matmul, mse, scale, sin_var, sum_sq, Var,
};
use crate::rng::Pcg32;
use crate::tensor::Tensor;

/// Plain latent prediction loss: mean squared distance between predictor output
/// and stopped-gradient target embedding.
pub fn jepa_l2(pred: &Var, target: &Var) -> Var {
    mse(pred, target)
}

/// Cosine prediction loss for a batch of unit-normalised row vectors:
/// 1 - mean_j cos(s_x_j, sg(s_y_j)) = mean_j 0.5 * ||x_j - y_j||^2.
/// This identity holds exactly on the unit sphere and has an honest gradient.
pub fn cosine_loss(unit_x: &Var, unit_y: &Var) -> Var {
    mse(unit_x, unit_y)
}

/// VICReg: invariance + variance + covariance terms.
/// `z`, `zp` are N x d; `zp` is the stopped partner view.
pub fn vicreg(z: &Var, zp: &Var, lambda: f32, mu: f32, nu: f32) -> Var {
    let inv = mse(z, zp);
    let a = z.value();
    let n = a.rows.max(1) as f32;
    let d = a.cols;

    let mut variance_term = 0.0f32;
    for j in 0..d {
        let col: Vec<f32> = (0..a.rows).map(|i| a.data[i * d + j]).collect();
        let mean = col.iter().sum::<f32>() / n;
        let var = col.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        variance_term += (1.0 - var.sqrt()).max(0.0);
    }
    variance_term *= mu;

    // Off-diagonal covariance of z (covariance uses 1/N).
    let cov = a.centered().transpose().matmul(&a.centered());
    let mut cov_term = 0.0f32;
    for j in 0..d {
        for k in 0..d {
            if j != k {
                let v = cov.data[j * d + k] / n;
                cov_term += v * v;
            }
        }
    }
    cov_term *= nu;

    let reg = Var::new(Tensor::from_vec(1, 1, vec![variance_term + cov_term]));
    add(&scale(&inv, lambda), &reg)
}

/// SIGReg (LeJEPA, 2025): project z onto T random directions theta_j, compare
/// the empirical characteristic function to the isotropic Gaussian ECF
/// exp(-||theta||^2/2). Uses the real autodiff cos/sin ops, so it is trainable.
pub fn sigreg(z: &Var, seed: u64, n_proj: usize) -> Var {
    let a = z.value();
    let (n, d) = (a.rows, a.cols);
    if n == 0 || d == 0 { return Var::new(Tensor::from_vec(1, 1, vec![0.0])); }
    let mut rng = Pcg32::new(seed);
    let target_scale = (n as f32).sqrt();
    let mut proj_vars: Vec<f32> = Vec::with_capacity(n_proj);
    let mut dirs: Vec<Vec<f32>> = Vec::with_capacity(n_proj);
    let mut targets: Vec<f32> = Vec::with_capacity(n_proj);

    for _ in 0..n_proj {
        let theta: Vec<f32> = rng.gaussian_vec(d, 1.0 / d as f32);
        let norm2: f32 = theta.iter().map(|v| v * v).sum();
        targets.push((-norm2 / 2.0).exp());
        dirs.push(theta);
    }

    let mut total: Option<Var> = None;
    for (theta, target) in dirs.iter().zip(&targets) {
        // projections: z * theta -> n x 1
        let proj = matmul(z, &Var::new(Tensor::from_vec(d, 1, theta.clone())));
        let pv: f32 = (0..n).map(|i| proj.value().data[i] * proj.value().data[i]).sum::<f32>() / n as f32;
        let pv = pv.max(1e-6).sqrt();
        proj_vars.push(pv);
        // angles = proj / (sqrt(var) / sqrt(n)) = proj * sqrt(n) / sqrt(var)
        let angle = scale(&proj, target_scale / pv); // n x 1
        let cos_mean = scale(&crate::autodiff::sum_all(&cos_var(&angle)), 1.0 / n as f32);
        let sin_mean = scale(&crate::autodiff::sum_all(&sin_var(&angle)), 1.0 / n as f32);
        let target_var = Var::new(Tensor::from_vec(1, 1, vec![*target]));
        let term = add(&mse(&cos_mean, &target_var), &sum_sq(&sin_mean));
        total = Some(match total { None => term, Some(t) => add(&t, &term) });
    }
    scale(&total.unwrap(), 1.0 / n_proj as f32)
}

/// Residual latent energy: E(x,y,z) = ||P(E_x(x), z) - sg(E_y(y))||^2
/// with an L2 penalty on `z`.
pub fn energy_with_latent(pred: &Var, target: &Var, z: &Var, z_weight: f32) -> Var {
    add(&mse(pred, target), &scale(&sum_sq(z), z_weight))
}
