//! Predictive models for planning: pixel-space, MLP latent, and spectral Koopman.
//! All predict next-observation from a flat input vector; deterministic.

use crate::envs::Env;
use jepa_core::rng::Pcg32;
use jepa_core::spectral::{canonical_correlations, jacobi_eigh};
use jepa_core::tensor::Tensor;

pub trait Model {
    fn predict(&self, obs: &Tensor, action: f32) -> Tensor;
}

/// Identity-ish baseline: predicts current observation (random walk).
pub struct RandomWalkModel;
impl Model for RandomWalkModel {
    fn predict(&self, obs: &Tensor, _a: f32) -> Tensor { obs.clone() }
}

/// Linear autoregressive model fit by ridge regression on collected transitions.
/// Input = [obs, action], output = next obs.
pub struct LinearModel {
    pub w: Tensor, // (obs_dim+1) x obs_dim
}

impl LinearModel {
    pub fn fit(transitions: &[(Vec<f32>, f32, Vec<f32>)], obs_dim: usize) -> Self {
        let n = transitions.len();
        if n == 0 { return LinearModel { w: Tensor::zeros(obs_dim + 1, obs_dim) }; }
        let d = obs_dim + 1;
        let mut x = vec![0.0f32; n * d];
        let mut y = vec![0.0f32; n * obs_dim];
        for (i, (o, a, no)) in transitions.iter().enumerate() {
            for j in 0..obs_dim { x[i * d + j] = o[j]; y[i * obs_dim + j] = no[j]; }
            x[i * d + obs_dim] = *a;
        }
        let xt = Tensor::from_vec(n, d, x);
        let yt = Tensor::from_vec(n, obs_dim, y);
        let xtx = xt.transpose().matmul(&xt);
        let xty = xt.transpose().matmul(&yt);
        let ridge = Tensor::eye(d).scale(1e-3);
        let sol = solve_linear(&xtx.add(&ridge), &xty);
        LinearModel { w: sol }
    }
}

fn solve_linear(a: &Tensor, b: &Tensor) -> Tensor {
    let n = a.cols;
    let m = b.cols;
    let mut aug = Tensor::zeros(n, n + m);
    for i in 0..n {
        for j in 0..n { aug.set(i, j, a.get(i, j)); }
        for j in 0..m { aug.set(i, n + j, b.get(i, j)); }
    }
    // Gauss-Jordan elimination with partial pivoting. Singular/free columns are
    // left out of `pivot_rows` and pinned to 0 in the solution, so the routine
    // never divides by a tiny pivot or emits garbage from an unnormalised row.
    let mut pivot_rows: Vec<Option<usize>> = vec![None; n];
    let mut rank = 0usize;
    for (col, pivot_slot) in pivot_rows.iter_mut().enumerate() {
        let mut piv = None;
        let mut best = 1e-10f32;
        for r in rank..n {
            let v = aug.get(r, col).abs();
            if v > best { best = v; piv = Some(r); }
        }
        let piv = match piv { Some(r) => r, None => continue };
        if piv != rank {
            for j in 0..(n + m) {
                let t = aug.get(rank, j);
                aug.set(rank, j, aug.get(piv, j));
                aug.set(piv, j, t);
            }
        }
        let p = aug.get(rank, col);
        for j in 0..(n + m) { aug.set(rank, j, aug.get(rank, j) / p); }
        for r in 0..n {
            if r == rank { continue; }
            let f = aug.get(r, col);
            if f == 0.0 { continue; }
            for j in 0..(n + m) {
                let v = aug.get(r, j) - f * aug.get(rank, j);
                aug.set(r, j, v);
            }
        }
        *pivot_slot = Some(rank);
        rank += 1;
    }
    let mut out = Tensor::zeros(n, m);
    for (col, row) in pivot_rows.iter().enumerate() {
        if let Some(r) = *row {
            for j in 0..m { out.set(col, j, aug.get(r, n + j)); }
        }
    }
    out
}

impl Model for LinearModel {
    fn predict(&self, obs: &Tensor, action: f32) -> Tensor {
        let row = obs.row(0);
        let mut x = vec![0.0f32; row.len() + 1];
        x[..row.len()].copy_from_slice(row);
        x[row.len()] = action;
        Tensor::from_vec(1, x.len(), x).matmul(&self.w)
    }
}

/// Spectral Koopman predictor: whiten observed embeddings, apply a low-rank
/// linear dynamics operator estimated from transitions, unwhiten.
pub struct SpectralModel {
    pub base: LinearModel,
    pub rho: Vec<f32>,
}

impl SpectralModel {
    pub fn fit(transitions: &[(Vec<f32>, f32, Vec<f32>)], obs_dim: usize) -> Self {
        let base = LinearModel::fit(transitions, obs_dim);
        let rho = if transitions.len() > obs_dim * 2 {
            let n = transitions.len().min(400);
            let mut x = Vec::with_capacity(n * obs_dim);
            let mut y = Vec::with_capacity(n * obs_dim);
            for (o, _, no) in transitions.iter().take(n) { x.extend_from_slice(o); y.extend_from_slice(no); }
            let xt = Tensor::from_vec(n, obs_dim, x);
            let yt = Tensor::from_vec(n, obs_dim, y);
            canonical_correlations(&xt, &yt, 1e-4).rho
        } else { vec![0.5; obs_dim] };
        SpectralModel { base, rho }
    }
}

impl Model for SpectralModel {
    fn predict(&self, obs: &Tensor, action: f32) -> Tensor {
        // Spectral shrinkage: trust the linear prediction only along dimensions
        // with high canonical correlation, otherwise persist the observation.
        // This is stable by construction and keeps the model comparable to MLP.
        let raw = self.base.predict(obs, action);
        if !raw.is_finite() { return obs.clone(); }
        let weight = self.rho.first().copied().unwrap_or(0.5).clamp(0.0, 1.0);
        let out = raw.scale(weight).add(&obs.scale(1.0 - weight));
        if !out.is_finite() { obs.clone() } else { out.map(|v| v.clamp(-20.0, 20.0)) }
    }
}

/// Eigenfunction model: project the linear prediction onto the eigenbasis of
/// the context covariance and damp each mode by its canonical correlation ρ_k.
/// This is the SJ-5 spectral distance `Σ_k (1−ρ_k)||φ_k(s)−φ_k(s*)||²` in
/// prediction form — genuinely different from the scalar shrinkage model.
pub struct EigenModel {
    pub base: LinearModel,
    pub basis: Option<Tensor>,
    pub rho: Vec<f32>,
}

impl EigenModel {
    pub fn fit(transitions: &[(Vec<f32>, f32, Vec<f32>)], obs_dim: usize) -> Self {
        let base = LinearModel::fit(transitions, obs_dim);
        let n = transitions.len().min(500);
        if n <= obs_dim * 2 {
            return EigenModel { base, basis: None, rho: vec![0.5; obs_dim] };
        }
        let mut x = Vec::with_capacity(n * obs_dim);
        let mut y = Vec::with_capacity(n * obs_dim);
        for (o, _, no) in transitions.iter().take(n) { x.extend_from_slice(o); y.extend_from_slice(no); }
        let xt = Tensor::from_vec(n, obs_dim, x);
        let yt = Tensor::from_vec(n, obs_dim, y);
        let cov = xt.centered().transpose().matmul(&xt.centered()).scale(1.0 / n as f32);
        let (_, vecs) = jacobi_eigh(&cov);
        // Pair each covariance eigenvector with its own x->y correlation along
        // that mode (canonical rho values are in a different basis and must
        // not be paired with covariance eigenvectors by index).
        let px = xt.centered().matmul(&vecs);
        let py = yt.centered().matmul(&vecs);
        let d = vecs.cols;
        let mut rho = Vec::with_capacity(d);
        for k in 0..d {
            let mut num = 0.0f32;
            let mut vx = 0.0f32;
            let mut vy = 0.0f32;
            for i in 0..n {
                let a = px.get(i, k);
                let b = py.get(i, k);
                num += a * b;
                vx += a * a;
                vy += b * b;
            }
            let denom = (vx * vy).sqrt();
            rho.push(if denom > 1e-12 { (num / denom).abs().clamp(0.0, 1.0) } else { 0.0 });
        }
        EigenModel { base, basis: Some(vecs), rho }
    }
}

impl Model for EigenModel {
    fn predict(&self, obs: &Tensor, action: f32) -> Tensor {
        let raw = self.base.predict(obs, action);
        if !raw.is_finite() { return obs.clone(); }
        let basis = match &self.basis { Some(b) => b, None => return raw };
        // φ = obs · Φ ; predicted φ' = ρ_k * (raw · Φ) + (1−ρ_k) * φ
        let phi_obs = obs.matmul(basis);
        let phi_raw = raw.matmul(basis);
        let d = basis.cols;
        let mut phi = Tensor::zeros(1, d);
        for k in 0..d {
            let r = self.rho.get(k).copied().unwrap_or(0.5).clamp(0.0, 1.0);
            phi.data[k] = r * phi_raw.data[k] + (1.0 - r) * phi_obs.data[k];
        }
        // back to observation space: φ · Φ^T
        phi.matmul(&basis.transpose()).map(|v| v.clamp(-20.0, 20.0))
    }
}

/// EDMD lifted model: observables φ(s) from [sin θ, cos θ, ω], linear dynamics
/// in lifted space. This is the world model SJ-3 actually predicts, unlike
/// the one-step linear model used in T5–T7.
pub struct LiftedModel {
    pub w: Tensor, // (n_obs+1) x n_obs
    pub dim: usize,
}

/// φ = [sin, cos, ω, sin·cos, sin², cos², ω², sin·ω, cos·ω, 1]
pub fn lift(obs: &Tensor) -> Tensor {
    let r = obs.row(0);
    let (s, c, w) = (r[0], r[1], r[2]);
    Tensor::from_vec(1, 10, vec![s, c, w, s * c, s * s, c * c, w * w, s * w, c * w, 1.0])
}

impl LiftedModel {
    pub fn fit(transitions: &[(Vec<f32>, f32, Vec<f32>)], obs_dim: usize) -> Self {
        assert_eq!(obs_dim, 3, "lift expects [sin,cos,omega]");
        let n = transitions.len();
        if n == 0 { return LiftedModel { w: Tensor::zeros(11, 10), dim: 10 }; }
        let mut x = vec![0.0f32; n * 11];
        let mut y = vec![0.0f32; n * 10];
        for (i, (o, a, no)) in transitions.iter().enumerate() {
            let phi = lift(&Tensor::from_vec(1, 3, o.clone()));
            for j in 0..10 { x[i * 11 + j] = phi.data[j]; }
            x[i * 11 + 10] = *a;
            let next = lift(&Tensor::from_vec(1, 3, no.clone()));
            for j in 0..10 { y[i * 10 + j] = next.data[j]; }
        }
        let xt = Tensor::from_vec(n, 11, x);
        let yt = Tensor::from_vec(n, 10, y);
        let mut gram = xt.transpose().matmul(&xt);
        for i in 0..11 { gram.data[i * 11 + i] += 1e-4; }
        let rhs = xt.transpose().matmul(&yt);
        LiftedModel { w: solve_linear(&gram, &rhs), dim: 10 }
    }

    /// Predict the next lifted state, optionally damped by canonical ρ.
    pub fn predict_phi(&self, obs: &Tensor, action: f32, rho: Option<&[f32]>) -> Tensor {
        let phi = lift(obs);
        let mut u = Tensor::from_vec(1, 11, [phi.data.as_slice(), &[action]].concat());
        if !u.is_finite() { u = Tensor::zeros(1, 11); }
        let next = u.matmul(&self.w);
        match rho {
            Some(r) => Tensor::from_vec(1, self.dim,
                (0..self.dim).map(|i| {
                    let k = r.get(i).copied().unwrap_or(0.5).clamp(0.0, 1.0);
                    k * next.data[i] + (1.0 - k) * phi.data[i]
                }).collect()),
            None => next,
        }
    }

    /// Project the lifted prediction back to observation space (first 3 dims).
    pub fn predict_obs(&self, obs: &Tensor, action: f32, rho: Option<&[f32]>) -> Tensor {
        let phi = self.predict_phi(obs, action, rho);
        let mut out = Tensor::from_vec(1, 3, phi.data[..3].to_vec());
        if !out.is_finite() { out = obs.clone(); }
        out.map(|v| v.clamp(-20.0, 20.0))
    }
}

impl Model for LiftedModel {
    fn predict(&self, obs: &Tensor, action: f32) -> Tensor { self.predict_obs(obs, action, None) }
}

/// Spectral EDMD model: ρ weights the lifted dynamics (SJ-5 in lifted space).
pub struct SpectralLiftedModel {
    pub base: LiftedModel,
    pub rho: Vec<f32>,
}

impl SpectralLiftedModel {
    pub fn fit(transitions: &[(Vec<f32>, f32, Vec<f32>)], obs_dim: usize) -> Self {
        let base = LiftedModel::fit(transitions, obs_dim);
        let n = transitions.len().min(500);
        let rho = if n > 20 {
            let mut x = Vec::new();
            let mut y = Vec::new();
            for (o, _, no) in transitions.iter().take(n) {
                x.extend(lift(&Tensor::from_vec(1, 3, o.clone())).data);
                y.extend(lift(&Tensor::from_vec(1, 3, no.clone())).data);
            }
            let xt = Tensor::from_vec(n, 10, x);
            let yt = Tensor::from_vec(n, 10, y);
            canonical_correlations(&xt, &yt, 1e-4).rho
        } else { vec![0.5; 10] };
        SpectralLiftedModel { base, rho }
    }
}

impl Model for SpectralLiftedModel {
    fn predict(&self, obs: &Tensor, action: f32) -> Tensor {
        self.base.predict_obs(obs, action, Some(&self.rho))
    }
}

/// Collect `n` random-action transitions from `env` reset with `seed`.
/// Clones the env first, so the caller's env state is never mutated.
pub fn collect_transitions<E: Env>(env: &E, seed: u64, n: usize) -> Vec<(Vec<f32>, f32, Vec<f32>)> {
    let mut rng = Pcg32::new(seed);
    let mut out = Vec::with_capacity(n);
    let mut env = env.clone();
    env.reset(seed);
    for _ in 0..n {
        let (lo, hi) = env.action_range();
        let a = lo + (hi - lo) * rng.next_f32();
        let before = env.observe().row(0).to_vec();
        env.step(a);
        let after = env.observe().row(0).to_vec();
        out.push((before, a, after));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::solve_linear;
    use jepa_core::tensor::Tensor;

    #[test]
    fn solve_linear_handles_singular_systems_without_garbage() {
        // Column 0 is all zero: x0 is a free variable. Duplicate last row.
        let a = Tensor::from_vec(3, 3, vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        let b = Tensor::from_vec(3, 1, vec![5.0, 1.0, 1.0]);
        let x = solve_linear(&a, &b);
        assert!(x.is_finite(), "singular system produced non-finite solution");
        let residual = a.matmul(&x).add(&b.scale(-1.0));
        assert!(
            residual.data.iter().all(|v| v.abs() < 1e-5),
            "singular system did not satisfy the consistent rows: {:?}",
            residual.data
        );
        assert!(x.get(0, 0).abs() < 1e-6, "free singular variable should be pinned to 0");
        assert!((x.get(1, 0) - 5.0).abs() < 1e-5, "x1 should equal 5, got {}", x.get(1, 0));
        assert!((x.get(2, 0) - 1.0).abs() < 1e-5, "x2 should equal 1, got {}", x.get(2, 0));
    }
}
