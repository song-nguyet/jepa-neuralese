//! TD trainer for the SJ-6 energy head with HER goal relabeling and
//! expectile TD loss (plus optional pairwise ranking loss).

use jepa_core::autodiff::{add, expectile_td, relu, scale, sub, Var};
use jepa_core::optim::AdamW;
use jepa_core::rng::Pcg32;
use jepa_core::tensor::Tensor;

use crate::energy_head::{td_features, TdEnergyHead};
use crate::models::{lift, LiftedModel};

#[derive(Clone, Debug)]
pub struct TdConfig {
    pub gamma: f32,
    pub kappa: f32,
    pub lr: f32,
    pub steps: usize,
    pub batch: usize,
    pub tau: f32,
    pub sync_every: usize,
    pub rank_margin: f32,
    pub use_rank: bool,
    pub hindsight_deltas: Vec<usize>,
}

impl Default for TdConfig {
    fn default() -> Self {
        TdConfig {
            gamma: 0.98,
            kappa: 0.75,
            lr: 1e-2,
            steps: 60,
            batch: 32,
            tau: 0.01,
            sync_every: 25,
            rank_margin: 0.5,
            use_rank: false,
            hindsight_deltas: vec![1, 2, 4, 8],
        }
    }
}

#[derive(Clone)]
pub struct TdSample {
    pub z: Vec<f32>,
    pub next_z: Vec<f32>,
    pub z_g: Vec<f32>,
    pub done: bool,
}

#[derive(Clone)]
pub struct RankPair {
    pub z_far: Vec<f32>,
    pub z_near: Vec<f32>,
    pub z_g: Vec<f32>,
}

pub struct TrainedEnergy {
    pub head: TdEnergyHead,
    pub bellman_residual: f32,
    pub rank_loss: f32,
}

fn lift_vec(obs: &[f32]) -> Vec<f32> {
    assert!(obs.len() >= 3, "EDMD lift requires [sin,cos,omega]; got {}", obs.len());
    lift(&Tensor::from_vec(1, 3, obs[..3].to_vec())).row(0).to_vec()
}

fn obs_goal_dist(obs: &[f32], goal: &[f32]) -> f32 {
    if obs.len() >= 3 && goal.len() >= 3 {
        let d0 = obs[0] - goal[0];
        let d1 = obs[1] - goal[1];
        let d2 = obs[2] - goal[2];
        d0 * d0 + d1 * d1 + 0.1 * d2 * d2
    } else {
        obs.iter().zip(goal).map(|(a, b)| (a - b) * (a - b)).sum()
    }
}

fn sq_dist(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Build HER-augmented replay samples and ranking pairs from transitions.
pub fn build_replay(
    transitions: &[(Vec<f32>, f32, Vec<f32>)],
    lifted: &LiftedModel,
    goal_obs: &[f32],
    cfg: &TdConfig,
) -> (Vec<TdSample>, Vec<RankPair>) {
    assert_eq!(lifted.dim, 10, "TD energy head expects frozen EDMD lifted dim 10");
    let n = transitions.len();
    if n == 0 { return (Vec::new(), Vec::new()); }
    let z: Vec<Vec<f32>> = transitions.iter().map(|(o, _, _)| lift_vec(o)).collect();
    let zn: Vec<Vec<f32>> = transitions.iter().map(|(_, _, no)| lift_vec(no)).collect();
    let zg_true = lift_vec(goal_obs);
    let mut samples = Vec::with_capacity(n * (1 + cfg.hindsight_deltas.len()));
    for t in 0..n {
        let done_true = obs_goal_dist(&transitions[t].2, goal_obs) < 0.2;
        samples.push(TdSample { z: z[t].clone(), next_z: zn[t].clone(), z_g: zg_true.clone(), done: done_true });
        for &delta in &cfg.hindsight_deltas {
            let j = t + delta;
            if j < n {
                let zg = z[j].clone();
                let done = sq_dist(&zn[t], &zg) < 0.02;
                samples.push(TdSample { z: z[t].clone(), next_z: zn[t].clone(), z_g: zg, done });
            }
        }
    }
    let mut pairs = Vec::new();
    for t in 0..n {
        let mut push_pair = |zg: Vec<f32>| {
            let d_t = sq_dist(&z[t], &zg);
            let d_n = sq_dist(&zn[t], &zg);
            if d_n < d_t {
                pairs.push(RankPair { z_far: z[t].clone(), z_near: zn[t].clone(), z_g: zg });
            }
        };
        push_pair(zg_true.clone());
        for &delta in &cfg.hindsight_deltas {
            let j = t + delta;
            if j < n { push_pair(z[j].clone()); }
        }
    }
    (samples, pairs)
}

fn rows_tensor(rows: &[Vec<f32>], d: usize) -> Tensor {
    let mut v = Vec::with_capacity(rows.len() * d);
    for r in rows { v.extend_from_slice(&r[..d]); }
    Tensor::from_vec(rows.len(), d, v)
}

fn sample_batch(samples: &[TdSample], idx: &[usize], d: usize) -> (Tensor, Tensor, Tensor, Vec<f32>) {
    let z: Vec<Vec<f32>> = idx.iter().map(|&i| samples[i].z.clone()).collect();
    let zn: Vec<Vec<f32>> = idx.iter().map(|&i| samples[i].next_z.clone()).collect();
    let zg: Vec<Vec<f32>> = idx.iter().map(|&i| samples[i].z_g.clone()).collect();
    let done: Vec<f32> = idx.iter().map(|&i| if samples[i].done { 1.0 } else { 0.0 }).collect();
    (rows_tensor(&z, d), rows_tensor(&zn, d), rows_tensor(&zg, d), done)
}

/// Train a TD energy head on frozen EDMD-lifted transitions.
pub fn train_td_head(
    transitions: &[(Vec<f32>, f32, Vec<f32>)],
    lifted: &LiftedModel,
    goal_obs: &[f32],
    seed: u64,
    cfg: &TdConfig,
) -> TrainedEnergy {
    let (samples, pairs) = build_replay(transitions, lifted, goal_obs, cfg);
    let d = lifted.dim;
    let mut head = TdEnergyHead::new(d, seed + 9000);
    let mut opt = AdamW::new(cfg.lr, 1e-4);
    let mut params = head.online_params();
    let mut rng = Pcg32::new(seed + 9100);
    if samples.is_empty() {
        return TrainedEnergy { head, bellman_residual: 0.0, rank_loss: 0.0 };
    }
    for step in 0..cfg.steps {
        let b = cfg.batch.min(samples.len()).max(1);
        let mut idx = Vec::with_capacity(b);
        for _ in 0..b { idx.push(rng.below(samples.len())); }
        let (zb, znb, zgb, done) = sample_batch(&samples, &idx, d);
        let ft_next = head.target_energy_batch(&znb, &zgb); // F_target >= 0
        let ys: Vec<f32> = (0..b).map(|i| {
            if done[i] > 0.5 { 0.0 } else { -1.0 - cfg.gamma * ft_next.data[i] }
        }).collect();
        let target = Var::new(Tensor::from_vec(b, 1, ys));
        let v = head.value_var(&zb, &zgb);
        let mut loss = expectile_td(&v, &target, cfg.kappa);
        if cfg.use_rank && !pairs.is_empty() {
            let m = 4usize.min(pairs.len());
            for _ in 0..m {
                let p = &pairs[rng.below(pairs.len())];
                let zn = Tensor::from_vec(1, d, p.z_near.clone());
                let zf = Tensor::from_vec(1, d, p.z_far.clone());
                let zg = Tensor::from_vec(1, d, p.z_g.clone());
                let f_near = head.energy_var(&zn, &zg);
                let f_far = head.energy_var(&zf, &zg);
                let margin = Var::new(Tensor::from_vec(1, 1, vec![cfg.rank_margin]));
                let hinge = relu(&add(&sub(&f_near, &f_far), &margin));
                loss = add(&loss, &scale(&hinge, 1.0 / m as f32));
            }
        }
        loss.backward();
        opt.step(&mut params);
        if cfg.tau > 0.0 {
            head.polyak_update(cfg.tau);
        } else if cfg.sync_every > 0 && (step + 1) % cfg.sync_every == 0 {
            head.hard_sync();
        }
    }
    // Final Bellman residual E|y - V_online(z,zg)|.
    let mut residual = 0.0f32;
    for s in &samples {
        let zn = Tensor::from_vec(1, d, s.next_z.clone());
        let zg = Tensor::from_vec(1, d, s.z_g.clone());
        let y = if s.done { 0.0 } else { -1.0 - cfg.gamma * head.target_energy_tensor(&zn, &zg) };
        let z = Tensor::from_vec(1, d, s.z.clone());
        let v = -head.energy_tensor(&z, &zg);
        residual += (y - v).abs();
    }
    residual /= samples.len() as f32;
    let mut rank_loss = 0.0f32;
    if !pairs.is_empty() {
        for p in &pairs {
            let zn = Tensor::from_vec(1, d, p.z_near.clone());
            let zf = Tensor::from_vec(1, d, p.z_far.clone());
            let zg = Tensor::from_vec(1, d, p.z_g.clone());
            let f_near = head.energy_tensor(&zn, &zg);
            let f_far = head.energy_tensor(&zf, &zg);
            rank_loss += (cfg.rank_margin + f_near - f_far).max(0.0);
        }
        rank_loss /= pairs.len() as f32;
    }
    let _ = td_features;
    TrainedEnergy { head, bellman_residual: residual, rank_loss }
}

/// Frozen EDMD latent model operating directly on lifted z in R^10.
pub struct EdmdLatentModel {
    pub w: Tensor,
}

impl EdmdLatentModel {
    pub fn from_lifted(m: &LiftedModel) -> Self { EdmdLatentModel { w: m.w.clone() } }
}

impl crate::models::Model for EdmdLatentModel {
    fn predict(&self, obs: &Tensor, action: f32) -> Tensor {
        let r = obs.row(0);
        let mut x = r.to_vec();
        x.push(action);
        Tensor::from_vec(1, x.len(), x).matmul(&self.w)
    }
}
