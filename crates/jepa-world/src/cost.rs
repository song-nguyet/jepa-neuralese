//! Rollout cost functions and a cost-generic CEM planner for SJ-6.

use crate::energy_head::TdEnergyHead;
use crate::envs::Env;
use crate::models::{lift, Model};
use crate::planner::{reaches_goal, PlanResult};
use jepa_core::rng::Pcg32;
use jepa_core::tensor::Tensor;

/// Cost accumulated along a predicted rollout relative to a goal.
pub trait RolloutCost {
    /// Per-step cost of a predicted observation given the raw environment goal.
    fn cost(&self, obs: &Tensor, goal: &[f32]) -> f32;
}

/// Uniform Euclidean squared distance in observation space.
#[derive(Clone)]
pub struct L2GoalCost {
    pub weights: Vec<f32>,
}

impl L2GoalCost {
    pub fn uniform(dim: usize) -> Self { L2GoalCost { weights: vec![1.0; dim] } }
}

impl RolloutCost for L2GoalCost {
    fn cost(&self, obs: &Tensor, goal: &[f32]) -> f32 {
        let row = obs.row(0);
        let mut c = 0.0f32;
        for k in 0..row.len().min(goal.len()) {
            let d = row[k] - goal[k];
            c += self.weights.get(k).copied().unwrap_or(1.0) * d * d;
        }
        c
    }
}

/// Spectral metric weighted by (1 - rho_k) on the first observation dims.
#[derive(Clone)]
pub struct SpectralRhoCost {
    pub weights: Vec<f32>,
}

impl SpectralRhoCost {
    pub fn from_rho(rho: &[f32]) -> Self {
        SpectralRhoCost {
            weights: rho.iter().map(|r| (1.0 - *r).max(0.05)).collect(),
        }
    }
}

impl RolloutCost for SpectralRhoCost {
    fn cost(&self, obs: &Tensor, goal: &[f32]) -> f32 {
        let row = obs.row(0);
        let mut c = 0.0f32;
        for k in 0..row.len().min(goal.len()) {
            let d = row[k] - goal[k];
            c += self.weights.get(k).copied().unwrap_or(0.05) * d * d;
        }
        c
    }
}

/// TD energy head evaluated on frozen EDMD-lifted predictions.
#[derive(Clone)]
pub struct TdEnergyCost {
    pub head: TdEnergyHead,
    pub goal_lift: Tensor,
}

impl TdEnergyCost {
    pub fn new(head: TdEnergyHead, goal_obs: &[f32]) -> Self {
        let goal_lift = lift(&Tensor::from_vec(1, 3, goal_obs[..3].to_vec()));
        TdEnergyCost { head, goal_lift }
    }
}

impl RolloutCost for TdEnergyCost {
    fn cost(&self, obs: &Tensor, _goal: &[f32]) -> f32 {
        let phi = lift(obs);
        let f = self.head.energy_tensor(&phi, &self.goal_lift);
        if f.is_finite() { f } else { 1e6 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostMode {
    Cumulative,
    Terminal,
}

/// Receding-horizon CEM with an arbitrary `RolloutCost` and cumulative or terminal scoring.
#[allow(clippy::too_many_arguments)]
pub fn cem_plan_cost_mode<E: Env, M: Model + ?Sized, C: RolloutCost + ?Sized>(
    env: &E,
    model: &M,
    cost_fn: &C,
    goal: &[f32],
    horizon: usize,
    samples: usize,
    iterations: usize,
    seed: u64,
    mode: CostMode,
) -> PlanResult {
    assert!(samples > 0, "samples must be greater than zero");
    let mut rng = Pcg32::new(seed);
    let (lo, hi) = env.action_range();
    let mut mean = vec![0.0f32; horizon];
    let mut std = vec![(hi - lo) * 0.25; horizon];
    let obs0 = env.observe();
    let mut best_cost = f32::INFINITY;
    let mut best_actions = mean.clone();

    for _ in 0..iterations {
        let mut candidates: Vec<(f32, Vec<f32>)> = Vec::with_capacity(samples);
        for _ in 0..samples {
            let actions: Vec<f32> = (0..horizon)
                .map(|t| (mean[t] + std[t] * rng.next_gauss()).clamp(lo, hi))
                .collect();
            let mut obs = obs0.clone();
            let mut cost = 0.0f32;
            for &a in &actions {
                obs = model.predict(&obs, a);
                if !obs.is_finite() { cost = f32::INFINITY; break; }
                if mode == CostMode::Cumulative {
                    let c = cost_fn.cost(&obs, goal);
                    if !c.is_finite() { cost = f32::INFINITY; break; }
                    cost += c;
                }
            }
            if mode == CostMode::Terminal && horizon > 0 && cost.is_finite() {
                let c = cost_fn.cost(&obs, goal);
                if !c.is_finite() { cost = f32::INFINITY; } else { cost = c; }
            }
            candidates.push((cost, actions));
        }
        candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let elite = (samples / 5).max(1);
        if candidates[0].0 < best_cost {
            best_cost = candidates[0].0;
            best_actions = candidates[0].1.clone();
        }
        for t in 0..horizon {
            mean[t] = candidates[..elite].iter().map(|(_, a)| a[t]).sum::<f32>() / elite as f32;
            std[t] = (candidates[..elite].iter().map(|(_, a)| (a[t] - mean[t]) * (a[t] - mean[t])).sum::<f32>() / elite as f32).sqrt().max(1e-3);
        }
    }
    let success = best_cost.is_finite() && reaches_goal(env, &best_actions);
    PlanResult { actions: best_actions, success, final_cost: best_cost }
}

/// Receding-horizon CEM with cumulative rollout cost.
#[allow(clippy::too_many_arguments)]
pub fn cem_plan_cost<E: Env, M: Model + ?Sized, C: RolloutCost + ?Sized>(
    env: &E,
    model: &M,
    cost_fn: &C,
    horizon: usize,
    samples: usize,
    iterations: usize,
    seed: u64,
) -> PlanResult {
    let goal = env.goal();
    cem_plan_cost_mode(env, model, cost_fn, &goal, horizon, samples, iterations, seed, CostMode::Cumulative)
}

/// Deterministic mean energy of several frozen TD energy heads.
#[derive(Clone)]
pub struct EnsembleTdEnergyCost {
    pub heads: Vec<TdEnergyCost>,
}

impl EnsembleTdEnergyCost {
    pub fn new(heads: Vec<TdEnergyHead>, goal_obs: &[f32]) -> Self {
        EnsembleTdEnergyCost {
            heads: heads.into_iter().map(|h| TdEnergyCost::new(h, goal_obs)).collect(),
        }
    }
}

impl RolloutCost for EnsembleTdEnergyCost {
    fn cost(&self, obs: &Tensor, goal: &[f32]) -> f32 {
        if self.heads.is_empty() { return 1e6; }
        let sum: f32 = self.heads.iter().map(|h| h.cost(obs, goal)).sum();
        let f = sum / self.heads.len() as f32;
        if f.is_finite() { f } else { 1e6 }
    }
}
