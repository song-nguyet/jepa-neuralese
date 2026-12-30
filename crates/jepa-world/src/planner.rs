//! Cross-entropy method planners. All share the same sample/iteration budget.

use crate::envs::Env;
use crate::models::Model;
use jepa_core::rng::Pcg32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannerKind { Oracle, Random, PixelMpc, MlpMpc, SpectralMpc, EigenMpc }

/// Historical CEM benchmark criterion: predicted rollout cost below this.
pub const PREDICTED_SUCCESS_COST: f32 = 0.3;
/// True-environment goal distance threshold used for success.
pub const TRUE_SUCCESS_COST: f32 = 0.2;

/// Whether every action is a finite number.
pub fn actions_are_finite(actions: &[f32]) -> bool {
    actions.iter().all(|a| a.is_finite())
}

/// True iff the actions reach the goal in the real simulator.
pub fn reaches_goal<E: Env>(env: &E, actions: &[f32]) -> bool {
    actions_are_finite(actions) && env.simulate(actions) < TRUE_SUCCESS_COST
}

pub struct PlanResult {
    pub actions: Vec<f32>,
    /// Whether the planned actions reach the goal in the simulator.
    pub success: bool,
    /// The objective used to select the plan (model rollout cost for CEM).
    pub final_cost: f32,
}

impl PlanResult {
    /// Historical CEM benchmark criterion, based only on predicted rollout cost.
    pub fn predicted_success(&self) -> bool {
        self.final_cost.is_finite()
            && self.final_cost < PREDICTED_SUCCESS_COST
            && actions_are_finite(&self.actions)
    }
}

/// Oracle: CEM directly on the env's true horizon cost (cheating, upper bound).
/// Uses the same sample budget per iteration as the learned CEM planners, but
/// refines around elites for `ORACLE_ITERATIONS` iterations instead of a single
/// random-shooting pass.
pub const ORACLE_ITERATIONS: usize = 5;

pub fn oracle_plan<E: Env>(env: &E, horizon: usize, samples: usize, seed: u64) -> PlanResult {
    assert!(samples > 0, "samples must be greater than zero");
    let mut rng = Pcg32::new(seed);
    let (lo, hi) = env.action_range();
    let mut mean = vec![0.0f32; horizon];
    let mut std = vec![(hi - lo) * 0.25f32; horizon];
    let mut best_cost = f32::INFINITY;
    let mut best_actions = mean.clone();
    for _ in 0..ORACLE_ITERATIONS {
        let mut candidates: Vec<(f32, Vec<f32>)> = Vec::with_capacity(samples);
        for _ in 0..samples {
            let actions: Vec<f32> = (0..horizon)
                .map(|t| (mean[t] + std[t] * rng.next_gauss()).clamp(lo, hi))
                .collect();
            candidates.push((env.simulate(&actions), actions));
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
    let success = best_cost.is_finite() && actions_are_finite(&best_actions) && best_cost < TRUE_SUCCESS_COST;
    PlanResult { actions: best_actions, success, final_cost: best_cost }
}

/// Model-based CEM planner. `model=None` means pixel/raw rollout via env clone.
pub fn cem_plan<E: Env, M: Model + ?Sized>(
    env: &E,
    model: &M,
    horizon: usize,
    samples: usize,
    iterations: usize,
    seed: u64,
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
            // rollout in latent (model) space
            let mut obs = obs0.clone();
            let mut cost = 0.0f32;
            for &a in &actions {
                obs = model.predict(&obs, a);
                if !obs.is_finite() { cost = f32::INFINITY; break; }
                let row = obs.row(0);
                // cost = distance to goal representation (env-specific, last two dims used)
                let goal = env.goal();
                let d: f32 = row.iter().zip(goal.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
                cost += d;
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

/// CEM planner with an explicit dimension-weighted goal distance.
/// Holds the world model and sampling budget fixed so only the metric changes.
#[allow(clippy::too_many_arguments)]
pub fn cem_plan_weighted<E: Env, M: Model + ?Sized>(
    env: &E,
    model: &M,
    goal: &[f32],
    weights: &[f32],
    horizon: usize,
    samples: usize,
    iterations: usize,
    seed: u64,
) -> PlanResult {
    assert!(samples > 0, "samples must be greater than zero");
    let mut rng = Pcg32::new(seed);
    let (lo, hi) = env.action_range();
    let mut mean = vec![0.0f32; horizon];
    let mut std = vec![(hi - lo) * 0.25; horizon];
    let obs0 = env.observe();
    let mut best_cost = f32::INFINITY;
    let mut best_actions = mean.clone();
    let dim = goal.len();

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
                let row = obs.row(0);
                let mut d = 0.0f32;
                for k in 0..dim.min(row.len()) {
                    let diff = row[k] - goal[k];
                    d += weights.get(k).copied().unwrap_or(1.0) * diff * diff;
                }
                cost += d;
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
