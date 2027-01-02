//! Action-conditioned JEPA representation and exact-verifier beam planning.

use jepa_core::autodiff::{add, mse, scale, Var};
use jepa_core::diagnostics::diagnostics;
use jepa_core::layers::Linear;
use jepa_core::optim::AdamW;
use jepa_core::rng::Pcg32;
use jepa_core::spectral::canonical_correlations;
use jepa_core::tensor::Tensor;

use crate::energy_head::TdEnergyHead;
use crate::fsa_env::{FsaEnv, FsaInstance, FsaStep};

#[derive(Clone, Debug)]
pub struct FsaJepaConfig {
    pub epochs: usize,
    pub lr: f32,
    pub sigreg_weight: f32,
    pub hidden: usize,
}

impl Default for FsaJepaConfig {
    fn default() -> Self { FsaJepaConfig { epochs: 24, lr: 1e-2, sigreg_weight: 1e-2, hidden: 32 } }
}

#[derive(Clone)]
pub struct FsaJepaModel {
    pub state_encoder: Linear,
    pub action_encoder: Linear,
    pub predictor: Linear,
    pub hidden: usize,
}

impl FsaJepaModel {
    pub fn new(rng: &mut Pcg32, hidden: usize) -> Self {
        FsaJepaModel {
            state_encoder: Linear::new(rng, 16, 16),
            action_encoder: Linear::new(rng, 16, 16),
            predictor: Linear::new(rng, 32, 16),
            hidden,
        }
    }

    pub fn encode_state(&self, state: u16) -> Tensor {
        let x = Var::new(bits_tensor(state));
        self.state_encoder.forward(&x).value().map(|v| v.tanh())
    }

    pub fn encode_action(&self, action: u16) -> Tensor {
        let x = Var::new(bits_tensor(action));
        self.action_encoder.forward(&x).value().map(|v| v.tanh())
    }

    pub fn predict(&self, z: &Tensor, action: u16) -> Tensor {
        let za = self.encode_action(action);
        let joined = Tensor::from_vec(1, 32, [z.row(0), za.row(0)].concat());
        let x = Var::new(joined);
        self.predictor.forward(&x).value().map(|v| v.tanh())
    }

    fn params(&self) -> Vec<Var> {
        let mut p = self.state_encoder.params();
        p.extend(self.action_encoder.params());
        p.extend(self.predictor.params());
        p
    }
}

pub struct FsaTrainResult {
    pub model: FsaJepaModel,
    pub energy: TdEnergyHead,
    pub retrieval_at_1: f32,
    pub retrieval_at_2: f32,
    pub retrieval_at_4: f32,
    pub effective_rank: f32,
    pub top_rho_gap: f32,
    pub loss: f32,
}

pub struct FsaPlanResult {
    pub actions: Vec<u16>,
    pub executed: Vec<FsaStep>,
    pub success: bool,
    pub final_cost: f32,
}

#[derive(Clone)]
pub struct FsaArPolicy {
    pub logits: Vec<Vec<f32>>,
    pub rules: usize,
}

fn bits_tensor(bits: u16) -> Tensor {
    Tensor::from_vec(1, 16, (0..16).map(|i| if bits & (1 << i) != 0 { 1.0 } else { 0.0 }).collect())
}

fn transition_rows(instances: &[FsaInstance]) -> Vec<(u16, u16, u16)> {
    let mut rows = Vec::new();
    for instance in instances {
        let env = FsaEnv::generate(instance.seed, 1..=instance.optimal_depth, instance.rules.len());
        let proof = env.shortest_proof().unwrap_or_default();
        let mut state = instance.start;
        for &action in &proof {
            let rule = instance.rules[action as usize];
            let next = state | rule.add;
            rows.push((state, action, next));
            state = next;
        }
    }
    rows
}

pub fn train_fsa_jepa(instances: &[FsaInstance], cfg: &FsaJepaConfig, seed: u64, use_sigreg: bool) -> FsaTrainResult {
    let mut rng = Pcg32::new(seed);
    let model = FsaJepaModel::new(&mut rng, cfg.hidden);
    let rows = transition_rows(instances);
    let mut params = model.params();
    let mut opt = AdamW::new(cfg.lr, 1e-4);
    let mut loss_value = 0.0;
    for _ in 0..cfg.epochs {
        for &(state, action, next) in &rows {
            let x = Var::new(bits_tensor(state));
            let za = Var::new(bits_tensor(action));
            let target = Var::new(bits_tensor(next));
            let z = model.state_encoder.forward(&x);
            let a = model.action_encoder.forward(&za);
            let joined = Var::new(Tensor::from_vec(1, 32, [z.value().row(0), a.value().row(0)].concat()));
            let pred = model.predictor.forward(&joined);
            let base = mse(&pred, &target);
            let loss = if use_sigreg {
                add(&base, &scale(&jepa_core::objectives::sigreg(&pred, seed, 8), cfg.sigreg_weight))
            } else { base };
            loss_value = loss.value().data[0];
            loss.backward();
            opt.step(&mut params);
        }
    }
    let mut zt = Vec::new();
    let mut zn = Vec::new();
    let mut retrieval = [0usize; 3];
    for &(state, action, next) in &rows {
        let z = model.encode_state(state);
        let pred = model.predict(&z, action);
        let candidates: Vec<Tensor> = rows.iter().map(|(s, _, _)| model.encode_state(*s)).collect();
        let mut distances: Vec<(f32, usize)> = candidates.iter().enumerate().map(|(i, c)| {
            (pred.row(0).iter().zip(c.row(0)).map(|(a,b)| (a-b)*(a-b)).sum(), i)
        }).collect();
        distances.sort_by(|a,b| a.0.partial_cmp(&b.0).unwrap());
        for (slot, k) in [0usize, 1, 3].into_iter().enumerate() {
            let target_index = rows.iter().position(|(s, a, n)| *s == state && *a == action && *n == next).unwrap();
            if distances.iter().take(k+1).any(|(_, i)| *i == target_index) { retrieval[slot] += 1; }
        }
        zt.extend_from_slice(z.row(0));
        zn.extend_from_slice(model.encode_state(next).row(0));
    }
    let n = rows.len().max(1) as f32;
    let x = Tensor::from_vec(rows.len().max(1), 16, zt);
    let y = Tensor::from_vec(rows.len().max(1), 16, zn);
    let spectrum = canonical_correlations(&x, &y, 1e-4);
    let diag = diagnostics(&x);
    let top = spectrum.rho.first().copied().unwrap_or(0.0);
    let second = spectrum.rho.get(1).copied().unwrap_or(0.0);
    let energy = TdEnergyHead::new(16, seed + 77);
    FsaTrainResult {
        model,
        energy,
        retrieval_at_1: retrieval[0] as f32 / n,
        retrieval_at_2: retrieval[1] as f32 / n,
        retrieval_at_4: retrieval[2] as f32 / n,
        effective_rank: diag.effective_rank,
        top_rho_gap: top - second,
        loss: loss_value,
    }
}

pub fn train_fsa_ar_policy(instances: &[FsaInstance], seed: u64) -> FsaArPolicy {
    let mut rules = 0usize;
    let mut counts: Vec<Vec<f32>> = Vec::new();
    for instance in instances {
        rules = rules.max(instance.rules.len());
        let env = FsaEnv::generate(instance.seed, 1..=instance.optimal_depth, instance.rules.len());
        let proof = env.shortest_proof().unwrap_or_default();
        let mut state = instance.start;
        for action in proof {
            while counts.len() <= state as usize { counts.push(vec![0.0; 32]); }
            counts[state as usize][action as usize] += 1.0;
            state |= instance.rules[action as usize].add;
        }
    }
    let _ = seed;
    for row in &mut counts {
        let sum: f32 = row.iter().sum::<f32>().max(1.0);
        for v in row { *v /= sum; }
    }
    FsaArPolicy { logits: counts, rules }
}

pub fn fsa_ar_action(policy: &FsaArPolicy, state: u16, valid: &[u16]) -> Option<u16> {
    valid.iter().copied().max_by(|a, b| {
        let pa = policy.logits.get(state as usize).and_then(|r| r.get(*a as usize)).copied().unwrap_or(0.0);
        let pb = policy.logits.get(state as usize).and_then(|r| r.get(*b as usize)).copied().unwrap_or(0.0);
        pa.partial_cmp(&pb).unwrap_or(std::cmp::Ordering::Equal).then_with(|| b.cmp(a))
    })
}

fn goal_latent(model: &FsaJepaModel, goal: u16) -> Tensor { model.encode_state(goal) }

pub fn fsa_beam_plan(
    env: &FsaEnv,
    model: &FsaJepaModel,
    energy: Option<&TdEnergyHead>,
    horizon: usize,
    beam_width: usize,
) -> FsaPlanResult {
    let mut working = env.clone();
    let goal_z = goal_latent(model, working.goal_bits());
    let mut actions = Vec::new();
    let mut executed = Vec::new();
    let mut total_cost = 0.0;
    for _ in 0..working.optimal_depth().saturating_add(horizon) {
        if working.is_solved() { break; }
        let mut beam = vec![(working.clone(), Vec::<u16>::new(), 0.0f32)];
        for _ in 0..horizon.max(1) {
            let mut next_beam = Vec::new();
            for (state_env, seq, cost) in &beam {
                for action in state_env.valid_actions() {
                    let mut child = state_env.clone();
                    if !child.apply_rule(action) { continue; }
                    let z = model.encode_state(child.state_bits());
                    let step_cost = if let Some(head) = energy {
                        head.energy_tensor(&z, &goal_z)
                    } else {
                        z.row(0).iter().zip(goal_z.row(0)).map(|(a,b)| (a-b)*(a-b)).sum()
                    };
                    let mut child_seq = seq.clone(); child_seq.push(action);
                    next_beam.push((child, child_seq, cost + step_cost));
                }
            }
            next_beam.sort_by(|a,b| a.2.partial_cmp(&b.2).unwrap());
            next_beam.truncate(beam_width.max(1));
            beam = next_beam;
            if beam.iter().any(|(e,_,_)| e.is_solved()) { break; }
        }
        let best = match beam.into_iter().min_by(|a,b| a.2.partial_cmp(&b.2).unwrap()) {
            Some(best) => best,
            None => break,
        };
        let action = match best.1.first() { Some(action) => *action, None => break };
        if let Some(step) = working.step_record(action) {
            actions.push(action);
            total_cost += best.2;
            executed.push(step);
        } else { break; }
    }
    FsaPlanResult { success: working.is_solved(), actions, executed, final_cost: total_cost }
}

pub fn execute_fsa_plan(env: &mut FsaEnv, plan: &FsaPlanResult) -> bool {
    env.execute_proof(&plan.actions)
}
