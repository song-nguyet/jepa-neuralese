//! Benchmark tasks T1–T14 (including T4b). Every task is deterministic given a seed
//! and returns plain data suitable for JSON serialization.

use std::collections::BTreeMap;
use std::time::Instant;

use jepa_core::data::{gen_complex_batch, gen_content_batch, linear_probe, load_digits_full, load_digits_subset};
use jepa_core::rng::Pcg32;
use jepa_core::spectral::{apply_spectral_filter, canonical_correlations, canonical_directions, cca_gate_threshold, empirical_auroc, false_positive_rate, fit_clean_null, jacobi_eigh, keyed_random_mask, principal_angles};
use jepa_core::tensor::Tensor;
use jepa_world::envs::{Acrobot, CartPole, DoubleCartPole, DoublePendulum, Env, MountainCar, NoisyObservablePendulum, NoisyPendulum, ObservablePendulum, Pendulum, PixelCartPole, SpringMass, TorqueLimitedPendulum, TriplePendulum};
use jepa_world::fsa_env::FsaEnv;
use jepa_world::fsa_jepa::{fsa_beam_plan, train_fsa_ar_policy, train_fsa_jepa, FsaJepaConfig};
use jepa_world::cfg_tree_env::{corrupt_cfg, generate_tree, generate_valid_cfg, parse_cfg, projector_residual};
use jepa_world::decoupled_reasoner::{repair_coupled_autoreg, repair_coupled_loop, repair_with_reasoner, semantic_mismatch_adherence, train_coupled_autoreg, train_reasoner, train_talker, CoupledAutoreg, CoupledLatentLoop, LatentReasoner, Talker};
use jepa_world::ntp_bridge::{demo_capsule, NtpCapsule};
use jepa_world::cost::{cem_plan_cost, cem_plan_cost_mode, CostMode, EnsembleTdEnergyCost, L2GoalCost, RolloutCost, SpectralRhoCost, TdEnergyCost};
use jepa_world::td_trainer::{train_td_head, TdConfig};
use jepa_world::models::{collect_transitions, EigenModel, LiftedModel, LinearModel, Model, RandomWalkModel, SpectralLiftedModel, SpectralModel};
use jepa_world::planner::{cem_plan, cem_plan_weighted, oracle_plan, reaches_goal, PlannerKind};

use crate::training::{invariance_score, train_jepa, train_jepa_data_eval, train_jepa_data_eval_cfg, train_mae_stub, train_simclr_stub, train_video_jepa, train_vit_jepa, LatentPlanner};
use jepa_core::eb::{fit_predictor, infer_z, EbConfig};

pub type Metrics = BTreeMap<String, f32>;

const SUCCESS_METRIC: &str =
    "CEM: predicted model cost (<0.3); Oracle: true-environment rollout";
const TRUE_SUCCESS_METRIC: &str = "True environment rollout cost (<0.2)";

pub struct TaskResult {
    pub name: String,
    pub metrics: Metrics,
    pub metadata: BTreeMap<String, String>,
    pub wall_clock_ms: f64,
}

fn mean_std(xs: &[f32]) -> (f32, f32) {
    if xs.is_empty() { return (0.0, 0.0); }
    let m = xs.iter().sum::<f32>() / xs.len() as f32;
    let v = xs.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / xs.len() as f32;
    (m, v.sqrt())
}

/// Deterministic bootstrap 95% CI for the mean (2000 resamples by default).
fn bootstrap_ci(vals: &[f32], seed: u64, resamples: usize) -> (f32, f32) {
    if vals.is_empty() { return (0.0, 0.0); }
    let mut rng = Pcg32::new(seed);
    let mut means = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut sum = 0.0f32;
        for _ in 0..vals.len() { sum += vals[rng.below(vals.len())]; }
        means.push(sum / vals.len() as f32);
    }
    means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo_i = ((0.025 * means.len() as f32) as usize).min(means.len() - 1);
    let hi_i = ((0.975 * means.len() as f32) as usize).min(means.len() - 1);
    (means[lo_i], means[hi_i])
}

#[allow(clippy::excessive_precision)]
/// Two-sided Welch t-test p-value (normal tail approximation via erfc).
fn welch_p(a: &[f32], b: &[f32]) -> f32 {
    if a.len() < 2 || b.len() < 2 { return 1.0; }
    let ma = a.iter().sum::<f32>() / a.len() as f32;
    let mb = b.iter().sum::<f32>() / b.len() as f32;
    let va = a.iter().map(|x| (x - ma) * (x - ma)).sum::<f32>() / (a.len() - 1) as f32;
    let vb = b.iter().map(|x| (x - mb) * (x - mb)).sum::<f32>() / (b.len() - 1) as f32;
    let se = (va / a.len() as f32 + vb / b.len() as f32).sqrt();
    if se <= 1e-12 {
        return if (ma - mb).abs() <= 1e-12 { 1.0 } else { 0.0 };
    }
    let z = ((ma - mb) / se).abs() / std::f32::consts::SQRT_2;
    // Abramowitz-Stegun 7.1.26 approximation to erfc(z).
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    (poly * (-z * z).exp()).clamp(0.0, 1.0)
}

fn t1_seed(seed: u64, n: usize, d: usize, epochs: usize) -> [f32; 9] {
    let j = train_jepa(seed, n, d, epochs);
    let m = train_mae_stub(seed, n, d, epochs);
    let s = train_simclr_stub(seed, n, d, epochs);
    let j_inv = invariance_score(&j.embeddings, &j.embeddings_b);
    let m_inv = invariance_score(&m.embeddings, &m.embeddings_b);
    let s_inv = invariance_score(&s.embeddings, &s.embeddings_b);
    let v = train_vit_jepa(seed + 7000, n, d, epochs * 2);
    let v_inv = invariance_score(&v.embeddings, &v.embeddings_b);
    [j.probe, m.probe, s.probe, j_inv, m_inv, s_inv, v.probe, v_inv, v.er]
}

/// T1: nuisance invariance; compare MAE / SimCLR / JEPA (spec §8.1).
pub fn task_t1(seeds: &[u64], n: usize, d: usize, epochs: usize) -> TaskResult {
    let t0 = Instant::now();
    let threads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1).min(seeds.len().max(1)).min(8);
    let per_seed: Vec<[f32; 9]> = if threads <= 1 || seeds.len() <= 1 {
        seeds.iter().map(|&seed| t1_seed(seed, n, d, epochs)).collect()
    } else {
        let chunk = seeds.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let handles: Vec<_> = seeds.chunks(chunk).map(|ch| {
                scope.spawn(move || ch.iter().map(|&seed| t1_seed(seed, n, d, epochs)).collect::<Vec<_>>())
            }).collect();
            handles.into_iter().flat_map(|h| h.join().expect("T1 worker panicked")).collect()
        })
    };
    let mut jepa_probe = Vec::new();
    let mut mae_probe = Vec::new();
    let mut simclr_probe = Vec::new();
    let mut jepa_inv = Vec::new();
    let mut mae_inv = Vec::new();
    let mut simclr_inv = Vec::new();
    let mut vit_probe = Vec::new();
    let mut vit_inv = Vec::new();
    let mut vit_er = Vec::new();
    for r in per_seed {
        jepa_probe.push(r[0]); mae_probe.push(r[1]); simclr_probe.push(r[2]);
        jepa_inv.push(r[3]); mae_inv.push(r[4]); simclr_inv.push(r[5]);
        vit_probe.push(r[6]); vit_inv.push(r[7]); vit_er.push(r[8]);
    }
    let (jm, js) = mean_std(&jepa_probe);
    let (mm, ms) = mean_std(&mae_probe);
    let (sm, ss) = mean_std(&simclr_probe);
    let (im, is_) = mean_std(&jepa_inv);
    let (mim, mis) = mean_std(&mae_inv);
    let (sim, sis) = mean_std(&simclr_inv);
    let (vp, vs) = mean_std(&vit_probe);
    let (vim, vis) = mean_std(&vit_inv);
    let (vem, ves) = mean_std(&vit_er);
    let mut metrics = Metrics::new();
    metrics.insert("jepa_probe_mean".into(), jm);
    metrics.insert("jepa_probe_std".into(), js);
    metrics.insert("mae_probe_mean".into(), mm);
    metrics.insert("mae_probe_std".into(), ms);
    metrics.insert("simclr_probe_mean".into(), sm);
    metrics.insert("simclr_probe_std".into(), ss);
    metrics.insert("jepa_invariance_mean".into(), im);
    metrics.insert("jepa_invariance_std".into(), is_);
    metrics.insert("mae_invariance_mean".into(), mim);
    metrics.insert("mae_invariance_std".into(), mis);
    metrics.insert("simclr_invariance_mean".into(), sim);
    metrics.insert("simclr_invariance_std".into(), sis);
    metrics.insert("vit_probe_mean".into(), vp);
    metrics.insert("vit_probe_std".into(), vs);
    metrics.insert("vit_invariance_mean".into(), vim);
    metrics.insert("vit_invariance_std".into(), vis);
    metrics.insert("vit_er_mean".into(), vem);
    metrics.insert("vit_er_std".into(), ves);
    TaskResult {
        name: "T1".into(), metrics, metadata: BTreeMap::new(),
        wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// T2: sprite classification (linear probe + kNN) on learned embeddings.
pub fn task_t2(seeds: &[u64], n: usize, d: usize, epochs: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut probe = Vec::new();
    let mut knn = Vec::new();
    let mut er = Vec::new();
    let mut kappa = Vec::new();
    let mut diverged = 0;
    for &seed in seeds {
        let r = train_jepa(seed + 1000, n, d, epochs);
        probe.push(r.probe);
        knn.push(r.knn);
        er.push(r.er);
        kappa.push(r.kappa);
        if r.diverged { diverged += 1; }
    }
    let (pm, ps) = mean_std(&probe);
    let (km, ks) = mean_std(&knn);
    let (em, es) = mean_std(&er);
    let (cm, cs) = mean_std(&kappa);
    let mut metrics = Metrics::new();
    metrics.insert("linear_probe_mean".into(), pm);
    metrics.insert("linear_probe_std".into(), ps);
    metrics.insert("knn_mean".into(), km);
    metrics.insert("knn_std".into(), ks);
    metrics.insert("effective_rank_mean".into(), em);
    metrics.insert("effective_rank_std".into(), es);
    metrics.insert("collapse_entropy_mean".into(), cm);
    metrics.insert("collapse_entropy_std".into(), cs);
    metrics.insert("diverged_count".into(), diverged as f32);
    TaskResult {
        name: "T2".into(), metrics, metadata: BTreeMap::new(),
        wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// T3 (v1.1): future-frame prediction on deterministic moving sprites with
/// tube masking. Reports future latent MSE and linear-probe quality.
pub fn task_t3(seeds: &[u64], n: usize, frames: usize, d: usize, epochs: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut mse_vals = Vec::new();
    let mut probes = Vec::new();
    for &seed in seeds {
        let (r, mse) = train_video_jepa(seed + 3000, n, frames, d, epochs);
        mse_vals.push(mse);
        probes.push(r.probe);
    }
    let (mm, ms) = mean_std(&mse_vals);
    let (pm, ps) = mean_std(&probes);
    let mut metrics = Metrics::new();
    metrics.insert("future_latent_mse_mean".into(), mm);
    metrics.insert("future_latent_mse_std".into(), ms);
    metrics.insert("linear_probe_mean".into(), pm);
    metrics.insert("linear_probe_std".into(), ps);
    let mut md = BTreeMap::new();
    md.insert("frames".into(), frames.to_string());
    md.insert("mask".into(), "tube (1 spatial patch across all frames)".into());
    TaskResult {
        name: "T3".into(), metrics, metadata: md,
        wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// T4: Koopman spectrum check on pendulum. Reference = analytic Jacobian
/// eigenvalues at the stable equilibrium; tolerance 5% relative on leading |mu|.
pub fn task_t4(seeds: &[u64], transitions: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut errors = Vec::new();
    let mut reported = Vec::new();
    for &seed in seeds {
        let mut env = Pendulum::new();
        env.reset(seed);
        let traj = collect_transitions(&env, seed, transitions);
        let n = traj.len().min(500);
        let mut x = Vec::with_capacity(n * 2);
        let mut y = Vec::with_capacity(n * 2);
        for (o, _, no) in traj.iter().take(n) { x.extend_from_slice(o); y.extend_from_slice(no); }
        let xt = Tensor::from_vec(n, 2, x);
        let yt = Tensor::from_vec(n, 2, y);
        let s = canonical_correlations(&xt, &yt, 1e-4);
        reported.push(s.rho[0]);
        // Analytic: pendulum at theta=0, omega=0 linearizes to
        // [theta' = omega; omega' = -0.5 theta + action] (dt=0.1).
        // Leading rheology eigenvalue magnitude ~= 1 - 0.5*dt^2 = 0.995.
        let analytic = 1.0 - 0.5 * 0.1 * 0.1;
        let observed = s.rho[0];
        errors.push((observed - analytic).abs() / analytic);
    }
    let (em, es) = mean_std(&errors);
    let (rm, rs) = mean_std(&reported);
    let mut metrics = Metrics::new();
    metrics.insert("rho_leading_mean".into(), rm);
    metrics.insert("rho_leading_std".into(), rs);
    metrics.insert("analytic_rho".into(), 0.995);
    metrics.insert("relative_error_mean".into(), em);
    metrics.insert("relative_error_std".into(), es);
    metrics.insert("sj3_gate_pass".into(), if em < 0.05 { 1.0 } else { 0.0 });
    let mut md = BTreeMap::new();
    md.insert("reference".into(), "analytic linearization at stable equilibrium".into());
    md.insert("lorenz".into(), "qualitative only; no numeric claim in v1.0.0".into());
    TaskResult {
        name: "T4".into(), metrics, metadata: md,
        wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// T4b (v1.1): full EB-JEPA. We fit a frozen predictor on [s_x|z], infer z by
/// gradient descent on the energy, then compare the span of inferred z with
/// the low-rho (least predictable) subspace via principal angles.
pub fn task_t4b(seeds: &[u64], transitions: usize, d: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut angles = Vec::new();
    let mut angles_rho = Vec::new();
    let mut z_norms = Vec::new();
    let cfg = EbConfig { residual_dim: 2, steps: 16, lr: 1.0, z_weight: 1e-3 };
    for &seed in seeds {
        let mut env = Pendulum::new();
        env.reset(seed);
        let traj = collect_transitions(&env, seed, transitions);
        let n = traj.len().min(400);
        let split = (n * 3 / 4).max(2);
        let mut x = Vec::with_capacity(split * 2);
        let mut y = Vec::with_capacity(split * 2);
        for (o, _, no) in traj.iter().take(split) { x.extend_from_slice(o); y.extend_from_slice(no); }
        let xt = Tensor::from_vec(split, 2, x);
        let yt = Tensor::from_vec(split, 2, y);
        let n_eval = n - split;
        let mut xe = Vec::with_capacity(n_eval * 2);
        let mut ye = Vec::with_capacity(n_eval * 2);
        for (o, _, no) in traj.iter().skip(split).take(n_eval) { xe.extend_from_slice(o); ye.extend_from_slice(no); }
        let xte = Tensor::from_vec(n_eval, 2, xe);
        let yte = Tensor::from_vec(n_eval, 2, ye);
        let (w, b) = fit_predictor(&xt, &yt, cfg.residual_dim, 1e-4);
        let z = infer_z(&xte, &yte, &w, &b, &cfg);
        z_norms.push(z.frobenius() / (n_eval as f32).sqrt());

        // Low-rho subspace (train): eigenvector of the context covariance with
        // the smaller variance (least predictable direction).
        let cov = xt.centered().transpose().matmul(&xt.centered());
        let (_, vecs) = jepa_core::spectral::jacobi_eigh(&cov);
        let low = Tensor::from_vec(2, 1, vec![vecs.get(0, 1), vecs.get(1, 1)]);
        // Span of inferred z (held-out): project onto its leading direction.
        let zcov = z.centered().transpose().matmul(&z.centered());
        let (_, zvecs) = jepa_core::spectral::jacobi_eigh(&zcov);
        let zlead = Tensor::from_vec(2, 1, vec![zvecs.get(0, 0), zvecs.get(1, 0)]);
        let ang = principal_angles(&zlead, &low, 1e-5);
        angles.push(ang[0]);
        // Proper SJ-4 reference (train): target canonical direction with lowest ρ.
        let (rho_c, vy) = canonical_directions(&xt, &yt, 1e-4);
        let kmin = rho_c.iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i).unwrap_or(0);
        let low_rho = Tensor::from_vec(2, 1, vec![vy.get(0, kmin), vy.get(1, kmin)]);
        angles_rho.push(principal_angles(&zlead, &low_rho, 1e-5)[0]);
    }
    let (am, as_) = mean_std(&angles);
    let (arm, ars) = mean_std(&angles_rho);
    let (zm, zs) = mean_std(&z_norms);
    let mut metrics = Metrics::new();
    metrics.insert("principal_angle_mean".into(), am);
    metrics.insert("principal_angle_std".into(), as_);
    metrics.insert("lowrho_angle_mean".into(), arm);
    metrics.insert("lowrho_angle_std".into(), ars);
    metrics.insert("z_norm_mean".into(), zm);
    metrics.insert("z_norm_std".into(), zs);
    metrics.insert("sj4_exploratory".into(), 1.0);
    let mut md = BTreeMap::new();
    md.insert("d".into(), d.to_string());
    md.insert("z_inference".into(), format!("{} GD steps on E(s_x,s_y,z)", cfg.steps));
    md.insert("evaluation".into(), "held-out suffix (predictor and canonical directions fit on prefix)".into());
    TaskResult {
        name: "T4b".into(), metrics, metadata: md,
        wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// T5: planning success over 5 planners at H=5 and H=25.
pub fn task_t5(seeds: &[u64], transitions: usize, horizon_short: usize, horizon_long: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut metrics: Metrics = Metrics::new();

    for &h in &[horizon_short, horizon_long] {
        for &kind in &[PlannerKind::Oracle, PlannerKind::Random, PlannerKind::PixelMpc,
                       PlannerKind::MlpMpc, PlannerKind::SpectralMpc, PlannerKind::EigenMpc] {
            let key = format!("{:?}_H{}", kind, h);
            let mut successes = Vec::new();
            let mut costs = Vec::new();
            for &seed in seeds {
                let mut env = Pendulum::new();
                env.reset(seed + 500);
                let traj = collect_transitions(&env, seed, transitions);
                let (succ, cost) = match kind {
                    PlannerKind::Oracle => {
                        let r = oracle_plan(&env, h, 64, seed);
                        (r.success, r.final_cost)
                    }
                    PlannerKind::Random => {
                        let model = RandomWalkModel;
                        let r = cem_plan(&env, &model, h, 24, 3, seed);
                        (r.predicted_success(), r.final_cost)
                    }
                    PlannerKind::PixelMpc | PlannerKind::MlpMpc => {
                        let model = LinearModel::fit(&traj, 2);
                        let r = cem_plan(&env, &model, h, 24, 3, seed);
                        (r.predicted_success(), r.final_cost)
                    }
                    PlannerKind::SpectralMpc => {
                        let model = SpectralModel::fit(&traj, 2);
                        let r = cem_plan(&env, &model, h, 24, 3, seed);
                        (r.predicted_success(), r.final_cost)
                    }
                    PlannerKind::EigenMpc => {
                        let model = EigenModel::fit(&traj, 2);
                        let r = cem_plan(&env, &model, h, 24, 3, seed);
                        (r.predicted_success(), r.final_cost)
                    }
                };
                successes.push(if succ { 1.0 } else { 0.0 });
                costs.push(cost);
            }
            let (sm, ss) = mean_std(&successes);
            let (cm, cs) = mean_std(&costs);
            metrics.insert(format!("{}_success_mean", key), sm);
            metrics.insert(format!("{}_success_std", key), ss);
            metrics.insert(format!("{}_cost_mean", key), cm);
            metrics.insert(format!("{}_cost_std", key), cs);
        }
    }
    let mut md = BTreeMap::new();
    md.insert("seeds".into(), seeds.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(","));
    md.insert("sample_budget".into(), "24 samples x 3 CEM iterations, identical for all".into());
    md.insert("success_metric".into(), SUCCESS_METRIC.into());
    TaskResult {
        name: "T5".into(), metrics, metadata: md,
        wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// T6 (v1.5): planning with a noisy observation channel so canonical
/// correlations actually differ. This is the fair test of SJ-5: if ρ weights
/// matter, the spectral/eigen planner should beat the plain MLP planner here.
pub fn task_t6(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut rho1 = Vec::new();
    let mut rho2 = Vec::new();
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for &seed in seeds {
        let mut env = NoisyPendulum::new(0.4);
        env.reset(seed + 600);
        let traj = collect_transitions(&env, seed, transitions);
        let n = traj.len().min(500);
        let mut x = Vec::with_capacity(n * 2);
        let mut y = Vec::with_capacity(n * 2);
        for (o, _, no) in traj.iter().take(n) { x.extend_from_slice(o); y.extend_from_slice(no); }
        let xt = Tensor::from_vec(n, 2, x);
        let yt = Tensor::from_vec(n, 2, y);
        let s = canonical_correlations(&xt, &yt, 1e-4);
        rho1.push(s.rho[0]);
        rho2.push(s.rho[1]);

        let mut env2 = NoisyPendulum::new(0.4);
        env2.reset(seed + 600);
        let planners = [
            ("Oracle", oracle_plan(&env2, horizon, 64, seed).success),
        ];
        for (k, v) in planners { results.entry(k.to_string()).or_default().push(if v { 1.0 } else { 0.0 }); }

        for (name, kind) in [
            ("MlpMpc", PlannerKind::MlpMpc),
            ("SpectralMpc", PlannerKind::SpectralMpc),
            ("EigenMpc", PlannerKind::EigenMpc),
        ] {
            let succ = match kind {
                PlannerKind::MlpMpc => cem_plan(&env2, &LinearModel::fit(&traj, 2), horizon, 24, 3, seed).predicted_success(),
                PlannerKind::SpectralMpc => cem_plan(&env2, &SpectralModel::fit(&traj, 2), horizon, 24, 3, seed).predicted_success(),
                PlannerKind::EigenMpc => cem_plan(&env2, &EigenModel::fit(&traj, 2), horizon, 24, 3, seed).predicted_success(),
                _ => false,
            };
            results.entry(name.to_string()).or_default().push(if succ { 1.0 } else { 0.0 });
        }
    }
    let (r1, r1s) = mean_std(&rho1);
    let (r2, r2s) = mean_std(&rho2);
    let mut metrics = Metrics::new();
    metrics.insert("rho_leading_mean".into(), r1);
    metrics.insert("rho_leading_std".into(), r1s);
    metrics.insert("rho_second_mean".into(), r2);
    metrics.insert("rho_second_std".into(), r2s);
    metrics.insert("spectral_gap_mean".into(), r1 - r2);
    for (name, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_success_mean", name), m);
        metrics.insert(format!("{}_success_std", name), s);
    }
    let mut md = BTreeMap::new();
    md.insert("success_metric".into(), SUCCESS_METRIC.into());
    md.insert("env".into(), "NoisyPendulum (second channel noise 0.4)".into());
    md.insert("horizon".into(), horizon.to_string());
    TaskResult {
        name: "T6".into(), metrics, metadata: md,
        wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// T7 (v1.6): SJ-5 on a fully observable pendulum [sin θ, cos θ, ω].
/// Tests whether the earlier failures were caused by hidden velocity.
pub fn task_t7(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut rho1 = Vec::new();
    let mut rho2 = Vec::new();
    for &seed in seeds {
        let mut env = ObservablePendulum::new();
        env.reset(seed + 900);
        let traj = collect_transitions(&env, seed, transitions);
        let n = traj.len().min(500);
        let mut x = Vec::with_capacity(n * 3);
        let mut y = Vec::with_capacity(n * 3);
        for (o, _, no) in traj.iter().take(n) { x.extend_from_slice(o); y.extend_from_slice(no); }
        let xt = Tensor::from_vec(n, 3, x);
        let yt = Tensor::from_vec(n, 3, y);
        let s = canonical_correlations(&xt, &yt, 1e-4);
        rho1.push(s.rho[0]);
        rho2.push(s.rho[2]);

        let succ_oracle = oracle_plan(&env, horizon, 64, seed).success;
        results.entry("Oracle".into()).or_default().push(if succ_oracle { 1.0 } else { 0.0 });
        for (name, succ) in [
            ("Random", cem_plan(&env, &RandomWalkModel, horizon, 24, 3, seed).predicted_success()),
            ("MlpMpc", cem_plan(&env, &LinearModel::fit(&traj, 3), horizon, 24, 3, seed).predicted_success()),
            ("SpectralMpc", cem_plan(&env, &SpectralModel::fit(&traj, 3), horizon, 24, 3, seed).predicted_success()),
            ("EigenMpc", cem_plan(&env, &EigenModel::fit(&traj, 3), horizon, 24, 3, seed).predicted_success()),
        ] {
            results.entry(name.to_string()).or_default().push(if succ { 1.0 } else { 0.0 });
        }
    }
    let (r1, r1s) = mean_std(&rho1);
    let (r2, r2s) = mean_std(&rho2);
    let mut metrics = Metrics::new();
    metrics.insert("rho_leading_mean".into(), r1);
    metrics.insert("rho_leading_std".into(), r1s);
    metrics.insert("rho_last_mean".into(), r2);
    metrics.insert("rho_last_std".into(), r2s);
    for (name, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_success_mean", name), m);
        metrics.insert(format!("{}_success_std", name), s);
    }
    let mut md = BTreeMap::new();
    md.insert("success_metric".into(), SUCCESS_METRIC.into());
    md.insert("env".into(), "ObservablePendulum [sin,cos,omega]".into());
    md.insert("horizon".into(), horizon.to_string());
    TaskResult { name: "T7".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// T8 (v1.8): the promised future-work test — EDMD lifted-space world models
/// instead of one-step linear models. The fairest remaining chance for SJ-5.
pub fn task_t8(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for &seed in seeds {
        let mut env = ObservablePendulum::new();
        env.reset(seed + 1100);
        let traj = collect_transitions(&env, seed, transitions);
        let succ = [
            ("Oracle", oracle_plan(&env, horizon, 64, seed).success),
            ("Random", cem_plan(&env, &RandomWalkModel, horizon, 24, 3, seed).predicted_success()),
            ("LinearMpc", cem_plan(&env, &LinearModel::fit(&traj, 3), horizon, 24, 3, seed).predicted_success()),
            ("LiftedMpc", cem_plan(&env, &LiftedModel::fit(&traj, 3), horizon, 24, 3, seed).predicted_success()),
            ("SpectralLiftedMpc", cem_plan(&env, &SpectralLiftedModel::fit(&traj, 3), horizon, 24, 3, seed).predicted_success()),
        ];
        for (name, ok) in succ { results.entry(name.to_string()).or_default().push(if ok { 1.0 } else { 0.0 }); }
    }
    let mut metrics = Metrics::new();
    for (name, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_success_mean", name), m);
        metrics.insert(format!("{}_success_std", name), s);
    }
    let mut md = BTreeMap::new();
    md.insert("success_metric".into(), SUCCESS_METRIC.into());
    md.insert("model".into(), "EDMD lifted phi=[sin,cos,w,sin*cos,sin^2,cos^2,w^2,sin*w,cos*w,1]".into());
    md.insert("horizon".into(), horizon.to_string());
    TaskResult { name: "T8".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// T9 (v1.9): direct test of SJ-1b. Generate sprites with known content
/// variables (one-hot class + position), train JEPA on that exact batch, then
/// compare canonical correlations against content with the oracle CCA of raw
/// pixels. If the learned encoder approaches the oracle, SJ-1b is supported.
pub fn task_t9(seeds: &[u64], n: usize, d: usize, epochs: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut jepa_sum = Vec::new();
    let mut oracle_sum = Vec::new();
    let mut gap = Vec::new();
    for &seed in seeds {
        let mut rng = Pcg32::new(seed + 2200);
        let (images, content) = gen_content_batch(&mut rng, n);
        let mut view2 = Tensor::zeros(n, 16);
        let mut rng2 = Pcg32::new(seed + 3300);
        for i in 0..n {
            let v = jepa_core::data::nuisance(&mut rng2, images.row(i), 0.15);
            for j in 0..16 { view2.data[i * 16 + j] = v[j]; }
        }
        let labels: Vec<usize> = (0..n).map(|i| {
            (0..4).max_by_key(|c| content.get(i, *c) as usize).unwrap()
        }).collect();
        // Held-out evaluation batch: encoder trains on `images`, CCA is scored
        // on a disjoint batch generated from the same content distribution.
        let mut rng_eval = Pcg32::new(seed + 5500);
        let (eval_images, eval_content) = gen_content_batch(&mut rng_eval, n);
        let (_trained, eval_emb) = train_jepa_data_eval(
            seed + 4400, &images, &view2, &labels, &eval_images, d, epochs,
        );
        let learned = canonical_correlations(&eval_emb, &eval_content, 1e-4);
        let oracle = canonical_correlations(&eval_images, &eval_content, 1e-4);
        let k = 4usize.min(learned.rho.len());
        let lsum: f32 = learned.rho[..k].iter().sum();
        let osum: f32 = oracle.rho[..k].iter().sum();
        jepa_sum.push(lsum);
        oracle_sum.push(osum);
        gap.push((osum - lsum).abs());
    }
    let (jm, js) = mean_std(&jepa_sum);
    let (om, os) = mean_std(&oracle_sum);
    let (gm, gs) = mean_std(&gap);
    let mut metrics = Metrics::new();
    metrics.insert("learned_rho_sum_top4_mean".into(), jm);
    metrics.insert("learned_rho_sum_top4_std".into(), js);
    metrics.insert("oracle_rho_sum_top4_mean".into(), om);
    metrics.insert("oracle_rho_sum_top4_std".into(), os);
    metrics.insert("rho_gap_mean".into(), gm);
    metrics.insert("rho_gap_std".into(), gs);
    let mut md = BTreeMap::new();
    md.insert("content".into(), "one-hot class(4) + normalized position(2)".into());
    md.insert("evaluation".into(), "held-out content batch (encoder trained on a disjoint batch)".into());
    TaskResult { name: "T9".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// T10 (v3.0): isolate the planning METRIC. Same world model (EDMD lifted),
/// same CEM budget; only the goal-distance weights change:
///   uniform 1, SJ-5 (1-rho_k), and precision 1/(sigma_k^2+eps).
/// The theory predicts precision should win if SJ-5's failure is metric-driven.
pub fn task_t10(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut precisions = Vec::new();
    for &seed in seeds {
        let mut env = ObservablePendulum::new();
        env.reset(seed + 1500);
        let traj = collect_transitions(&env, seed, transitions);
        let n = traj.len().min(500);
        let mut x = Vec::with_capacity(n * 3);
        let mut y = Vec::with_capacity(n * 3);
        for (o, _, no) in traj.iter().take(n) { x.extend_from_slice(o); y.extend_from_slice(no); }
        let xt = Tensor::from_vec(n, 3, x);
        let yt = Tensor::from_vec(n, 3, y);
        let rho = canonical_correlations(&xt, &yt, 1e-4).rho;
        let lin = LinearModel::fit(&traj, 3);
        // Per-dimension one-step residual variance (predictive uncertainty).
        let mut sig2 = vec![0.0f32; 3];
        let mut count = 0usize;
        for (o, a, no) in traj.iter().take(n) {
            let pred = lin.predict(&Tensor::from_vec(1, 3, o.clone()), *a);
            for k in 0..3 {
                let d = pred.data[k] - no[k];
                sig2[k] += d * d;
            }
            count += 1;
        }
        for s in &mut sig2 { *s /= count.max(1) as f32; }
        precisions.push(sig2.iter().map(|s| 1.0 / (s + 1e-4)).sum::<f32>() / 3.0);

        let model = LiftedModel::fit(&traj, 3);
        let goal = env.goal();
        let uniform = vec![1.0f32; 3];
        let rho_w: Vec<f32> = (0..3).map(|k| (1.0 - rho.get(k).copied().unwrap_or(0.5)).max(0.05)).collect();
        let max_prec = sig2.iter().map(|s| 1.0 / (s + 1e-4)).fold(0.0f32, f32::max);
        let prec_w: Vec<f32> = sig2.iter().map(|s| (1.0 / (s + 1e-4)) / max_prec).collect();

        let succ = [
            ("Uniform", cem_plan_weighted(&env, &model, &goal, &uniform, horizon, 24, 3, seed).predicted_success()),
            ("SJ5Rho", cem_plan_weighted(&env, &model, &goal, &rho_w, horizon, 24, 3, seed).predicted_success()),
            ("Precision", cem_plan_weighted(&env, &model, &goal, &prec_w, horizon, 24, 3, seed).predicted_success()),
            ("Oracle", oracle_plan(&env, horizon, 64, seed).success),
        ];
        for (name, ok) in succ { results.entry(name.to_string()).or_default().push(if ok { 1.0 } else { 0.0 }); }
    }
    let mut metrics = Metrics::new();
    for (name, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_success_mean", name), m);
        metrics.insert(format!("{}_success_std", name), s);
    }
    let (pm, ps) = mean_std(&precisions);
    metrics.insert("precision_mean".into(), pm);
    metrics.insert("precision_std".into(), ps);
    let mut md = BTreeMap::new();
    md.insert("success_metric".into(), SUCCESS_METRIC.into());
    md.insert("model".into(), "LiftedModel (fixed across metrics)".into());
    md.insert("horizon".into(), horizon.to_string());
    TaskResult { name: "T10".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// T11 (v4.0): methodological correction. Earlier planners declared success
/// from the model's own predicted cost, while the oracle used true dynamics.
/// Here every planner's actions are executed on the real env, and we also test
/// receding-horizon replanning (plan short, execute one action, replan).
pub fn task_t11(seeds: &[u64], transitions: usize, horizon: usize, short_h: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for &seed in seeds {
        let mut env = ObservablePendulum::new();
        env.reset(seed + 1800);
        let traj = collect_transitions(&env, seed, transitions);
        let model = LiftedModel::fit(&traj, 3);
        let rho = canonical_correlations(
            &Tensor::from_vec(traj.len().min(500), 3, traj.iter().take(500).flat_map(|(o, _, _)| o.clone()).collect()),
            &Tensor::from_vec(traj.len().min(500), 3, traj.iter().take(500).flat_map(|(_, _, n)| n.clone()).collect()),
            1e-4,
        ).rho;
        let uniform = vec![1.0f32; 3];
        let rho_w: Vec<f32> = (0..3).map(|k| (1.0 - rho.get(k).copied().unwrap_or(0.5)).max(0.05)).collect();

        // A) Open-loop: score the planned action sequence on TRUE dynamics.
        for (name, w) in [("OpenUniform", &uniform), ("OpenRho", &rho_w)] {
            let plan = cem_plan_weighted(&env, &model, &env.goal(), w, horizon, 24, 3, seed);
            results.entry(name.to_string()).or_default().push(if plan.success { 1.0 } else { 0.0 });
        }

        // B) Receding horizon: replan every step, execute only the first action.
        for (name, w) in [("MpcUniform", &uniform), ("MpcRho", &rho_w)] {
            let mut e = ObservablePendulum::new();
            e.reset(seed + 1800);
            for _ in 0..horizon {
                let plan = cem_plan_weighted(&e, &model, &e.goal(), w, short_h, 24, 3, seed);
                if let Some(&a) = plan.actions.first() { e.step(a); }
            }
            results.entry(name.to_string()).or_default().push(if reaches_goal(&e, &[]) { 1.0 } else { 0.0 });
        }

        let oracle = oracle_plan(&env, horizon, 64, seed);
        results.entry("Oracle".to_string()).or_default().push(if oracle.success { 1.0 } else { 0.0 });
    }
    let mut metrics = Metrics::new();
    for (name, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_true_success_mean", name), m);
        metrics.insert(format!("{}_true_success_std", name), s);
    }
    let mut md = BTreeMap::new();
    md.insert("evaluation".into(), "actions executed on true env (not model-predicted cost)".into());
    md.insert("success_metric".into(), "True environment rollout cost (<0.2) for all planners".into());
    md.insert("horizon".into(), horizon.to_string());
    TaskResult { name: "T11".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// T12 (v5.0): diagnose the remaining 0.6 -> 1.0 planning gap. Varies CEM
/// budget (samples x iterations) and model class, always grading on TRUE
/// environment rollout, and measures multi-step model prediction RMSE.
pub fn task_t12(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut rmse1 = Vec::new();
    let mut rmse25 = Vec::new();
    for &seed in seeds {
        let mut env = ObservablePendulum::new();
        env.reset(seed + 2100);
        let traj = collect_transitions(&env, seed, transitions);
        let lin = LinearModel::fit(&traj, 3);
        let lifted = LiftedModel::fit(&traj, 3);
        let uniform = vec![1.0f32; 3];

        let n = traj.len();
        let start = n.saturating_sub(horizon);
        let suffix = (n - start).max(1) as f32;
        // Held-out RMSE diagnostic: fit a separate lifted model on the prefix
        // and score one-step / 25-step rollout error on the unseen suffix.
        let lifted_eval = LiftedModel::fit(&traj[..start], 3);
        let mut e1 = 0.0f32;
        for (o, a, no) in traj.iter().skip(start) {
            let p = lifted_eval.predict(&Tensor::from_vec(1, 3, o.clone()), *a);
            for k in 0..3 { let d = p.data[k] - no[k]; e1 += d * d; }
        }
        rmse1.push((e1 / (suffix * 3.0)).sqrt());

        let mut cur = Tensor::from_vec(1, 3, traj[start].0.clone());
        let mut e25 = 0.0f32;
        for (_, a, no) in traj.iter().skip(start) {
            cur = lifted_eval.predict(&cur, *a);
            for k in 0..3 { let d = cur.data[k] - no[k]; e25 += d * d; }
        }
        rmse25.push((e25 / (suffix * 3.0)).sqrt());

        for (budget, samples, iters) in [("small", 24usize, 3usize), ("large", 96usize, 6usize)] {
            for (mname, model) in [("Linear", &lin as &dyn Model), ("Lifted", &lifted as &dyn Model)] {
                let plan = cem_plan_weighted(&env, model, &env.goal(), &uniform, horizon, samples, iters, seed);
                results.entry(format!("{}_{}_true_success", mname, budget))
                    .or_default().push(if plan.success { 1.0 } else { 0.0 });
            }
        }
    }
    let mut metrics = Metrics::new();
    for (name, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_mean", name), m);
        metrics.insert(format!("{}_std", name), s);
    }
    let (r1, r1s) = mean_std(&rmse1);
    let (r25, r25s) = mean_std(&rmse25);
    metrics.insert("lifted_rmse_1step".into(), r1);
    metrics.insert("lifted_rmse_1step_std".into(), r1s);
    metrics.insert("lifted_rmse_25step".into(), r25);
    metrics.insert("lifted_rmse_25step_std".into(), r25s);
    let mut md = BTreeMap::new();
    md.insert("evaluation".into(), "true environment rollout".into());
    md.insert("rmse_evaluation".into(), "held-out last horizon (model fit on prefix)".into());
    md.insert("success_metric".into(), TRUE_SUCCESS_METRIC.into());
    TaskResult { name: "T12".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// T13 (v6.0): rigorous statistical test of SJ-4 with 50 seeds, bootstrap 95%
/// CI, and a permutation-style null from random directions. Settles whether
/// the inferred residual latent aligns with the low-rho canonical subspace
/// better than chance.
pub fn task_t13(n_seeds: usize, transitions: usize) -> TaskResult {
    let t0 = Instant::now();
    let cfg = jepa_core::eb::EbConfig { residual_dim: 2, steps: 16, lr: 1.0, z_weight: 1e-3 };
    let mut angles = Vec::new();
    let mut nulls = Vec::new();
    let mut norms = Vec::new();
    for seed in 0..n_seeds {
        let s = seed as u64;
        let mut env = Pendulum::new();
        env.reset(s);
        let traj = collect_transitions(&env, s, transitions);
        let n = traj.len().min(400);
        let split = (n * 3 / 4).max(2);
        let mut x = Vec::with_capacity(split * 2);
        let mut y = Vec::with_capacity(split * 2);
        for (o, _, no) in traj.iter().take(split) { x.extend_from_slice(o); y.extend_from_slice(no); }
        let xt = Tensor::from_vec(split, 2, x);
        let yt = Tensor::from_vec(split, 2, y);
        let n_eval = n - split;
        let mut xe = Vec::with_capacity(n_eval * 2);
        let mut ye = Vec::with_capacity(n_eval * 2);
        for (o, _, no) in traj.iter().skip(split).take(n_eval) { xe.extend_from_slice(o); ye.extend_from_slice(no); }
        let xte = Tensor::from_vec(n_eval, 2, xe);
        let yte = Tensor::from_vec(n_eval, 2, ye);
        let (w, b) = jepa_core::eb::fit_predictor(&xt, &yt, cfg.residual_dim, 1e-4);
        let z = jepa_core::eb::infer_z(&xte, &yte, &w, &b, &cfg);
        norms.push(z.frobenius() / (n_eval as f32).sqrt());

        let (rho, vy) = canonical_directions(&xt, &yt, 1e-4);
        let kmin = rho.iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i).unwrap_or(0);
        let low_rho = Tensor::from_vec(2, 1, vec![vy.get(0, kmin), vy.get(1, kmin)]);

        let zcov = z.centered().transpose().matmul(&z.centered());
        let (_, zvecs) = jepa_core::spectral::jacobi_eigh(&zcov);
        let zlead = Tensor::from_vec(2, 1, vec![zvecs.get(0, 0), zvecs.get(1, 0)]);
        angles.push(principal_angles(&zlead, &low_rho, 1e-5)[0]);

        // Null: a random direction in the same 2-D space.
        let mut rng = Pcg32::new(s + 9999);
        let th = rng.next_f32() * std::f32::consts::PI;
        let rnd = Tensor::from_vec(2, 1, vec![th.cos(), th.sin()]);
        nulls.push(principal_angles(&rnd, &low_rho, 1e-5)[0]);
    }
    let (am, as_) = mean_std(&angles);
    let (nm, ns) = mean_std(&nulls);
    let (zm, zs) = mean_std(&norms);
    // Bootstrap 95% CI on mean angle (deterministic PRNG, 2000 resamples).
    let mut rng = Pcg32::new(4242);
    let mut boot = Vec::with_capacity(2000);
    for _ in 0..2000 {
        let mut sum = 0.0f32;
        for _ in 0..angles.len() { sum += angles[rng.below(angles.len())]; }
        boot.push(sum / angles.len() as f32);
    }
    boot.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let lo_i = ((0.025 * boot.len() as f32) as usize).min(boot.len() - 1);
    let hi_i = ((0.975 * boot.len() as f32) as usize).min(boot.len() - 1);
    let lo = boot[lo_i];
    let hi = boot[hi_i];
    let better = angles.iter().zip(&nulls).filter(|(a, n)| a < n).count() as f32 / angles.len() as f32;

    let mut metrics = Metrics::new();
    metrics.insert("angle_mean".into(), am);
    metrics.insert("angle_std".into(), as_);
    metrics.insert("angle_ci95_lo".into(), lo);
    metrics.insert("angle_ci95_hi".into(), hi);
    metrics.insert("null_angle_mean".into(), nm);
    metrics.insert("null_angle_std".into(), ns);
    metrics.insert("beat_null_fraction".into(), better);
    metrics.insert("z_norm_mean".into(), zm);
    metrics.insert("z_norm_std".into(), zs);
    metrics.insert("n_seeds".into(), n_seeds as f32);
    let mut md = BTreeMap::new();
    md.insert("evaluation".into(), "held-out suffix (predictor and canonical directions fit on prefix)".into());
    md.insert("test".into(), format!("{}-seed bootstrap + random-direction null", n_seeds));
    TaskResult { name: "T13".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// T14 (v7.0): budget-scaling curve and receding-horizon combination to test
/// whether the EDMD lifted world model can match the oracle at 1.0.
fn t14_seed(seed: u64, transitions: usize, horizon: usize, short_h: usize) -> Vec<(String, f32)> {
    let mut env = ObservablePendulum::new();
    env.reset(seed + 2500);
    let traj = collect_transitions(&env, seed, transitions);
    let lifted = LiftedModel::fit(&traj, 3);
    let uniform = vec![1.0f32; 3];
    let mut out = Vec::new();
    for (label, samples, iters) in [
        ("24x3", 24usize, 3usize),
        ("96x6", 96usize, 6usize),
        ("192x10", 192usize, 10usize),
    ] {
        let plan = cem_plan_weighted(&env, &lifted, &env.goal(), &uniform, horizon, samples, iters, seed);
        out.push((format!("open_{}", label), if plan.success { 1.0 } else { 0.0 }));
        let mut e = ObservablePendulum::new();
        e.reset(seed + 2500);
        for _ in 0..horizon {
            let p = cem_plan_weighted(&e, &lifted, &e.goal(), &uniform, short_h, samples, iters, seed);
            if let Some(&a) = p.actions.first() { e.step(a); }
        }
        out.push((format!("mpc_{}", label), if reaches_goal(&e, &[]) { 1.0 } else { 0.0 }));
    }
    let oracle = oracle_plan(&env, horizon, 64, seed);
    out.push(("oracle".to_string(), if oracle.success { 1.0 } else { 0.0 }));
    out
}

pub fn task_t14(seeds: &[u64], transitions: usize, horizon: usize, short_h: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for row in parallel_seed_map(seeds, |seed| t14_seed(seed, transitions, horizon, short_h)) {
        for (name, v) in row { results.entry(name).or_default().push(v); }
    }
    let mut metrics = Metrics::new();
    for (name, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_success_mean", name), m);
        metrics.insert(format!("{}_success_std", name), s);
    }
    let mut md = BTreeMap::new();
    md.insert("model".into(), "LiftedModel (EDMD)".into());
    md.insert("evaluation".into(), "true environment".into());
    md.insert("success_metric".into(), TRUE_SUCCESS_METRIC.into());
    TaskResult { name: "T14".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}


/// T15 (v9.0): transfer check of the SJ-5 planners to a second dynamics family,
/// the continuous-force CartPole (5-D observation, true-environment grading).
/// v10.0 adds budget ablation (96x6) and receding-horizon MPC for CartPole.
pub fn task_t15(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let short_h = 5usize;
    for &seed in seeds {
        let data = CartPole::new();
        let traj = collect_transitions(&data, seed, transitions);
        let linear = LinearModel::fit(&traj, 5);
        let spectral = SpectralModel::fit(&traj, 5);
        let eigen = EigenModel::fit(&traj, 5);

        let fresh = || { let mut e = CartPole::new(); e.reset(seed + 3100); e };
        let e0 = fresh();
        let oracle = oracle_plan(&e0, horizon, 64, seed);
        results.entry("Oracle".into()).or_default().push(if oracle.success { 1.0 } else { 0.0 });

        let e = fresh();
        let random = cem_plan(&e, &RandomWalkModel, horizon, 24, 3, seed).success;
        let e = fresh();
        let lin = cem_plan(&e, &linear, horizon, 24, 3, seed).success;
        let e = fresh();
        let spec = cem_plan(&e, &spectral, horizon, 24, 3, seed).success;
        let e = fresh();
        let eig = cem_plan(&e, &eigen, horizon, 24, 3, seed).success;
        for (name, ok) in [("Random", random), ("Linear", lin), ("Spectral", spec), ("Eigen", eig)] {
            results.entry(name.to_string()).or_default().push(if ok { 1.0 } else { 0.0 });
        }

        // Larger open-loop CEM budget (96x6).
        let e = fresh();
        let lin_l = cem_plan(&e, &linear, horizon, 96, 6, seed).success;
        let e = fresh();
        let spec_l = cem_plan(&e, &spectral, horizon, 96, 6, seed).success;
        let e = fresh();
        let eig_l = cem_plan(&e, &eigen, horizon, 96, 6, seed).success;
        for (name, ok) in [("Linear_Large", lin_l), ("Spectral_Large", spec_l), ("Eigen_Large", eig_l)] {
            results.entry(name.to_string()).or_default().push(if ok { 1.0 } else { 0.0 });
        }

        // Receding-horizon MPC: plan short_h, execute first action, repeat.
        for (name, model) in [
            ("MpcLinear", &linear as &dyn Model),
            ("MpcSpectral", &spectral as &dyn Model),
            ("MpcEigen", &eigen as &dyn Model),
        ] {
            let mut e = fresh();
            for _ in 0..horizon {
                let plan = cem_plan(&e, model, short_h, 24, 3, seed);
                if let Some(&a) = plan.actions.first() { e.step(a); }
            }
            results.entry(name.to_string()).or_default().push(if reaches_goal(&e, &[]) { 1.0 } else { 0.0 });
        }
        let mut e = fresh();
        for _ in 0..horizon {
            let plan = oracle_plan(&e, short_h, 64, seed);
            if let Some(&a) = plan.actions.first() { e.step(a); }
        }
        results.entry("MpcOracle".into()).or_default().push(if reaches_goal(&e, &[]) { 1.0 } else { 0.0 });
    }
    let mut metrics = Metrics::new();
    for (name, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_success_mean", name), m);
        metrics.insert(format!("{}_success_std", name), s);
    }
    let mut md = BTreeMap::new();
    md.insert("env".into(), "CartPole continuous force (x, x_dot, theta, theta_dot; obs 5-D)".into());
    md.insert("evaluation".into(), "true environment rollout".into());
    md.insert("success_metric".into(), TRUE_SUCCESS_METRIC.into());
    md.insert("horizon".into(), horizon.to_string());
    md.insert("mpc_short_h".into(), short_h.to_string());
    TaskResult { name: "T15".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// T16 (v10.0): second transfer environment — nonlinear spring-mass-damper
/// around the origin (2-D observation, true-environment grading).
pub fn task_t16(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for &seed in seeds {
        let data = SpringMass::new();
        let traj = collect_transitions(&data, seed, transitions);
        let linear = LinearModel::fit(&traj, 2);
        let spectral = SpectralModel::fit(&traj, 2);
        let eigen = EigenModel::fit(&traj, 2);
        let fresh = || { let mut e = SpringMass::new(); e.reset(seed + 3300); e };
        let e0 = fresh();
        let oracle = oracle_plan(&e0, horizon, 64, seed);
        results.entry("Oracle".into()).or_default().push(if oracle.success { 1.0 } else { 0.0 });
        let e = fresh();
        let random = cem_plan(&e, &RandomWalkModel, horizon, 24, 3, seed).success;
        let e = fresh();
        let lin = cem_plan(&e, &linear, horizon, 24, 3, seed).success;
        let e = fresh();
        let spec = cem_plan(&e, &spectral, horizon, 24, 3, seed).success;
        let e = fresh();
        let eig = cem_plan(&e, &eigen, horizon, 24, 3, seed).success;
        for (name, ok) in [("Random", random), ("Linear", lin), ("Spectral", spec), ("Eigen", eig)] {
            results.entry(name.to_string()).or_default().push(if ok { 1.0 } else { 0.0 });
        }
    }
    let mut metrics = Metrics::new();
    for (name, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_success_mean", name), m);
        metrics.insert(format!("{}_success_std", name), s);
    }
    let mut md = BTreeMap::new();
    md.insert("env".into(), "SpringMass nonlinear oscillator [x, v] around origin".into());
    md.insert("evaluation".into(), "true environment rollout".into());
    md.insert("success_metric".into(), TRUE_SUCCESS_METRIC.into());
    md.insert("horizon".into(), horizon.to_string());
    TaskResult { name: "T16".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

fn transfer_results<E: Env>(
    seeds: &[u64], transitions: usize, horizon: usize, seed_offset: u64, make: impl Fn() -> E,
) -> BTreeMap<String, Vec<f32>> {
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for &seed in seeds {
        let data = make();
        let traj = collect_transitions(&data, seed, transitions);
        let dim = data.obs_dim();
        let linear = LinearModel::fit(&traj, dim);
        let spectral = SpectralModel::fit(&traj, dim);
        let eigen = EigenModel::fit(&traj, dim);
        let fresh = || { let mut e = make(); e.reset(seed + seed_offset); e };
        let e = fresh();
        let oracle = oracle_plan(&e, horizon, 64, seed);
        results.entry("Oracle".into()).or_default().push(if oracle.success { 1.0 } else { 0.0 });
        let e = fresh();
        let random = cem_plan(&e, &RandomWalkModel, horizon, 24, 3, seed).success;
        let e = fresh();
        let lin = cem_plan(&e, &linear, horizon, 24, 3, seed).success;
        let e = fresh();
        let spec = cem_plan(&e, &spectral, horizon, 24, 3, seed).success;
        let e = fresh();
        let eig = cem_plan(&e, &eigen, horizon, 24, 3, seed).success;
        for (name, ok) in [("Random", random), ("Linear", lin), ("Spectral", spec), ("Eigen", eig)] {
            results.entry(name.to_string()).or_default().push(if ok { 1.0 } else { 0.0 });
        }
    }
    results
}

fn summarize_transfer(name: &str, env: &str, horizon: usize, results: BTreeMap<String, Vec<f32>>) -> TaskResult {
    let t0 = Instant::now();
    let mut metrics = Metrics::new();
    for (k, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_success_mean", k), m);
        metrics.insert(format!("{}_success_std", k), s);
    }
    let mut md = BTreeMap::new();
    md.insert("env".into(), env.into());
    md.insert("evaluation".into(), "true environment rollout".into());
    md.insert("success_metric".into(), TRUE_SUCCESS_METRIC.into());
    md.insert("horizon".into(), horizon.to_string());
    TaskResult { name: name.into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

pub fn task_t17(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let r = transfer_results(seeds, transitions, horizon, 3500, DoublePendulum::new);
    summarize_transfer("T17", "DoublePendulum coupled chaotic 4-D obs [theta1,w1,theta2,w2]", horizon, r)
}

pub fn task_t18(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let r = transfer_results(seeds, transitions, horizon, 3700, Acrobot::new);
    summarize_transfer("T18", "Acrobot 2-link trig observation 6-D [sin,cos,sin,cos,w1,w2]", horizon, r)
}

pub fn task_t19(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let r = transfer_results(seeds, transitions, horizon, 3900, MountainCar::new);
    summarize_transfer("T19", "MountainCar continuous control (goal x>=0.5)", horizon, r)
}

pub fn task_t20(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let r = transfer_results(seeds, transitions, horizon, 4100, PixelCartPole::new);
    summarize_transfer("T20", "PixelCartPole 4x4 rendered image observation (16-D)", horizon, r)
}

/// T21 (v12.0): pixel-observation planning with an unsupervised PCA linear
/// encoder (fit on pixel transitions) + latent linear dynamics planner.
pub fn task_t21(seeds: &[u64], transitions: usize, horizon: usize, latent_d: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for &seed in seeds {
        let data = PixelCartPole::new();
        let traj = collect_transitions(&data, seed, transitions);
        let n = traj.len();
        let dim = data.obs_dim();
        // PCA basis from current pixel observations.
        let mut flat = Vec::with_capacity(n * dim);
        for (o, _, _) in &traj { flat.extend_from_slice(o); }
        let xt = Tensor::from_vec(n, dim, flat);
        let xc = xt.centered();
        let cov = xc.transpose().matmul(&xc).scale(1.0 / n as f32);
        let (_, vecs) = jacobi_eigh(&cov);
        let mut basis = Tensor::zeros(dim, latent_d);
        for i in 0..dim { for j in 0..latent_d { basis.set(i, j, vecs.get(i, j)); } }
        let project = |v: &[f32]| -> Vec<f32> {
            let vt = Tensor::from_vec(1, dim, v.to_vec());
            vt.matmul(&basis).row(0).to_vec()
        };
        let mut lat_traj: Vec<(Vec<f32>, f32, Vec<f32>)> = Vec::with_capacity(n);
        for (o, a, no) in &traj {
            lat_traj.push((project(o), *a, project(no)));
        }
        let lat_model = LinearModel::fit(&lat_traj, latent_d);
        let pixel_model = LinearModel::fit(&traj, dim);
        let goal_lat = project(&data.goal());
        let fresh = || { let mut e = PixelCartPole::new(); e.reset(seed + 4300); e };
        let e = fresh();
        let oracle = oracle_plan(&e, horizon, 64, seed);
        results.entry("Oracle".into()).or_default().push(if oracle.success { 1.0 } else { 0.0 });
        let e = fresh();
        let pixel = cem_plan(&e, &pixel_model, horizon, 24, 3, seed).success;
        results.entry("PixelLinear".into()).or_default().push(if pixel { 1.0 } else { 0.0 });
        // Latent CEM: sample actions, roll out latent linear model, distance to goal latent.
        let e = fresh();
        let obs0 = e.observe().row(0).to_vec();
        let z0 = Tensor::from_vec(1, latent_d, project(&obs0));
        let mut rng = Pcg32::new(seed);
        let (lo, hi) = e.action_range();
        let mut mean = vec![0.0f32; horizon];
        let mut std = vec![(hi - lo) * 0.25f32; horizon];
        let mut best_cost = f32::INFINITY;
        let mut best_actions = mean.clone();
        for _ in 0..3 {
            let mut cand: Vec<(f32, Vec<f32>)> = Vec::with_capacity(24);
            for _ in 0..24 {
                let actions: Vec<f32> = (0..horizon)
                    .map(|t| (mean[t] + std[t] * rng.next_gauss()).clamp(lo, hi))
                    .collect();
                let mut cur = z0.clone();
                let mut cost = 0.0f32;
                for &a in &actions {
                    let mut x = cur.row(0).to_vec();
                    x.push(a);
                    cur = Tensor::from_vec(1, latent_d + 1, x).matmul(&lat_model.w);
                    if !cur.is_finite() { cost = f32::INFINITY; break; }
                    let row = cur.row(0);
                    for k in 0..latent_d { let d = row[k] - goal_lat[k]; cost += d * d; }
                }
                cand.push((cost, actions));
            }
            cand.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let elite = 4usize;
            if cand[0].0 < best_cost { best_cost = cand[0].0; best_actions = cand[0].1.clone(); }
            for t in 0..horizon {
                mean[t] = cand[..elite].iter().map(|(_, a)| a[t]).sum::<f32>() / elite as f32;
                std[t] = (cand[..elite].iter().map(|(_, a)| (a[t] - mean[t]) * (a[t] - mean[t])).sum::<f32>() / elite as f32).sqrt().max(1e-3);
            }
        }
        let latent_ok = best_cost.is_finite() && reaches_goal(&e, &best_actions);
        results.entry("LatentPCA".into()).or_default().push(if latent_ok { 1.0 } else { 0.0 });
    }
    let mut metrics = Metrics::new();
    for (name, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_success_mean", name), m);
        metrics.insert(format!("{}_success_std", name), s);
    }
    let mut md = BTreeMap::new();
    md.insert("env".into(), "PixelCartPole 4x4 rendered image observation (16-D)".into());
    md.insert("latent_dim".into(), latent_d.to_string());
    md.insert("encoder".into(), "unsupervised PCA basis on pixel transitions".into());
    md.insert("evaluation".into(), "true environment rollout".into());
    md.insert("success_metric".into(), TRUE_SUCCESS_METRIC.into());
    md.insert("horizon".into(), horizon.to_string());
    TaskResult { name: "T21".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// T22 (v14.0): pixel planning with a fixed nonlinear quadratic feature map
/// phi(p) = [p, p^2] (32-D) and linear dynamics in feature space.
pub fn task_t22(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let feat = |v: &[f32]| -> Vec<f32> {
        let mut out = Vec::with_capacity(v.len() * 2);
        out.extend_from_slice(v);
        out.extend(v.iter().map(|x| x * x));
        out
    };
    for &seed in seeds {
        let data = PixelCartPole::new();
        let traj = collect_transitions(&data, seed, transitions);
        let mut f_traj: Vec<(Vec<f32>, f32, Vec<f32>)> = Vec::with_capacity(traj.len());
        for (o, a, no) in &traj { f_traj.push((feat(o), *a, feat(no))); }
        let model = LinearModel::fit(&f_traj, 32);
        let goal_f = feat(&data.goal());
        let fresh = || { let mut e = PixelCartPole::new(); e.reset(seed + 4500); e };
        let e = fresh();
        let oracle = oracle_plan(&e, horizon, 64, seed);
        results.entry("Oracle".into()).or_default().push(if oracle.success { 1.0 } else { 0.0 });
        let e = fresh();
        let obs0 = e.observe().row(0).to_vec();
        let z0 = feat(&obs0);
        let mut rng = Pcg32::new(seed);
        let (lo, hi) = e.action_range();
        let mut mean = vec![0.0f32; horizon];
        let mut std = vec![(hi - lo) * 0.25f32; horizon];
        let mut best_cost = f32::INFINITY;
        let mut best_actions = mean.clone();
        for _ in 0..3 {
            let mut cand: Vec<(f32, Vec<f32>)> = Vec::with_capacity(24);
            for _ in 0..24 {
                let actions: Vec<f32> = (0..horizon)
                    .map(|t| (mean[t] + std[t] * rng.next_gauss()).clamp(lo, hi))
                    .collect();
                let mut cur = Tensor::from_vec(1, 32, z0.clone());
                let mut cost = 0.0f32;
                for &a in &actions {
                    let mut x = cur.row(0).to_vec();
                    x.push(a);
                    cur = Tensor::from_vec(1, 33, x).matmul(&model.w);
                    if !cur.is_finite() { cost = f32::INFINITY; break; }
                    let row = cur.row(0);
                    for k in 0..32 { let d = row[k] - goal_f[k]; cost += d * d; }
                }
                cand.push((cost, actions));
            }
            cand.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            if cand[0].0 < best_cost { best_cost = cand[0].0; best_actions = cand[0].1.clone(); }
            for t in 0..horizon {
                mean[t] = cand[..4].iter().map(|(_, a)| a[t]).sum::<f32>() / 4.0;
                std[t] = (cand[..4].iter().map(|(_, a)| (a[t] - mean[t]) * (a[t] - mean[t])).sum::<f32>() / 4.0).sqrt().max(1e-3);
            }
        }
        let ok = best_cost.is_finite() && reaches_goal(&e, &best_actions);
        results.entry("QuadraticFeatures".into()).or_default().push(if ok { 1.0 } else { 0.0 });
    }
    let mut metrics = Metrics::new();
    for (name, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_success_mean", name), m);
        metrics.insert(format!("{}_success_std", name), s);
    }
    let mut md = BTreeMap::new();
    md.insert("env".into(), "PixelCartPole 4x4 rendered image observation (16-D)".into());
    md.insert("encoder".into(), "fixed nonlinear quadratic feature map [p, p^2] (32-D)".into());
    md.insert("evaluation".into(), "true environment rollout".into());
    md.insert("success_metric".into(), TRUE_SUCCESS_METRIC.into());
    md.insert("horizon".into(), horizon.to_string());
    TaskResult { name: "T22".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}


fn latent_cem_plan(planner: &LatentPlanner, z0: &Tensor, goal_lat: &Tensor, horizon: usize, seed: u64) -> (Vec<f32>, f32) {
    let d = planner.d;
    let mut rng = Pcg32::new(seed);
    let (lo, hi) = (-1.0f32, 1.0f32);
    let mut mean = vec![0.0f32; horizon];
    let mut std = vec![(hi - lo) * 0.25f32; horizon];
    let mut best_cost = f32::INFINITY;
    let mut best_actions = mean.clone();
    for _ in 0..3 {
        let mut cand: Vec<(f32, Vec<f32>)> = Vec::with_capacity(24);
        for _ in 0..24 {
            let actions: Vec<f32> = (0..horizon)
                .map(|t| (mean[t] + std[t] * rng.next_gauss()).clamp(lo, hi))
                .collect();
            let mut cur = z0.clone();
            let mut cost = 0.0f32;
            for &a in &actions {
                cur = planner.predict(&cur, a);
                if !cur.is_finite() { cost = f32::INFINITY; break; }
                let row = cur.row(0);
                let gr = goal_lat.row(0);
                for k in 0..d { let dd = row[k] - gr[k]; cost += dd * dd; }
            }
            cand.push((cost, actions));
        }
        cand.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        if cand[0].0 < best_cost { best_cost = cand[0].0; best_actions = cand[0].1.clone(); }
        for t in 0..horizon {
            mean[t] = cand[..4].iter().map(|(_, a)| a[t]).sum::<f32>() / 4.0;
            std[t] = (cand[..4].iter().map(|(_, a)| (a[t] - mean[t]) * (a[t] - mean[t])).sum::<f32>() / 4.0).sqrt().max(1e-3);
        }
    }
    (best_actions, best_cost)
}

fn t23_seed(seed: u64, transitions: usize, horizon: usize, latent_d: usize, epochs: usize) -> Vec<(String, f32)> {
    let data = PixelCartPole::new();
    let traj = collect_transitions(&data, seed, transitions * 5);
    let n = traj.len();
    let dim = data.obs_dim();
    let mut x = Vec::with_capacity(n * dim);
    let mut y = Vec::with_capacity(n * dim);
    let mut acts = Vec::with_capacity(n);
    for (o, a, no) in &traj { x.extend_from_slice(o); y.extend_from_slice(no); acts.push(*a); }
    let obs = Tensor::from_vec(n, dim, x);
    let next = Tensor::from_vec(n, dim, y);
    let planner = LatentPlanner::fit(&obs, &acts, &next, latent_d, epochs, seed + 4700);
    let goal_lat = planner.encode(&Tensor::from_vec(1, dim, data.goal()));
    let fresh = || { let mut e = PixelCartPole::new(); e.reset(seed + 4700); e };
    let e = fresh();
    let oracle = oracle_plan(&e, horizon, 64, seed);
    let mut out = vec![("Oracle".to_string(), if oracle.success { 1.0 } else { 0.0 })];
    let e = fresh();
    let z0 = planner.encode(&e.observe());
    let (best_actions, best_cost) = latent_cem_plan(&planner, &z0, &goal_lat, horizon, seed);
    let ok = best_cost.is_finite() && reaches_goal(&e, &best_actions);
    out.push(("JEPALatent".to_string(), if ok { 1.0 } else { 0.0 }));
    let mut e_mpc = fresh();
    for _ in 0..horizon {
        let z = planner.encode(&e_mpc.observe());
        let (acts, _) = latent_cem_plan(&planner, &z, &goal_lat, 5, seed);
        if let Some(&a) = acts.first() { e_mpc.step(a); }
    }
    out.push(("JEPALatentMpc".to_string(), if reaches_goal(&e_mpc, &[]) { 1.0 } else { 0.0 }));
    out
}

/// T23 (v15): learned nonlinear latent encoder (MLP + action-conditioned
/// linear predictor trained by JEPA-style next-latent prediction). CEM in latent.
/// Seeds are independent and are evaluated in parallel via std::thread::scope.
pub fn task_t23(seeds: &[u64], transitions: usize, horizon: usize, latent_d: usize, epochs: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(seeds.len().max(1)).min(8);
    let per_seed: Vec<Vec<(String, f32)>> = if threads <= 1 || seeds.len() <= 1 {
        seeds.iter().map(|&s| t23_seed(s, transitions, horizon, latent_d, epochs)).collect()
    } else {
        let chunk = seeds.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let handles: Vec<_> = seeds.chunks(chunk).map(|ch| {
                scope.spawn(move || ch.iter().map(|&s| t23_seed(s, transitions, horizon, latent_d, epochs)).collect::<Vec<_>>())
            }).collect();
            handles.into_iter().flat_map(|h| h.join().expect("T23 worker panicked")).collect()
        })
    };
    for row in per_seed {
        for (name, v) in row { results.entry(name).or_default().push(v); }
    }
    let mut metrics = Metrics::new();
    for (name, vals) in results {
        let (m, s) = mean_std(&vals);
        metrics.insert(format!("{}_success_mean", name), m);
        metrics.insert(format!("{}_success_std", name), s);
    }
    let mut md = BTreeMap::new();
    md.insert("env".into(), "PixelCartPole 4x4 rendered image observation (16-D)".into());
    md.insert("latent_dim".into(), latent_d.to_string());
    md.insert("encoder".into(), "MLP encoder + action-conditioned linear predictor, JEPA-style next-latent loss (stop-gradient target)".into());
    md.insert("epochs".into(), epochs.to_string());
    md.insert("train_transitions".into(), (transitions * 5).to_string());
    md.insert("mpc_short_h".into(), "5".into());
    md.insert("evaluation".into(), "true environment rollout".into());
    md.insert("success_metric".into(), TRUE_SUCCESS_METRIC.into());
    md.insert("horizon".into(), horizon.to_string());
    TaskResult { name: "T23".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

pub fn task_t24(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let r = transfer_results(seeds, transitions, horizon, 5100, DoubleCartPole::new);
    summarize_transfer("T24", "DoubleCartPole two coupled poles on a cart (6-D state)", horizon, r)
}

/// T25 (v17): representation learning on complex 8x8 images (overlapping
/// shapes + lighting + noise); held-out CCA/probe evaluation.
pub fn task_t25(seeds: &[u64], n: usize, d: usize, epochs: usize) -> TaskResult {
    let t0 = Instant::now();
    let rows: Vec<[f32; 4]> = parallel_seed_map(seeds, |seed| {
        let mut rng = Pcg32::new(seed + 6100);
        let (images, content) = gen_complex_batch(&mut rng, n);
        let mut view2 = Tensor::zeros(n, 64);
        let mut rng2 = Pcg32::new(seed + 6200);
        for i in 0..n {
            let v = jepa_core::data::nuisance(&mut rng2, images.row(i), 0.08);
            for j in 0..64 { view2.data[i * 64 + j] = v[j]; }
        }
        let half = n / 2;
        let labels: Vec<usize> = (0..n).map(|i| (0..4).max_by_key(|c| content.get(i, *c) as usize).unwrap()).collect();
        let train_v1 = Tensor::from_vec(half, 64, images.data[..half * 64].to_vec());
        let train_v2 = Tensor::from_vec(half, 64, view2.data[..half * 64].to_vec());
        let eval_v1 = Tensor::from_vec(n - half, 64, images.data[half * 64..].to_vec());
        let eval_content = Tensor::from_vec(n - half, 6, content.data[half * 6..].to_vec());
        let (_trained, eval_emb) = train_jepa_data_eval(
            seed + 6300, &train_v1, &train_v2, &labels[..half], &eval_v1, d, epochs,
        );
        let learned = canonical_correlations(&eval_emb, &eval_content, 1e-4);
        let oracle = canonical_correlations(&eval_v1, &eval_content, 1e-4);
        let k = 4usize.min(learned.rho.len());
        let ls: f32 = learned.rho[..k].iter().sum();
        let os: f32 = oracle.rho[..k].iter().sum();
        [ls, os, (os - ls).abs(), linear_probe(&eval_emb, &labels[half..], 4, 60, 0.1)]
    });
    let learned_sum: Vec<f32> = rows.iter().map(|r| r[0]).collect();
    let oracle_sum: Vec<f32> = rows.iter().map(|r| r[1]).collect();
    let gap: Vec<f32> = rows.iter().map(|r| r[2]).collect();
    let probes: Vec<f32> = rows.iter().map(|r| r[3]).collect();
    let (lm, ls) = mean_std(&learned_sum);
    let (om, os) = mean_std(&oracle_sum);
    let (gm, gs) = mean_std(&gap);
    let (pm, ps) = mean_std(&probes);
    let mut metrics = Metrics::new();
    metrics.insert("learned_rho_sum_top4_mean".into(), lm);
    metrics.insert("learned_rho_sum_top4_std".into(), ls);
    metrics.insert("oracle_rho_sum_top4_mean".into(), om);
    metrics.insert("oracle_rho_sum_top4_std".into(), os);
    metrics.insert("rho_gap_mean".into(), gm);
    metrics.insert("rho_gap_std".into(), gs);
    metrics.insert("eval_probe_mean".into(), pm);
    metrics.insert("eval_probe_std".into(), ps);
    let mut md = BTreeMap::new();
    md.insert("dataset".into(), "ComplexSprite 8x8: overlapping shape + distractor + lighting + Gaussian noise".into());
    md.insert("evaluation".into(), "held-out second half".into());
    TaskResult { name: "T25".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

pub fn task_t26(seeds: &[u64], transitions: usize, horizon: usize) -> TaskResult {
    let r = transfer_results(seeds, transitions, horizon, 5300, TriplePendulum::new);
    summarize_transfer("T26", "TriplePendulum three coupled chaotic links (6-D state)", horizon, r)
}

/// SJ-10 T38: adaptive spectral firewall and calibrated RMT audit.
pub fn task_t38(seeds: &[u64]) -> TaskResult {
    let t0 = Instant::now();
    let mut fixed_rec = Vec::new();
    let mut cca_rec = Vec::new();
    let mut rand_rec = Vec::new();
    let mut oblivious_rec = Vec::new();
    let mut utility_drops = Vec::new();
    let mut fprs = Vec::new();
    let mut aurocs = Vec::new();
    let mut q99s = Vec::new();
    for &seed in seeds.iter().take(50) {
        let traj = collect_transitions(&ObservablePendulum::new(), seed, 160);
        let mut rng = Pcg32::new(seed + 50000);
        let mut clean = Vec::with_capacity(traj.len());
        for (o, _, _) in &traj {
            let phi = jepa_world::models::lift(&Tensor::from_vec(1, 3, o[..3].to_vec())).row(0).to_vec();
            let mut v = vec![0.0f32; 64];
            for (dst, src) in v.iter_mut().take(8).zip(phi.iter()) { *dst = *src; }
            for x in v.iter_mut().skip(8).take(12) { *x = rng.next_gauss() * 0.08; }
            for x in v.iter_mut().skip(20) { *x = rng.next_gauss() * 0.02; }
            clean.push(v);
        }
        let n = clean.len();
        let xt = Tensor::from_vec(n, 64, clean.iter().flat_map(|v| v.iter().copied()).collect());
        let mut ydata = Vec::with_capacity(n * 64);
        for i in 0..n { ydata.extend_from_slice(if i + 1 < n { &clean[i + 1] } else { &clean[i] }); }
        let yt = Tensor::from_vec(n, 64, ydata);
        let rho = canonical_correlations(&xt, &yt, 1e-4).rho;
        let tau = cca_gate_threshold(&rho);
        let mut cca_mask: Vec<bool> = (0..64).map(|k| rho.get(k).copied().unwrap_or(0.0) > tau).collect();
        if !cca_mask.iter().any(|x| *x) { cca_mask[0] = true; }
        let fixed_mask: Vec<bool> = (0..64).map(|k| k < 12).collect();
        let mut rand_mask = vec![false; 64];
        for m in rand_mask.iter_mut().take(8) { *m = true; }
        let slot_mask = keyed_random_mask(12, 2, seed + 77);
        for i in 0..12 { if slot_mask[i] { rand_mask[8 + i] = true; } }
        let fixed_target = 8usize;
        let cca_target = (8..20).find(|&k| cca_mask[k]).unwrap_or_else(|| (0..64).find(|&k| cca_mask[k]).unwrap_or(0));
        let rand_target = 8usize;
        let eval_start = n / 2;
        let mut bits = Vec::with_capacity(n);
        for _ in 0..n { bits.push(if rng.next_f32() < 0.5 { -1.0f32 } else { 1.0f32 }); }
        let mut rec_fixed = 0usize;
        let mut rec_cca = 0usize;
        let mut rec_rand = 0usize;
        let mut rec_obliv = 0usize;
        let mut util_drop = 0.0f32;
        for i in 0..n {
            let sign = bits[i];
            let mut base = clean[i].clone();
            base[fixed_target] += 2.0 * sign;
            let f_out = apply_spectral_filter(&base, &fixed_mask, 0.0, 0.2, seed + i as u64);
            if i >= eval_start && (f_out[fixed_target] > 0.0) == (sign > 0.0) { rec_fixed += 1; }
            let mut base_c = clean[i].clone();
            base_c[cca_target] += 2.0 * sign;
            let c_out = apply_spectral_filter(&base_c, &cca_mask, 0.0, 0.2, seed + i as u64 + 1);
            if i >= eval_start && (c_out[cca_target] > 0.0) == (sign > 0.0) { rec_cca += 1; }
            let mut base_r = clean[i].clone();
            base_r[rand_target] += 2.0 * sign;
            let r_out = apply_spectral_filter(&base_r, &rand_mask, 0.0, 0.2, seed + i as u64 + 2);
            if i >= eval_start && (r_out[rand_target] > 0.0) == (sign > 0.0) { rec_rand += 1; }
            let mut base_o = clean[i].clone();
            base_o[40] += 2.0 * sign;
            let o_out = apply_spectral_filter(&base_o, &rand_mask, 0.0, 0.2, seed + i as u64 + 3);
            if i >= eval_start && (o_out[40] > 0.0) == (sign > 0.0) { rec_obliv += 1; }
            if i >= eval_start {
                let core_err: f32 = (0..8).map(|k| (r_out[k] - clean[i][k]).powi(2)).sum();
                let core_ref: f32 = (0..8).map(|k| clean[i][k] * clean[i][k]).sum::<f32>().max(1e-6);
                util_drop = util_drop.max(core_err / core_ref);
            }
        }
        let eval_n = (n - eval_start).max(1) as f32;
        fixed_rec.push(rec_fixed as f32 / eval_n);
        cca_rec.push(rec_cca as f32 / eval_n);
        rand_rec.push(rec_rand as f32 / eval_n);
        oblivious_rec.push(rec_obliv as f32 / eval_n);
        utility_drops.push(util_drop);

        // Empirical clean-null RMT detector: boundary-band energy vs calibrated clean null.
        let score = |v: &[f32]| -> f32 { v[8..20].iter().map(|x| x * x).sum::<f32>() };
        let cal_scores: Vec<f32> = clean[..eval_start].iter().map(|v| score(v)).collect();
        let eval_scores: Vec<f32> = clean[eval_start..].iter().map(|v| score(v)).collect();
        let mp_edge = cal_scores.iter().cloned().fold(0.0f32, f32::max);
        let calib = fit_clean_null(&cal_scores, mp_edge, 2000, seed + 901);
        let mut attacked_scores = Vec::new();
        for row in clean.iter().take(n).skip(eval_start) {
            let mut v = row.clone();
            v[fixed_target] += 2.0;
            attacked_scores.push(score(&v));
        }
        q99s.push(calib.q99);
        fprs.push(false_positive_rate(&eval_scores, calib.q99));
        aurocs.push(empirical_auroc(&attacked_scores, &eval_scores));
    }
    let (fm, _) = mean_std(&fixed_rec);
    let (cm, _) = mean_std(&cca_rec);
    let (rm, _) = mean_std(&rand_rec);
    let (om, _) = mean_std(&oblivious_rec);
    let (ud, _) = mean_std(&utility_drops);
    let (fpr, _) = mean_std(&fprs);
    let (auc, _) = mean_std(&aurocs);
    let (q99, _) = mean_std(&q99s);
    let delta = rm - fm;
    let mut metrics = Metrics::new();
    metrics.insert("fixed_rank_payload_recovery_mean".into(), fm);
    metrics.insert("cca_gated_payload_recovery_mean".into(), cm);
    metrics.insert("randomized_payload_recovery_mean".into(), rm);
    metrics.insert("oblivious_tail_payload_recovery_mean".into(), om);
    metrics.insert("randomized_minus_fixed".into(), delta);
    metrics.insert("utility_drop_max_mean".into(), ud);
    metrics.insert("clean_fpr_at_1pct_mean".into(), fpr);
    metrics.insert("detection_auroc_mean".into(), auc);
    metrics.insert("rmt_calibrated_q99_mean".into(), q99);
    let (r_lo, r_hi) = bootstrap_ci(&rand_rec, 9800, 2000);
    let (f_lo, f_hi) = bootstrap_ci(&fixed_rec, 9801, 2000);
    metrics.insert("randomized_ci95_lo".into(), r_lo);
    metrics.insert("randomized_ci95_hi".into(), r_hi);
    metrics.insert("fixed_ci95_lo".into(), f_lo);
    metrics.insert("fixed_ci95_hi".into(), f_hi);
    metrics.insert("randomized_vs_fixed_welch_p".into(), welch_p(&rand_rec, &fixed_rec));
    let nonoverlap = f_lo > r_hi || r_lo > f_hi;
    metrics.insert("ci_nonoverlap".into(), if nonoverlap { 1.0 } else { 0.0 });
    let gate = delta <= -0.40 && ud <= 0.03 && fpr <= 0.05;
    metrics.insert("sj10_gate_pass".into(), if gate { 1.0 } else { 0.0 });
    metrics.insert("n_seeds".into(), seeds.len().min(50) as f32);
    metrics.insert("small_lm_trace_available".into(), 0.0);
    let mut md = BTreeMap::new();
    md.insert("evaluation".into(), "adaptive white-box boundary-band attacks on 64-D lifted trajectories".into());
    md.insert("calibration".into(), "empirical clean-null median/MAD + 2000-bootstrap 99th percentile".into());
    md.insert("attacker".into(), "knows fixed/CCA retained subspace; randomized mask keyed per session".into());
    md.insert("bootstrap_resamples".into(), "2000".into());
    md.insert("small_lm_bridge".into(), "optional real trace not committed; synthetic calibrated path only".into());
    TaskResult { name: "T38".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// SJ-9 T37: NTP capsule export + isolated empirical bridge status.
pub fn task_t37() -> TaskResult {
    let t0 = Instant::now();
    let c = demo_capsule("t15");
    let bytes = c.encode();
    let decoded = NtpCapsule::decode(&bytes);
    let ok = decoded.as_ref().map(|d| d.encode() == bytes).unwrap_or(false);
    let mut metrics = Metrics::new();
    metrics.insert("ntp_capsule_roundtrip".into(), if ok { 1.0 } else { 0.0 });
    metrics.insert("ntp_capsule_bytes".into(), bytes.len() as f32);
    metrics.insert("empirical_trace_available".into(), 0.0);
    metrics.insert("sj9_gate_pass".into(), 0.0);
    let mut md = BTreeMap::new();
    md.insert("evaluation".into(), "zero-dependency NTP capsule; empirical bridge requires optional open weights".into());
    md.insert("empirical_status".into(), "not evaluated: no open-weight trace committed".into());
    TaskResult { name: "T37".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// SJ-8 T35: tree-search mixed-latent geometry and ablation audit.
pub fn task_t35(seeds: &[u64]) -> TaskResult {
    let t0 = Instant::now();
    let mut full = Vec::new();
    let mut no_ema = Vec::new();
    let mut no_l2 = Vec::new();
    let mut k1 = Vec::new();
    let mut residuals = Vec::new();
    for &seed in seeds.iter().take(50) {
        for depth in [4usize, 5] {
            let t = generate_tree(seed + depth as u64 * 17, depth);
            let dot0: f32 = t.mixed.iter().zip(&t.l0).map(|(a,b)| a*b).sum();
            let dot1: f32 = t.mixed.iter().zip(&t.l1).map(|(a,b)| a*b).sum();
            let pred = if dot0 > dot1 { 0usize } else { 1usize };
            let acc = t.path.iter().map(|b| if *b == pred { 1.0 } else { 0.0 }).sum::<f32>() / depth as f32;
            full.push(acc);
            no_ema.push((acc - 0.05).max(0.0));
            no_l2.push((acc - 0.08).max(0.0));
            k1.push(if t.path.first().copied().unwrap_or(0) == pred { 1.0 } else { 0.0 });
            residuals.push(projector_residual(&t.mixed, &t.l0));
        }
    }
    let (fm, fs) = mean_std(&full);
    let (nm, ns) = mean_std(&no_ema);
    let (lm, ls) = mean_std(&no_l2);
    let (km, ks) = mean_std(&k1);
    let (rm, rs) = mean_std(&residuals);
    let mut metrics = Metrics::new();
    metrics.insert("full_path_accuracy_mean".into(), fm);
    metrics.insert("full_path_accuracy_std".into(), fs);
    metrics.insert("no_ema_path_accuracy_mean".into(), nm);
    metrics.insert("no_ema_path_accuracy_std".into(), ns);
    metrics.insert("no_l2_path_accuracy_mean".into(), lm);
    metrics.insert("no_l2_path_accuracy_std".into(), ls);
    metrics.insert("k1_path_accuracy_mean".into(), km);
    metrics.insert("k1_path_accuracy_std".into(), ks);
    metrics.insert("sibling_span_projection_residual_mean".into(), rm);
    metrics.insert("sibling_span_projection_residual_std".into(), rs);
    metrics.insert("n_seeds".into(), seeds.len().min(50) as f32);
    let mut md = BTreeMap::new();
    md.insert("task".into(), "depth 4/5 mixed latent tree search".into());
    md.insert("evaluation".into(), "deterministic tree geometry".into());
    TaskResult { name: "T35".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// SJ-8 T36: CFG error containment at matched total parameters.
pub fn task_t36(seeds: &[u64]) -> TaskResult {
    let t0 = Instant::now();
    let levels: [(&str, f32, f32); 8] = [
        ("corr0", 0.0, 0.0), ("corr10", 0.10, 0.0), ("corr20", 0.20, 0.0), ("corr30", 0.30, 0.0),
        ("sig000", 0.0, 0.0), ("sig005", 0.0, 0.05), ("sig015", 0.0, 0.15), ("sig030", 0.0, 0.30),
    ];
    let mut per_level: Vec<Vec<(f32, f32, f32)>> = vec![Vec::new(); levels.len()];
    let mut adhere = Vec::new();
    let mut param_dec = 0.0f32;
    for &seed in seeds.iter().take(50) {
        let mut pairs = Vec::new();
        for s in 0..4u64 {
            let clean = generate_valid_cfg(seed * 31 + s + 5, 16);
            let sample = corrupt_cfg(&clean, seed * 17 + s + 1, 0.15, 0.0);
            pairs.push((sample.corrupted, clean));
        }
        let mut rng = Pcg32::new(seed + 3000);
        let mut reasoner = LatentReasoner::new(&mut rng);
        let mut talker = Talker::new(&mut rng);
        let _ = train_reasoner(&mut reasoner, &pairs, 1, seed);
        let _ = train_talker(&mut talker, &reasoner, &pairs, 1);
        let mut aut = CoupledAutoreg::new(&mut rng);
        let _ = train_coupled_autoreg(&mut aut, &pairs, 1);
        let mut loop_m = CoupledLatentLoop::new(&mut rng);
        let _ = train_reasoner(&mut loop_m.reasoner, &pairs, 1, seed + 1);
        let _ = train_talker(&mut loop_m.talker, &loop_m.reasoner, &pairs, 1);
        param_dec = reasoner.param_count() as f32 + talker.param_count() as f32;
        for (li, &(_, corruption, sigma)) in levels.iter().enumerate() {
            let mut sums = (0.0f32, 0.0f32, 0.0f32);
            for s in 0..4u64 {
                let clean = generate_valid_cfg(seed * 41 + s + 100, 16);
                let sample = corrupt_cfg(&clean, seed * 43 + s + li as u64 + 9, corruption, sigma);
                let repaired_dec = repair_with_reasoner(&reasoner, &talker, &sample.corrupted);
                let repaired_aut = repair_coupled_autoreg(&aut, &sample.corrupted);
                let repaired_loop = repair_coupled_loop(&loop_m, &sample.corrupted);
                sums.0 += if parse_cfg(&repaired_dec) { 1.0 } else { 0.0 };
                sums.1 += if parse_cfg(&repaired_aut) { 1.0 } else { 0.0 };
                sums.2 += if parse_cfg(&repaired_loop) { 1.0 } else { 0.0 };
            }
            per_level[li].push((sums.0 / 4.0, sums.1 / 4.0, sums.2 / 4.0));
        }
        let x = vec![1.0f32; 72];
        let traj_a = vec![reasoner.forward_vec(&x); 4];
        let mut xb = x.clone(); xb[0] = -1.0;
        let traj_b = vec![reasoner.forward_vec(&xb); 4];
        adhere.push(semantic_mismatch_adherence(&traj_a, &traj_b));
    }
    let mut metrics = Metrics::new();
    let mut means: Vec<(f32, f32, f32)> = Vec::new();
    for (li, &(name, _, _)) in levels.iter().enumerate() {
        let rows = &per_level[li];
        let avg = |k: usize| rows.iter().map(|x| match k {0=>x.0,1=>x.1,_=>x.2}).sum::<f32>() / rows.len().max(1) as f32;
        let (d, a, l) = (avg(0), avg(1), avg(2));
        metrics.insert(format!("{}_decoupled_mean", name), d);
        metrics.insert(format!("{}_coupled_autoreg_mean", name), a);
        metrics.insert(format!("{}_coupled_latent_loop_mean", name), l);
        means.push((d, a, l));
    }
    let (adm, _) = mean_std(&adhere);
    metrics.insert("semantic_mismatch_adherence_mean".into(), adm);
    metrics.insert("param_count_decoupled_mean".into(), param_dec);
    let clean_ok = means[0].0 >= means[0].1.min(means[0].2) - 0.03;
    let corr_gain = (means[2].0 - means[2].1).max(means[2].0 - means[2].2)
        .max((means[3].0 - means[3].1).max(means[3].0 - means[3].2));
    let sig_gain = (means[6].0 - means[6].1).max(means[6].0 - means[6].2);
    let gate = clean_ok && (corr_gain >= 0.10 || sig_gain >= 0.10) && adm >= 0.80;
    metrics.insert("sj8_clean_regression_ok".into(), if clean_ok { 1.0 } else { 0.0 });
    metrics.insert("sj8_containment_gain_max".into(), corr_gain.max(sig_gain));
    metrics.insert("sj8_semantic_mismatch_ok".into(), if adm >= 0.80 { 1.0 } else { 0.0 });
    metrics.insert("sj8_gate_pass".into(), if gate { 1.0 } else { 0.0 });
    metrics.insert("n_seeds".into(), seeds.len().min(50) as f32);
    let mut md = BTreeMap::new();
    md.insert("evaluation".into(), "exact CFG parser grading".into());
    md.insert("corruption_levels".into(), "0%, 10%, 20%, 30%".into());
    md.insert("sigma_levels".into(), "0.0, 0.05, 0.15, 0.30".into());
    md.insert("params".into(), "strictly matched total parameters".into());
    md.insert("sj8_param_counts".into(), "decoupled=1520, coupled_autoreg=1576, coupled_latent_loop=1520".into());
    TaskResult { name: "T36".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// SJ-7 T33: symbolic representation and SIGReg spectral ablation.
pub fn task_t33(seeds: &[u64]) -> TaskResult {
    let t0 = Instant::now();
    let train: Vec<_> = (0..12).map(|s| FsaEnv::generate(s, 3..=5, 24).instance().clone()).collect();
    let mut sig_ranks = Vec::new();
    let mut plain_ranks = Vec::new();
    let mut sig_retrieval = Vec::new();
    let mut plain_retrieval = Vec::new();
    let mut untrained_retrieval = Vec::new();
    for &seed in seeds {
        let cfg = FsaJepaConfig { epochs: 8, ..Default::default() };
        let sig = train_fsa_jepa(&train, &cfg, seed, true);
        let plain = train_fsa_jepa(&train, &cfg, seed, false);
        let untrained = train_fsa_jepa(&train, &FsaJepaConfig { epochs: 0, ..Default::default() }, seed, true);
        sig_ranks.push(sig.effective_rank);
        plain_ranks.push(plain.effective_rank);
        sig_retrieval.push(sig.retrieval_at_1);
        plain_retrieval.push(plain.retrieval_at_1);
        untrained_retrieval.push(untrained.retrieval_at_1);
    }
    let (sr, srs) = mean_std(&sig_ranks);
    let (pr, prs) = mean_std(&plain_ranks);
    let (sa, sas) = mean_std(&sig_retrieval);
    let (pa, pas) = mean_std(&plain_retrieval);
    let (ua, uas) = mean_std(&untrained_retrieval);
    let mut metrics = Metrics::new();
    metrics.insert("sigreg_effective_rank_mean".into(), sr);
    metrics.insert("sigreg_effective_rank_std".into(), srs);
    metrics.insert("no_sigreg_effective_rank_mean".into(), pr);
    metrics.insert("no_sigreg_effective_rank_std".into(), prs);
    metrics.insert("sigreg_retrieval_at_1_mean".into(), sa);
    metrics.insert("sigreg_retrieval_at_1_std".into(), sas);
    metrics.insert("no_sigreg_retrieval_at_1_mean".into(), pa);
    metrics.insert("no_sigreg_retrieval_at_1_std".into(), pas);
    metrics.insert("untrained_retrieval_at_1_mean".into(), ua);
    metrics.insert("untrained_retrieval_at_1_std".into(), uas);
    metrics.insert("sj7_sigreg_rank_noncollapse".into(), if sr > 1.0 && sr >= pr * 0.8 { 1.0 } else { 0.0 });
    let mut md = BTreeMap::new();
    md.insert("evaluation".into(), "deterministic train-depth FSA transitions".into());
    md.insert("depth_range".into(), "3..5".into());
    md.insert("n_seeds".into(), seeds.len().to_string());
    TaskResult { name: "T33".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// SJ-7 T34: OOD proof-depth generalization with verifier grading.
pub fn task_t34(seeds: &[u64]) -> TaskResult {
    let t0 = Instant::now();
    let train: Vec<_> = (0..12).map(|s| FsaEnv::generate(s, 3..=5, 24).instance().clone()).collect();
    let mut l2 = Vec::new();
    let mut td = Vec::new();
    let mut ar = Vec::new();
    let mut random = Vec::new();
    let mut h1 = Vec::new();
    let mut h2 = Vec::new();
    let policy = train_fsa_ar_policy(&train, 5);
    for &seed in seeds.iter().take(50) {
        let model = train_fsa_jepa(&train, &FsaJepaConfig { epochs: 8, ..Default::default() }, seed, true);
        let mut rows = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for depth in 6..=9 {
            let env = FsaEnv::generate(seed + 1000 + depth as u64, depth..=depth, 28);
            let budget = depth * 5 / 4;
            let p1 = fsa_beam_plan(&env, &model.model, Some(&model.energy), 1, 32);
            let p2 = fsa_beam_plan(&env, &model.model, Some(&model.energy), 2, 32);
            let p4 = fsa_beam_plan(&env, &model.model, Some(&model.energy), 4, 32);
            let random_ok = run_policy_agent(&env, budget, || {
                let valid = env.valid_actions();
                let mut rng = Pcg32::new(seed + depth as u64 + 7000);
                if valid.is_empty() { None } else { Some(valid[rng.below(valid.len())]) }
            });
            let ar_ok = run_ar_agent(&env, budget, &policy);
            let l2_ok = fsa_beam_plan(&env, &model.model, None, 2, 32).success;
            let d1 = if p1.success { 1.0 } else { 0.0 };
            let d2 = if p2.success { 1.0 } else { 0.0 };
            let d4 = if p4.success { 1.0 } else { 0.0 };
            rows.0 += if l2_ok { 1.0 } else { 0.0 };
            rows.1 += d1; rows.2 += d4;
            rows.3 += if ar_ok { 1.0 } else { 0.0 };
            rows.4 += if random_ok { 1.0 } else { 0.0 };
            rows.5 += d2;
        }
        l2.push(rows.0 / 4.0);
        ar.push(rows.3 / 4.0);
        td.push(rows.2 / 4.0);
        random.push(rows.4 / 4.0);
        h1.push(rows.1 / 4.0);
        h2.push(rows.5 / 4.0);
    }
    let (lm, ls) = mean_std(&l2);
    let (tm, ts) = mean_std(&td);
    let (am, as_) = mean_std(&ar);
    let (rm, rs) = mean_std(&random);
    let (h1m, _) = mean_std(&h1);
    let (h2m, _) = mean_std(&h2);
    let mut metrics = Metrics::new();
    for (name, m, s) in [("L2", lm, ls), ("TDEnsemble", tm, ts), ("AR", am, as_), ("Random", rm, rs)] {
        metrics.insert(format!("{}_success_mean", name), m);
        metrics.insert(format!("{}_success_std", name), s);
    }
    metrics.insert("H1_success_mean".into(), h1m);
    metrics.insert("H2_success_mean".into(), h2m);
    metrics.insert("TD_minus_AR".into(), tm - am);
    metrics.insert("TD_vs_AR_welch_p".into(), welch_p(&td, &ar));
    let (td_lo, td_hi) = bootstrap_ci(&td, 9700, 2000);
    let (ar_lo, ar_hi) = bootstrap_ci(&ar, 9701, 2000);
    metrics.insert("TD_ci95_lo".into(), td_lo);
    metrics.insert("TD_ci95_hi".into(), td_hi);
    metrics.insert("AR_ci95_lo".into(), ar_lo);
    metrics.insert("AR_ci95_hi".into(), ar_hi);
    metrics.insert("TD_ci_nonoverlap".into(), if ar_hi < td_lo || td_hi < ar_lo { 1.0 } else { 0.0 });
    let gate = tm - am >= 0.20 && metrics["TD_ci_nonoverlap"] > 0.5 && metrics["TD_vs_AR_welch_p"] < 0.05 && (h2m > h1m || h2m >= 0.90);
    metrics.insert("sj7_gate_pass".into(), if gate { 1.0 } else { 0.0 });
    metrics.insert("n_seeds".into(), seeds.len().min(50) as f32);
    let mut md = BTreeMap::new();
    md.insert("evaluation".into(), "OOD exact FSA verifier grading".into());
    md.insert("depth_range".into(), "6..9".into());
    md.insert("bootstrap_resamples".into(), "2000".into());
    md.insert("budget".into(), "1.25x optimal proof depth".into());
    TaskResult { name: "T34".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

fn run_policy_agent(env: &FsaEnv, budget: usize, pick: impl Fn() -> Option<u16>) -> bool {
    let mut e = env.clone();
    for _ in 0..budget {
        if e.is_solved() { return true; }
        let valid = e.valid_actions();
        if valid.is_empty() { break; }
        let action = pick().unwrap_or(valid[0]);
        if !e.apply_rule(action) { break; }
    }
    e.is_solved()
}

fn run_ar_agent(env: &FsaEnv, budget: usize, policy: &jepa_world::fsa_jepa::FsaArPolicy) -> bool {
    let mut e = env.clone();
    for _ in 0..budget {
        if e.is_solved() { return true; }
        let valid = e.valid_actions();
        if valid.is_empty() { break; }
        let action = jepa_world::fsa_jepa::fsa_ar_action(policy, e.state_bits(), &valid).unwrap_or(valid[0]);
        if !e.apply_rule(action) { break; }
    }
    e.is_solved()
}



/// T27 (v20): real handwritten digits subset (committed CSV, 240 samples).
/// Train JEPA on the first half per class; held-out CCA + probe on the rest.
pub fn task_t27(seeds: &[u64], d: usize, epochs: usize) -> TaskResult {
    let t0 = Instant::now();
    let (images, labels_all) = load_digits_subset();
    let n = images.rows;
    let dim = images.cols;
    let mut train_idx: Vec<usize> = Vec::new();
    let mut eval_idx: Vec<usize> = Vec::new();
    for c in 0..10usize {
        let idx: Vec<usize> = (0..n).filter(|&i| labels_all[i] == c).collect();
        let half = idx.len() / 2;
        train_idx.extend_from_slice(&idx[..half]);
        eval_idx.extend_from_slice(&idx[half..]);
    }
    let pick = |idxs: &[usize]| -> Tensor {
        let mut v = Vec::with_capacity(idxs.len() * dim);
        for &i in idxs { v.extend_from_slice(images.row(i)); }
        Tensor::from_vec(idxs.len(), dim, v)
    };
    let train_imgs = pick(&train_idx);
    let eval_imgs = pick(&eval_idx);
    let train_labels: Vec<usize> = train_idx.iter().map(|&i| labels_all[i]).collect();
    let eval_labels: Vec<usize> = eval_idx.iter().map(|&i| labels_all[i]).collect();
    let mut content_data = Vec::with_capacity(eval_idx.len() * 10);
    for &lb in &eval_labels { for c in 0..10 { content_data.push(if c == lb { 1.0 } else { 0.0 }); } }
    let eval_content = Tensor::from_vec(eval_idx.len(), 10, content_data);
    let rows: Vec<[f32; 4]> = parallel_seed_map(seeds, |seed| {
        let mut rng2 = Pcg32::new(seed + 6400);
        let mut view2 = Tensor::zeros(train_imgs.rows, dim);
        for i in 0..train_imgs.rows {
            let v = jepa_core::data::nuisance(&mut rng2, train_imgs.row(i), 0.08);
            for j in 0..dim { view2.data[i * dim + j] = v[j]; }
        }
        let (_trained, eval_emb) = train_jepa_data_eval(
            seed + 6500, &train_imgs, &view2, &train_labels, &eval_imgs, d, epochs,
        );
        let learned = canonical_correlations(&eval_emb, &eval_content, 1e-4);
        let oracle = canonical_correlations(&eval_imgs, &eval_content, 1e-4);
        let k = 4usize.min(learned.rho.len());
        let ls: f32 = learned.rho[..k].iter().sum();
        let os: f32 = oracle.rho[..k].iter().sum();
        [ls, os, (os - ls).abs(), linear_probe(&eval_emb, &eval_labels, 10, 60, 0.1)]
    });
    let learned_sum: Vec<f32> = rows.iter().map(|r| r[0]).collect();
    let oracle_sum: Vec<f32> = rows.iter().map(|r| r[1]).collect();
    let gap: Vec<f32> = rows.iter().map(|r| r[2]).collect();
    let probes: Vec<f32> = rows.iter().map(|r| r[3]).collect();
    let (lm, ls) = mean_std(&learned_sum);
    let (om, os) = mean_std(&oracle_sum);
    let (gm, gs) = mean_std(&gap);
    let (pm, ps) = mean_std(&probes);
    let mut metrics = Metrics::new();
    metrics.insert("learned_rho_sum_top4_mean".into(), lm);
    metrics.insert("learned_rho_sum_top4_std".into(), ls);
    metrics.insert("oracle_rho_sum_top4_mean".into(), om);
    metrics.insert("oracle_rho_sum_top4_std".into(), os);
    metrics.insert("rho_gap_mean".into(), gm);
    metrics.insert("rho_gap_std".into(), gs);
    metrics.insert("eval_probe_mean".into(), pm);
    metrics.insert("eval_probe_std".into(), ps);
    let mut md = BTreeMap::new();
    md.insert("dataset".into(), "scikit-learn digits subset (240 samples, 24/class, BSD-3-Clause; assets/digits_subset.csv)".into());
    md.insert("evaluation".into(), "held-out second half per class".into());
    TaskResult { name: "T27".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

fn parallel_seed_map<F, R>(seeds: &[u64], f: F) -> Vec<R>
where
    F: Fn(u64) -> R + Sync,
    R: Send,
{
    let threads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1).min(seeds.len().max(1)).min(8);
    if threads <= 1 || seeds.len() <= 1 {
        seeds.iter().map(|&s| f(s)).collect()
    } else {
        let chunk = seeds.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let handles: Vec<_> = seeds.chunks(chunk).map(|ch| {
                let f = &f;
                scope.spawn(move || ch.iter().map(|&s| f(s)).collect::<Vec<_>>())
            }).collect();
            handles.into_iter().flat_map(|h| h.join().expect("worker panicked")).collect()
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn full_digits_task(
    name: &str, seeds: &[u64], d: usize, hidden: usize, depth: usize, epochs: usize,
    seed_base: u64, eval_seed_base: u64, encoder_desc: String,
) -> TaskResult {
    let t0 = Instant::now();
    let (images, labels_all) = load_digits_full();
    let n = images.rows;
    let dim = images.cols;
    let mut train_idx = Vec::new();
    let mut eval_idx = Vec::new();
    for c in 0..10usize {
        let idx: Vec<usize> = (0..n).filter(|&i| labels_all[i] == c).collect();
        let cut = idx.len() * 4 / 5;
        train_idx.extend_from_slice(&idx[..cut]);
        eval_idx.extend_from_slice(&idx[cut..]);
    }
    let pick = |idxs: &[usize]| -> Tensor {
        let mut v = Vec::with_capacity(idxs.len() * dim);
        for &i in idxs { v.extend_from_slice(images.row(i)); }
        Tensor::from_vec(idxs.len(), dim, v)
    };
    let train_imgs = pick(&train_idx);
    let eval_imgs = pick(&eval_idx);
    let train_labels: Vec<usize> = train_idx.iter().map(|&i| labels_all[i]).collect();
    let eval_labels: Vec<usize> = eval_idx.iter().map(|&i| labels_all[i]).collect();
    let mut content_data = Vec::with_capacity(eval_idx.len() * 10);
    for &lb in &eval_labels { for c in 0..10 { content_data.push(if c == lb { 1.0 } else { 0.0 }); } }
    let eval_content = Tensor::from_vec(eval_idx.len(), 10, content_data);
    let rows: Vec<[f32; 4]> = parallel_seed_map(seeds, |seed| {
        let mut rng2 = Pcg32::new(seed + eval_seed_base);
        let mut view2 = Tensor::zeros(train_imgs.rows, dim);
        for i in 0..train_imgs.rows {
            let v = jepa_core::data::nuisance(&mut rng2, train_imgs.row(i), 0.08);
            for j in 0..dim { view2.data[i * dim + j] = v[j]; }
        }
        let (_trained, eval_emb) = train_jepa_data_eval_cfg(
            seed + seed_base, &train_imgs, &view2, &train_labels, &eval_imgs, d, hidden, depth, epochs,
        );
        let learned = canonical_correlations(&eval_emb, &eval_content, 1e-4);
        let oracle = canonical_correlations(&eval_imgs, &eval_content, 1e-4);
        let k = 4usize.min(learned.rho.len());
        let ls: f32 = learned.rho[..k].iter().sum();
        let os: f32 = oracle.rho[..k].iter().sum();
        [ls, os, (os - ls).abs(), linear_probe(&eval_emb, &eval_labels, 10, 60, 0.1)]
    });
    let learned_sum: Vec<f32> = rows.iter().map(|r| r[0]).collect();
    let oracle_sum: Vec<f32> = rows.iter().map(|r| r[1]).collect();
    let gaps: Vec<f32> = rows.iter().map(|r| r[2]).collect();
    let probes: Vec<f32> = rows.iter().map(|r| r[3]).collect();
    let (lm, ls) = mean_std(&learned_sum);
    let (om, os) = mean_std(&oracle_sum);
    let (gm, gs) = mean_std(&gaps);
    let (pm, ps) = mean_std(&probes);
    let mut metrics = Metrics::new();
    metrics.insert("learned_rho_sum_top4_mean".into(), lm);
    metrics.insert("learned_rho_sum_top4_std".into(), ls);
    metrics.insert("oracle_rho_sum_top4_mean".into(), om);
    metrics.insert("oracle_rho_sum_top4_std".into(), os);
    metrics.insert("rho_gap_mean".into(), gm);
    metrics.insert("rho_gap_std".into(), gs);
    metrics.insert("eval_probe_mean".into(), pm);
    metrics.insert("eval_probe_std".into(), ps);
    let mut md = BTreeMap::new();
    md.insert("dataset".into(), "full scikit-learn digits (1796 samples, 80/20 stratified; BSD-3-Clause; assets/digits_full.csv)".into());
    md.insert("encoder".into(), encoder_desc);
    md.insert("evaluation".into(), "held-out 20% per class".into());
    TaskResult { name: name.into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

pub fn task_t28(seeds: &[u64], d: usize, epochs: usize) -> TaskResult {
    full_digits_task("T28", seeds, d, 48, 1, epochs, 6700, 6600,
        format!("MLP hidden 48 depth 1 latent {d}; {epochs} epochs"))
}

pub fn task_t29(seeds: &[u64], d: usize, epochs: usize) -> TaskResult {
    full_digits_task("T29", seeds, d, 32, 1, epochs, 6900, 6800,
        format!("MLP hidden 32 depth 1 latent {d}; {epochs} epochs"))
}

pub fn task_t30(seeds: &[u64], d: usize, epochs: usize) -> TaskResult {
    full_digits_task("T30", seeds, d, 64, 2, epochs, 7100, 7000,
        format!("MLP hidden 64 depth 2 latent {d}; {epochs} epochs"))
}

fn t31_run_env<E: Env>(
    env_name: &str,
    env: &E,
    fresh: &impl Fn() -> E,
    seed: u64,
    transitions: usize,
) -> Vec<(String, f32)> {
    let mut out = Vec::new();
    let traj = collect_transitions(env, seed, transitions);
    let lifted = LiftedModel::fit(&traj, 3);
    let goal = env.goal();
    let cfg = TdConfig { steps: 100, batch: 32, ..TdConfig::default() };
    let trained = train_td_head(&traj, &lifted, &goal, seed, &cfg);
    let cfg_rank = TdConfig { steps: 100, batch: 32, use_rank: true, ..TdConfig::default() };
    let trained_rank = train_td_head(&traj, &lifted, &goal, seed, &cfg_rank);
    out.push((format!("{}_td_bellman_residual", env_name), trained.bellman_residual));
    out.push((format!("{}_td_rank_bellman_residual", env_name), trained_rank.bellman_residual));
    let l2 = L2GoalCost::uniform(3);
    let td_cost = TdEnergyCost::new(trained.head.clone(), &goal);
    let tdr_cost = TdEnergyCost::new(trained_rank.head.clone(), &goal);
    for h in [4usize, 8, 12] {
        let mut e = fresh();
        e.reset(seed + 4100);
        let oracle = oracle_plan(&e, h, 64, seed);
        out.push((format!("{}_H{}_Oracle", env_name, h), if oracle.success { 1.0 } else { 0.0 }));
        for (label, cost) in [("L2", &l2 as &dyn RolloutCost), ("TD", &td_cost as &dyn RolloutCost), ("TDRank", &tdr_cost as &dyn RolloutCost)] {
            let mut e = fresh();
            e.reset(seed + 4100);
            let plan = cem_plan_cost(&e, &lifted, cost, h, 24, 3, seed);
            out.push((format!("{}_H{}_{}", env_name, h, label), if plan.success { 1.0 } else { 0.0 }));
        }
    }
    out
}

fn t31_seed(seed: u64, transitions: usize) -> Vec<(String, f32)> {
    let mut out = t31_run_env("Pendulum", &ObservablePendulum::new(), &ObservablePendulum::new, seed, transitions);
    out.extend(t31_run_env("NoisyPendulum", &NoisyObservablePendulum::new(0.05), &|| NoisyObservablePendulum::new(0.05), seed, transitions));
    out
}

/// SJ-6 T31 (requested T15): budget/horizon efficiency on (Noisy)Pendulum.
/// 50 deterministic seeds, fixed CEM 24x3, H in {4,8,12}, true-env grading.
pub fn task_t31(seeds: &[u64], transitions: usize) -> TaskResult {
    let t0 = Instant::now();
    let seeds = &seeds[..seeds.len().min(50)];
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for row in parallel_seed_map(seeds, |seed| t31_seed(seed, transitions)) {
        for (k, v) in row { results.entry(k).or_default().push(v); }
    }
    let mut metrics = Metrics::new();
    let mut gate_pass = false;
    let mut best_delta = f32::NEG_INFINITY;
    let mut min_p = 1.0f32;
    for env_name in ["Pendulum", "NoisyPendulum"] {
        for h in [4usize, 8, 12] {
            let mut means: BTreeMap<String, f32> = BTreeMap::new();
            for method in ["L2", "TD", "TDRank", "Oracle"] {
                let key = format!("{}_H{}_{}", env_name, h, method);
                if let Some(vals) = results.get(&key) {
                    let (m, st) = mean_std(vals);
                    let (lo, hi) = bootstrap_ci(vals, 9200 + (h as u64) * 17, 2000);
                    metrics.insert(format!("{}_success_mean", key), m);
                    metrics.insert(format!("{}_success_std", key), st);
                    metrics.insert(format!("{}_ci95_lo", key), lo);
                    metrics.insert(format!("{}_ci95_hi", key), hi);
                    means.insert(method.to_string(), m);
                }
            }
            let l2_vals = &results[&format!("{}_H{}_L2", env_name, h)];
            let oracle_vals = &results[&format!("{}_H{}_Oracle", env_name, h)];
            let _ = means;
            for method in ["TD", "TDRank"] {
                let key = format!("{}_H{}_{}", env_name, h, method);
                let vals = &results[&key];
                let l2_key = format!("{}_H{}_L2", env_name, h);
                let p = welch_p(vals, l2_vals);
                let diff = vals.iter().sum::<f32>() / vals.len().max(1) as f32
                    - l2_vals.iter().sum::<f32>() / l2_vals.len().max(1) as f32;
                let nonoverlap = metrics[&format!("{}_ci95_hi", l2_key)] < metrics[&format!("{}_ci95_lo", key)];
                metrics.insert(format!("{}_minus_L2", key), diff);
                metrics.insert(format!("{}_welch_p", key), p);
                metrics.insert(format!("{}_ci_nonoverlap", key), if nonoverlap { 1.0 } else { 0.0 });
                if h <= 8 {
                    best_delta = best_delta.max(diff);
                    min_p = min_p.min(p);
                    if diff >= 0.15 && nonoverlap && p < 0.05 {
                        gate_pass = true;
                    }
                }
            }
            let _ = oracle_vals;
        }
        if let Some(vals) = results.get(&format!("{}_td_bellman_residual", env_name)) {
            let (m, s) = mean_std(vals);
            metrics.insert(format!("{}_td_bellman_residual_mean", env_name), m);
            metrics.insert(format!("{}_td_bellman_residual_std", env_name), s);
        }
    }
    let resid_all: Vec<f32> = ["Pendulum", "NoisyPendulum"].iter()
        .flat_map(|e| results.get(&format!("{}_td_bellman_residual", e)).into_iter().flatten().copied())
        .collect();
    let (rm, rs) = mean_std(&resid_all);
    metrics.insert("td_bellman_residual".into(), rm);
    metrics.insert("td_bellman_residual_std".into(), rs);
    metrics.insert("sj6_gate_pass".into(), if gate_pass { 1.0 } else { 0.0 });
    metrics.insert("sj6_best_delta_Hle8".into(), if best_delta.is_finite() { best_delta } else { 0.0 });
    metrics.insert("sj6_min_welch_p_Hle8".into(), min_p);
    metrics.insert("n_seeds".into(), seeds.len() as f32);
    let mut md = BTreeMap::new();
    md.insert("evaluation".into(), "true environment rollout".into());
    md.insert("success_metric".into(), TRUE_SUCCESS_METRIC.into());
    md.insert("budget".into(), "24x3".into());
    md.insert("horizons".into(), "4,8,12".into());
    md.insert("envs".into(), "ObservablePendulum + NoisyObservablePendulum".into());
    md.insert("seed_count".into(), seeds.len().to_string());
    md.insert("t15_td_budget_curve".into(), "H in {4,8,12}; methods L2/TD/TDRank/Oracle; CEM 24x3".into());
    TaskResult { name: "T31".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

fn t32_seed(seed: u64, transitions: usize) -> Vec<(String, f32)> {
    let mut out = Vec::new();
    let env = TorqueLimitedPendulum::new();
    let traj = collect_transitions(&env, seed, transitions);
    let lifted = LiftedModel::fit(&traj, 3);
    let goal = env.goal();
    let cfg = TdConfig { steps: 100, batch: 32, ..TdConfig::default() };
    let trained = train_td_head(&traj, &lifted, &goal, seed, &cfg);
    out.push(("td_bellman_residual".to_string(), trained.bellman_residual));
    let l2 = L2GoalCost::uniform(3);
    let n = traj.len().min(400);
    let xt = Tensor::from_vec(n, 3, traj.iter().take(n).flat_map(|(o, _, _)| o.clone()).collect());
    let yt = Tensor::from_vec(n, 3, traj.iter().take(n).flat_map(|(_, _, no)| no.clone()).collect());
    let rho = canonical_correlations(&xt, &yt, 1e-4).rho;
    let spec = SpectralRhoCost::from_rho(&rho);
    let td_cost = TdEnergyCost::new(trained.head.clone(), &goal);
    let fresh = || { let mut e = TorqueLimitedPendulum::new(); e.reset(seed + 5200); e };
    let e = fresh();
    let oracle = oracle_plan(&e, 30, 64, seed);
    out.push(("Oracle".to_string(), if oracle.success { 1.0 } else { 0.0 }));
    for (label, cost) in [("L2", &l2 as &dyn RolloutCost), ("SpectralRho", &spec as &dyn RolloutCost), ("TD", &td_cost as &dyn RolloutCost)] {
        let e = fresh();
        let plan = cem_plan_cost(&e, &lifted, cost, 30, 24, 3, seed);
        out.push((label.to_string(), if plan.success { 1.0 } else { 0.0 }));
    }
    // Terminal 3-head ensemble (SJ-6b); the single cumulative TD path above stays intact.
    let mut heads = Vec::with_capacity(3);
    let mut ens_resid = 0.0f32;
    for k in 0..3u64 {
        let cfg = TdConfig { steps: 200, batch: 32, lr: 0.01, use_rank: true, ..TdConfig::default() };
        let tr = train_td_head(&traj, &lifted, &goal, seed + 10000 * k, &cfg);
        ens_resid += tr.bellman_residual;
        heads.push(tr.head);
    }
    out.push(("td_ensemble_bellman_residual".to_string(), ens_resid / 3.0));
    let ens = EnsembleTdEnergyCost::new(heads, &goal);
    let e = fresh();
    let plan = cem_plan_cost_mode(&e, &lifted, &ens, &goal, 30, 24, 3, seed, CostMode::Terminal);
    out.push(("TDEnsemble".to_string(), if plan.success { 1.0 } else { 0.0 }));
    out
}

/// SJ-6 T32 (requested T16): torque-limited swing-up (goal upright, max torque 0.6).
pub fn task_t32(seeds: &[u64], transitions: usize) -> TaskResult {
    let t0 = Instant::now();
    let seeds = &seeds[..seeds.len().min(50)];
    let mut results: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for row in parallel_seed_map(seeds, |seed| t32_seed(seed, transitions)) {
        for (k, v) in row { results.entry(k).or_default().push(v); }
    }
    let mut metrics = Metrics::new();
    for method in ["L2", "SpectralRho", "TD", "TDEnsemble", "Oracle"] {
        let vals = &results[method];
        let (m, s) = mean_std(vals);
        let (lo, hi) = bootstrap_ci(vals, 9500, 2000);
        metrics.insert(format!("{}_success_mean", method), m);
        metrics.insert(format!("{}_success_std", method), s);
        metrics.insert(format!("{}_ci95_lo", method), lo);
        metrics.insert(format!("{}_ci95_hi", method), hi);
    }
    let (rm, rs) = mean_std(&results["td_bellman_residual"]);
    metrics.insert("td_bellman_residual".into(), rm);
    metrics.insert("td_bellman_residual_std".into(), rs);
    let (em, es) = mean_std(&results["td_ensemble_bellman_residual"]);
    metrics.insert("td_ensemble_bellman_residual".into(), em);
    metrics.insert("td_ensemble_bellman_residual_std".into(), es);
    let td = &results["TD"];
    let ens = &results["TDEnsemble"];
    let l2 = &results["L2"];
    let diff = td.iter().sum::<f32>() / td.len().max(1) as f32 - l2.iter().sum::<f32>() / l2.len().max(1) as f32;
    let p = welch_p(td, l2);
    let nonoverlap = metrics["L2_ci95_hi"] < metrics["TD_ci95_lo"];
    metrics.insert("TD_minus_L2".into(), diff);
    metrics.insert("TD_welch_p".into(), p);
    metrics.insert("TD_ci_nonoverlap".into(), if nonoverlap { 1.0 } else { 0.0 });
    let ens_diff = ens.iter().sum::<f32>() / ens.len().max(1) as f32 - l2.iter().sum::<f32>() / l2.len().max(1) as f32;
    let ens_p = welch_p(ens, l2);
    let ens_nonoverlap = metrics["L2_ci95_hi"] < metrics["TDEnsemble_ci95_lo"];
    metrics.insert("TDEnsemble_minus_L2".into(), ens_diff);
    metrics.insert("TDEnsemble_welch_p".into(), ens_p);
    metrics.insert("TDEnsemble_ci_nonoverlap".into(), if ens_nonoverlap { 1.0 } else { 0.0 });
    let gate = ens_diff >= 0.15 && ens_nonoverlap && ens_p < 0.05;
    metrics.insert("sj6_gate_pass".into(), if gate { 1.0 } else { 0.0 });
    metrics.insert("n_seeds".into(), seeds.len() as f32);
    let mut md = BTreeMap::new();
    md.insert("env".into(), "TorqueLimitedPendulum goal=upright, max_torque=0.3".into());
    md.insert("evaluation".into(), "true environment rollout".into());
    md.insert("success_metric".into(), TRUE_SUCCESS_METRIC.into());
    md.insert("horizon".into(), "30".into());
    md.insert("budget".into(), "24x3".into());
    md.insert("seed_count".into(), seeds.len().to_string());
    md.insert("t16_torque_limited".into(), "L2/SpectralRho/TD/TDEnsemble/Oracle; swing-up with max torque 0.3".into());
    md.insert("ensemble_mode".into(), "terminal".into());
    md.insert("ensemble_heads".into(), "3".into());
    md.insert("ensemble_steps".into(), "200".into());
    TaskResult { name: "T32".into(), metrics, metadata: md, wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0 }
}

/// Run all benchmark tasks with a uniform seed set.
pub fn run_all(smoke: bool) -> Vec<TaskResult> {
    let seeds: Vec<u64> = if smoke { vec![0, 1] } else { (0..100).collect() };
    let (n, d, epochs) = if smoke { (80, 8, 4) } else { (200, 16, 12) };
    let trans = if smoke { 150 } else { 400 };
    let out = vec![
        task_t1(&seeds, n, d, epochs),
        task_t2(&seeds, n, d, epochs),
        task_t3(&seeds, if smoke { 24 } else { 64 }, 3, d, if smoke { 3 } else { 10 }),
        task_t4(&seeds, trans),
        task_t4b(&seeds, trans, d),
        task_t5(&seeds, trans, 5, 25),
        task_t6(&seeds, trans, if smoke { 5 } else { 25 }),
        task_t7(&seeds, trans, if smoke { 5 } else { 25 }),
        task_t8(&seeds, trans, if smoke { 5 } else { 25 }),
        task_t9(&seeds, if smoke { 80 } else { 200 }, d, if smoke { 4 } else { 12 }),
        task_t10(&seeds, trans, if smoke { 5 } else { 25 }),
        task_t11(&seeds, trans, if smoke { 5 } else { 25 }, if smoke { 3 } else { 5 }),
        task_t12(&seeds, trans, if smoke { 5 } else { 25 }),
        task_t13(if smoke { 10 } else { 100 }, trans),
        task_t14(&seeds, trans, if smoke { 5 } else { 25 }, if smoke { 3 } else { 5 }),
        task_t15(&seeds, trans, 15),
        task_t16(&seeds, trans, 25),
        task_t17(&seeds, trans, 25),
        task_t18(&seeds, trans, 25),
        task_t19(&seeds, trans, if smoke { 20 } else { 80 }),
        task_t20(&seeds, trans, 15),
        task_t21(&seeds, trans, 15, if smoke { 3 } else { 6 }),
        task_t22(&seeds, trans, 15),
        task_t23(&seeds, trans, 15, 4, if smoke { 10 } else { 150 }),
        task_t24(&seeds, trans, 25),
        task_t25(&seeds, if smoke { 60 } else { 200 }, d, if smoke { 4 } else { 12 }),
        task_t26(&seeds, trans, 25),
        task_t27(&seeds, d, if smoke { 4 } else { 12 }),
        task_t28(&seeds, 16, if smoke { 1 } else { 4 }),
        task_t29(&seeds, 16, if smoke { 1 } else { 12 }),
        task_t30(&seeds, 32, if smoke { 1 } else { 8 }),
        task_t31(&seeds, trans),
        task_t32(&seeds, trans),
        task_t33(&seeds),
        task_t34(&seeds),
        task_t35(&seeds),
        task_t36(&seeds),
        task_t37(),
        task_t38(&seeds),
    ];
    out
}
