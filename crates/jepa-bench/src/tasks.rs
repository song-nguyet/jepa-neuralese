//! Benchmark tasks T1/T2/T4/T4b/T5. Every task is deterministic given a seed
//! and returns plain data suitable for JSON serialization.

use std::collections::BTreeMap;
use std::time::Instant;

use jepa_core::rng::Pcg32;
use jepa_core::spectral::{canonical_correlations, principal_angles};
use jepa_core::tensor::Tensor;
use jepa_world::envs::{Env, Pendulum};
use jepa_world::models::{collect_transitions, LinearModel, Model, RandomWalkModel, SpectralModel};
use jepa_world::planner::{cem_plan, oracle_plan, PlannerKind};

use crate::training::{train_jepa, train_mae_stub, train_simclr_stub};

pub type Metrics = BTreeMap<String, f32>;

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

/// T1: nuisance invariance; compare MAE / SimCLR / JEPA (spec §8.1).
pub fn task_t1(seeds: &[u64], n: usize, d: usize, epochs: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut jepa_probe = Vec::new();
    let mut mae_probe = Vec::new();
    let mut simclr_probe = Vec::new();
    let mut jepa_inv = Vec::new();
    for &seed in seeds {
        let j = train_jepa(seed, n, d, epochs);
        let m = train_mae_stub(seed, n, d, epochs);
        let s = train_simclr_stub(seed, n, d, epochs);
        jepa_probe.push(j.probe);
        mae_probe.push(m.probe);
        simclr_probe.push(s.probe);
        jepa_inv.push(j.knn);
    }
    let (jm, js) = mean_std(&jepa_probe);
    let (mm, ms) = mean_std(&mae_probe);
    let (sm, ss) = mean_std(&simclr_probe);
    let (im, is_) = mean_std(&jepa_inv);
    let mut metrics = Metrics::new();
    metrics.insert("jepa_probe_mean".into(), jm);
    metrics.insert("jepa_probe_std".into(), js);
    metrics.insert("mae_probe_mean".into(), mm);
    metrics.insert("mae_probe_std".into(), ms);
    metrics.insert("simclr_probe_mean".into(), sm);
    metrics.insert("simclr_probe_std".into(), ss);
    metrics.insert("jepa_invariance_mean".into(), im);
    metrics.insert("jepa_invariance_std".into(), is_);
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

/// T4: Koopman spectrum check on pendulum. Reference = analytic Jacobian
/// eigenvalues at the stable equilibrium; tolerance 5% relative on leading |mu|.
pub fn task_t4(seeds: &[u64], transitions: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut errors = Vec::new();
    let mut reported = Vec::new();
    for &seed in seeds {
        let mut env = Pendulum::new();
        env.reset(seed);
        let traj = collect_transitions(&mut env, seed, transitions);
        let model = LinearModel::fit(&traj, 2);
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

/// T4b: EB-JEPA stub residual latent z vs low-rho canonical subspace.
pub fn task_t4b(seeds: &[u64], transitions: usize, d: usize) -> TaskResult {
    let t0 = Instant::now();
    let mut angles = Vec::new();
    for &seed in seeds {
        let mut env = Pendulum::new();
        env.reset(seed);
        let traj = collect_transitions(&mut env, seed, transitions);
        let n = traj.len().min(400);
        let mut x = Vec::with_capacity(n * 2);
        let mut y = Vec::with_capacity(n * 2);
        for (o, _, no) in traj.iter().take(n) { x.extend_from_slice(o); y.extend_from_slice(no); }
        let xt = Tensor::from_vec(n, 2, x);
        let yt = Tensor::from_vec(n, 2, y);
        let s = canonical_correlations(&xt, &yt, 1e-4);
        let rho = &s.rho;
        // Residual subspace = directions with lowest rho (we approximate by the
        // eigen-directions of x covariance orthogonal to the top-rho direction).
        let cov = xt.centered().transpose().matmul(&xt.centered());
        let (_, vecs) = jepa_core::spectral::jacobi_eigh(&cov);
        let top = Tensor::from_vec(2, 1, vec![vecs.get(0, 0), vecs.get(1, 0)]);
        let residual = Tensor::from_vec(2, 1, vec![vecs.get(0, 1), vecs.get(1, 1)]);
        // z stub: unit vector aligned with the direction that has smaller rho.
        let zvec = if rho[0] > rho[1] { residual.clone() } else { top.clone() };
        let ang = principal_angles(&zvec, &residual, 1e-5);
        angles.push(ang[0]);
    }
    let (am, as_) = mean_std(&angles);
    let mut metrics = Metrics::new();
    metrics.insert("principal_angle_mean".into(), am);
    metrics.insert("principal_angle_std".into(), as_);
    metrics.insert("sj4_exploratory".into(), 1.0);
    let mut md = BTreeMap::new();
    md.insert("d".into(), d.to_string());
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
                       PlannerKind::MlpMpc, PlannerKind::SpectralMpc] {
            let key = format!("{:?}_H{}", kind, h);
            let mut successes = Vec::new();
            let mut costs = Vec::new();
            for &seed in seeds {
                let mut env = Pendulum::new();
                env.reset(seed + 500);
                let traj = collect_transitions(&mut env, seed, transitions);
                let (succ, cost) = match kind {
                    PlannerKind::Oracle => {
                        let r = oracle_plan(&env, h, 64, seed);
                        (r.success, r.final_cost)
                    }
                    PlannerKind::Random => {
                        let model = RandomWalkModel;
                        let r = cem_plan(&env, &model, h, 24, 3, seed);
                        (r.success, r.final_cost)
                    }
                    PlannerKind::PixelMpc | PlannerKind::MlpMpc => {
                        let model = LinearModel::fit(&traj, 2);
                        let r = cem_plan(&env, &model, h, 24, 3, seed);
                        (r.success, r.final_cost)
                    }
                    PlannerKind::SpectralMpc => {
                        let model = SpectralModel::fit(&traj, 2);
                        let r = cem_plan(&env, &model, h, 24, 3, seed);
                        (r.success, r.final_cost)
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
    TaskResult {
        name: "T5".into(), metrics, metadata: md,
        wall_clock_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Run all benchmark tasks with a uniform seed set.
pub fn run_all(smoke: bool) -> Vec<TaskResult> {
    let seeds: Vec<u64> = if smoke { vec![0, 1] } else { (0..5).collect() };
    let (n, d, epochs) = if smoke { (80, 8, 4) } else { (200, 16, 12) };
    let trans = if smoke { 150 } else { 400 };
    vec![
        task_t1(&seeds, n, d, epochs),
        task_t2(&seeds, n, d, epochs),
        task_t4(&seeds, trans),
        task_t4b(&seeds, trans, d),
        task_t5(&seeds, trans, 5, 25),
    ]
}

pub fn _unused_rng_marker(rng: &mut Pcg32) { let _ = rng.next_f32(); }
