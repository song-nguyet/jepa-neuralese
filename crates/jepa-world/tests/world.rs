use jepa_world::envs::{Acrobot, CartPole, DoublePendulum, Env, MountainCar, NoisyPendulum, ObservablePendulum, Pendulum, PixelCartPole, SpringMass, TriplePendulum};
use jepa_world::models::{collect_transitions, EigenModel, LinearModel, Model, SpectralModel};
use jepa_world::planner::{cem_plan, cem_plan_weighted, oracle_plan, PlanResult};
use jepa_world::fsa_env::FsaEnv;
use jepa_world::fsa_jepa::{fsa_beam_plan, train_fsa_jepa, FsaJepaConfig};
use jepa_core::tensor::Tensor;

#[test]
fn pendulum_is_deterministic_and_bounded() {
    let mut e = Pendulum::new();
    e.reset(42);
    let o1 = e.observe();
    let mut e2 = Pendulum::new();
    e2.reset(42);
    let o2 = e2.observe();
    assert_eq!(o1.data, o2.data);
    for _ in 0..100 { e.step(1.0); }
    assert!(e.observe().is_finite());
    assert!(e.goal_dist().is_finite() && e.goal_dist() >= 0.0);
    assert_eq!(e.goal().len(), 2);
}

#[test]
fn fsa_env_solution_verifier_is_exact() {
    let mut a = FsaEnv::generate(17, 3..=5, 24);
    let b = FsaEnv::generate(17, 3..=5, 24);
    assert_eq!(a.instance_hash(), b.instance_hash());
    assert_eq!(a.state_bits(), b.state_bits());
    assert_eq!(a.goal_bits(), b.goal_bits());
    assert!(a.optimal_depth() >= 3 && a.optimal_depth() <= 5);
    let proof = a.shortest_proof().expect("generated instance must be solvable");
    assert_eq!(proof.len(), a.optimal_depth());
    assert!(a.verify_proof(&proof));
    assert!(a.execute_proof(&proof));
    assert!(a.is_solved());
    assert!(!b.verify_proof(&proof[..proof.len() - 1]));
    assert_eq!(a.instance_hash(), b.instance_hash());
}

#[test]
fn fsa_env_rejects_invalid_rule_preconditions() {
    let mut env = FsaEnv::generate(23, 3..=5, 24);
    let invalid = (0..env.rule_count())
        .map(|i| i as u16)
        .find(|&i| !env.valid_actions().contains(&i))
        .expect("generated rule pool should include an invalid action");
    assert!(!env.apply_rule(invalid));
    assert!(!env.is_solved() || env.state_bits() == env.goal_bits());
}

#[test]
fn fsa_jepa_sigreg_prevents_trivial_collapse() {
    let instances: Vec<_> = (0..4).map(|seed| FsaEnv::generate(seed, 3..=5, 24).instance().clone()).collect();
    let cfg = FsaJepaConfig { epochs: 8, ..FsaJepaConfig::default() };
    let with_sigreg = train_fsa_jepa(&instances, &cfg, 99, true);
    let without_sigreg = train_fsa_jepa(&instances, &cfg, 99, false);
    assert!(with_sigreg.effective_rank.is_finite());
    assert!(with_sigreg.effective_rank > 1.0, "SIGReg rank {}", with_sigreg.effective_rank);
    assert!(with_sigreg.effective_rank >= without_sigreg.effective_rank * 0.8);
}

#[test]
fn fsa_beam_planner_executes_valid_rules_only() {
    let env = FsaEnv::generate(71, 3..=5, 24);
    let instances = vec![env.instance().clone()];
    let trained = train_fsa_jepa(&instances, &FsaJepaConfig { epochs: 4, ..Default::default() }, 71, true);
    let plan = fsa_beam_plan(&env, &trained.model, None, 2, 64);
    assert!(plan.executed.iter().all(|step| {
        let mut before = env.clone();
        before.reset_instance(env.instance().clone());
        before.execute_proof(&plan.actions[..0]);
        (step.rule as usize) < before.rule_count() && step.before & env.instance().rules[step.rule as usize].pre == env.instance().rules[step.rule as usize].pre
    }));
    let mut checked = env.clone();
    assert_eq!(jepa_world::fsa_jepa::execute_fsa_plan(&mut checked, &plan), plan.success);
    assert_eq!(checked.is_solved(), plan.success);
}

#[test]
fn oracle_beats_random_in_latent_cost() {
    let mut e = Pendulum::new();
    e.reset(7);
    let oracle = oracle_plan(&e, 25, 64, 7);
    let traj = collect_transitions(&e, 7, 400);
    let lin = LinearModel::fit(&traj, 2);
    let learned = cem_plan(&e, &lin, 25, 24, 3, 7);
    assert!(oracle.final_cost < learned.final_cost, "oracle {} vs learned {}", oracle.final_cost, learned.final_cost);
    assert!(oracle.success);
}

#[test]
fn spectral_model_is_stable_and_comparable() {
    let mut e = Pendulum::new();
    e.reset(3);
    let traj = collect_transitions(&e, 3, 400);
    let m = SpectralModel::fit(&traj, 2);
    let obs = e.observe();
    let mut cur = obs.clone();
    for _ in 0..50 {
        cur = m.predict(&cur, 0.5);
        assert!(cur.is_finite(), "spectral prediction diverged");
    }
    let lin = LinearModel::fit(&traj, 2);
    let a = m.predict(&obs, 0.3);
    let b = lin.predict(&obs, 0.3);
    assert_eq!((a.rows, a.cols), (b.rows, b.cols));
}

#[test]
#[should_panic(expected = "samples must be greater than zero")]
fn oracle_rejects_zero_samples() {
    let e = Pendulum::new();
    let _ = oracle_plan(&e, 5, 0, 1);
}

#[test]
#[should_panic(expected = "samples must be greater than zero")]
fn cem_rejects_zero_samples() {
    let mut e = Pendulum::new();
    e.reset(1);
    let model = LinearModel::fit(&collect_transitions(&e, 1, 8), 2);
    let _ = cem_plan(&e, &model, 5, 0, 1, 1);
}

#[test]
fn eigen_model_pairs_rho_with_its_covariance_eigenvector() {
    // Covariance eigenvectors are axis-aligned: dim 0 has variance 4 and is
    // uncorrelated across the step; dim 1 has variance 0.25 and rho = 1.
    let mut transitions = Vec::new();
    let pattern = [
        ([2.0f32, 0.5f32], [1.0f32, 0.5f32]),
        ([2.0, -0.5], [-1.0, -0.5]),
        ([-2.0, 0.5], [1.0, 0.5]),
        ([-2.0, -0.5], [-1.0, -0.5]),
    ];
    for _ in 0..20 {
        for (x, y) in pattern.iter() {
            transitions.push((x.to_vec(), 0.0f32, y.to_vec()));
        }
    }
    let model = EigenModel::fit(&transitions, 2);
    assert!(model.rho[0] < 0.2, "high-variance mode rho should be near 0, got {}", model.rho[0]);
    assert!(model.rho[1] > 0.8, "correlated low-variance mode rho should be near 1, got {}", model.rho[1]);
}

#[test]
fn pendulum_has_gravity_restoring_torque() {
    // Real pendulum: omega' = action - 0.5 * sin(theta), not sin(omega).
    let mut env = ObservablePendulum::new();
    env.reset(0);
    let before = env.observe().data.clone();
    let theta = before[0].atan2(before[1]);
    let omega = before[2];
    env.step(0.0);
    let after = env.observe().data;
    let expected_omega = omega + (-0.5 * theta.sin()) * 0.1;
    assert!(
        (after[2] - expected_omega).abs() < 1e-5,
        "gravity should depend on theta: got omega={}, expected {}",
        after[2], expected_omega
    );
}

#[test]
fn collect_transitions_does_not_mutate_caller_env() {
    let mut p = Pendulum::new();
    p.reset(42);
    let before = p.observe().data;
    let _ = collect_transitions(&p, 7, 25);
    assert_eq!(p.observe().data, before, "Pendulum was mutated by data collection");

    let mut n = NoisyPendulum::new(0.4);
    n.reset(42);
    let before = n.observe().data;
    let _ = collect_transitions(&n, 7, 25);
    assert_eq!(n.observe().data, before, "NoisyPendulum was mutated by data collection");

    let mut o = ObservablePendulum::new();
    o.reset(42);
    let before = o.observe().data;
    let _ = collect_transitions(&o, 7, 25);
    assert_eq!(o.observe().data, before, "ObservablePendulum was mutated by data collection");
}

#[test]
fn predicted_success_rejects_non_finite_cost() {
    let p = PlanResult { actions: vec![0.0], success: false, final_cost: f32::NEG_INFINITY };
    assert!(!p.predicted_success());
    let p = PlanResult { actions: vec![0.0], success: false, final_cost: f32::NAN };
    assert!(!p.predicted_success());
}

#[test]
fn cem_rejects_non_finite_model_predictions() {
    struct NanModel;
    impl Model for NanModel {
        fn predict(&self, obs: &Tensor, _action: f32) -> Tensor {
            let mut t = obs.clone();
            t.data[0] = f32::NAN;
            t
        }
    }
    let env = Pendulum::new();
    let plan = cem_plan(&env, &NanModel, 1, 5, 1, 1);
    assert!(plan.actions.iter().all(|a| a.is_finite()));
    assert!(!plan.success);
    assert!(!plan.predicted_success());
}

#[test]
fn cem_zero_horizon_and_single_sample_do_not_panic() {
    let mut env = Pendulum::new();
    env.reset(3);
    let model = LinearModel::fit(&collect_transitions(&env, 3, 10), 2);
    let plan = cem_plan(&env, &model, 0, 1, 1, 1);
    assert!(plan.actions.is_empty());
    assert_eq!(plan.final_cost, 0.0);
    let weighted = cem_plan_weighted(&env, &model, &env.goal(), &[1.0, 1.0], 0, 1, 1, 1);
    assert!(weighted.actions.is_empty());
    assert_eq!(weighted.final_cost, 0.0);
}

#[test]
fn cem_success_requires_reaching_the_simulated_goal() {
    struct OptimisticModel(Vec<f32>);

    impl Model for OptimisticModel {
        fn predict(&self, _obs: &Tensor, _action: f32) -> Tensor {
            Tensor::from_rows(&[&self.0])
        }
    }

    let env = Pendulum::new();
    let goal = env.goal();
    let model = OptimisticModel(goal.clone());
    for plan in [
        cem_plan(&env, &model, 1, 5, 1, 1),
        cem_plan_weighted(&env, &model, &goal, &[1.0, 1.0], 1, 5, 1, 1),
    ] {
        assert_eq!(plan.final_cost, 0.0);
        assert!(plan.predicted_success());
        assert!(env.simulate(&plan.actions) >= 0.2);
        assert!(!plan.success);
    }
}

#[test]
fn cartpole_is_deterministic_and_bounded() {
    let mut a = CartPole::new();
    a.reset(11);
    let mut b = CartPole::new();
    b.reset(11);
    assert_eq!(a.observe().data, b.observe().data);
    for _ in 0..100 { a.step(0.5); }
    assert!(a.observe().data.iter().all(|v| v.is_finite()));
    assert!(a.goal_dist().is_finite() && a.goal_dist() >= 0.0);
    let mut c = CartPole::new();
    c.reset(11);
    for _ in 0..20 { c.step(1.0); }
    let obs = c.observe();
    assert_eq!(obs.cols, 5);
    assert_eq!(obs.rows, 1);
}

#[test]
fn spring_mass_is_deterministic_and_bounded() {
    let mut a = SpringMass::new();
    a.reset(5);
    let mut b = SpringMass::new();
    b.reset(5);
    assert_eq!(a.observe().data, b.observe().data);
    for _ in 0..100 { a.step(0.5); }
    assert!(a.observe().data.iter().all(|v| v.is_finite()));
    assert!(a.goal_dist().is_finite() && a.goal_dist() >= 0.0);
}

#[test]
fn transfer_envs_are_deterministic_and_bounded() {
    fn check<E: Env>(mut a: E, mut b: E, action: f32, steps: usize) {
        a.reset(9); b.reset(9);
        assert_eq!(a.observe().data, b.observe().data);
        for _ in 0..steps { a.step(action); }
        assert!(a.observe().data.iter().all(|v| v.is_finite()));
        assert!(a.goal_dist().is_finite() && a.goal_dist() >= 0.0);
    }
    check(DoublePendulum::new(), DoublePendulum::new(), 0.4, 60);
    check(TriplePendulum::new(), TriplePendulum::new(), 0.4, 60);
    check(Acrobot::new(), Acrobot::new(), 0.4, 60);
    check(MountainCar::new(), MountainCar::new(), 0.8, 100);
    check(PixelCartPole::new(), PixelCartPole::new(), 0.2, 40);
}

#[test]
fn td_energy_head_adamw_updates_leaves() {
    use jepa_core::autodiff::{expectile_td, Var};
    use jepa_core::optim::AdamW;
    use jepa_world::TdEnergyHead;

    let mut head = TdEnergyHead::new(10, 7);
    let before = head.online.l1.w.value();
    let target_before = head.target.w1.clone();
    let z = Tensor::from_vec(1, 10, (0..10).map(|i| 0.1 * i as f32 - 0.3).collect());
    let zg = Tensor::from_vec(1, 10, vec![0.0; 10]);
    let v = head.value_var(&z, &zg);
    let y = Var::new(Tensor::from_vec(1, 1, vec![-1.0]));
    let loss = expectile_td(&v, &y, 0.75);
    loss.backward();
    let mut params = head.online_params();
    assert!(params.iter().any(|p| p.grad().is_some()));
    let mut opt = AdamW::new(1e-2, 1e-4);
    opt.step(&mut params);
    let after = head.online.l1.w.value();
    let changed = before.data.iter().zip(&after.data).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert!(changed > 0, "AdamW must update online leaves through shared Rc handles");
    assert_eq!(head.target.w1.data, target_before.data, "target waits for EMA/hard sync");
    head.polyak_update(0.01);
    assert_ne!(head.target.w1.data[0].to_bits(), target_before.data[0].to_bits());
}

#[test]
fn td_energy_head_golden_bit_determinism() {
    use jepa_core::tensor::Tensor;
    use jepa_world::envs::ObservablePendulum;
    use jepa_world::models::{collect_transitions, LiftedModel};
    use jepa_world::{train_td_head, TdConfig};

    let env = ObservablePendulum::new();
    let traj = collect_transitions(&env, 5, 60);
    let lifted = LiftedModel::fit(&traj, 3);
    let cfg = TdConfig { steps: 4, batch: 8, ..TdConfig::default() };
    let a = train_td_head(&traj, &lifted, &env.goal(), 11, &cfg);
    let b = train_td_head(&traj, &lifted, &env.goal(), 11, &cfg);
    let wa = a.head.online.l1.w.value();
    let wb = b.head.online.l1.w.value();
    assert_eq!(wa.data.len(), wb.data.len());
    for (x, y) in wa.data.iter().zip(&wb.data) {
        assert_eq!(x.to_bits(), y.to_bits(), "golden bit determinism violated");
    }
    assert_eq!(a.bellman_residual.to_bits(), b.bellman_residual.to_bits());
    let z = Tensor::from_vec(1, 10, vec![0.1; 10]);
    let zg = Tensor::from_vec(1, 10, vec![0.0; 10]);
    assert_eq!(a.head.energy_tensor(&z, &zg).to_bits(), b.head.energy_tensor(&z, &zg).to_bits());
}

#[test]
fn td_energy_zero_at_goal_sanity() {
    use jepa_core::tensor::Tensor;
    use jepa_world::TdEnergyHead;

    let head = TdEnergyHead::new(10, 3);
    let zg = Tensor::from_vec(1, 10, vec![0.2, -0.4, 0.5, 0.1, 0.0, 0.3, -0.2, 0.6, 0.1, 1.0]);
    let z = Tensor::from_vec(1, 10, vec![0.7, -0.1, 0.2, -0.5, 0.4, 0.0, 0.3, -0.6, 0.2, 1.0]);
    assert_eq!(head.energy_tensor(&zg, &zg), 0.0, "F(z_g,z_g) must be exactly zero");
    assert_eq!(head.target_energy_tensor(&zg, &zg), 0.0, "target F(z_g,z_g) must be exactly zero");
    let f = head.energy_tensor(&z, &zg);
    assert!(f.is_finite() && f >= 0.0, "energy must be non-negative");
    let v = head.value_var(&z, &zg).value();
    assert!(v.data.iter().all(|x| *x <= 0.0), "V = -F must satisfy V <= 0");
    let vg = head.value_var(&zg, &zg).value();
    assert_eq!(vg.data[0], 0.0, "V(z_g,z_g) must be zero");
}

#[test]
fn td_cem_success_requires_reaching_the_simulated_goal() {
    use jepa_world::cost::TdEnergyCost;
    use jepa_world::envs::{Env, ObservablePendulum};
    use jepa_world::models::{collect_transitions, LiftedModel, Model};
    use jepa_world::cost::cem_plan_cost;
    use jepa_world::TdEnergyHead;

    struct GoalModel(Vec<f32>);
    impl Model for GoalModel {
        fn predict(&self, _obs: &Tensor, _action: f32) -> Tensor {
            Tensor::from_rows(&[&self.0])
        }
    }
    let env = ObservablePendulum::new();
    let goal = env.goal();
    let traj = collect_transitions(&env, 1, 40);
    let lifted = LiftedModel::fit(&traj, 3);
    let cfg = jepa_world::TdConfig { steps: 2, batch: 4, ..Default::default() };
    let trained = jepa_world::train_td_head(&traj, &lifted, &goal, 3, &cfg);
    let cost = TdEnergyCost::new(trained.head, &goal);
    let model = GoalModel(goal.clone());
    let plan = cem_plan_cost(&env, &model, &cost, 1, 5, 1, 1);
    assert_eq!(plan.final_cost, 0.0);
    assert!(plan.predicted_success());
    assert!(env.simulate(&plan.actions) >= 0.2);
    assert!(!plan.success, "true success must be graded on the simulator");
    let _ = TdEnergyHead::new(10, 0);
}

#[test]
fn terminal_td_cost_ignores_intermediate_and_counts_endpoint() {
    use jepa_world::cost::{cem_plan_cost_mode, CostMode, RolloutCost, TdEnergyCost};
    use jepa_world::envs::ObservablePendulum;
    use jepa_world::models::{collect_transitions, LiftedModel};
    use jepa_world::{train_td_head, TdConfig};

    struct CountingCost { inner: TdEnergyCost, calls: std::cell::Cell<usize> }
    impl RolloutCost for CountingCost {
        fn cost(&self, obs: &Tensor, goal: &[f32]) -> f32 {
            self.calls.set(self.calls.get() + 1);
            self.inner.cost(obs, goal)
        }
    }

    let env = ObservablePendulum::new();
    let traj = collect_transitions(&env, 2, 40);
    let lifted = LiftedModel::fit(&traj, 3);
    let goal = env.goal();
    let cfg = TdConfig { steps: 2, batch: 4, ..TdConfig::default() };
    let tr = train_td_head(&traj, &lifted, &goal, 2, &cfg);
    let inner = TdEnergyCost::new(tr.head, &goal);

    let counting = CountingCost { inner: inner.clone(), calls: std::cell::Cell::new(0) };
    let _ = cem_plan_cost_mode(&env, &lifted, &counting, &goal, 5, 6, 2, 5, CostMode::Terminal);
    // 6 samples * 2 iterations = 12 endpoint evaluations, never 5 per rollout.
    assert_eq!(counting.calls.get(), 12);

    let cumulative = CountingCost { inner, calls: std::cell::Cell::new(0) };
    let _ = cem_plan_cost_mode(&env, &lifted, &cumulative, &goal, 5, 6, 2, 5, CostMode::Cumulative);
    assert_eq!(cumulative.calls.get(), 60);
}

#[test]
fn terminal_cem_rejects_nan_and_handles_zero_horizon() {
    use jepa_world::cost::{cem_plan_cost_mode, CostMode, L2GoalCost};
    use jepa_world::models::Model;

    struct NanModel;
    impl Model for NanModel {
        fn predict(&self, obs: &Tensor, _action: f32) -> Tensor {
            let mut t = obs.clone();
            t.data[0] = f32::NAN;
            t
        }
    }
    let env = ObservablePendulum::new();
    let goal = env.goal();
    let l2 = L2GoalCost::uniform(3);
    let bad = cem_plan_cost_mode(&env, &NanModel, &l2, &goal, 4, 5, 1, 1, CostMode::Terminal);
    assert!(!bad.success && bad.final_cost.is_infinite());
    let zero = cem_plan_cost_mode(&env, &NanModel, &l2, &goal, 0, 5, 1, 1, CostMode::Terminal);
    assert!(zero.actions.is_empty());
    assert_eq!(zero.final_cost, 0.0);
}

#[test]
fn ensemble_td_energy_is_zero_at_goal_and_mean_of_heads() {
    use jepa_world::cost::{EnsembleTdEnergyCost, RolloutCost};
    use jepa_world::TdEnergyHead;

    let goal = [0.84147098, 0.54030231, 0.0];
    let e0 = TdEnergyHead::new(10, 1);
    let e1 = TdEnergyHead::new(10, 2);
    let expected = EnsembleTdEnergyCost::new(vec![e0.clone(), e1.clone()], &goal);
    let zg = Tensor::from_vec(1, 3, goal.to_vec());
    assert_eq!(expected.cost(&zg, &goal), 0.0);
    let z = Tensor::from_vec(1, 3, vec![0.0, 1.0, 0.3]);
    let c = expected.cost(&z, &goal);
    let direct = (jepa_world::TdEnergyCost::new(e0, &goal).cost(&z, &goal)
        + jepa_world::TdEnergyCost::new(e1, &goal).cost(&z, &goal)) / 2.0;
    assert!(c.is_finite() && c >= 0.0);
    assert!((c - direct).abs() < 1e-5, "{c} vs {direct}");
}

#[test]
fn decoupled_param_budget_is_strictly_matched() {
    use jepa_core::rng::Pcg32;
    use jepa_world::decoupled_reasoner::{CoupledAutoreg, CoupledLatentLoop, LatentReasoner, Talker};
    let mut rng = Pcg32::new(7);
    let r = LatentReasoner::new(&mut rng);
    let t = Talker::new(&mut rng);
    let a = CoupledAutoreg::new(&mut rng);
    let l = CoupledLatentLoop::new(&mut rng);
    let dec = r.param_count() + t.param_count();
    assert!(dec <= a.param_count(), "decoupled {dec} > coupled autoreg {}", a.param_count());
    assert!(dec <= l.param_count(), "decoupled {dec} > coupled latent loop {}", l.param_count());
}

#[test]
fn reasoner_l2_norm_bounds_latent_magnitude() {
    use jepa_core::rng::Pcg32;
    use jepa_world::decoupled_reasoner::{latent_magnitude, LatentReasoner};
    let mut rng = Pcg32::new(11);
    let r = LatentReasoner::new(&mut rng);
    let x = vec![0.1f32; 72];
    let z = r.forward_vec(&x);
    let n = latent_magnitude(&z);
    assert!(n.is_finite() && n > 0.0 && n <= 1.001, "norm {n}");
}

#[test]
fn talker_cannot_leak_into_reasoner_trajectory() {
    use jepa_core::rng::Pcg32;
    use jepa_world::decoupled_reasoner::{LatentReasoner, Talker};
    let mut rng = Pcg32::new(13);
    let r = LatentReasoner::new(&mut rng);
    let t = Talker::new(&mut rng);
    let x = vec![0.2f32; 72];
    let before = r.forward_vec(&x);
    let _ = t.predict(&before);
    let after = r.forward_vec(&x);
    assert_eq!(before.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), after.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn sj8_determinism_golden_hash() {
    use jepa_core::rng::Pcg32;
    use jepa_world::cfg_tree_env::{generate_tree, generate_valid_cfg};
    use jepa_world::decoupled_reasoner::{LatentReasoner, Talker};
    let a = generate_tree(41, 5);
    let b = generate_tree(41, 5);
    assert_eq!(a.path, b.path);
    assert_eq!(a.mixed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.mixed.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let c = generate_valid_cfg(41, 16);
    let d = generate_valid_cfg(41, 16);
    assert_eq!(c, d);
    let mut r1 = Pcg32::new(9);
    let mut r2 = Pcg32::new(9);
    let m1 = LatentReasoner::new(&mut r1);
    let m2 = LatentReasoner::new(&mut r2);
    let t1 = Talker::new(&mut r1);
    let t2 = Talker::new(&mut r2);
    let x = vec![0.3f32; 72];
    assert_eq!(m1.forward_vec(&x).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), m2.forward_vec(&x).iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_eq!(t1.predict(&m1.forward_vec(&x)), t2.predict(&m2.forward_vec(&x)));
}

#[test]
fn ntp_capsule_roundtrip_bit_exact() {
    use jepa_world::ntp_bridge::{demo_capsule, sha256, NtpCapsule};
    let c = demo_capsule("t15");
    let bytes = c.encode();
    let d = NtpCapsule::decode(&bytes).expect("capsule must decode");
    assert_eq!(c.encode(), d.encode());
    assert_eq!(c.z.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), d.z.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_eq!(c.sha256, sha256(&c.payload_for_test()));
    let mut bad = bytes.clone();
    bad[20] ^= 1;
    assert!(NtpCapsule::decode(&bad).is_none());
}
