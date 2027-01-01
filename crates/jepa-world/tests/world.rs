use jepa_world::envs::{Acrobot, CartPole, DoublePendulum, Env, MountainCar, NoisyPendulum, ObservablePendulum, Pendulum, PixelCartPole, SpringMass, TriplePendulum};
use jepa_world::models::{collect_transitions, EigenModel, LinearModel, Model, SpectralModel};
use jepa_world::planner::{cem_plan, cem_plan_weighted, oracle_plan, PlanResult};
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
