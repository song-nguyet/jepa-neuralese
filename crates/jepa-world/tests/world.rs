use jepa_world::envs::{Env, Pendulum};
use jepa_world::models::{collect_transitions, LinearModel, Model, SpectralModel};
use jepa_world::planner::{cem_plan, cem_plan_weighted, oracle_plan};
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
    let traj = collect_transitions(&mut e, 7, 400);
    let lin = LinearModel::fit(&traj, 2);
    let learned = cem_plan(&e, &lin, 25, 24, 3, 7);
    assert!(oracle.final_cost < learned.final_cost, "oracle {} vs learned {}", oracle.final_cost, learned.final_cost);
    assert!(oracle.success);
}

#[test]
fn spectral_model_is_stable_and_comparable() {
    let mut e = Pendulum::new();
    e.reset(3);
    let traj = collect_transitions(&mut e, 3, 400);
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
fn cem_rejects_zero_samples() {
    let mut e = Pendulum::new();
    e.reset(1);
    let model = LinearModel::fit(&collect_transitions(&mut e, 1, 8), 2);
    let _ = cem_plan(&e, &model, 5, 0, 1, 1);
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
