//! Deterministic toy environments for latent world-model planning.
//! Each implements a small `Env` trait. No external dependencies.

use jepa_core::tensor::Tensor;
use jepa_core::rng::Pcg32;

pub trait Env: Clone {
    fn reset(&mut self, seed: u64);
    fn step(&mut self, action: f32) -> f32; // returns immediate reward
    fn observe(&self) -> Tensor;            // 1 x obs_dim
    fn goal(&self) -> Vec<f32>;
    fn goal_dist(&self) -> f32;             // lower is better
    /// True-dynamics rollout used to score plans without mutating the environment.
    fn simulate(&self, actions: &[f32]) -> f32;
    fn horizon_cost(&self, obs: &Tensor) -> f32;
    fn obs_dim(&self) -> usize;
    fn action_range(&self) -> (f32, f32);
}

/// Pendulum swing-up between [-1, 1] (theta normalized), action torque in [-2,2].
#[derive(Clone)]
pub struct Pendulum {
    theta: f32,
    omega: f32,
    dt: f32,
    goal_theta: f32,
}

impl Default for Pendulum {
    fn default() -> Self { Self::new() }
}

impl Pendulum {
    pub fn new() -> Self { Pendulum { theta: 0.0, omega: 0.0, dt: 0.1, goal_theta: 1.0 } }
    pub fn set_goal(&mut self, g: f32) { self.goal_theta = g; }
}

impl Env for Pendulum {
    fn reset(&mut self, seed: u64) {
        let mut rng = Pcg32::new(seed);
        self.theta = -2.5 + 5.0 * rng.next_f32();
        self.omega = -1.0 + 2.0 * rng.next_f32();
    }
    fn step(&mut self, action: f32) -> f32 {
        let a = action.clamp(-2.0, 2.0);
        self.omega += (a - 0.5 * self.theta.sin()) * self.dt;
        self.theta += self.omega * self.dt;
        while self.theta > std::f32::consts::PI { self.theta -= 2.0 * std::f32::consts::PI; }
        while self.theta < -std::f32::consts::PI { self.theta += 2.0 * std::f32::consts::PI; }
        -self.goal_dist()
    }
    fn observe(&self) -> Tensor {
        Tensor::from_vec(1, 2, vec![self.theta.sin(), self.theta.cos()])
    }
    fn goal(&self) -> Vec<f32> { vec![self.goal_theta.sin(), self.goal_theta.cos()] }
    fn goal_dist(&self) -> f32 {
        let d = (self.theta - self.goal_theta).sin();
        d * d + 0.1 * self.omega * self.omega
    }
    fn simulate(&self, actions: &[f32]) -> f32 {
        let mut e = Pendulum { theta: self.theta, omega: self.omega, dt: self.dt, goal_theta: self.goal_theta };
        for &a in actions { e.step(a); }
        e.goal_dist()
    }
    fn horizon_cost(&self, obs: &Tensor) -> f32 {
        let row = obs.row(0);
        // latent distance to goal representation (sin/cos of target)
        let gs = self.goal_theta.sin();
        let gc = self.goal_theta.cos();
        (row[0] - gs) * (row[0] - gs) + (row[1] - gc) * (row[1] - gc)
    }
    fn obs_dim(&self) -> usize { 2 }
    fn action_range(&self) -> (f32, f32) { (-2.0, 2.0) }
}

/// Pendulum whose second observation channel carries deterministic noise.
/// This makes the two canonical correlations genuinely different (ρ₁ ≫ ρ₂),
/// the precondition for SJ-5's ρ-weighted planner to mean anything.
#[derive(Clone)]
pub struct NoisyPendulum {
    inner: Pendulum,
    noise_std: f32,
    step: u32,
}

impl NoisyPendulum {
    pub fn new(noise_std: f32) -> Self {
        NoisyPendulum { inner: Pendulum::new(), noise_std, step: 0 }
    }
    #[allow(clippy::excessive_precision)]
    fn noise(&self) -> f32 {
        let x = (self.step as f32 * 12.9898).sin() * 43758.5453;
        (x - x.floor()) * 2.0 - 1.0
    }
}

impl Env for NoisyPendulum {
    fn reset(&mut self, seed: u64) { self.inner.reset(seed); self.step = 0; }
    fn step(&mut self, action: f32) -> f32 { self.step += 1; self.inner.step(action) }
    fn observe(&self) -> Tensor {
        let o = self.inner.observe();
        Tensor::from_vec(1, 2, vec![o.data[0], o.data[1] + self.noise() * self.noise_std])
    }
    fn goal(&self) -> Vec<f32> { self.inner.goal() }
    fn goal_dist(&self) -> f32 { self.inner.goal_dist() }
    fn simulate(&self, actions: &[f32]) -> f32 { self.inner.simulate(actions) }
    fn horizon_cost(&self, obs: &Tensor) -> f32 { self.inner.horizon_cost(obs) }
    fn obs_dim(&self) -> usize { 2 }
    fn action_range(&self) -> (f32, f32) { self.inner.action_range() }
}

/// Pendulum with a **fully observable** state: [sin θ, cos θ, ω].
/// The original 2-D observation hid velocity, making one-step prediction
/// underdetermined — a likely confound in the earlier SJ-5 tests.
#[derive(Clone)]
pub struct ObservablePendulum {
    theta: f32,
    omega: f32,
    dt: f32,
    goal_theta: f32,
}

impl Default for ObservablePendulum {
    fn default() -> Self { Self::new() }
}

impl ObservablePendulum {
    pub fn new() -> Self { ObservablePendulum { theta: 0.0, omega: 0.0, dt: 0.1, goal_theta: 1.0 } }
}

impl Env for ObservablePendulum {
    fn reset(&mut self, seed: u64) {
        let mut rng = Pcg32::new(seed);
        self.theta = -2.5 + 5.0 * rng.next_f32();
        self.omega = -1.0 + 2.0 * rng.next_f32();
    }
    fn step(&mut self, action: f32) -> f32 {
        let a = action.clamp(-2.0, 2.0);
        self.omega += (a - 0.5 * self.theta.sin()) * self.dt;
        self.theta += self.omega * self.dt;
        while self.theta > std::f32::consts::PI { self.theta -= 2.0 * std::f32::consts::PI; }
        while self.theta < -std::f32::consts::PI { self.theta += 2.0 * std::f32::consts::PI; }
        -((self.theta - self.goal_theta).sin().powi(2) + 0.1 * self.omega * self.omega)
    }
    fn observe(&self) -> Tensor {
        Tensor::from_vec(1, 3, vec![self.theta.sin(), self.theta.cos(), self.omega])
    }
    fn goal(&self) -> Vec<f32> { vec![self.goal_theta.sin(), self.goal_theta.cos(), 0.0] }
    fn goal_dist(&self) -> f32 {
        (self.theta - self.goal_theta).sin().powi(2) + 0.1 * self.omega * self.omega
    }
    fn simulate(&self, actions: &[f32]) -> f32 {
        let mut e = ObservablePendulum { theta: self.theta, omega: self.omega, dt: self.dt, goal_theta: self.goal_theta };
        for &a in actions { e.step(a); }
        e.goal_dist()
    }
    fn horizon_cost(&self, obs: &Tensor) -> f32 {
        let r = obs.row(0);
        let g = self.goal();
        (0..3).map(|i| (r[i] - g[i]) * (r[i] - g[i])).sum()
    }
    fn obs_dim(&self) -> usize { 3 }
    fn action_range(&self) -> (f32, f32) { (-2.0, 2.0) }
}

/// Continuous-force cart-pole: balance the pole upright near the origin.
/// State: cart position/velocity and pole angle/angular velocity.
/// Observation: [x, x_dot, sin θ, cos θ, θ_dot] (5-D); action is normalised
/// force in [-1, 1] scaled by 10 N.
#[derive(Clone)]
pub struct CartPole {
    x: f32,
    x_dot: f32,
    theta: f32,
    theta_dot: f32,
    dt: f32,
}

impl Default for CartPole {
    fn default() -> Self { Self::new() }
}

impl CartPole {
    pub fn new() -> Self {
        CartPole { x: 0.0, x_dot: 0.0, theta: 0.0, theta_dot: 0.0, dt: 0.05 }
    }

    pub fn cart_dynamics(&self, action: f32) -> (f32, f32) {
        // Standard Gym-style cart-pole equations (Euler integration).
        let force = action.clamp(-1.0, 1.0) * 10.0;
        let g = 9.8f32;
        let masscart = 1.0f32;
        let masspole = 0.1f32;
        let total_mass = masscart + masspole;
        let length = 0.5f32; // half pole length
        let polemass_length = masspole * length;
        let costheta = self.theta.cos();
        let sintheta = self.theta.sin();
        let temp = (force + polemass_length * self.theta_dot * self.theta_dot * sintheta) / total_mass;
        let thetaacc = (g * sintheta - costheta * temp)
            / (length * (4.0 / 3.0 - masspole * costheta * costheta / total_mass));
        let xacc = temp - polemass_length * thetaacc * costheta / total_mass;
        (xacc, thetaacc)
    }
}

impl Env for CartPole {
    fn reset(&mut self, seed: u64) {
        let mut rng = Pcg32::new(seed);
        self.x = -0.1 + 0.2 * rng.next_f32();
        self.x_dot = -0.1 + 0.2 * rng.next_f32();
        self.theta = -0.05 + 0.1 * rng.next_f32();
        self.theta_dot = -0.1 + 0.2 * rng.next_f32();
    }
    fn step(&mut self, action: f32) -> f32 {
        let (xacc, thetaacc) = self.cart_dynamics(action);
        self.x += self.dt * self.x_dot;
        self.x_dot += self.dt * xacc;
        self.theta += self.dt * self.theta_dot;
        self.theta_dot += self.dt * thetaacc;
        while self.theta > std::f32::consts::PI { self.theta -= 2.0 * std::f32::consts::PI; }
        while self.theta < -std::f32::consts::PI { self.theta += 2.0 * std::f32::consts::PI; }
        -self.goal_dist()
    }
    fn observe(&self) -> Tensor {
        Tensor::from_vec(1, 5, vec![
            self.x, self.x_dot, self.theta.sin(), self.theta.cos(), self.theta_dot,
        ])
    }
    fn goal(&self) -> Vec<f32> { vec![0.0, 0.0, 0.0, 1.0, 0.0] }
    fn goal_dist(&self) -> f32 {
        5.0 * (self.x * self.x
            + 0.1 * self.x_dot * self.x_dot
            + 2.0 * (1.0 - self.theta.cos())
            + 0.1 * self.theta_dot * self.theta_dot)
    }
    fn simulate(&self, actions: &[f32]) -> f32 {
        let mut e = self.clone();
        for &a in actions { e.step(a); }
        e.goal_dist()
    }
    fn horizon_cost(&self, obs: &Tensor) -> f32 {
        let r = obs.row(0);
        let g = self.goal();
        (0..5).map(|i| (r[i] - g[i]) * (r[i] - g[i])).sum()
    }
    fn obs_dim(&self) -> usize { 5 }
    fn action_range(&self) -> (f32, f32) { (-1.0, 1.0) }
}

/// Nonlinear spring-mass-damper: x'' = -2 x - 0.2 v - 0.5 x^3 + action,
/// action in [-2, 2], dt = 0.05. Observation [x, v] (2-D); goal is rest at x = 0.5
/// (against the restoring spring), so a non-zero holding force is required.
#[derive(Clone)]
pub struct SpringMass {
    x: f32,
    v: f32,
    dt: f32,
}

impl Default for SpringMass {
    fn default() -> Self { Self::new() }
}

impl SpringMass {
    pub fn new() -> Self { SpringMass { x: 0.0, v: 0.0, dt: 0.05 } }
}

impl Env for SpringMass {
    fn reset(&mut self, seed: u64) {
        let mut rng = Pcg32::new(seed);
        self.x = -1.0 + 2.0 * rng.next_f32();
        self.v = -0.5 + 1.0 * rng.next_f32();
    }
    fn step(&mut self, action: f32) -> f32 {
        let a = action.clamp(-2.0, 2.0);
        let acc = -2.0 * self.x - 0.2 * self.v - 0.5 * self.x * self.x * self.x + a;
        self.x += self.dt * self.v;
        self.v += self.dt * acc;
        -self.goal_dist()
    }
    fn observe(&self) -> Tensor { Tensor::from_vec(1, 2, vec![self.x, self.v]) }
    fn goal(&self) -> Vec<f32> { vec![0.5, 0.0] }
    fn goal_dist(&self) -> f32 { 3.0 * (self.x - 0.5) * (self.x - 0.5) + 0.1 * self.v * self.v }
    fn simulate(&self, actions: &[f32]) -> f32 {
        let mut e = self.clone();
        for &a in actions { e.step(a); }
        e.goal_dist()
    }
    fn horizon_cost(&self, obs: &Tensor) -> f32 {
        let r = obs.row(0);
        3.0 * (r[0] - 0.5) * (r[0] - 0.5) + 0.1 * r[1] * r[1]
    }
    fn obs_dim(&self) -> usize { 2 }
    fn action_range(&self) -> (f32, f32) { (-2.0, 2.0) }
}
