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

/// Coupled double pendulum with torque on the first joint:
/// θ1'' = a - 0.5 sin θ1 - 0.2 sin(θ1-θ2), θ2'' = -0.5 sin θ2 - 0.2 sin(θ2-θ1).
/// Observation [θ1, ω1, θ2, ω2] (4-D); goal is both links upright at rest.
#[derive(Clone)]
pub struct DoublePendulum { th1: f32, w1: f32, th2: f32, w2: f32, dt: f32 }
impl Default for DoublePendulum { fn default() -> Self { Self::new() } }
impl DoublePendulum {
    pub fn new() -> Self { DoublePendulum { th1: 0.0, w1: 0.0, th2: 0.0, w2: 0.0, dt: 0.05 } }
    fn wrap(a: f32) -> f32 {
        let mut t = a;
        while t > std::f32::consts::PI { t -= 2.0 * std::f32::consts::PI; }
        while t < -std::f32::consts::PI { t += 2.0 * std::f32::consts::PI; }
        t
    }
}
impl Env for DoublePendulum {
    fn reset(&mut self, seed: u64) {
        let mut rng = Pcg32::new(seed);
        self.th1 = -0.25 + 0.5 * rng.next_f32();
        self.w1 = -0.4 + 0.8 * rng.next_f32();
        self.th2 = -0.25 + 0.5 * rng.next_f32();
        self.w2 = -0.4 + 0.8 * rng.next_f32();
    }
    fn step(&mut self, action: f32) -> f32 {
        let a = action.clamp(-2.0, 2.0);
        let a1 = a - 0.5 * self.th1.sin() - 0.2 * (self.th1 - self.th2).sin();
        let a2 = -0.5 * self.th2.sin() - 0.2 * (self.th2 - self.th1).sin();
        self.w1 += a1 * self.dt; self.th1 = Self::wrap(self.th1 + self.w1 * self.dt);
        self.w2 += a2 * self.dt; self.th2 = Self::wrap(self.th2 + self.w2 * self.dt);
        -self.goal_dist()
    }
    fn observe(&self) -> Tensor { Tensor::from_vec(1, 4, vec![self.th1, self.w1, self.th2, self.w2]) }
    fn goal(&self) -> Vec<f32> { vec![0.0, 0.0, 0.0, 0.0] }
    fn goal_dist(&self) -> f32 { 2.0 * ((1.0 - self.th1.cos()) + (1.0 - self.th2.cos())) + 0.1 * (self.w1 * self.w1 + self.w2 * self.w2) }
    fn simulate(&self, actions: &[f32]) -> f32 { let mut e = self.clone(); for &a in actions { e.step(a); } e.goal_dist() }
    fn horizon_cost(&self, obs: &Tensor) -> f32 {
        let r = obs.row(0);
        2.0 * ((1.0 - r[0].cos()) + (1.0 - r[2].cos())) + 0.1 * (r[1] * r[1] + r[3] * r[3])
    }
    fn obs_dim(&self) -> usize { 4 }
    fn action_range(&self) -> (f32, f32) { (-2.0, 2.0) }
}

/// Acrobot-style 2-link pendulum observed via [sin θ1, cos θ1, sin θ2, cos θ2, ω1, ω2].
#[derive(Clone)]
pub struct Acrobot { inner: DoublePendulum }
impl Default for Acrobot { fn default() -> Self { Self::new() } }
impl Acrobot { pub fn new() -> Self { Acrobot { inner: DoublePendulum::new() } } }
impl Env for Acrobot {
    fn reset(&mut self, seed: u64) { self.inner.reset(seed); }
    fn step(&mut self, action: f32) -> f32 { self.inner.step(action) }
    fn observe(&self) -> Tensor {
        let r = self.inner.observe();
        let v = r.row(0);
        Tensor::from_vec(1, 6, vec![v[0].sin(), v[0].cos(), v[2].sin(), v[2].cos(), v[1], v[3]])
    }
    fn goal(&self) -> Vec<f32> { vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0] }
    fn goal_dist(&self) -> f32 { self.inner.goal_dist() }
    fn simulate(&self, actions: &[f32]) -> f32 { self.inner.simulate(actions) }
    fn horizon_cost(&self, obs: &Tensor) -> f32 {
        let r = obs.row(0);
        2.0 * ((1.0 - r[1]) + (1.0 - r[3])) + 0.1 * (r[4] * r[4] + r[5] * r[5])
    }
    fn obs_dim(&self) -> usize { 6 }
    fn action_range(&self) -> (f32, f32) { (-2.0, 2.0) }
}

/// MountainCar: build momentum to reach x >= 0.5 from the valley.
#[derive(Clone)]
pub struct MountainCar { x: f32, v: f32 }
impl Default for MountainCar { fn default() -> Self { Self::new() } }
impl MountainCar { pub fn new() -> Self { MountainCar { x: -0.5, v: 0.0 } } }
impl Env for MountainCar {
    fn reset(&mut self, seed: u64) {
        let mut rng = Pcg32::new(seed);
        self.x = -0.6 + 0.2 * rng.next_f32();
        self.v = -0.02 + 0.04 * rng.next_f32();
    }
    fn step(&mut self, action: f32) -> f32 {
        let a = action.clamp(-1.0, 1.0);
        self.v += 0.01 * a - 0.0025 * (3.0 * self.x).cos();
        self.v = self.v.clamp(-0.07, 0.07);
        self.x += self.v;
        if self.x < -1.2 { self.x = -1.2; self.v = 0.0; }
        if self.x > 0.6 { self.x = 0.6; }
        self.v *= 0.999;
        -self.goal_dist()
    }
    fn observe(&self) -> Tensor { Tensor::from_vec(1, 2, vec![self.x, self.v]) }
    fn goal(&self) -> Vec<f32> { vec![0.5, 0.0] }
    fn goal_dist(&self) -> f32 { ((0.5 - self.x).max(0.0)) + 0.1 * self.v.abs() }
    fn simulate(&self, actions: &[f32]) -> f32 { let mut e = self.clone(); for &a in actions { e.step(a); } e.goal_dist() }
    fn horizon_cost(&self, obs: &Tensor) -> f32 { let r = obs.row(0); (0.5 - r[0]).max(0.0) + 0.1 * r[1].abs() }
    fn obs_dim(&self) -> usize { 2 }
    fn action_range(&self) -> (f32, f32) { (-1.0, 1.0) }
}

/// Pixel-observation wrapper around CartPole: a 4x4 rendered image encodes cart
/// position (bottom row) and pole angle (upper rows). Observation dim = 16.
#[derive(Clone)]
pub struct PixelCartPole { inner: CartPole }
impl Default for PixelCartPole { fn default() -> Self { Self::new() } }
impl PixelCartPole { pub fn new() -> Self { PixelCartPole { inner: CartPole::new() } } }
fn render_cartpole(x: f32, theta: f32) -> Vec<f32> {
    let mut img = vec![0.0f32; 16];
    let cx = ((x + 0.6) / 1.2).clamp(0.0, 1.0) * 3.0;
    for c in 0..4 { let d = c as f32 - cx; img[12 + c] = (-(d * d) / 0.4).exp(); }
    let px = (theta.sin().clamp(-0.5, 0.5) + 0.5) / 1.0 * 3.0;
    for r in 0..3 { let d = r as f32 - (2.0 - 2.0 * (theta.abs().min(0.5) / 0.5)) * 1.5; for c in 0..4 { let dd = c as f32 - px; img[r * 4 + c] += 0.7 * (-(dd * dd) / 0.4).exp() * (-(d * d) / 0.5).exp(); } }
    img
}
impl Env for PixelCartPole {
    fn reset(&mut self, seed: u64) { self.inner.reset(seed); }
    fn step(&mut self, action: f32) -> f32 { self.inner.step(action) }
    fn observe(&self) -> Tensor {
        let o = self.inner.observe();
        let row = o.row(0);
        let theta = row[2].atan2(row[3]);
        Tensor::from_vec(1, 16, render_cartpole(row[0], theta))
    }
    fn goal(&self) -> Vec<f32> { render_cartpole(0.0, 0.0) }
    fn goal_dist(&self) -> f32 { self.inner.goal_dist() }
    fn simulate(&self, actions: &[f32]) -> f32 { self.inner.simulate(actions) }
    fn horizon_cost(&self, obs: &Tensor) -> f32 {
        let r = obs.row(0); let g = self.goal();
        (0..16).map(|i| (r[i] - g[i]) * (r[i] - g[i])).sum()
    }
    fn obs_dim(&self) -> usize { 16 }
    fn action_range(&self) -> (f32, f32) { (-1.0, 1.0) }
}

/// Double-pole cart: cart x plus two coupled poles (6-D state).
#[derive(Clone)]
pub struct DoubleCartPole { x: f32, xd: f32, th1: f32, w1: f32, th2: f32, w2: f32 }
impl Default for DoubleCartPole { fn default() -> Self { Self::new() } }
impl DoubleCartPole {
    pub fn new() -> Self { DoubleCartPole { x: 0.0, xd: 0.0, th1: 0.0, w1: 0.0, th2: 0.0, w2: 0.0 } }
    fn wrap(a: f32) -> f32 {
        let mut t = a;
        while t > std::f32::consts::PI { t -= 2.0 * std::f32::consts::PI; }
        while t < -std::f32::consts::PI { t += 2.0 * std::f32::consts::PI; }
        t
    }
}
impl Env for DoubleCartPole {
    fn reset(&mut self, seed: u64) {
        let mut rng = Pcg32::new(seed);
        self.x = -0.3 + 0.6 * rng.next_f32();
        self.xd = -0.35 + 0.7 * rng.next_f32();
        self.th1 = -0.3 + 0.6 * rng.next_f32();
        self.w1 = -0.7 + 1.4 * rng.next_f32();
        self.th2 = -0.3 + 0.6 * rng.next_f32();
        self.w2 = -0.7 + 1.4 * rng.next_f32();
    }
    fn step(&mut self, action: f32) -> f32 {
        let a = action.clamp(-1.0, 1.0) * 2.0;
        let dt = 0.05f32;
        let xdd = a - 0.1 * self.xd - 0.2 * (self.th1.sin() + self.th2.sin());
        let a1 = -self.th1.sin() - 0.2 * (self.th1 - self.th2).sin();
        let a2 = -self.th2.sin() - 0.2 * (self.th2 - self.th1).sin();
        self.x += self.xd * dt; self.xd += xdd * dt;
        self.w1 += a1 * dt; self.th1 = Self::wrap(self.th1 + self.w1 * dt);
        self.w2 += a2 * dt; self.th2 = Self::wrap(self.th2 + self.w2 * dt);
        -self.goal_dist()
    }
    fn observe(&self) -> Tensor { Tensor::from_vec(1, 6, vec![self.x, self.xd, self.th1, self.w1, self.th2, self.w2]) }
    fn goal(&self) -> Vec<f32> { vec![0.0; 6] }
    fn goal_dist(&self) -> f32 {
        2.0 * ((1.0 - self.th1.cos()) + (1.0 - self.th2.cos())) + 2.0 * self.x * self.x
            + 0.1 * (self.xd * self.xd + self.w1 * self.w1 + self.w2 * self.w2)
    }
    fn simulate(&self, actions: &[f32]) -> f32 { let mut e = self.clone(); for &a in actions { e.step(a); } e.goal_dist() }
    fn horizon_cost(&self, obs: &Tensor) -> f32 {
        let r = obs.row(0);
        2.0 * ((1.0 - r[2].cos()) + (1.0 - r[4].cos())) + 2.0 * r[0] * r[0]
            + 0.1 * (r[1] * r[1] + r[3] * r[3] + r[5] * r[5])
    }
    fn obs_dim(&self) -> usize { 6 }
    fn action_range(&self) -> (f32, f32) { (-1.0, 1.0) }
}

/// Triple pendulum: three coupled links with torque on the first joint.
/// State [θ1, ω1, θ2, ω2, θ3, ω3] (6-D); goal all upright at rest.
#[derive(Clone)]
pub struct TriplePendulum { th: [f32; 3], w: [f32; 3], dt: f32 }
impl Default for TriplePendulum { fn default() -> Self { Self::new() } }
impl TriplePendulum {
    pub fn new() -> Self { TriplePendulum { th: [0.0;3], w: [0.0;3], dt: 0.05 } }
    fn wrap(a: f32) -> f32 {
        let mut t = a;
        while t > std::f32::consts::PI { t -= 2.0 * std::f32::consts::PI; }
        while t < -std::f32::consts::PI { t += 2.0 * std::f32::consts::PI; }
        t
    }
}
impl Env for TriplePendulum {
    fn reset(&mut self, seed: u64) {
        let mut rng = Pcg32::new(seed);
        for i in 0..3 {
            self.th[i] = -0.25 + 0.5 * rng.next_f32();
            self.w[i] = -0.6 + 1.2 * rng.next_f32();
        }
    }
    fn step(&mut self, action: f32) -> f32 {
        let a = action.clamp(-2.0, 2.0);
        let mut acc = [0.0f32; 3];
        for i in 0..3 {
            let mut v = -0.5 * self.th[i].sin();
            if i > 0 { v -= 0.2 * (self.th[i] - self.th[i-1]).sin(); }
            if i < 2 { v -= 0.2 * (self.th[i] - self.th[i+1]).sin(); }
            acc[i] = v;
        }
        acc[0] += a;
        for i in 0..3 {
            self.w[i] += acc[i] * self.dt;
            self.th[i] = Self::wrap(self.th[i] + self.w[i] * self.dt);
        }
        -self.goal_dist()
    }
    fn observe(&self) -> Tensor {
        Tensor::from_vec(1, 6, vec![self.th[0], self.w[0], self.th[1], self.w[1], self.th[2], self.w[2]])
    }
    fn goal(&self) -> Vec<f32> { vec![0.0; 6] }
    fn goal_dist(&self) -> f32 {
        2.0 * ((1.0 - self.th[0].cos()) + (1.0 - self.th[1].cos()) + (1.0 - self.th[2].cos()))
            + 0.1 * (self.w[0]*self.w[0] + self.w[1]*self.w[1] + self.w[2]*self.w[2])
    }
    fn simulate(&self, actions: &[f32]) -> f32 { let mut e = self.clone(); for &x in actions { e.step(x); } e.goal_dist() }
    fn horizon_cost(&self, obs: &Tensor) -> f32 {
        let r = obs.row(0);
        2.0 * ((1.0 - r[0].cos()) + (1.0 - r[2].cos()) + (1.0 - r[4].cos()))
            + 0.1 * (r[1]*r[1] + r[3]*r[3] + r[5]*r[5])
    }
    fn obs_dim(&self) -> usize { 6 }
    fn action_range(&self) -> (f32, f32) { (-2.0, 2.0) }
}

/// Observable pendulum with deterministic sensor noise on all channels.
#[derive(Clone)]
pub struct NoisyObservablePendulum { inner: ObservablePendulum, noise_std: f32, step: u32 }
impl Default for NoisyObservablePendulum { fn default() -> Self { Self::new(0.05) } }
impl NoisyObservablePendulum {
    pub fn new(noise_std: f32) -> Self { NoisyObservablePendulum { inner: ObservablePendulum::new(), noise_std, step: 0 } }
    #[allow(clippy::excessive_precision)]
    fn noise(&self, k: u32) -> f32 {
        let x = ((self.step as f32 + 1.0) * (12.9898 + 2.3 * k as f32)).sin() * 43758.5453;
        (x - x.floor()) * 2.0 - 1.0
    }
}
impl Env for NoisyObservablePendulum {
    fn reset(&mut self, seed: u64) { self.inner.reset(seed); self.step = 0; }
    fn step(&mut self, action: f32) -> f32 { self.step += 1; self.inner.step(action) }
    fn observe(&self) -> Tensor {
        let o = self.inner.observe();
        let s = self.noise_std;
        Tensor::from_vec(1, 3, vec![
            o.data[0] + s * self.noise(0),
            o.data[1] + s * self.noise(1),
            o.data[2] + s * self.noise(2),
        ])
    }
    fn goal(&self) -> Vec<f32> { self.inner.goal() }
    fn goal_dist(&self) -> f32 { self.inner.goal_dist() }
    fn simulate(&self, actions: &[f32]) -> f32 { self.inner.simulate(actions) }
    fn horizon_cost(&self, obs: &Tensor) -> f32 { self.inner.horizon_cost(obs) }
    fn obs_dim(&self) -> usize { 3 }
    fn action_range(&self) -> (f32, f32) { self.inner.action_range() }
}

/// Torque-limited swing-up pendulum (goal upright at theta = pi).
/// Gravity term `-0.5 sin(theta)` with max torque 0.3 makes direct inversion
/// impossible from rest: energy must be pumped by swinging.
#[derive(Clone)]
pub struct TorqueLimitedPendulum { theta: f32, omega: f32, dt: f32, goal_theta: f32, max_torque: f32 }
impl Default for TorqueLimitedPendulum { fn default() -> Self { Self::new() } }
impl TorqueLimitedPendulum {
    pub fn new() -> Self {
        TorqueLimitedPendulum { theta: 0.0, omega: 0.0, dt: 0.1, goal_theta: std::f32::consts::PI, max_torque: 0.3 }
    }
    pub fn with_torque(max_torque: f32) -> Self {
        let mut e = Self::new();
        e.max_torque = max_torque;
        e
    }
}
impl Env for TorqueLimitedPendulum {
    fn reset(&mut self, seed: u64) {
        let mut rng = Pcg32::new(seed);
        self.theta = -0.5 + rng.next_f32();
        self.omega = -0.3 + 0.6 * rng.next_f32();
    }
    fn step(&mut self, action: f32) -> f32 {
        let a = action.clamp(-self.max_torque, self.max_torque);
        self.omega += (a - 0.5 * self.theta.sin()) * self.dt;
        self.theta += self.omega * self.dt;
        while self.theta > std::f32::consts::PI { self.theta -= 2.0 * std::f32::consts::PI; }
        while self.theta < -std::f32::consts::PI { self.theta += 2.0 * std::f32::consts::PI; }
        -self.goal_dist()
    }
    fn observe(&self) -> Tensor {
        Tensor::from_vec(1, 3, vec![self.theta.sin(), self.theta.cos(), self.omega])
    }
    fn goal(&self) -> Vec<f32> { vec![self.goal_theta.sin(), self.goal_theta.cos(), 0.0] }
    fn goal_dist(&self) -> f32 {
        let d = (self.theta - self.goal_theta).sin();
        d * d + 0.1 * self.omega * self.omega
    }
    fn simulate(&self, actions: &[f32]) -> f32 {
        let mut e = self.clone();
        for &a in actions { e.step(a); }
        e.goal_dist()
    }
    fn horizon_cost(&self, obs: &Tensor) -> f32 {
        let r = obs.row(0);
        let g = self.goal();
        (0..2).map(|i| (r[i] - g[i]) * (r[i] - g[i])).sum::<f32>() + 0.1 * r[2] * r[2]
    }
    fn obs_dim(&self) -> usize { 3 }
    fn action_range(&self) -> (f32, f32) { (-self.max_torque, self.max_torque) }
}
