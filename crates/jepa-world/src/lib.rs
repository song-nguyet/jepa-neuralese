//! Deterministic toy worlds and latent planners.

pub mod cost;
pub mod energy_head;
pub mod envs;
pub mod fsa_env;
pub mod fsa_jepa;
pub mod models;
pub mod planner;
pub mod td_trainer;

pub use cost::{cem_plan_cost, cem_plan_cost_mode, CostMode, EnsembleTdEnergyCost, L2GoalCost, RolloutCost, SpectralRhoCost, TdEnergyCost};
pub use energy_head::TdEnergyHead;
pub use envs::{Env, NoisyObservablePendulum, NoisyPendulum, ObservablePendulum, Pendulum, TorqueLimitedPendulum};
pub use fsa_env::{FsaEnv, FsaInstance, FsaProof, FsaRule, FsaStep};
pub use fsa_jepa::{FsaJepaConfig, FsaJepaModel, FsaPlanResult, FsaTrainResult};
pub use models::{collect_transitions, EigenModel, LinearModel, LiftedModel, Model, RandomWalkModel, SpectralLiftedModel, SpectralModel};
pub use planner::{cem_plan, cem_plan_weighted, oracle_plan, PlanResult, PlannerKind};
pub use td_trainer::{build_replay, train_td_head, TdConfig, TrainedEnergy};
