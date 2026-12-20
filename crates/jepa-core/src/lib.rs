//! JEPA-Neuralese core: tensor + reverse-mode AD, pocket JEPA machinery
//! (masks, objectives, collapse diagnostics) and spectral (CCA/Koopman) solvers.
//! Zero external crates by design.

pub mod autodiff;
pub mod diagnostics;
pub mod eb;
pub mod encoders;
pub mod data;
pub mod layers;
pub mod masks;
pub mod objectives;
pub mod optim;
pub mod rng;
pub mod spectral;
pub mod tensor;

pub fn version() -> &'static str {
    "1.4.0"
}
