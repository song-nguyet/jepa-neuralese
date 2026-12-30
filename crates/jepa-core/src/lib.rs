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
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    #[test]
    fn version_matches_cargo_pkg() {
        assert_eq!(super::version(), env!("CARGO_PKG_VERSION"));
    }
}
