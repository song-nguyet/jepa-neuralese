//! Shape/semantics tests for layers and the AdamW/EMA helpers.

use jepa_core::autodiff::*;
use jepa_core::layers::{Linear, MlpBlock};
use jepa_core::optim::{ema_update, AdamW};
use jepa_core::rng::Pcg32;
use jepa_core::tensor::Tensor;

#[test]
fn linear_shapes_and_param_count() {
    let mut rng = Pcg32::new(3);
    let lin = Linear::new(&mut rng, 5, 2);
    let x = Var::new(Tensor::zeros(7, 5));
    let y = lin.forward(&x);
    assert_eq!((y.shape().0, y.shape().1), (7, 2));
    assert_eq!(lin.params().len(), 2);
    assert_eq!(lin.params()[0].shape(), (5, 2));
    assert_eq!(lin.params()[1].shape(), (1, 2));
}

#[test]
fn mlp_block_shapes() {
    let mut rng = Pcg32::new(4);
    let block = MlpBlock::new(&mut rng, 6, 8, 6);
    let x = Var::new(Tensor::zeros(3, 6));
    let y = block.forward(&x);
    assert_eq!((y.shape().0, y.shape().1), (3, 6));
    assert_eq!(block.params().len(), 4);
}

#[test]
fn adamw_descends_quadratic() {
    // f(w) = (w - 2)^2  => minimum at w = 2
    let mut w = vec![Var::new(Tensor::from_vec(1, 1, vec![-1.0]))];
    let mut opt = AdamW::new(0.05, 0.0);
    for _ in 0..300 {
        let diff = sub(&w[0], &Var::new(Tensor::from_vec(1, 1, vec![2.0])));
        let loss = sum_sq(&diff);
        loss.backward();
        opt.step(&mut w);
    }
    assert!((w[0].value().data[0] - 2.0).abs() < 0.05, "w = {}", w[0].value().data[0]);
}

#[test]
fn adamw_updates_through_rc_clone() {
    // A layer keeps its own Var handle; stepping a params vector built from
    // clones must change the value seen through that handle.
    let mut rng = Pcg32::new(5);
    let lin = Linear::new(&mut rng, 3, 2);
    let held = lin.params()[0].clone();
    let before = held.value().clone();
    let mut params = lin.params();
    let mut opt = AdamW::new(0.1, 0.0);
    for _ in 0..20 {
        let loss = sum_sq(&lin.forward(&Var::new(Tensor::ones(4, 3))));
        loss.backward();
        opt.step(&mut params);
    }
    assert!(!held.value().approx_eq(&before, 1e-6), "Rc-held parameter was not updated");
}

#[test]
fn ema_moves_toward_online() {
    let mut target = Tensor::from_vec(1, 2, vec![0.0, 10.0]);
    let online = Tensor::from_vec(1, 2, vec![1.0, 8.0]);
    for _ in 0..200 { ema_update(&mut target, &online, 0.9); }
    // f32 iteration stalls within ~ulp/(1-m) of the fixed point (~5e-6 for 8.0).
    assert!((target.data[0] - 1.0).abs() < 1e-5);
    assert!((target.data[1] - 8.0).abs() < 1e-5);
}
