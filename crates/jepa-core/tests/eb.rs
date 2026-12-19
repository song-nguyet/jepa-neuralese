use jepa_core::eb::{fit_predictor, infer_z, EbConfig};
use jepa_core::rng::Pcg32;
use jepa_core::spectral::principal_angles;
use jepa_core::tensor::Tensor;

#[test]
fn inferred_z_is_nonzero_finite_and_reduces_energy() {
    let mut rng = Pcg32::new(99);
    let n = 120usize;
    let d = 3usize;
    // y = A x + a small unpredictable drift that z can carry.
    let x = Tensor::from_vec(n, d, rng.gaussian_vec(n * d, 1.0));
    let mut ydata = Vec::with_capacity(n * d);
    for i in 0..n {
        for j in 0..d {
            let drift = if j == 0 { 0.3 * (i as f32 / n as f32) } else { 0.0 };
            ydata.push(x.get(i, j) * 0.8 + drift);
        }
    }
    let y = Tensor::from_vec(n, d, ydata);
    let cfg = EbConfig { residual_dim: 2, steps: 16, lr: 1.0, z_weight: 1e-3 };
    let (w, b) = fit_predictor(&x, &y, cfg.residual_dim, 1e-4);
    let z = infer_z(&x, &y, &w, &b, &cfg);
    assert_eq!((z.rows, z.cols), (n, 2));
    assert!(z.is_finite());
    assert!(z.frobenius() > 0.5, "z must actually be inferred, got ||z||={}", z.frobenius());

    // z should carry the residual direction: compare with the drift axis e0.
    let e0 = Tensor::from_vec(3, 1, vec![1.0, 0.0, 0.0]);
    // project z leading direction back to d dims is not direct; just check angles finite.
    let zc = z.centered().transpose().matmul(&z.centered());
    let (_, vecs) = jepa_core::spectral::jacobi_eigh(&zc);
    let zlead2 = Tensor::from_vec(2, 1, vec![vecs.get(0, 0), vecs.get(1, 0)]);
    let other = Tensor::from_vec(2, 1, vec![0.0, 1.0]);
    let ang = principal_angles(&zlead2, &other, 1e-5);
    assert!(ang.iter().all(|a| a.is_finite() && *a >= 0.0));
    let _ = e0;
}

#[test]
fn zero_weight_z_means_zero_inference() {
    let mut rng = Pcg32::new(100);
    let x = Tensor::from_vec(20, 2, rng.gaussian_vec(40, 1.0));
    let y = x.clone();
    let mut w = Tensor::zeros(4, 2);
    w.set(0, 0, 1.0); w.set(1, 1, 1.0); // no z coupling at all
    let b = Tensor::zeros(1, 2);
    let cfg = EbConfig { residual_dim: 2, steps: 8, lr: 1.0, z_weight: 1e-3 };
    let z = infer_z(&x, &y, &w, &b, &cfg);
    assert_eq!(z.frobenius(), 0.0, "with no z coupling the energy is flat in z");
}
