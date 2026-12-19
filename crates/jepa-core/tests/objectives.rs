use jepa_core::diagnostics::diagnostics;
use jepa_core::masks::{sample_multiblock, sample_tube};
use jepa_core::objectives::{sigreg, vicreg};
use jepa_core::rng::Pcg32;
use jepa_core::tensor::Tensor;

fn batch(rng: &mut Pcg32, n: usize, d: usize, scale: f32) -> Tensor {
    Tensor::from_vec(n, d, rng.gaussian_vec(n * d, scale))
}

#[test]
fn sigreg_on_gauss_is_small_vs_broken() {
    let mut rng = Pcg32::new(11);
    let good = batch(&mut rng, 512, 16, 1.0);
    let good_v = sigreg(&jepa_core::autodiff::Var::new(good), 9, 32).value().data[0];
    let mut broken_data = vec![0.0; 512 * 16];
    for i in 0..512 { broken_data[i * 16] = 5.0; } // rank-1 collapsed
    let broken = Tensor::from_vec(512, 16, broken_data);
    let broken_v = sigreg(&jepa_core::autodiff::Var::new(broken), 9, 32).value().data[0];
    assert!(good_v < broken_v, "good {good_v} vs broken {broken_v}");
    assert!(good_v.is_finite() && broken_v.is_finite());
}

#[test]
fn vicreg_penalises_constant_batch() {
    let mut rng = Pcg32::new(12);
    let c = Tensor::from_vec(16, 8, vec![0.5; 128]);
    let cv = jepa_core::autodiff::Var::new(c);
    let cp = jepa_core::autodiff::Var::new(Tensor::from_vec(16, 8, vec![0.5; 128]));
    let loss = vicreg(&cv, &cp, 25.0, 1.0, 1.0).value().data[0];
    assert!(loss > 1.0, "constant batch should be penalised, got {loss}");
    let good = batch(&mut rng, 16, 8, 1.0);
    let gp = good.clone();
    let good_loss = vicreg(&jepa_core::autodiff::Var::new(good), &jepa_core::autodiff::Var::new(gp), 25.0, 1.0, 1.0).value().data[0];
    assert!(good_loss < loss, "good {good_loss} vs collapsed {loss}");
}

#[test]
fn masks_disjoint_and_nonempty_over_200_draws() {
    let mut rng = Pcg32::new(13);
    for _ in 0..200 {
        let m = sample_multiblock(&mut rng, 6, 4);
        assert!(m.context_count() > 0, "empty context");
        assert!(m.target_count() > 0, "empty target");
        assert_eq!(m.context.len(), 36);
        for (c, t) in m.context.iter().zip(&m.target) {
            assert!(!(*c && *t), "context/target overlap");
        }
        assert!(m.target_blocks.len() == 4);
    }
    let mut v = sample_tube(&mut rng, 6, 3, 2);
    assert_eq!(v.target.len(), 108);
    assert_eq!(v.context.iter().filter(|b| **b).count(), 108 - 2 * 3);
    assert!(v.context.iter().zip(&v.target).all(|(c, t)| !(*c && *t)));
    v.grid = 6; // keep used
}

#[test]
fn diagnostics_er_and_pr() {
    let mut rng = Pcg32::new(14);
    let constant = Tensor::from_vec(32, 8, vec![2.0; 256]);
    let d = diagnostics(&constant);
    assert!(d.degenerate && d.finite && (d.effective_rank - 1.0).abs() < 1e-3);

    // Centering removes one degree of freedom, so rank-8 identity => effective rank 7.
    let orth = Tensor::eye(8).scale(3.0);
    let d2 = diagnostics(&orth);
    assert!((d2.effective_rank - 7.0).abs() < 1e-2, "ER {}", d2.effective_rank);
    assert!((d2.participation_ratio - 7.0).abs() < 1e-2);

    let d3 = diagnostics(&batch(&mut rng, 32, 8, 1.0));
    assert!(d3.finite && !d3.degenerate && d3.effective_rank > 1.0);
    let d4 = diagnostics(&Tensor::from_vec(1, 1, vec![f32::NAN]));
    assert!(!d4.finite && d4.degenerate);
}
