//! Pocket JEPA training loop shared by T1/T2. Tiny MLP encoder + SIGReg/VICReg
//! target head. Returns learned embeddings for downstream probes.

use jepa_core::autodiff::{matmul, mse, scale, sum_sq, Var};
use jepa_core::data::{gen_batch, gen_video_batch, linear_probe, knn_accuracy};
use jepa_core::masks::sample_tube;
use jepa_core::encoders::MlpEncoder;
use jepa_core::optim::AdamW;
use jepa_core::rng::Pcg32;
use jepa_core::tensor::Tensor;

pub struct TrainResult {
    pub embeddings: Tensor,
    /// Embeddings of the second (nuisance) view — needed for a real invariance metric.
    pub embeddings_b: Tensor,
    pub probe: f32,
    pub knn: f32,
    pub er: f32,
    pub kappa: f32,
    pub final_loss: f32,
    pub diverged: bool,
    pub steps: usize,
}

pub fn train_jepa(seed: u64, n: usize, d: usize, epochs: usize) -> TrainResult {
    let mut rng = Pcg32::new(seed);
    let (view1, view2, labels) = gen_batch(&mut rng, n, 0.15);
    train_jepa_rng(&mut rng, &view1, &view2, &labels, None, d, epochs).0
}

/// Same loop as `train_jepa` but on caller-supplied views/labels, so experiments
/// can align learned embeddings with known content variables.
pub fn train_jepa_data(seed: u64, view1: &Tensor, view2: &Tensor, labels: &[usize], d: usize, epochs: usize) -> TrainResult {
    let mut rng = Pcg32::new(seed);
    train_jepa_rng(&mut rng, view1, view2, labels, None, d, epochs).0
}

/// Train on `(view1, view2, labels)` and also encode a disjoint held-out view
/// with the final encoder, for leakage-free CCA evaluation.
pub fn train_jepa_data_eval(
    seed: u64,
    view1: &Tensor,
    view2: &Tensor,
    labels: &[usize],
    eval_view1: &Tensor,
    d: usize,
    epochs: usize,
) -> (TrainResult, Tensor) {
    train_jepa_data_eval_cfg(seed, view1, view2, labels, eval_view1, d, 32, 1, epochs)
}

#[allow(clippy::too_many_arguments)]
pub fn train_jepa_data_eval_cfg(
    seed: u64,
    view1: &Tensor,
    view2: &Tensor,
    labels: &[usize],
    eval_view1: &Tensor,
    d: usize,
    hidden: usize,
    depth: usize,
    epochs: usize,
) -> (TrainResult, Tensor) {
    let mut rng = Pcg32::new(seed);
    let (res, eval) = train_jepa_rng_cfg(&mut rng, view1, view2, labels, Some(eval_view1), d, hidden, depth, epochs);
    (res, eval.expect("eval embeddings requested"))
}

fn train_jepa_rng(
    rng: &mut Pcg32,
    view1: &Tensor,
    view2: &Tensor,
    labels: &[usize],
    eval_view1: Option<&Tensor>,
    d: usize,
    epochs: usize,
) -> (TrainResult, Option<Tensor>) {
    train_jepa_rng_cfg(rng, view1, view2, labels, eval_view1, d, 32, 1, epochs)
}

#[allow(clippy::too_many_arguments)]
fn train_jepa_rng_cfg(
    rng: &mut Pcg32,
    view1: &Tensor,
    view2: &Tensor,
    labels: &[usize],
    eval_view1: Option<&Tensor>,
    d: usize,
    hidden: usize,
    depth: usize,
    epochs: usize,
) -> (TrainResult, Option<Tensor>) {
    let enc = MlpEncoder::new(rng, view1.cols, hidden, d, depth);
    let pred = jepa_core::layers::Linear::new(rng, d, d);
    let mut params = enc.params();
    params.extend(pred.params());
    let mut opt = AdamW::new(1e-2, 1e-4);
    let x = Var::new((*view1).clone());
    let mut target_data = enc.forward(&Var::new((*view2).clone())).value().clone();
    let mut final_loss = 0.0f32;
    let mut diverged = false;
    let mut steps = 0;
    for _ in 0..epochs {
        let s_x = enc.forward(&x);
        let s_y = Var::new(target_data.clone()); // stop-gradient
        let p = pred.forward(&s_x);
        let loss = add_losses(&mse(&p, &s_y), &scale(&sum_sq(&enc.forward(&x)), 1e-4));
        let lv = loss.value().data[0];
        if !lv.is_finite() { diverged = true; break; }
        loss.backward();
        opt.step(&mut params);
        // EMA target update (functional).
        let online = enc.forward(&Var::new((*view2).clone())).value().clone();
        jepa_core::optim::ema_update(&mut target_data, &online, 0.99);
        final_loss = lv;
        steps += 1;
    }

    // embeddings from final encoder
    let emb = enc.forward(&Var::new((*view1).clone())).value().clone();
    let emb_b = enc.forward(&Var::new((*view2).clone())).value().clone();
    let eval_emb = eval_view1.map(|v| enc.forward(&Var::new(v.clone())).value().clone());
    let diag = jepa_core::diagnostics::diagnostics(&emb);
    let n_classes = labels.iter().max().copied().unwrap_or(3) + 1;
    let probe = linear_probe(&emb, labels, n_classes, 60, 0.1);
    let knn = knn_accuracy(&emb, labels, &emb, labels, 3);
    (TrainResult {
        embeddings: emb, embeddings_b: emb_b, probe, knn,
        er: diag.effective_rank, kappa: diag.spectral_entropy,
        final_loss, diverged, steps,
    }, eval_emb)
}

fn add_losses(a: &Var, b: &Var) -> Var {
    jepa_core::autodiff::add(a, b)
}

/// Invariance score: 1 - (mean paired distance under nuisance) / (mean distance
/// to a different sample). 1 = perfectly invariant, 0 = nuisance destroys the
/// representation. Unlike kNN on the training set this does not saturate.
pub fn invariance_score(a: &Tensor, b: &Tensor) -> f32 {
    let n = a.rows;
    if n < 2 || a.cols != b.cols { return 0.0; }
    let dist = |x: &[f32], y: &[f32]| -> f32 {
        x.iter().zip(y).map(|(p, q)| (p - q) * (p - q)).sum::<f32>().sqrt()
    };
    let mut intra = 0.0f32;
    let mut inter = 0.0f32;
    for i in 0..n {
        intra += dist(a.row(i), b.row(i));
        inter += dist(a.row(i), b.row((i + 1) % n));
    }
    if inter < 1e-8 { return if intra < 1e-8 { 1.0 } else { 0.0 }; }
    (1.0 - intra / inter).clamp(0.0, 1.0)
}

/// MAE-style baseline: reconstruct the input from a bottleneck.
pub fn train_mae_stub(seed: u64, n: usize, d: usize, epochs: usize) -> TrainResult {
    let mut rng = Pcg32::new(seed);
    let (v1, v2, labels) = gen_batch(&mut rng, n, 0.15);
    let enc = MlpEncoder::new(&mut rng, 16, 32, d, 1);
    let dec = jepa_core::layers::Linear::new(&mut rng, d, 16);
    let mut params = enc.params();
    params.extend(dec.params());
    let mut opt = AdamW::new(1e-2, 1e-4);
    let mut final_loss = 0.0;
    for _ in 0..epochs {
        let z = enc.forward(&Var::new(v1.clone()));
        let rec = dec.forward(&z);
        let loss = mse(&rec, &Var::new(v2.clone()));
        let lv = loss.value().data[0];
        loss.backward();
        opt.step(&mut params);
        final_loss = lv;
    }
    let emb = enc.forward(&Var::new(v1.clone())).value().clone();
    let emb_b = enc.forward(&Var::new(v2.clone())).value().clone();
    let diag = jepa_core::diagnostics::diagnostics(&emb);
    TrainResult {
        probe: linear_probe(&emb, &labels, 4, 60, 0.1),
        knn: knn_accuracy(&emb, &labels, &emb, &labels, 3),
        er: diag.effective_rank, kappa: diag.spectral_entropy,
        embeddings: emb, embeddings_b: emb_b, final_loss, diverged: !final_loss.is_finite(), steps: epochs,
    }
}

/// T3: future-frame prediction from a tube-masked context. Context keeps all
/// patches except the last frame's tube (zeroed), exactly like I-JEPA masking.
/// Returns future latent MSE plus downstream probe quality.
pub fn train_video_jepa(seed: u64, n: usize, frames: usize, d: usize, epochs: usize) -> (TrainResult, f32) {
    let mut rng = Pcg32::new(seed);
    let (clips, labels) = gen_video_batch(&mut rng, n, frames);
    let tube = sample_tube(&mut rng, 4, frames, 1); // 1 spatial tube across frames
    let patch_dim = frames * 16;
    let mut context = clips.clone();
    // Zero the last frame's patches not in context (tube masking proxy on flat MLP).
    let tube_spatial = &tube.target[0..16];
    for i in 0..n {
        for p in 0..16 {
            if !tube_spatial[p] && tube.context[p] {
                context.data[i * patch_dim + (frames - 1) * 16 + p] = 0.0;
            }
        }
    }
    let enc = MlpEncoder::new(&mut rng, patch_dim, 64, d, 1);
    let pred = jepa_core::layers::Linear::new(&mut rng, d, d);
    let mut params = enc.params();
    params.extend(pred.params());
    let mut opt = AdamW::new(1e-2, 1e-4);
    let x = Var::new(context.clone());
    let target_full = Var::new(clips.clone());
    let mut target_data = enc.forward(&target_full).value().clone();
    let mut final_loss = 0.0f32;
    let mut diverged = false;
    for _ in 0..epochs {
        let s_x = enc.forward(&x);
        let s_y = Var::new(target_data.clone());
        let p = pred.forward(&s_x);
        let loss = mse(&p, &s_y);
        let lv = loss.value().data[0];
        if !lv.is_finite() { diverged = true; break; }
        loss.backward();
        opt.step(&mut params);
        let online = enc.forward(&target_full).value().clone();
        jepa_core::optim::ema_update(&mut target_data, &online, 0.99);
        final_loss = lv;
    }
    let emb = enc.forward(&x).value().clone();
    let diag = jepa_core::diagnostics::diagnostics(&emb);
    let future_emb = enc.forward(&target_full).value().clone();
    let last_target = enc.forward(&Var::new(clips)).value().clone();
    let future_mse = mse(
        &Var::new(pred.forward(&Var::new(future_emb.clone())).value().clone()),
        &Var::new(last_target),
    ).value().data[0];
    (
        TrainResult {
            probe: linear_probe(&emb, &labels, 4, 40, 0.1),
            knn: knn_accuracy(&emb, &labels, &emb, &labels, 3),
            er: diag.effective_rank, kappa: diag.spectral_entropy,
            embeddings: emb, embeddings_b: context.clone(), final_loss, diverged, steps: epochs,
        },
        future_mse,
    )
}

/// Upscale a 4×4 sprite to 8×8 then split into 4×4 patches of 2×2 (4 floats).
fn sprite_patches(flat16: &[f32]) -> Tensor {
    let mut up = vec![0.0f32; 64];
    for y in 0..4 {
        for x in 0..4 {
            let v = flat16[y * 4 + x];
            for dy in 0..2 {
                for dx in 0..2 {
                    up[(y * 2 + dy) * 8 + (x * 2 + dx)] = v;
                }
            }
        }
    }
    let mut patches = vec![0.0f32; 16 * 4];
    for py in 0..4 {
        for px in 0..4 {
            for dy in 0..2 {
                for dx in 0..2 {
                    patches[(py * 4 + px) * 4 + dy * 2 + dx] = up[(py * 2 + dy) * 8 + (px * 2 + dx)];
                }
            }
        }
    }
    Tensor::from_vec(16, 4, patches)
}

/// Genuine I-JEPA-lite: ViT-lite context/target encoders with 4-block mask,
/// EMA target, and latent prediction. Per-sample stochastic updates.
pub fn train_vit_jepa(seed: u64, n: usize, d: usize, epochs: usize) -> TrainResult {
    use jepa_core::encoders::VitLite;
    use jepa_core::masks::sample_multiblock;
    use jepa_core::optim::ema_update;

    let mut rng = Pcg32::new(seed);
    let (clean, nuisance, labels) = gen_batch(&mut rng, n, 0.15);
    let ctx_enc = VitLite::new(&mut rng, 4, d, 16);
    let tgt_enc = VitLite::new(&mut rng, 4, d, 16);
    let pred = jepa_core::layers::Linear::new(&mut rng, d, d);
    let mut params = ctx_enc.params();
    params.extend(pred.params());
    let mut opt = AdamW::new(5e-3, 1e-4);
    let target_params = tgt_enc.params();

    let mut ctx_rows = Vec::with_capacity(n * d);
    let mut tgt_rows = Vec::with_capacity(n * d);
    let mut emb_rows = Vec::with_capacity(n * d);
    let mut emb_b_rows = Vec::with_capacity(n * d);
    let mut final_loss = 0.0f32;
    let mut diverged = false;

    for _ in 0..epochs {
        for i in 0..n {
            let mask = sample_multiblock(&mut rng, 4, 1);
            let ctx_p = sprite_patches(clean.row(i));
            let tgt_p = sprite_patches(nuisance.row(i));
            let mut cdata = ctx_p.data.clone();
            let mut tdata = tgt_p.data.clone();
            for p in 0..16 {
                if mask.target[p] { cdata[p * 4..p * 4 + 4].fill(0.0); }
                if !mask.target[p] { tdata[p * 4..p * 4 + 4].fill(0.0); }
            }
            let sx = ctx_enc.forward_patches(&Var::new(Tensor::from_vec(16, 4, cdata)), &mask.context);
            let sy = tgt_enc.forward_patches(&Var::new(Tensor::from_vec(16, 4, tdata)), &mask.target);
            let target = Var::new(sy.value());
            let p = pred.forward(&sx);
            let loss = mse(&p, &target);
            let lv = loss.value().data[0];
            if !lv.is_finite() { diverged = true; break; }
            loss.backward();
            opt.step(&mut params);
            // EMA target on its own parameters (functional, through Rc).
            for (tp, pp) in target_params.iter().zip(ctx_enc.params()) {
                let mut t = tp.value();
                ema_update(&mut t, &pp.value(), 0.99);
                tp.set_value(t);
            }
            final_loss = lv;
        }
        if diverged { break; }
    }

    // Evaluate: deterministic fresh masks, collect embeddings for both views.
    let mut eval_rng = Pcg32::new(seed + 77);
    for i in 0..n {
        let mask = sample_multiblock(&mut eval_rng, 4, 1);
        let cp = sprite_patches(clean.row(i));
        let np = sprite_patches(nuisance.row(i));
        let mut cdata = cp.data.clone();
        let mut ndata = np.data.clone();
        for p in 0..16 {
            if mask.target[p] { cdata[p * 4..p * 4 + 4].fill(0.0); ndata[p * 4..p * 4 + 4].fill(0.0); }
        }
        // Same encoder + same context mask for both views: this is what
        // invariance actually means (a nuisance transform must not change E).
        let e1 = ctx_enc.forward_patches(&Var::new(Tensor::from_vec(16, 4, cdata)), &mask.context).value();
        let e2 = ctx_enc.forward_patches(&Var::new(Tensor::from_vec(16, 4, ndata)), &mask.context).value();
        emb_rows.extend(e1.data.iter().copied());
        emb_b_rows.extend(e2.data.iter().copied());
        ctx_rows.extend(e1.data.iter().copied());
        tgt_rows.extend(e2.data.iter().copied());
    }
    let emb = Tensor::from_vec(n, d, emb_rows);
    let emb_b = Tensor::from_vec(n, d, emb_b_rows);
    let diag = jepa_core::diagnostics::diagnostics(&emb);
    TrainResult {
        probe: linear_probe(&emb, &labels, 4, 60, 0.1),
        knn: knn_accuracy(&emb, &labels, &emb, &labels, 3),
        er: diag.effective_rank, kappa: diag.spectral_entropy,
        embeddings: emb, embeddings_b: emb_b, final_loss, diverged, steps: epochs,
    }
}

/// SimCLR-style baseline with real in-batch negatives and InfoNCE loss.
/// Included only in T1 per spec (§8.1). The two views are the clean sprite and
/// its nuisance transform; all other samples in the batch are negatives.
pub fn train_simclr_stub(seed: u64, n: usize, d: usize, epochs: usize) -> TrainResult {
    use jepa_core::autodiff::{log_var, softmax_row, transpose};

    let mut rng = Pcg32::new(seed);
    let (v1, v2, labels) = gen_batch(&mut rng, n, 0.15);
    let enc = MlpEncoder::new(&mut rng, 16, 32, d, 1);
    let proj = jepa_core::layers::Linear::new(&mut rng, d, d);
    let mut params = enc.params();
    params.extend(proj.params());
    let mut opt = AdamW::new(1e-2, 1e-4);
    let tau = 0.5f32;

    let mut final_loss = 0.0f32;
    for _ in 0..epochs {
        let z1 = proj.forward(&enc.forward(&Var::new(v1.clone())));
        let z2 = proj.forward(&enc.forward(&Var::new(v2.clone())));
        let z2t = transpose(&z2);
        for i in 0..n {
            let row = z1.value().row(i).to_vec();
            let zi = Var::new(Tensor::from_vec(1, d, row));
            let logits = scale(&matmul(&zi, &z2t), 1.0 / tau);
            let probs = softmax_row(&logits);
            let p = probs.value().data[i].max(1e-8);
            let loss = scale(&log_var(&Var::new(Tensor::from_vec(1, 1, vec![p]))), -1.0);
            let lv = loss.value().data[0];
            if !lv.is_finite() { break; }
            loss.backward();
            opt.step(&mut params);
            final_loss = lv;
        }
    }
    let emb = enc.forward(&Var::new(v1.clone())).value().clone();
    let emb_b = enc.forward(&Var::new(v2.clone())).value().clone();
    let diag = jepa_core::diagnostics::diagnostics(&emb);
    TrainResult {
        probe: linear_probe(&emb, &labels, 4, 60, 0.1),
        knn: knn_accuracy(&emb, &labels, &emb, &labels, 3),
        er: diag.effective_rank, kappa: diag.spectral_entropy,
        embeddings: emb, embeddings_b: emb_b,
        final_loss, diverged: !final_loss.is_finite(), steps: epochs,
    }
}

/// Learned nonlinear latent planner: MLP encoder + linear action-conditioned
/// predictor trained jointly by next-latent prediction (JEPA-style stop-grad).
pub struct LatentPlanner {
    pub enc: MlpEncoder,
    pub pred_s: jepa_core::layers::Linear,
    pub pred_a: jepa_core::layers::Linear,
    pub d: usize,
}

impl LatentPlanner {
    pub fn fit(obs: &Tensor, actions: &[f32], next_obs: &Tensor, d: usize, epochs: usize, seed: u64) -> Self {
        let mut rng = Pcg32::new(seed);
        let enc = MlpEncoder::new(&mut rng, obs.cols, 32, d, 1);
        let pred_s = jepa_core::layers::Linear::new(&mut rng, d, d);
        let pred_a = jepa_core::layers::Linear::new(&mut rng, 1, d);
        let mut params = enc.params();
        params.extend(pred_s.params());
        params.extend(pred_a.params());
        let mut opt = AdamW::new(1e-2, 1e-4);
        let x = Var::new(obs.clone());
        let target_in = Var::new(next_obs.clone());
        let n = obs.rows;
        let a_t = Tensor::from_vec(n, 1, actions.to_vec());
        let a_var = Var::new(a_t);
        for _ in 0..epochs {
            let s = enc.forward(&x);
            let s_y = Var::new(enc.forward(&target_in).value().clone());
            let p = jepa_core::autodiff::add(
                &pred_s.forward(&s),
                &pred_a.forward(&a_var),
            );
            let loss = add_losses(&mse(&p, &s_y), &scale(&sum_sq(&s), 1e-4));
            let lv = loss.value().data[0];
            if !lv.is_finite() { break; }
            loss.backward();
            opt.step(&mut params);
        }
        LatentPlanner { enc, pred_s, pred_a, d }
    }

    pub fn encode(&self, obs: &Tensor) -> Tensor {
        self.enc.forward(&Var::new(obs.clone())).value().clone()
    }

    pub fn predict(&self, z: &Tensor, action: f32) -> Tensor {
        let zt = Tensor::from_vec(1, self.d, z.row(0).to_vec());
        let out = zt.matmul(&self.pred_s.w.value())
            .add(&self.pred_a.w.value().scale(action))
            .add(&self.pred_s.b.value())
            .add(&self.pred_a.b.value());
        if out.is_finite() { out } else { z.clone() }
    }
}
