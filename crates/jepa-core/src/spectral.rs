//! Spectral solvers: symmetric Jacobi eigensolver, whitening, canonical
//! correlations (SJ-1), spectral predictor, principal angles (SJ-4, SJ-5).
//!
//! Zero external crates. Everything is f32 with ridge guards for singular
//! covariances (Review Focus #2).

use crate::tensor::Tensor;

/// Symmetric Jacobi eigen-decomposition. Returns (eigenvalues descending,
/// eigenvectors as columns: V[r*n+k]). Converges in ~8-12 sweeps for d<=128.
pub fn jacobi_eigh(a: &Tensor) -> (Vec<f32>, Tensor) {
    assert_eq!(a.rows, a.cols);
    let n = a.cols;
    let mut m = a.clone();
    let mut v = Tensor::eye(n);
    for _sweep in 0..40 {
        let mut off = 0.0f32;
        for i in 0..n {
            for j in (i + 1)..n { off = off.max(m.get(i, j).abs()); }
        }
        if off < 1e-7 { break; }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m.get(p, q);
                if apq.abs() < 1e-10 { continue; }
                let app = m.get(p, p);
                let aqq = m.get(q, q);
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                // m = J^T m J
                for k in 0..n {
                    let mkp = m.get(k, p);
                    let mkq = m.get(k, q);
                    m.set(k, p, c * mkp - s * mkq);
                    m.set(k, q, s * mkp + c * mkq);
                }
                for k in 0..n {
                    let mpk = m.get(p, k);
                    let mqk = m.get(q, k);
                    m.set(p, k, c * mpk - s * mqk);
                    m.set(q, k, s * mpk + c * mqk);
                }
                for k in 0..n {
                    let vkp = v.get(k, p);
                    let vkq = v.get(k, q);
                    v.set(k, p, c * vkp - s * vkq);
                    v.set(k, q, s * vkp + c * vkq);
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| m.get(j, j).partial_cmp(&m.get(i, i)).unwrap_or(std::cmp::Ordering::Equal));
    let eig: Vec<f32> = order.iter().map(|&i| m.get(i, i)).collect();
    let mut ev = Tensor::zeros(n, n);
    for (new_col, &old_col) in order.iter().enumerate() {
        for row in 0..n { ev.data[row * n + new_col] = v.get(row, old_col); }
    }
    (eig, ev)
}

/// Whitening transform W = V diag((lambda+ridge)^-1/2) V^T for covariance `cov`.
pub fn whitening(cov: &Tensor, ridge: f32) -> Tensor {
    let (eig, vecs) = jacobi_eigh(cov);
    let d = cov.cols;
    let mut w = Tensor::zeros(d, d);
    for k in 0..d {
        let s = (eig[k].max(0.0) + ridge).sqrt().recip();
        for i in 0..d {
            for j in 0..d {
                w.data[i * d + j] += vecs.data[i * d + k] * s * vecs.data[j * d + k];
            }
        }
    }
    w
}

#[derive(Debug)]
pub struct Spectrum {
    pub rho: Vec<f32>,
    pub rank_deficient: bool,
    pub spectral_gap: f32,
    pub spectral_efficiency: f32,
}

/// Canonical correlations between two Nxd batches, descending, clamped [0,1].
/// SJ-1: with both sides whitened, singular values of the cross-covariance
/// ARE the canonical correlations; we compute those via Jacobi on S^T S.
pub fn canonical_correlations(x: &Tensor, y: &Tensor, ridge: f32) -> Spectrum {
    assert_eq!(x.rows, y.rows, "CCA requires equal batch sizes");
    let d = x.cols.min(y.cols);
    if x.rows < 2 {
        return Spectrum { rho: vec![0.0; d], rank_deficient: true, spectral_gap: 0.0, spectral_efficiency: 0.0 };
    }
    let xc = x.centered();
    let yc = y.centered();
    let n = x.rows as f32;
    let cxx = xc.transpose().matmul(&xc).scale(1.0 / n);
    let cyy = yc.transpose().matmul(&yc).scale(1.0 / n);
    let cxy = xc.transpose().matmul(&yc).scale(1.0 / n);
    let wx = whitening(&cxx, ridge);
    let wy = whitening(&cyy, ridge);
    // K = Wx^T Cxy Wy   (dxd; use leading d dims)
    let k = wx.transpose().matmul(&cxy).matmul(&wy);
    // singular values of K via eigh of K^T K (d <= 64 here)
    let ktk = k.transpose().matmul(&k);
    let (eig, _) = jacobi_eigh(&ktk);
    let mut rho: Vec<f32> = eig[..d].iter().map(|v| v.max(0.0).sqrt().min(1.0)).collect();
    rho.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let rank_deficient = cxx.data.iter().chain(cyy.data.iter()).any(|v| v.is_nan() || !v.is_finite());
    let gap = if rho.len() >= 2 { rho[0] - rho[1] } else { 0.0 };
    let eff = rho.iter().map(|v| v * v).sum::<f32>() / d as f32;
    Spectrum { rho, rank_deficient, spectral_gap: gap, spectral_efficiency: eff }
}

/// Directions in the **target** space ordered by decreasing canonical
/// correlation. Column k is the target canonical direction for ρ_k.
/// Uses the right singular vectors of K = Wx^T Cxy Wy, mapped back via Wy.
pub fn canonical_directions(x: &Tensor, y: &Tensor, ridge: f32) -> (Vec<f32>, Tensor) {
    assert_eq!(x.rows, y.rows);
    let d = x.cols.min(y.cols);
    if x.rows < 2 { return (vec![0.0; d], Tensor::zeros(y.cols, d)); }
    let xc = x.centered();
    let yc = y.centered();
    let n = x.rows as f32;
    let cxx = xc.transpose().matmul(&xc).scale(1.0 / n);
    let cyy = yc.transpose().matmul(&yc).scale(1.0 / n);
    let cxy = xc.transpose().matmul(&yc).scale(1.0 / n);
    let wx = whitening(&cxx, ridge);
    let wy = whitening(&cyy, ridge);
    let k = wx.transpose().matmul(&cxy).matmul(&wy);
    let (eig, vecs) = jacobi_eigh(&k.transpose().matmul(&k));
    // jacobi_eigh returns eigenvalues DESCENDING; vecs columns match.
    let rho: Vec<f32> = eig[..d].iter().map(|v| v.max(0.0).sqrt().min(1.0)).collect();
    // vy_white = vecs[:, i] (dy x 1); map back: vy = Wy @ vy_white.
    let mut vy = Tensor::zeros(y.cols, d);
    for i in 0..d {
        let mut vw = Tensor::zeros(y.cols, 1);
        for r in 0..y.cols { vw.set(r, 0, vecs.get(r, i)); }
        let column = wy.matmul(&vw);
        for r in 0..y.cols { vy.set(r, i, column.get(r, 0)); }
    }
    (rho, vy)
}

/// Principal angles between two subspaces spanned by columns of A and B
/// (small samples). Returns angles in [0, pi/2], sorted ascending.
pub fn principal_angles(a: &Tensor, b: &Tensor, ridge: f32) -> Vec<f32> {
    assert_eq!(a.rows, b.rows);
    let k = a.cols.min(b.cols);
    let qa = orthonormal_basis(a);
    let qb = orthonormal_basis(b);
    let m = qa.transpose().matmul(&qb);
    let mtm = m.transpose().matmul(&m);
    let (eig, _) = jacobi_eigh(&mtm);
    let mut angles: Vec<f32> = (0..k)
        .map(|i| {
            let e = eig[i].clamp(0.0, 1.0);
            (1.0 - e).max(0.0).sqrt().asin()
        })
        .collect();
    angles.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let _ = ridge;
    angles
}

fn orthonormal_basis(a: &Tensor) -> Tensor {
    let n = a.rows;
    let k = a.cols.min(n);
    let mut q = Tensor::zeros(n, k);
    for col in 0..k {
        let mut v: Vec<f32> = (0..n).map(|i| a.get(i, col)).collect();
        for prev in 0..col {
            let dot: f32 = (0..n).map(|i| v[i] * q.get(i, prev)).sum();
            for (i, vi) in v.iter_mut().enumerate() { *vi -= dot * q.get(i, prev); }
        }
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-8 { for i in 0..n { q.data[i * k + col] = v[i] / norm; } }
    }
    q
}

#[derive(Clone, Debug)]
pub struct RmtCalibration {
    pub median: f32,
    pub mad: f32,
    pub q99: f32,
    pub mp_edge: f32,
    pub bootstrap_resamples: usize,
}

/// Calibrate a clean-null baseline from held-out clean detector scores.
/// Robust median/MAD plus a deterministic bootstrap 99th percentile.
pub fn fit_clean_null(clean_scores: &[f32], mp_edge: f32, resamples: usize, seed: u64) -> RmtCalibration {
    if clean_scores.is_empty() {
        return RmtCalibration { median: 0.0, mad: 0.0, q99: 0.0, mp_edge, bootstrap_resamples: resamples };
    }
    let mut s = clean_scores.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = s[s.len() / 2];
    let mut dev: Vec<f32> = s.iter().map(|x| (x - median).abs()).collect();
    dev.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mad = dev[dev.len() / 2];
    let n = s.len();
    let q99_emp = s[((0.99 * (n as f32 - 1.0)).round() as usize).min(n - 1)];
    let mut rng = crate::rng::Pcg32::new(seed);
    let mut q99s = Vec::with_capacity(resamples);
    if n > 1 {
        for _ in 0..resamples {
            let mut boot = Vec::with_capacity(n);
            for _ in 0..n { boot.push(s[rng.below(n)]); }
            boot.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let idx = ((0.99 * (n as f32 - 1.0)).round() as usize).min(n - 1);
            q99s.push(boot[idx]);
        }
    } else {
        q99s.push(q99_emp);
    }
    q99s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q99_boot = q99s[q99s.len() / 2];
    let q99 = q99_emp.max(q99_boot);
    RmtCalibration { median, mad, q99, mp_edge, bootstrap_resamples: resamples }
}

/// Mann-Whitney ROC-AUC (no transcendental functions).
pub fn empirical_auroc(pos: &[f32], neg: &[f32]) -> f32 {
    if pos.is_empty() || neg.is_empty() { return 0.5; }
    let mut wins = 0.0f32;
    for &p in pos {
        for &n in neg {
            if p > n { wins += 1.0; }
            else if (p - n).abs() <= 1e-12 { wins += 0.5; }
        }
    }
    wins / (pos.len() as f32 * neg.len() as f32)
}

pub fn false_positive_rate(clean_scores: &[f32], threshold: f32) -> f32 {
    if clean_scores.is_empty() { return 0.0; }
    clean_scores.iter().filter(|&&x| x > threshold).count() as f32 / clean_scores.len() as f32
}

/// Threshold / gating rule derived from canonical correlations (SJ-1).
pub fn cca_gate_threshold(rho: &[f32]) -> f32 {
    if rho.is_empty() { return 0.5; }
    let mut s = rho.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = s[s.len() / 2];
    let mut dev: Vec<f32> = s.iter().map(|x| (x - med).abs()).collect();
    dev.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mad = dev[dev.len() / 2];
    (med + mad).clamp(0.25, 0.98)
}

/// Deterministic keyed random mask retaining exactly `r` of `d` coordinates.
pub fn keyed_random_mask(d: usize, r: usize, seed: u64) -> Vec<bool> {
    let mut idx: Vec<usize> = (0..d).collect();
    let mut rng = crate::rng::Pcg32::new(seed);
    for i in (1..d).rev() {
        let j = rng.below(i + 1);
        idx.swap(i, j);
    }
    let mut keep = vec![false; d];
    for &i in idx.iter().take(r.min(d)) { keep[i] = true; }
    keep
}

/// Apply a spectral projection/jamming firewall in coefficient space:
/// keep retained coordinates exactly; jam discarded coordinates with gamma*coeff + sigma*noise.
pub fn apply_spectral_filter(coeffs: &[f32], keep: &[bool], gamma: f32, sigma: f32, seed: u64) -> Vec<f32> {
    let mut rng = crate::rng::Pcg32::new(seed);
    coeffs.iter().enumerate().map(|(k, &x)| {
        if keep.get(k).copied().unwrap_or(false) {
            x
        } else {
            let n = if sigma > 0.0 { rng.next_gauss() * sigma } else { 0.0 };
            gamma * x + n
        }
    }).collect()
}
