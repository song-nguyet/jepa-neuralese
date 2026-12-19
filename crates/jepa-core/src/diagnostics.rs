//! Collapse diagnostics: effective rank, participation ratio, spectral entropy,
//! alignment/uniformity. All finite-guarded (NaN => explicit flag upstream).

use crate::tensor::Tensor;

pub struct Diagnostics {
    pub effective_rank: f32,
    pub participation_ratio: f32,
    pub spectral_entropy: f32,
    pub variance_mean: f32,
    pub finite: bool,
    pub degenerate: bool,
}

/// Spectrum of the covariance via symmetric Jacobi (see `spectral::jacobi_eigh`).
pub fn covariance_spectrum(z: &Tensor) -> Vec<f32> {
    let cov = z.centered().transpose().matmul(&z.centered());
    let _d = cov.cols;
    let (eig, _) = crate::spectral::jacobi_eigh(&cov);
    eig.into_iter().map(|v| v.max(0.0)).collect()
}

pub fn diagnostics(z: &Tensor) -> Diagnostics {
    if !z.is_finite() || z.rows == 0 || z.cols == 0 {
        return Diagnostics {
            effective_rank: 0.0, participation_ratio: 0.0, spectral_entropy: 0.0,
            variance_mean: 0.0, finite: false, degenerate: true,
        };
    }
    let spectrum = covariance_spectrum(z);
    let sum: f32 = spectrum.iter().sum();
    let degenerate = sum <= 1e-10;
    if degenerate {
        return Diagnostics {
            effective_rank: 1.0, participation_ratio: 1.0, spectral_entropy: 0.0,
            variance_mean: 0.0, finite: true, degenerate: true,
        };
    }
    let p: Vec<f32> = spectrum.iter().map(|v| v / sum).collect();
    let er = (-p.iter().map(|v| if *v > 0.0 { v * v.ln() } else { 0.0 }).sum::<f32>()).exp();
    let pr = sum * sum / spectrum.iter().map(|v| v * v).sum::<f32>();
    let entropy = -p.iter().map(|v| if *v > 0.0 { v * v.ln() } else { 0.0 }).sum::<f32>();
    Diagnostics {
        effective_rank: er,
        participation_ratio: pr,
        spectral_entropy: entropy,
        variance_mean: sum / z.cols as f32,
        finite: true,
        degenerate,
    }
}

/// alignment = mean row cosine between two batches; uniformity = log mean exp(-2||z||^2).
pub fn alignment_uniformity(a: &Tensor, b: &Tensor) -> (f32, f32) {
    assert_eq!((a.rows, a.cols), (b.rows, b.cols));
    let n = a.rows;
    let mut align = 0.0f32;
    for i in 0..n {
        let rowa = a.row(i);
        let rowb = b.row(i);
        let dot: f32 = rowa.iter().zip(rowb).map(|(x, y)| x * y).sum();
        let na: f32 = rowa.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
        let nb: f32 = rowb.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
        align += dot / (na * nb);
    }
    let uniform = a.data.chunks(a.cols).map(|row| {
        let normsq: f32 = row.iter().map(|v| v * v).sum();
        (-2.0 * normsq).exp()
    }).sum::<f32>() / n as f32;
    (align / n as f32, uniform.max(1e-12).ln())
}
