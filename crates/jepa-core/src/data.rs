//! Deterministic synthetic data: sprite shapes and nuisance transforms.
//! No downloads, no randomness outside the seeded `Pcg32`.

use crate::rng::Pcg32;
use crate::tensor::Tensor;

/// A 4x4 binary sprite of one of 4 classes, placed at a random offset.
/// Returns a flat 16-length row (values 0/1) and its class label.
/// Full sprite generator exposing the hidden content variables:
/// returns (image, class, x-offset, y-offset).
pub fn gen_sprite_full(rng: &mut Pcg32) -> (Vec<f32>, usize, usize, usize) {
    let class = rng.below(4);
    let ox = rng.below(2);
    let oy = rng.below(2);
    let mut grid = vec![0.0f32; 16];
    let put = |grid: &mut Vec<f32>, x: usize, y: usize| {
        if x < 4 && y < 4 { grid[y * 4 + x] = 1.0; }
    };
    match class {
        0 => { // plus
            put(&mut grid, ox + 1, oy); put(&mut grid, ox + 1, oy + 1);
            put(&mut grid, ox + 1, oy + 2); put(&mut grid, ox, oy + 1);
            put(&mut grid, ox + 2, oy + 1);
        }
        1 => { // square 2x2
            for dx in 0..2 { for dy in 0..2 { put(&mut grid, ox + dx, oy + dy); } }
        }
        2 => { // diagonal
            put(&mut grid, ox, oy); put(&mut grid, ox + 1, oy + 1); put(&mut grid, ox + 2, oy + 2);
        }
        _ => { // L
            put(&mut grid, ox, oy); put(&mut grid, ox, oy + 1); put(&mut grid, ox, oy + 2);
            put(&mut grid, ox + 1, oy + 2); put(&mut grid, ox + 2, oy + 2);
        }
    }
    (grid, class, ox, oy)
}

/// Back-compatible wrapper returning only (image, class).
pub fn gen_sprite(rng: &mut Pcg32) -> (Vec<f32>, usize) {
    let (img, class, _, _) = gen_sprite_full(rng);
    (img, class)
}

/// Build a batch with explicit 6-D content variables:
/// one-hot class (4) + normalized x/y offset (2).
pub fn gen_content_batch(rng: &mut Pcg32, n: usize) -> (Tensor, Tensor) {
    let mut images = Vec::with_capacity(n * 16);
    let mut content = Vec::with_capacity(n * 6);
    for _ in 0..n {
        let (img, class, ox, oy) = gen_sprite_full(rng);
        images.extend(img);
        for c in 0..4 { content.push(if c == class { 1.0 } else { 0.0 }); }
        content.push(ox as f32 / 3.0);
        content.push(oy as f32 / 3.0);
    }
    (Tensor::from_vec(n, 16, images), Tensor::from_vec(n, 6, content))
}

/// Nuisance view: random brightness and Gaussian pixel noise, label preserved.
pub fn nuisance(rng: &mut Pcg32, image: &[f32], strength: f32) -> Vec<f32> {
    let b = 0.8 + 0.4 * rng.next_f32();
    image.iter().map(|v| v * b + rng.next_gauss() * strength).collect()
}

pub fn gen_batch(rng: &mut Pcg32, n: usize, nuisance_strength: f32) -> (Tensor, Tensor, Vec<usize>) {
    let mut x = Vec::with_capacity(n * 16);
    let mut y = Vec::with_capacity(n * 16);
    let mut labels = Vec::with_capacity(n);
    for _ in 0..n {
        let (img, label) = gen_sprite(rng);
        let view = nuisance(rng, &img, nuisance_strength);
        x.extend(img);
        y.extend(view);
        labels.push(label);
    }
    (
        Tensor::from_vec(n, 16, x),
        Tensor::from_vec(n, 16, y),
        labels,
    )
}

/// Generate a video clip of a moving sprite: `frames` rows of 16 floats each,
/// returned as a flat (frames*16) row. `vx`,`vy` are deterministic per seed.
pub fn gen_video(rng: &mut Pcg32, frames: usize) -> (Tensor, usize) {
    let (base, label) = gen_sprite(rng);
    let vx = if rng.below(2) == 0 { 1 } else { -1 };
    let vy = if rng.below(2) == 0 { 1 } else { -1 };
    let mut xoff = rng.below(3) as i32;
    let mut yoff = rng.below(3) as i32;
    let mut data = Vec::with_capacity(frames * 16);
    for _ in 0..frames {
        let mut f = vec![0.0f32; 16];
        for (idx, v) in base.iter().enumerate() {
            if *v > 0.0 {
                let gx = (idx % 4) as i32 + xoff;
                let gy = (idx / 4) as i32 + yoff;
                if (0..4).contains(&gx) && (0..4).contains(&gy) { f[(gy * 4 + gx) as usize] = 1.0; }
            }
        }
        data.extend(f);
        xoff += vx; yoff += vy;
        // simple reflect within [-1,3]
        if xoff < -1 { xoff = 0; } else if xoff > 3 { xoff = 2; }
        if yoff < -1 { yoff = 0; } else if yoff > 3 { yoff = 2; }
    }
    (Tensor::from_vec(1, frames * 16, data), label)
}

/// Build a batch of video clips. Returns flat rows and labels.
pub fn gen_video_batch(rng: &mut Pcg32, n: usize, frames: usize) -> (Tensor, Vec<usize>) {
    let mut data = Vec::with_capacity(n * frames * 16);
    let mut labels = Vec::with_capacity(n);
    for _ in 0..n {
        let (clip, lab) = gen_video(rng, frames);
        data.extend(clip.data);
        labels.push(lab);
    }
    (Tensor::from_vec(n, frames * 16, data), labels)
}

/// Logistic-regression style linear probe accuracy via batch gradient ascent.
/// `feats`: N x d, `labels`: N. Returns top-1 accuracy in [0,1].
pub fn linear_probe(feats: &Tensor, labels: &[usize], classes: usize, steps: usize, lr: f32) -> f32 {
    let (n, d) = (feats.rows, feats.cols);
    if n == 0 { return 0.0; }
    let mut w = vec![0.0f32; d * classes];
    for _ in 0..steps {
        let mut grad = vec![0.0f32; d * classes];
        for i in 0..n {
            let row = feats.row(i);
            let mut best = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for c in 0..classes {
                let s: f32 = (0..d).map(|j| row[j] * w[c * d + j]).sum();
                if s > best_score { best_score = s; best = c; }
            }
            if best != labels[i] {
                for j in 0..d {
                    grad[best * d + j] -= row[j];
                    grad[labels[i] * d + j] += row[j];
                }
            }
        }
        for (g, wi) in grad.iter().zip(&mut w) { *wi += lr * g / n as f32; }
    }
    let mut correct = 0;
    for (i, &label) in labels.iter().enumerate().take(n) {
        let row = feats.row(i);
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for c in 0..classes {
            let s: f32 = (0..d).map(|j| row[j] * w[c * d + j]).sum();
            if s > best_score { best_score = s; best = c; }
        }
        if best == label { correct += 1; }
    }
    correct as f32 / n as f32
}

pub fn knn_accuracy(train: &Tensor, train_labels: &[usize], test: &Tensor, test_labels: &[usize], k: usize) -> f32 {
    if train.rows == 0 || test.rows == 0 { return 0.0; }
    let mut correct = 0;
    for (i, &test_label) in test_labels.iter().enumerate().take(test.rows) {
        let mut dists: Vec<(f32, usize)> = (0..train.rows)
            .map(|j| {
                let d: f32 = test.row(i).iter().zip(train.row(j)).map(|(a, b)| (a - b) * (a - b)).sum();
                (d, train_labels[j])
            })
            .collect();
        dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let classes = train_labels.iter().max().copied().unwrap_or(0) + 1;
        let mut votes = vec![0usize; classes];
        for (_, lab) in dists.into_iter().take(k) { votes[lab] += 1; }
        let pred = votes.iter().enumerate().max_by_key(|(_, v)| *v).map(|(c, _)| c).unwrap();
        if pred == test_label { correct += 1; }
    }
    correct as f32 / test.rows as f32
}

/// Complex 8x8 synthetic image batch: one of 4 shapes at a random position
/// plus a distractor shape, brightness variation and Gaussian pixel noise.
/// Content vector = one-hot class(4) + normalized x + normalized y (6-D).
pub fn gen_complex_batch(rng: &mut Pcg32, n: usize) -> (Tensor, Tensor) {
    let mut images = Vec::with_capacity(n * 64);
    let mut content = Vec::with_capacity(n * 6);
    for _ in 0..n {
        let class = rng.below(4);
        let x = rng.below(6);
        let y = rng.below(6);
        let bright = 0.6 + 0.6 * rng.next_f32();
        let mut img = vec![0.05f32; 64];
        let dx = rng.below(6);
        let dy = rng.below(6);
        for row in 0..8usize {
            for col in 0..8usize {
                let on_shape = match class {
                    0 => (col == x || col == x + 1) && (row == y || row == y + 1),
                    1 => row == y && (col == x || col == x + 1 || col == x + 2),
                    2 => col == x && (row == y || row == y + 1 || row == y + 2),
                    _ => (col == x && row >= y && row <= y + 2) || (row == y + 1 && col >= x && col <= x + 2),
                };
                let on_dist = (col == dx || col == dx + 1) && (row == dy || row == dy + 1);
                if on_shape { img[row * 8 + col] += bright; }
                if on_dist { img[row * 8 + col] += 0.35 * bright; }
                img[row * 8 + col] += 0.04 * rng.next_gauss();
            }
        }
        images.extend(img);
        for c in 0..4 { content.push(if c == class { 1.0 } else { 0.0 }); }
        content.push(x as f32 / 7.0);
        content.push(y as f32 / 7.0);
    }
    (Tensor::from_vec(n, 64, images), Tensor::from_vec(n, 6, content))
}

fn parse_digits_csv(csv: &str) -> (Tensor, Vec<usize>) {
    let mut data = Vec::new();
    let mut labels = Vec::new();
    for (i, line) in csv.lines().enumerate() {
        if i == 0 || line.is_empty() { continue; }
        let mut it = line.split(',');
        let target: usize = it.next().unwrap_or("0").parse().unwrap_or(0);
        labels.push(target);
        for tok in it.take(64) {
            let v: f32 = tok.parse().unwrap_or(0.0);
            data.push(v / 16.0);
        }
    }
    let n = labels.len();
    (Tensor::from_vec(n, 64, data), labels)
}

/// Load the committed real handwritten-digits subset (240 samples, 8x8,
/// stratified 24/class). Pixel intensities 0..16 are scaled to 0..1.
pub fn load_digits_subset() -> (Tensor, Vec<usize>) {
    parse_digits_csv(include_str!("../../../assets/digits_subset.csv"))
}

/// Load the full committed real handwritten-digits dataset (1796 samples, 8x8).
pub fn load_digits_full() -> (Tensor, Vec<usize>) {
    parse_digits_csv(include_str!("../../../assets/digits_full.csv"))
}
