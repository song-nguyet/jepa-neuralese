//! Masking strategies: I-JEPA multi-block (images) and tube masking (video).
//! All sampling is deterministic given the caller's `Pcg32`.

use crate::rng::Pcg32;

/// A masking draw on a square patch grid.
#[derive(Clone, Debug)]
pub struct MaskSet {
    pub grid: usize,
    /// Per-patch context flags (len grid*grid).
    pub context: Vec<bool>,
    /// Union of all target blocks.
    pub target: Vec<bool>,
    /// One mask per target block (each len grid*grid).
    pub target_blocks: Vec<Vec<bool>>,
}

impl MaskSet {
    pub fn context_count(&self) -> usize { self.context.iter().filter(|b| **b).count() }
    pub fn target_count(&self) -> usize { self.target.iter().filter(|b| **b).count() }
}

fn rect_mask(grid: usize, top: usize, left: usize, h: usize, w: usize) -> Vec<bool> {
    let mut m = vec![false; grid * grid];
    for i in top..(top + h).min(grid) {
        for j in left..(left + w).min(grid) {
            m[i * grid + j] = true;
        }
    }
    m
}

/// Sample a rectangle whose area is `area_frac` of the grid with aspect `ar`.
fn sample_rect(rng: &mut Pcg32, grid: usize, area_frac: f32, ar: f32) -> (usize, usize, usize, usize) {
    let area = area_frac * (grid * grid) as f32;
    let mut h = (area * ar).sqrt().round() as usize;
    let mut w = (area / ar).sqrt().round() as usize;
    h = h.clamp(1, grid);
    w = w.clamp(1, grid);
    let top = rng.below(grid - h + 1);
    let left = rng.below(grid - w + 1);
    (top, left, h, w)
}

/// I-JEPA multi-block masking: 4 target blocks (15-20% area, AR 0.75-1.5),
/// context 85-100%, context minus targets, guaranteed non-empty and disjoint.
pub fn sample_multiblock(rng: &mut Pcg32, grid: usize, n_blocks: usize) -> MaskSet {
    assert!(grid >= 2, "grid too small");
    let mut target_blocks = Vec::with_capacity(n_blocks);
    let mut target = vec![false; grid * grid];
    for _ in 0..n_blocks {
        let area = 0.15 + 0.05 * rng.next_f32();
        let ar = 0.75 + 0.75 * rng.next_f32();
        let (top, left, h, w) = sample_rect(rng, grid, area, ar);
        let m = rect_mask(grid, top, left, h, w);
        for (t, b) in target.iter_mut().zip(&m) { *t |= *b; }
        target_blocks.push(m);
    }
    // Context block: 85-100% area, square-ish (AR 1).
    let mut context = vec![false; grid * grid];
    for _attempt in 0..16 {
        let area = 0.85 + 0.15 * rng.next_f32();
        let (top, left, h, w) = sample_rect(rng, grid, area, 1.0);
        let block = rect_mask(grid, top, left, h, w);
        let candidate: Vec<bool> = block.iter().zip(&target).map(|(b, t)| *b && !*t).collect();
        if candidate.iter().any(|b| *b) {
            context = candidate;
            break;
        }
    }
    if !context.iter().any(|b| *b) {
        // Fallback: every non-target patch is context (still disjoint, non-empty
        // because targets are 4 blocks of <=20% each).
        context = target.iter().map(|t| !*t).collect();
    }
    MaskSet { grid, context, target, target_blocks }
}

/// Video tube masking: pick `n_tubes` spatial patches and mask them in every frame.
/// `frames` copies of a `grid x grid` plane.
pub fn sample_tube(rng: &mut Pcg32, grid: usize, frames: usize, n_tubes: usize) -> MaskSet {
    assert!(grid >= 2 && frames >= 1);
    let n_tubes = n_tubes.clamp(1, grid * grid - 1);
    let mut spatial = vec![false; grid * grid];
    let mut chosen = 0;
    while chosen < n_tubes {
        let p = rng.below(grid * grid);
        if !spatial[p] { spatial[p] = true; chosen += 1; }
    }
    let mut target = Vec::with_capacity(grid * grid * frames);
    for _f in 0..frames { target.extend_from_slice(&spatial); }
    let context: Vec<bool> = target.iter().map(|t| !*t).collect();
    // Represent the tube as one block per frame-plane position is overkill;
    // keep a single block spanning all frames for the interface.
    MaskSet { grid, context, target, target_blocks: vec![spatial] }
}
