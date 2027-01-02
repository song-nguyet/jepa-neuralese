//! Deterministic tree-search and hierarchical CFG tasks for SJ-8.

use jepa_core::rng::Pcg32;

pub const CFG_VOCAB: usize = 24;
pub const BRACKET_PAIRS: usize = 8;

#[derive(Clone, Debug)]
pub struct TreeTask {
    pub seed: u64,
    pub depth: usize,
    pub path: Vec<usize>,
    pub l0: Vec<f32>,
    pub l1: Vec<f32>,
    pub mixed: Vec<f32>,
    pub sibling_span: f32,
}

fn unit(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in &mut v { *x /= n; }
    v
}

pub fn generate_tree(seed: u64, depth: usize) -> TreeTask {
    let mut rng = Pcg32::new(seed);
    let mut path = Vec::with_capacity(depth);
    for _ in 0..depth { path.push(rng.below(2)); }
    let d = 8usize;
    let mut l0: Vec<f32> = (0..d).map(|_| rng.next_gauss()).collect();
    let mut l1: Vec<f32> = (0..d).map(|_| rng.next_gauss()).collect();
    l0 = unit(l0); l1 = unit(l1);
    let alpha = 0.5f32 + 0.45 * rng.next_f32();
    let mut mixed = vec![0.0; d];
    for i in 0..d { mixed[i] = alpha * l0[i] + (1.0 - alpha) * l1[i]; }
    let sibling_span = l0.iter().zip(&l1).map(|(a,b)| (a-b)*(a-b)).sum::<f32>().sqrt();
    TreeTask { seed, depth, path, l0, l1, mixed, sibling_span }
}

pub fn projector_residual(z: &[f32], reference: &[f32]) -> f32 {
    let denom = reference.iter().map(|x| x * x).sum::<f32>().max(1e-8);
    let dot: f32 = z.iter().zip(reference).map(|(a,b)| a*b).sum();
    z.iter().zip(reference).map(|(a,b)| { let p = dot / denom * b; (a - p)*(a - p) }).sum::<f32>().sqrt()
}

#[derive(Clone, Debug)]
pub struct CfgSample {
    pub clean: Vec<usize>,
    pub corrupted: Vec<usize>,
    pub valid: bool,
    pub seed: u64,
    pub corruption: f32,
    pub sigma: f32,
}

pub fn parse_cfg(tokens: &[usize]) -> bool {
    if tokens.len() < 16 || !tokens.len().is_multiple_of(2) { return false; }
    let mut stack = Vec::new();
    for &tok in tokens {
        if tok >= CFG_VOCAB { return false; }
        if tok < BRACKET_PAIRS * 2 {
            let pair = tok / 2;
            if tok.is_multiple_of(2) {
                stack.push(pair);
            } else if stack.pop() != Some(pair) {
                return false;
            }
        } else if tok >= 16 + 8 {
            return false;
        }
    }
    stack.is_empty()
}

fn push_atom_or_pair(rng: &mut Pcg32, out: &mut Vec<usize>, pair: usize, depth: usize) {
    if depth > 0 && rng.next_f32() < 0.55 {
        out.push(pair * 2);
        // deterministic balanced body: one nested pair or two atoms
        if depth > 1 && rng.next_f32() < 0.5 {
            let inner = rng.below(BRACKET_PAIRS);
            out.push(inner * 2);
            out.push(inner * 2 + 1);
        } else {
            out.push(16 + rng.below(8));
            out.push(16 + rng.below(8));
        }
        out.push(pair * 2 + 1);
    } else {
        out.push(16 + rng.below(8));
    }
}

pub fn generate_valid_cfg(seed: u64, len: usize) -> Vec<usize> {
    let mut rng = Pcg32::new(seed);
    let mut out = Vec::new();
    let target = if len.is_multiple_of(2) { len } else { len + 1 };
    let mut pair = rng.below(BRACKET_PAIRS);
    while out.len() + 4 <= target {
        push_atom_or_pair(&mut rng, &mut out, pair, 3);
        pair = rng.below(BRACKET_PAIRS);
    }
    while out.len() < target { out.push(16 + rng.below(8)); }
    out.truncate(target);
    // Repair length to valid balanced form by wrapping/replacing when needed.
    if !parse_cfg(&out) {
        out.clear();
        let half = target / 2;
        out.push(pair * 2);
        for i in 0..half.saturating_sub(2) { out.push(16 + (i % 8)); }
        out.push(pair * 2 + 1);
        while out.len() < target { out.push(16 + rng.below(8)); }
    }
    out
}

pub fn corrupt_cfg(clean: &[usize], seed: u64, corruption: f32, sigma: f32) -> CfgSample {
    let mut rng = Pcg32::new(seed);
    let mut corrupted = clean.to_vec();
    for tok in &mut corrupted {
        if rng.next_f32() < corruption { *tok = rng.below(CFG_VOCAB); }
    }
    if sigma > 0.0 {
        // Add deterministic latent perturbation through a permutation-like token flip.
        let flips = (sigma * 2.0).round() as usize;
        for _ in 0..flips {
            if corrupted.is_empty() { break; }
            let idx = rng.below(corrupted.len());
            corrupted[idx] = rng.below(CFG_VOCAB);
        }
    }
    let valid = parse_cfg(clean);
    CfgSample { clean: clean.to_vec(), corrupted, valid, seed, corruption, sigma }
}
