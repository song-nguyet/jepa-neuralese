//! Deterministic finite-state deduction chains for SJ-7.
//!
//! Facts are bits in a `u16`. Rules are monotone applications with a
//! precondition mask and an add mask. The verifier is deliberately exact:
//! validity is checked against the current bit state and success is checked
//! against the goal mask, never against a learned score.

use std::collections::VecDeque;
use std::ops::RangeInclusive;

use jepa_core::rng::Pcg32;

pub const FACT_COUNT: usize = 16;
pub const FACT_MASK: u16 = u16::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FsaRule {
    pub pre: u16,
    pub add: u16,
}

#[derive(Clone, Debug)]
pub struct FsaInstance {
    pub start: u16,
    pub goal: u16,
    pub rules: Vec<FsaRule>,
    pub optimal_depth: usize,
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FsaStep {
    pub rule: u16,
    pub before: u16,
    pub after: u16,
}

pub type FsaProof = Vec<u16>;

#[derive(Clone, Debug)]
pub struct FsaEnv {
    instance: FsaInstance,
    state: u16,
}

impl FsaEnv {
    /// Generate a guaranteed chain of the requested depth plus distractors.
    pub fn generate(seed: u64, depth_range: RangeInclusive<usize>, rule_count: usize) -> Self {
        let mut rng = Pcg32::new(seed);
        let lo = *depth_range.start();
        let hi = (*depth_range.end()).max(lo);
        let depth = lo + rng.below(hi - lo + 1);
        assert!((1..=FACT_COUNT - 1).contains(&depth), "FSA depth must fit in 16 facts");
        let chain_start = rng.below(FACT_COUNT - depth);
        let start = 1u16 << chain_start;
        let mut chain_masks = Vec::with_capacity(depth + 1);
        chain_masks.push(start);
        for i in 1..=depth {
            chain_masks.push(chain_masks[i - 1] | (1u16 << (chain_start + i)));
        }
        let goal = *chain_masks.last().unwrap();

        let mut rules = Vec::with_capacity(rule_count.max(depth));
        for (i, prefix) in chain_masks.iter().enumerate().take(depth) {
            rules.push(FsaRule {
                pre: *prefix,
                add: 1u16 << (chain_start + i + 1),
            });
        }

        let outside: Vec<u16> = (0..FACT_COUNT)
            .filter(|bit| (goal & (1u16 << bit)) == 0)
            .map(|bit| 1u16 << bit)
            .collect();
        // A valid dead-end branch is useful for testing exact action validity.
        if !outside.is_empty() && rules.len() < rule_count.max(depth) {
            rules.push(FsaRule { pre: start, add: outside[0] });
        }
        // At least one impossible rule is guaranteed when the pool has room.
        if outside.len() >= 2 && rules.len() < rule_count.max(depth) {
            rules.push(FsaRule { pre: outside[0], add: outside[1] });
        }
        let target_count = rule_count.clamp(depth, 32);
        while rules.len() < target_count {
            let pre = if outside.is_empty() {
                start
            } else if rng.next_f32() < 0.35 {
                outside[rng.below(outside.len())]
            } else {
                let prefix = chain_masks[rng.below(chain_masks.len())];
                prefix | if rng.next_f32() < 0.5 { 0 } else { outside[rng.below(outside.len())] }
            };
            let add = if outside.is_empty() {
                start
            } else {
                outside[rng.below(outside.len())]
            };
            rules.push(FsaRule { pre, add });
        }

        let instance = FsaInstance { start, goal, rules, optimal_depth: depth, seed };
        FsaEnv { state: instance.start, instance }
    }

    pub fn reset_instance(&mut self, instance: FsaInstance) {
        self.state = instance.start;
        self.instance = instance;
    }

    pub fn instance(&self) -> &FsaInstance { &self.instance }
    pub fn state_bits(&self) -> u16 { self.state }
    pub fn goal_bits(&self) -> u16 { self.instance.goal }
    pub fn rule_count(&self) -> usize { self.instance.rules.len() }
    pub fn optimal_depth(&self) -> usize { self.instance.optimal_depth }
    pub fn seed(&self) -> u64 { self.instance.seed }

    pub fn instance_hash(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        let mix = |h: &mut u64, x: u64| {
            *h ^= x;
            *h = h.wrapping_mul(0x100000001b3u64);
        };
        mix(&mut h, self.instance.start as u64);
        mix(&mut h, self.instance.goal as u64);
        mix(&mut h, self.instance.optimal_depth as u64);
        mix(&mut h, self.instance.seed);
        for rule in &self.instance.rules {
            mix(&mut h, rule.pre as u64);
            mix(&mut h, rule.add as u64);
        }
        h
    }

    pub fn valid_actions(&self) -> Vec<u16> {
        self.instance.rules.iter().enumerate()
            .filter_map(|(i, rule)| {
                let valid_pre = self.state & rule.pre == rule.pre;
                let adds_new_fact = self.state & rule.add != rule.add;
                if valid_pre && adds_new_fact { Some(i as u16) } else { None }
            })
            .collect()
    }

    pub fn apply_rule(&mut self, rule_index: u16) -> bool {
        let rule = match self.instance.rules.get(rule_index as usize) {
            Some(rule) => *rule,
            None => return false,
        };
        if self.state & rule.pre != rule.pre || self.state & rule.add == rule.add {
            return false;
        }
        self.state |= rule.add;
        true
    }

    pub fn is_solved(&self) -> bool { self.state & self.instance.goal == self.instance.goal }

    pub fn execute_proof(&mut self, proof: &[u16]) -> bool {
        self.state = self.instance.start;
        for &rule in proof {
            if !self.apply_rule(rule) { return false; }
        }
        self.is_solved()
    }

    pub fn verify_proof(&self, proof: &[u16]) -> bool {
        let mut env = self.clone();
        env.execute_proof(proof)
    }

    pub fn shortest_proof(&self) -> Option<FsaProof> {
        if self.is_solved() { return Some(Vec::new()); }
        let mut previous: Vec<Option<(u16, u16)>> = vec![None; 1 << FACT_COUNT];
        let mut queue = VecDeque::new();
        queue.push_back(self.instance.start);
        previous[self.instance.start as usize] = Some((self.instance.start, u16::MAX));
        while let Some(state) = queue.pop_front() {
            for (idx, rule) in self.instance.rules.iter().enumerate() {
                if state & rule.pre != rule.pre || state & rule.add == rule.add { continue; }
                let next = state | rule.add;
                if previous[next as usize].is_some() { continue; }
                previous[next as usize] = Some((state, idx as u16));
                if next & self.instance.goal == self.instance.goal {
                    let mut proof = Vec::new();
                    let mut cursor = next;
                    while cursor != self.instance.start {
                        let (parent, action) = previous[cursor as usize].unwrap();
                        proof.push(action);
                        cursor = parent;
                    }
                    proof.reverse();
                    return Some(proof);
                }
                queue.push_back(next);
            }
        }
        None
    }

    pub fn step_record(&mut self, rule: u16) -> Option<FsaStep> {
        let before = self.state;
        if self.apply_rule(rule) {
            Some(FsaStep { rule, before, after: self.state })
        } else { None }
    }
}
