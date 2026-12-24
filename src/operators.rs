//! Built-in operators. Use these directly or supply functions with the same signatures.
mod heavy_tail;
pub use heavy_tail::{HeavyTail, heavy_tail_rate};

use crate::{Individual, Parents, Plan, Rng, RngExt, Stats};
use rand::seq::SliceRandom;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rates {
    /// Probability per bit for bit mutation, per genome for swap mutation.
    pub mutation: f64,
    /// Number of tournament draws, with replacement.
    pub tournament: usize,
    /// Chance of mixing parents instead of copying the first.
    pub crossover: f64,
}

pub fn tournament<G>(
    population: &[Individual<G, Rates>],
    _: &[usize],
    rates: &Rates,
    rng: &mut Rng,
) -> Option<usize> {
    Some(tournament_index(population, rates.tournament, rng))
}

pub(crate) fn tournament_index<G, K>(
    population: &[Individual<G, K>],
    draws: usize,
    rng: &mut Rng,
) -> usize {
    assert!(draws > 0);
    let mut winner = rng.random_range(0..population.len());
    for _ in 1..draws {
        let i = rng.random_range(0..population.len());
        if population[i].fitness() > population[winner].fitness() {
            winner = i;
        }
    }
    winner
}

/// Ignore parental settings and use the generation-wide controls.
pub fn global<G, K: Clone>(_: &Parents<G, K>, controls: &K, child: &mut K, _: &mut Rng) {
    child.clone_from(controls);
}

/// Inherit the first parent's mutation probability, then multiply or divide it.
/// Crossover and tournament settings remain under population-level control.
pub fn heritable_rate<G>(
    factor: f64,
    min: f64,
    max: f64,
) -> impl FnMut(&Parents<G, Rates>, &Rates, &mut Rates, &mut Rng) {
    assert!(factor.is_finite() && factor >= 1.0 && 0.0 <= min && min <= max && max <= 1.0);
    move |parents, rates, child, rng| {
        *child = *rates;
        let rate = parents[0].controls().mutation;
        child.mutation = (if rng.random() {
            rate * factor
        } else {
            rate / factor
        })
        .clamp(min, max);
    }
}

pub fn clone_first<G: Clone, K>(parents: &Parents<G, K>, _: &K, child: &mut G, _: &mut Rng) {
    child.clone_from(parents[0].genome());
}

/// Uniform crossover: one parent clones, two use a single mask, and larger
/// families draw an independent, uniformly chosen donor per bit.
pub fn uniform_bits(parents: &Parents<u64, Rates>, rates: &Rates, child: &mut u64, rng: &mut Rng) {
    *child = if parents.count() == 1 || !rng.random_bool(rates.crossover) {
        *parents[0].genome()
    } else {
        uniform_word(parents.count(), |i| *parents[i].genome(), rng)
    };
}

pub(crate) fn uniform_word(count: usize, word: impl Fn(usize) -> u64, rng: &mut Rng) -> u64 {
    let first = word(0);
    if count == 2 {
        let mask: u64 = rng.random();
        (first & mask) | (word(1) & !mask)
    } else if count <= 4 {
        // Reservoir sampling per bit: donor i replaces the current choice
        // with probability 1/(i+1). For large families, draw donors directly.
        let mut bits = first;
        for i in 1..count {
            let mask = sample_mask(1.0 / (i + 1) as f64, rng);
            bits = (bits & !mask) | (word(i) & mask);
        }
        bits
    } else {
        let mut bits = 0;
        for bit in 0..64 {
            let donor = rng.random_range(0..count);
            bits |= word(donor) & (1 << bit);
        }
        bits
    }
}

// Compare 64 independent random binary fractions to p in parallel. Each word
// contributes one digit per lane. Only equal prefixes need another random bit.
fn sample_mask(mut p: f64, rng: &mut Rng) -> u64 {
    assert!((0.0..=1.0).contains(&p));
    if p == 1.0 {
        return u64::MAX;
    }
    let mut pending = u64::MAX;
    let mut mask = 0;
    while pending != 0 && p > 0.0 {
        let zeros = rng.random::<u64>();
        p *= 2.0;
        if p >= 1.0 {
            mask |= pending & zeros;
            pending &= !zeros;
            p -= 1.0;
        } else {
            pending &= zeros;
        }
    }
    mask
}

/// Flip each bit independently with the child's mutation probability.
pub fn flip_bits(bits: &mut u64, rates: &Rates, rng: &mut Rng) {
    flip_word(bits, rates.mutation, rng);
}

fn flip_word(bits: &mut u64, p: f64, rng: &mut Rng) {
    let strength = p * 64.0;
    let k = strength as u64;
    // Short binary fractions take at most three draws in the general kernel.
    if k < 64 && k & 7 != 0 && k as f64 == strength {
        // For k/64 compare 64 independent six-bit draws to k, bit-sliced
        // from least to most significant. A new digit combines the previous
        // mask with AND for a zero threshold bit or OR for a one.
        let mut mask = 0;
        for bit in 0..6 {
            let word = rng.random::<u64>();
            mask = if k & (1 << bit) == 0 {
                mask & word
            } else {
                mask | word
            };
        }
        *bits ^= mask;
    } else {
        *bits ^= sample_mask(p, rng);
    }
}

/// Independent bit mutation on a packed genome (all bits are active). For
/// sparse rates, skip unchanged spans using geometric gaps rather than scanning
/// every word. Pair with a single [heavy_tail_rate] draw per genome, not per word.
pub fn flip_words<G: AsMut<[u64]>>(genome: &mut G, rates: &Rates, rng: &mut Rng) {
    flip_slice(genome.as_mut(), rates.mutation, rng);
}

pub(crate) fn flip_slice(words: &mut [u64], p: f64, rng: &mut Rng) {
    assert!((0.0..=1.0).contains(&p));
    if p == 0.0 || words.is_empty() {
        return;
    }
    // A single f64 uniform cannot resolve arbitrarily rare first-position hits.
    if !(f64::EPSILON..1.0 / 64.0).contains(&p) || words.len() == 1 {
        for word in words {
            flip_word(word, p, rng);
        }
        return;
    }
    let end = words.len().checked_mul(64).expect("packed genome too long");
    let scale = 1.0 / (-p).ln_1p();
    let mut index = 0usize;
    while index < end {
        // Number of failures before the next success. Advancing past every
        // hit ensures there are no duplicate flips or temporary index sets.
        let gap = (1.0 - rng.random::<f64>()).ln() * scale;
        index = index.saturating_add(gap as usize);
        if index >= end {
            break;
        }
        words[index / 64] ^= 1 << (index % 64);
        index += 1;
    }
}

/// Swap two distinct positions without changing the set of genes.
pub fn swap<G: AsMut<[T]>, T>(genome: &mut G, rates: &Rates, rng: &mut Rng) {
    let genes = genome.as_mut();
    if genes.len() >= 2 && rng.random_bool(rates.mutation) {
        let a = rng.random_range(0..genes.len());
        let b = rng.random_range(0..genes.len() - 1);
        genes.swap(a, b + usize::from(b >= a));
    }
}

/// (μ + λ) selection. Partition rather than sorting the entire population.
pub fn elitist<G, K>(pool: &mut [Individual<G, K>], _: usize, plan: &Plan<K>, _: &mut Rng) {
    if plan.survivors < pool.len() {
        pool.select_nth_unstable_by(plan.survivors - 1, |a, b| {
            b.fitness()
                .partial_cmp(&a.fitness())
                .expect("scores cannot be NaN")
        });
    }
}

/// (μ, λ) selection. Parents retire unconditionally. Shuffle offspring before
/// partitioning so equal-fitness survival is independent of birth order.
/// Requires at least μ offspring. When used as a bare callback, the caller
/// must ensure this **before** stepping: callbacks cannot preflight a plan.
/// [`crate::parameters::Mainline`] checks it before any draws or scoring.
pub fn offspring_only<G, K>(
    pool: &mut [Individual<G, K>],
    old: usize,
    plan: &Plan<K>,
    rng: &mut Rng,
) {
    assert!(
        plan.survivors <= plan.offspring,
        "offspring-only selection requires λ >= μ"
    );
    pool[old..].shuffle(rng);
    elitist(&mut pool[old..], 0, plan, rng);
    // Forward swaps also work when the source and destination ranges overlap.
    for i in 0..plan.survivors {
        pool.swap(i, old + i);
    }
}

pub fn fixed<G, K>(_: &Stats, _: &[Individual<G, K>], _: &mut Plan<K>) {}

/// One-fifth success rule for λ: shrink on strict improvement, otherwise grow
/// by the fourth root of the factor. Keep fractional progress across generations.
pub fn one_fifth<G, K>(
    factor: f64,
    min: usize,
    max: usize,
) -> impl FnMut(&Stats, &[Individual<G, K>], &mut Plan<K>) {
    assert!(factor.is_finite() && factor > 1.0 && min > 0 && min <= max);
    let growth = factor.sqrt().sqrt();
    let mut previous = None;
    move |stats, _, plan| {
        let lambda = match previous {
            Some((rounded, value)) if rounded == plan.offspring => value,
            _ => plan.offspring as f64,
        };
        let next = if stats.improved {
            lambda / factor
        } else {
            lambda * growth
        };
        let next = next.clamp(min as f64, max as f64);
        plan.offspring = next.round() as usize;
        previous = Some((plan.offspring, next));
    }
}
