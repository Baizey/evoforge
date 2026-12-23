//! Built-in operators. Use these directly or supply functions with the same signatures.
use crate::{Individual, Parents, Plan, Rng, RngExt, Stats};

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
) -> usize {
    assert!(rates.tournament > 0);
    let mut winner = rng.random_range(0..population.len());
    for _ in 1..rates.tournament {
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
    let first = *parents[0].genome();
    *child = if parents.count() == 1 || !rng.random_bool(rates.crossover) {
        first
    } else if parents.count() == 2 {
        let mask: u64 = rng.random();
        (first & mask) | (parents[1].genome() & !mask)
    } else if parents.count() <= 4 {
        // Reservoir sampling per bit: donor i replaces the current choice
        // with probability 1/(i+1). For large families, draw donors directly.
        let mut bits = first;
        for i in 1..parents.count() {
            let mask = sample_mask(1.0 / (i + 1) as f64, rng);
            bits = (bits & !mask) | (parents[i].genome() & mask);
        }
        bits
    } else {
        let mut bits = 0;
        for bit in 0..64 {
            let donor = rng.random_range(0..parents.count());
            bits |= parents[donor].genome() & (1 << bit);
        }
        bits
    };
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
    *bits ^= sample_mask(rates.mutation, rng);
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
            b.fitness().total_cmp(&a.fitness())
        });
    }
}

/// (μ, λ) selection. Requires at least μ offspring.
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
    elitist(&mut pool[old..], 0, plan, rng);
    // Forward swaps also work when the source and destination ranges overlap.
    for i in 0..plan.survivors {
        pool.swap(i, old + i);
    }
}

pub fn fixed<K>(_: &Stats, _: &mut Plan<K>) {}

/// One-fifth success rule for λ: shrink on strict improvement, otherwise grow
/// by the fourth root of the factor. Keep fractional progress across generations.
pub fn one_fifth<K>(factor: f64, min: usize, max: usize) -> impl FnMut(&Stats, &mut Plan<K>) {
    assert!(factor.is_finite() && factor > 1.0 && min > 0 && min <= max);
    let growth = factor.sqrt().sqrt();
    let mut previous = None;
    move |stats, plan| {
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
