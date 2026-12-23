use super::Rates;
use crate::{Parents, Rng};
use rand_distr::{Distribution, weighted::WeightedAliasIndex};

/// Truncated power law for mutation strengths in 1..=floor(n/2).
/// At center x, strength k has weight (1 + |k - x|)^(-β). At x = 1 this
/// is the usual k^(-β). Moving the center needs no new table or allocation.
#[derive(Clone, Debug)]
pub struct HeavyTail {
    n: usize,
    offsets: WeightedAliasIndex<f64>,
    edge: WeightedAliasIndex<f64>,
}

impl HeavyTail {
    /// O(n) setup. Requires n ≥ 2 and finite β > 0.
    pub fn new(n: usize, beta: f64) -> Self {
        assert!(
            (2..=u32::MAX as usize).contains(&n),
            "n must be in 2..=u32::MAX"
        );
        assert!(
            beta.is_finite() && beta > 0.0,
            "beta must be finite and positive"
        );
        let weights: Vec<_> = (1..=n / 2).map(|k| (k as f64).powf(-beta)).collect();
        let signed = weights[1..].iter().rev().chain(&weights).copied().collect();
        Self {
            n,
            offsets: WeightedAliasIndex::new(signed).unwrap(),
            edge: WeightedAliasIndex::new(weights).unwrap(),
        }
    }

    /// Draw a strength in expected O(1), without allocating. The center must
    /// be in 1..=floor(n/2). The strength is not an exact flip count.
    #[inline]
    pub fn sample(&self, x: usize, rng: &mut Rng) -> usize {
        let max = self.n / 2;
        assert!((1..=max).contains(&x), "mutation center must be in 1..=n/2");
        if x == 1 {
            return 1 + self.edge.sample(rng);
        }
        if x == max {
            return max - self.edge.sample(rng);
        }
        // The signed distribution is symmetric and decreases with distance.
        // Every legal window retains at least half the mass. Reject, never
        // clamp: clipping an offset would give the edge extra probability.
        loop {
            let index = self.offsets.sample(rng);
            let lower = max - x;
            if (lower..lower + max).contains(&index) {
                return index - lower + 1;
            }
        }
    }

    #[inline]
    /// Draw k once for the whole child. Each gene then mutates with probability k/n.
    pub fn rate(&self, x: usize, rng: &mut Rng) -> f64 {
        self.sample(x, rng) as f64 / self.n as f64
    }
}

/// Draw a child's strategy before mutation. The center callback can use the
/// plan, the parents, or its own state. The sampled rate stays with the child.
/// Pair with a per-gene mutator such as [super::flip_bits].
///
/// ```rust
/// use evoforge::operators::heavy_tail_rate;
/// let fixed_center = heavy_tail_rate::<u64>(64, 1.5, |_, _| 1);
/// let inherited = heavy_tail_rate::<u64>(64, 1.5, |parents, _| {
///     (parents[0].controls().mutation * 64.0).round() as usize
/// });
/// ```
pub fn heavy_tail_rate<G>(
    n: usize,
    beta: f64,
    mut center: impl FnMut(&Parents<G, Rates>, &Rates) -> usize,
) -> impl FnMut(&Parents<G, Rates>, &Rates, &mut Rates, &mut Rng) {
    let distribution = HeavyTail::new(n, beta);
    move |parents, plan, child, rng| {
        *child = *plan;
        child.mutation = distribution.rate(center(parents, plan), rng);
    }
}
