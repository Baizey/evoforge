//! Evolution of reproductive parameters alongside a solution genome.
//!
//! The first parent sets the mating and inheritance rules for this birth.
//! The child's new controls govern its solution crossover and mutation, and
//! its own mating and transmission rules take effect when it reproduces.
// Shared by transmission, validation and logging. Exhaustive construction
// during transmission ensures that new parameters cannot be omitted.
macro_rules! fields {
    ($apply:ident) => {
        $apply! {
            parents,
            parameter_parents,
            tournament,
            splits,
            switch,
            donor_bias,
            strength,
            tail,
            shape,
            independent,
            blend,
            parameter_bias,
            parameter_rate,
            parameter_step
        }
    };
}

mod crossover;
mod inheritance;
mod mainline;
mod trace;

pub use crossover::{Packed, multipoint, multipoint_slice};
pub use inheritance::Aggregate;
pub use mainline::{Mainline, Observer};
pub use trace::{Distribution, Snapshot, Trace};

use crate::{
    Parents, Rng, RngExt,
    operators::{HeavyTail, flip_slice},
};

/// Separate from the solution and never directly scored. All fields, including
/// the transmission controls, are themselves inherited and subject to variation.
/// The default has zero parameter mutation. For discovery, supply a positive
/// rate and step, unpinned bounds and/or diverse founder settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameters {
    /// Requested solution parents including the lead.
    pub parents: usize,
    /// Requested meta parents including the same lead.
    pub parameter_parents: usize,
    /// Tournament draws for each additional mate.
    pub tournament: usize,
    /// Number of potential crossover boundaries.
    pub splits: usize,
    /// Probability of changing donors at a boundary.
    pub switch: f64,
    /// Signed preference for fitter (+) or less fit (-) solution donors.
    pub donor_bias: f64,
    /// Expected flips at the unperturbed rate x/n.
    pub strength: f64,
    /// Probability of replacing x by a power-law draw for this birth only.
    pub tail: f64,
    /// Index into the configured beta values, ordered from heavy to light.
    pub shape: usize,
    /// Probability each parameter draws its own donor rather than the shared one.
    pub independent: f64,
    /// Interpolation from one donor (0) to a family statistic (1).
    pub blend: f64,
    /// Signed fitness preference for parameter donors, separate from donor_bias.
    pub parameter_bias: f64,
    /// Probability of perturbing each inherited parameter, including this one.
    pub parameter_rate: f64,
    /// Perturbation radius as a fraction of each parameter's allowed range.
    pub parameter_step: f64,
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            parents: 2,
            parameter_parents: 2,
            tournament: 2,
            splits: 1,
            switch: 1.0,
            donor_bias: 0.0,
            strength: 1.0,
            tail: 0.0,
            shape: 0,
            independent: 0.0,
            blend: 0.0,
            parameter_bias: 0.0,
            parameter_rate: 0.0,
            parameter_step: 0.1,
        }
    }
}

// With probability |bias| pick an extreme, breaking ties by reservoir sampling.
// The neutral path is O(1), needs no ranks or weights, and never reads scores.
fn donor<G>(
    parents: &Parents<G, Parameters>,
    bias: f64,
    exclude: Option<usize>,
    rng: &mut Rng,
) -> usize {
    let choices = parents.count() - usize::from(exclude.is_some());
    if choices == 1 || bias == 0.0 || !rng.random_bool(bias.abs()) {
        let index = if choices == 1 {
            0
        } else {
            rng.random_range(0..choices)
        };
        return index + usize::from(exclude.is_some_and(|skip| index >= skip));
    }
    let mut best = 0;
    let mut ties = 0usize;
    for i in 0..parents.count() {
        if Some(i) == exclude {
            continue;
        }
        let score = parents[i].fitness();
        let previous = parents[best].fitness();
        if ties == 0 || (bias > 0.0 && score > previous) || (bias < 0.0 && score < previous) {
            best = i;
            ties = 1;
        } else if score == previous {
            ties += 1;
            if rng.random_range(0..ties) == 0 {
                best = i;
            }
        }
    }
    best
}

/// A bounded set of precomputed exponents shared by all children in a run.
/// No per-child construction, and no unbounded cache keyed by floating-point beta.
pub struct Space {
    min: Parameters,
    max: Parameters,
    bits: usize,
    tails: Vec<(f64, HeavyTail)>,
}

impl Space {
    /// Validate bounds before constructing tables. Supply increasing exponents.
    /// Equal endpoints pin a field. Inconsistent domains panic at construction.
    pub fn new(bits: usize, betas: &[f64], min: Parameters, max: Parameters) -> Self {
        min.validate();
        max.validate();
        min.check_bounds(&min, &max);
        assert!(
            max.strength <= bits as f64,
            "mutation strength exceeds genome length"
        );
        assert!(max.shape < betas.len(), "shape exceeds beta table");
        assert!(bits >= 2 && !betas.is_empty() && betas.windows(2).all(|pair| pair[0] < pair[1]));
        Self {
            min,
            max,
            bits,
            tails: betas
                .iter()
                .map(|&beta| (beta, HeavyTail::new(bits, beta)))
                .collect(),
        }
    }

    /// Validate an initial parameter genome before evaluating it.
    pub fn seed(&self, p: Parameters) -> Parameters {
        p.check_bounds(&self.min, &self.max);
        p
    }

    /// Draw a probability without changing the transmissible center. A tail
    /// draw uses the closest integer center in 1..=floor(n/2).
    pub fn probability(&self, p: &Parameters, rng: &mut Rng) -> f64 {
        assert!((0.0..=self.bits as f64).contains(&p.strength));
        let (_, tail) = &self.tails[p.shape];
        if p.tail != 0.0 && rng.random_bool(p.tail) {
            let center = (p.strength.round() as usize).clamp(1, self.bits / 2);
            tail.rate(center, rng)
        } else {
            p.strength / self.bits as f64
        }
    }

    /// Use the same sampled probability across the entire packed genome.
    pub fn packed<G: Packed>(&self) -> impl FnMut(&mut G, &Parameters, &mut Rng) + '_ {
        move |genome, p, rng| {
            let words = genome.words_mut();
            assert_eq!(words.len().checked_mul(64), Some(self.bits));
            flip_slice(words, self.probability(p, rng), rng);
        }
    }
}
