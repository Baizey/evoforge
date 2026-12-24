//! Matched-seed experiments. Each replication starts with a fresh engine and operators.
use crate::{Engine, Individual, Lifecycle, Plan, PlanError, Stats};
use std::{fmt, num::NonZeroU64};

#[derive(Clone, Copy, Debug)]
pub struct Experiment {
    /// A score at least this high ends the trial.
    pub target: f64,
    /// Maximum evaluations per seed, including the initial population.
    pub budget: u64,
    /// Record the initial state, the first generation crossing each multiple
    /// of this evaluation interval, and the final state. None disables tracing.
    pub sample_every: Option<NonZeroU64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sample<T> {
    pub stats: Stats,
    pub population: usize,
    /// User-defined measurements of the survivors and next generation's plan.
    pub metrics: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Trial<T> {
    pub outcome: Outcome,
    pub samples: Vec<Sample<T>>,
}

impl<T> Trial<T> {
    /// Estimate when `best_ever` first reached at least `target`. Returns `None`
    /// for a disabled (empty) trace or a NaN target. Pass the resulting outcomes
    /// to [`summarize`] to compare targets without rerunning the search.
    ///
    /// Charge all founders and complete batches through the first qualifying
    /// sample. Sampling every generation gives exact batch timing; sparse traces
    /// give an upper bound, with no interpolation back to an interval boundary.
    /// Misses are censored at actual final spend, even if the original target
    /// stopped the run early. Use an unreachable run target for full trajectories.
    pub fn attainment(&self, target: f64) -> Option<Outcome> {
        if self.samples.is_empty() || target.is_nan() {
            return None;
        }
        let index = self.samples.partition_point(|s| s.stats.best_ever < target);
        let hit = self.samples.get(index);
        Some(Outcome {
            seed: self.outcome.seed,
            reached: hit.is_some(),
            stats: hit.map_or(self.outcome.stats, |s| s.stats),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    pub seed: u64,
    pub reached: bool,
    pub stats: Stats,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    pub trials: usize,
    pub successes: usize,
    /// Mean cost across all trials, charging misses their actual final spend.
    /// This estimates mean time restricted to a common cap only when misses
    /// share that cap. None for an empty set of trials.
    pub mean_restricted_evaluations: Option<f64>,
    /// Conditional on success. None when no trial reached the target.
    pub median_evaluations: Option<f64>,
    /// Total evaluations (failures included) divided by successes.
    pub evaluations_per_success: Option<f64>,
}

pub fn summarize(trials: &[Outcome]) -> Summary {
    let mut hits = Vec::new();
    let mut total = 0u128;
    for trial in trials {
        total += trial.stats.evaluations as u128;
        if trial.reached {
            hits.push(trial.stats.evaluations);
        }
    }
    hits.sort_unstable();
    let n = hits.len();
    Summary {
        trials: trials.len(),
        successes: n,
        mean_restricted_evaluations: (!trials.is_empty())
            .then(|| total as f64 / trials.len() as f64),
        median_evaluations: (n != 0).then(|| (hits[(n - 1) / 2] as f64 + hits[n / 2] as f64) / 2.0),
        evaluations_per_success: (n != 0).then(|| total as f64 / n as f64),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExperimentError {
    InvalidTarget,
    InvalidPopulation { seed: u64, size: usize, budget: u64 },
    Step { seed: u64, error: PlanError },
}

impl fmt::Display for ExperimentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTarget => f.write_str("target cannot be NaN"),
            Self::InvalidPopulation { seed, size, budget } => write!(
                f,
                "seed {seed}: initial size {size} must be in 1..={budget}"
            ),
            Self::Step { seed, error } => write!(f, "seed {seed}: {error}"),
        }
    }
}
impl std::error::Error for ExperimentError {}

/// Initialize trials with shared plan controls or one parameter genome per solution.
pub enum Initial<G, K> {
    Genomes(Vec<G>),
    Individuals(Vec<(G, K)>),
}

impl<G, K> From<Vec<G>> for Initial<G, K> {
    fn from(genomes: Vec<G>) -> Self {
        Self::Genomes(genomes)
    }
}

impl Experiment {
    /// Repeat a configuration over the supplied seeds. Reuse the same deterministic
    /// initializer and seed sequence to compare treatments. Build stateful operators
    /// inside the factory so learning never leaks between seeds.
    ///
    /// Only complete generations are run. A trial ends at the target or when the
    /// next batch would exceed the budget. The last batch is never silently resized.
    /// Each distinct sampled generation appears only once, at its actual cost.
    /// This iterator is lazy. Keep only the outcomes when streaming long traces.
    pub fn run<G, K, L, I, T>(
        self,
        seeds: impl IntoIterator<Item = u64>,
        mut initialize: impl FnMut(u64) -> I,
        plan: Plan<K>,
        fitness: impl Fn(&G) -> f64,
        mut operators: impl FnMut() -> L,
        mut measure: impl FnMut(&[Individual<G, K>], &Plan<K>) -> T,
    ) -> impl Iterator<Item = Result<Trial<T>, ExperimentError>>
    where
        G: Clone,
        K: Clone,
        L: Lifecycle<G, K>,
        I: Into<Initial<G, K>>,
    {
        seeds.into_iter().map(move |seed| {
            if self.target.is_nan() {
                return Err(ExperimentError::InvalidTarget);
            }
            let initial = initialize(seed).into();
            let size = match &initial {
                Initial::Genomes(g) => g.len(),
                Initial::Individuals(p) => p.len(),
            };
            if size == 0 || size as u64 > self.budget {
                return Err(ExperimentError::InvalidPopulation {
                    seed,
                    size,
                    budget: self.budget,
                });
            }
            let mut engine = match initial {
                Initial::Genomes(g) => Engine::new(seed, g, plan.clone(), &fitness),
                Initial::Individuals(p) => Engine::with_controls(seed, p, plan.clone(), &fitness),
            };
            let mut ops = operators();
            let mut samples = Vec::new();
            let mut last_bucket = None;
            loop {
                let stats = engine.stats();
                let reached = stats.best_ever >= self.target;
                let done =
                    reached || engine.plan.offspring as u64 > self.budget - stats.evaluations;
                if let Some(interval) = self.sample_every {
                    let bucket = stats.evaluations / interval;
                    if done || last_bucket != Some(bucket) {
                        samples.push(Sample {
                            stats,
                            population: engine.population().len(),
                            metrics: measure(engine.population(), &engine.plan),
                        });
                        last_bucket = Some(bucket);
                    }
                }
                if done {
                    return Ok(Trial {
                        outcome: Outcome {
                            seed,
                            reached,
                            stats,
                        },
                        samples,
                    });
                }
                engine
                    .step(&mut ops)
                    .map_err(|error| ExperimentError::Step { seed, error })?;
            }
        })
    }
}
