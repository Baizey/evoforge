//! Matched-seed experiments. Each replication starts with a fresh engine and operators.
use crate::{Engine, Individual, Operators, Parents, Plan, PlanError, Rng, Stats};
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

impl Experiment {
    /// Repeat a configuration over the supplied seeds. Reuse the same deterministic
    /// initializer and seed sequence to compare treatments. Build stateful operators
    /// inside the factory so learning never leaks between seeds.
    ///
    /// Only complete generations are run. A trial ends at the target or when the
    /// next batch would exceed the budget. The last batch is never silently resized.
    /// Each distinct sampled generation appears only once, at its actual cost.
    /// This iterator is lazy. Keep only the outcomes when streaming long traces.
    pub fn run<G, K, S, H, B, M, V, A, T>(
        self,
        seeds: impl IntoIterator<Item = u64>,
        mut initialize: impl FnMut(u64) -> Vec<G>,
        plan: Plan<K>,
        fitness: impl Fn(&G) -> f64,
        mut operators: impl FnMut() -> Operators<S, H, B, M, V, A>,
        mut measure: impl FnMut(&[Individual<G, K>], &Plan<K>) -> T,
    ) -> impl Iterator<Item = Result<Trial<T>, ExperimentError>>
    where
        G: Clone,
        K: Clone,
        S: FnMut(&[Individual<G, K>], &[usize], &K, &mut Rng) -> usize,
        H: FnMut(&Parents<G, K>, &K, &mut K, &mut Rng),
        B: FnMut(&Parents<G, K>, &K, &mut G, &mut Rng),
        M: FnMut(&mut G, &K, &mut Rng),
        V: FnMut(&mut [Individual<G, K>], usize, &Plan<K>, &mut Rng),
        A: FnMut(&Stats, &mut Plan<K>),
    {
        seeds.into_iter().map(move |seed| {
            if self.target.is_nan() {
                return Err(ExperimentError::InvalidTarget);
            }
            let initial = initialize(seed);
            if initial.is_empty() || initial.len() as u64 > self.budget {
                return Err(ExperimentError::InvalidPopulation {
                    seed,
                    size: initial.len(),
                    budget: self.budget,
                });
            }
            let mut engine = Engine::new(seed, initial, plan.clone(), &fitness);
            let mut ops = operators();
            let mut samples = Vec::new();
            let mut last_bucket = None;
            loop {
                let stats = engine.stats();
                let reached = stats.best_ever >= self.target;
                let done =
                    reached || engine.plan.offspring as u64 > self.budget - stats.evaluations;
                if let Some(interval) = self.sample_every {
                    let bucket = stats.evaluations / interval.get();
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
