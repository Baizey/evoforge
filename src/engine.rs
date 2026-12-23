use crate::Rng;
use rand::SeedableRng;
use std::{fmt, ops::Index};

/// Generation-wide settings. The initial population need not have this size.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan<K> {
    /// Number to keep after selection (μ).
    pub survivors: usize,
    /// Number to generate (λ).
    pub offspring: usize,
    /// Number of selection calls per child. The selector decides whether draws repeat.
    pub parents: usize,
    /// Arbitrary operator-specific parameters.
    pub controls: K,
}

/// A scored genome and its own (possibly inherited) operator settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Individual<G, K> {
    genome: G,
    controls: K,
    fitness: f64,
}

impl<G, K> Individual<G, K> {
    pub fn genome(&self) -> &G {
        &self.genome
    }
    pub fn controls(&self) -> &K {
        &self.controls
    }
    pub fn fitness(&self) -> f64 {
        self.fitness
    }
}

/// Selected individuals in draw order, without copying their genomes.
pub struct Parents<'a, G, K> {
    population: &'a [Individual<G, K>],
    indices: &'a [usize],
}

impl<G, K> Parents<'_, G, K> {
    pub fn count(&self) -> usize {
        self.indices.len()
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &Individual<G, K>> {
        self.indices.iter().map(|&i| &self.population[i])
    }
}

impl<G, K> Index<usize> for Parents<'_, G, K> {
    type Output = Individual<G, K>;
    fn index(&self, i: usize) -> &Self::Output {
        &self.population[self.indices[i]]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    pub generation: u64,
    pub evaluations: u64,
    pub current_best: f64,
    /// Includes evaluated children that did not survive.
    pub best_ever: f64,
    /// Did any child strictly beat the previous population's best?
    pub improved: bool,
    /// Generations since a new all-time best.
    pub stagnant: u64,
}

/// Independent functions or stateful closures. Each field is statically dispatched.
pub struct Operators<S, H, B, M, V, A> {
    /// Return a valid population index, given the indices already drawn for this child.
    pub select: S,
    /// Overwrite the child's recycled parameters from the plan and/or its parents.
    pub inherit: H,
    /// Overwrite a recycled genome; its previous contents are unspecified.
    pub breed: B,
    /// Mutate the newly bred genome in place.
    pub mutate: M,
    /// Reorder [old population | offspring], putting survivors first.
    pub survive: V,
    /// Adjust the next generation's plan after updating statistics.
    pub adapt: A,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanError {
    NoParents,
    NoOffspring,
    InvalidSurvivors,
    PopulationOverflow,
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoParents => "each child needs at least one parent",
            Self::NoOffspring => "each generation needs at least one offspring",
            Self::InvalidSurvivors => "survivors must be in 1..=population + offspring",
            Self::PopulationOverflow => "population or parent storage exceeds capacity",
        })
    }
}
impl std::error::Error for PlanError {}

impl<K> Plan<K> {
    fn candidate_count<G>(&self, live: usize) -> Result<usize, PlanError> {
        let count = live
            .checked_add(self.offspring)
            .ok_or(PlanError::PopulationOverflow)?;
        if self.parents == 0 {
            return Err(PlanError::NoParents);
        }
        if self.offspring == 0 {
            return Err(PlanError::NoOffspring);
        }
        if !(1..=count).contains(&self.survivors) {
            return Err(PlanError::InvalidSurvivors);
        }
        std::alloc::Layout::array::<Individual<G, K>>(count)
            .map_err(|_| PlanError::PopulationOverflow)?;
        std::alloc::Layout::array::<usize>(self.parents)
            .map_err(|_| PlanError::PopulationOverflow)?;
        Ok(count)
    }
}

fn best<G, K>(population: &[Individual<G, K>]) -> &Individual<G, K> {
    population
        .iter()
        .reduce(|a, b| if b.fitness > a.fitness { b } else { a })
        .unwrap()
}

fn score<G, K>(individual: &mut Individual<G, K>, fitness: &impl Fn(&G) -> f64) {
    individual.fitness = fitness(&individual.genome);
    assert!(!individual.fitness.is_nan(), "fitness must not be NaN");
}

/// Maximizes a stationary fitness function. The live population is the prefix of
/// a high-water buffer; discarded candidates supply the next free genome slots.
pub struct Engine<G, K, F> {
    pub plan: Plan<K>,
    slots: Vec<Individual<G, K>>,
    live: usize,
    indices: Vec<usize>,
    rng: Rng,
    fitness: F,
    evaluate: fn(&mut [Individual<G, K>], &F),
    stats: Stats,
    record: Individual<G, K>,
}

impl<G: Clone, K: Clone, F: Fn(&G) -> f64> Engine<G, K, F> {
    /// Scores the initial population. Panics on empty input or NaN scores.
    pub fn new(seed: u64, genomes: impl IntoIterator<Item = G>, plan: Plan<K>, fitness: F) -> Self {
        let controls = plan.controls.clone();
        Self::with_controls(
            seed,
            genomes.into_iter().map(|g| (g, controls.clone())),
            plan,
            fitness,
        )
    }

    /// Like new, but each initial genome can start with different heritable settings.
    pub fn with_controls(
        seed: u64,
        initial: impl IntoIterator<Item = (G, K)>,
        plan: Plan<K>,
        fitness: F,
    ) -> Self {
        let slots: Vec<_> = initial
            .into_iter()
            .map(|(genome, controls)| {
                let mut item = Individual {
                    genome,
                    controls,
                    fitness: 0.0,
                };
                score(&mut item, &fitness);
                item
            })
            .collect();
        let live = slots.len();
        assert!(live > 0, "initial population must not be empty");
        let record = best(&slots).clone();
        let stats = Stats {
            generation: 0,
            evaluations: live as u64,
            current_best: record.fitness,
            best_ever: record.fitness,
            improved: false,
            stagnant: 0,
        };
        Self {
            plan,
            slots,
            live,
            indices: Vec::new(),
            rng: Rng::seed_from_u64(seed),
            fitness,
            evaluate: |batch, f| batch.iter_mut().for_each(|item| score(item, f)),
            stats,
            record,
        }
    }

    /// Parallelize only independent offspring scores. RNG draws stay in serial order.
    #[cfg(feature = "parallel")]
    pub fn parallel(mut self) -> Self
    where
        G: Send,
        K: Send,
        F: Sync,
    {
        use rayon::prelude::*;
        self.evaluate = |batch, f| batch.par_iter_mut().for_each(|item| score(item, f));
        self
    }

    pub fn population(&self) -> &[Individual<G, K>] {
        &self.slots[..self.live]
    }
    pub fn best_ever(&self) -> &Individual<G, K> {
        &self.record
    }
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Run one generation. Structural plan errors are returned before any draws
    /// or operator calls. Operator-specific preconditions are the caller's responsibility.
    pub fn step<S, H, B, M, V, A>(
        &mut self,
        ops: &mut Operators<S, H, B, M, V, A>,
    ) -> Result<Stats, PlanError>
    where
        S: FnMut(&[Individual<G, K>], &[usize], &K, &mut Rng) -> usize,
        H: FnMut(&Parents<G, K>, &K, &mut K, &mut Rng),
        B: FnMut(&Parents<G, K>, &K, &mut G, &mut Rng),
        M: FnMut(&mut G, &K, &mut Rng),
        V: FnMut(&mut [Individual<G, K>], usize, &Plan<K>, &mut Rng),
        A: FnMut(&Stats, &mut Plan<K>),
    {
        let count = self.plan.candidate_count::<G>(self.live)?;
        if self.slots.len() < count {
            self.slots.resize(count, self.slots[0].clone());
        }
        self.indices.resize(self.plan.parents, 0);
        let (population, children) = self.slots[..count].split_at_mut(self.live);
        let controls = &self.plan.controls;
        for child in &mut *children {
            for draw in 0..self.indices.len() {
                let index =
                    (ops.select)(population, &self.indices[..draw], controls, &mut self.rng);
                assert!(
                    index < population.len(),
                    "selector returned an invalid parent index"
                );
                self.indices[draw] = index;
            }
            let parents = Parents {
                population,
                indices: &self.indices,
            };
            (ops.inherit)(&parents, controls, &mut child.controls, &mut self.rng);
            (ops.breed)(&parents, &child.controls, &mut child.genome, &mut self.rng);
            (ops.mutate)(&mut child.genome, &child.controls, &mut self.rng);
        }
        (self.evaluate)(children, &self.fitness);
        let winner = best(children);
        self.stats.improved = winner.fitness > self.stats.current_best;
        if winner.fitness > self.record.fitness {
            self.record.genome.clone_from(&winner.genome);
            self.record.controls.clone_from(&winner.controls);
            self.record.fitness = winner.fitness;
            self.stats.best_ever = winner.fitness;
            self.stats.stagnant = 0;
        } else {
            self.stats.stagnant += 1;
        }
        (ops.survive)(
            &mut self.slots[..count],
            self.live,
            &self.plan,
            &mut self.rng,
        );
        self.live = self.plan.survivors;
        self.stats.generation += 1;
        self.stats.evaluations += self.plan.offspring as u64;
        self.stats.current_best = best(self.population()).fitness;
        (ops.adapt)(&self.stats, &mut self.plan);
        Ok(self.stats)
    }
}
