use super::Parameters;
use crate::{
    Individual, Lifecycle, Parents, Plan, PlanError, Rng, Stats,
    operators::{offspring_only, tournament_index},
};

/// Opt-in measurements. Birth and scored observations have the same ordering
/// within a batch. Neither callback gets the search RNG or mutable candidates.
pub trait Observer<G> {
    /// The two prefixes are the actual slots drawn, not necessarily distinct
    /// contributors. The child's controls already include parameter mutation.
    fn birth(
        &mut self,
        solution: &Parents<G, Parameters>,
        meta: &Parents<G, Parameters>,
        child: &Parameters,
    );
    /// All evaluated children, before any shuffling or replacement.
    fn scored(&mut self, _children: &[Individual<G, Parameters>]) {}
}

impl<G> Observer<G> for () {
    fn birth(&mut self, _: &Parents<G, Parameters>, _: &Parents<G, Parameters>, _: &Parameters) {}
}

/// Parent-only reproduction with independent solution and meta counts. The
/// lead is sampled anew at every birth. The best μ of λ newborns replace all
/// residents. No controller changes the plan between generations.
pub struct Mainline<H, B, M, O = ()> {
    lead_tournament: usize,
    inherit: H,
    breed: B,
    mutate: M,
    pub observer: O,
}

impl<H, B, M> Mainline<H, B, M> {
    /// Lead tournament size is external, independent of the inherited mate
    /// tournament. Supply your own representation-specific breed and mutate.
    pub fn new(lead_tournament: usize, inherit: H, breed: B, mutate: M) -> Self {
        assert!(lead_tournament > 0);
        Self {
            lead_tournament,
            inherit,
            breed,
            mutate,
            observer: (),
        }
    }

    pub fn observe<O>(self, observer: O) -> Mainline<H, B, M, O> {
        Mainline {
            lead_tournament: self.lead_tournament,
            inherit: self.inherit,
            breed: self.breed,
            mutate: self.mutate,
            observer,
        }
    }
}

impl<G, H, B, M, O> Lifecycle<G, Parameters> for Mainline<H, B, M, O>
where
    H: FnMut(&Parents<G, Parameters>, &Parameters, &mut Parameters, &mut Rng),
    B: FnMut(&Parents<G, Parameters>, &Parameters, &mut G, &mut Rng),
    M: FnMut(&mut G, &Parameters, &mut Rng),
    O: Observer<G>,
{
    fn validate(&self, plan: &Plan<Parameters>) -> Result<(), PlanError> {
        if plan.survivors > plan.offspring {
            return Err(PlanError::NotEnoughOffspring);
        }
        Ok(())
    }

    fn reproduce(
        &mut self,
        population: &[Individual<G, Parameters>],
        shared: &Parameters,
        indices: &mut [usize],
        genome: &mut G,
        controls: &mut Parameters,
        rng: &mut Rng,
    ) {
        indices[0] = tournament_index(population, self.lead_tournament, rng);
        let lead = population[indices[0]].controls();
        let solutions = lead.parents.min(indices.len());
        let settings = lead.parameter_parents.min(indices.len());
        for slot in &mut indices[1..solutions.max(settings)] {
            *slot = tournament_index(population, lead.tournament, rng);
        }
        let meta = Parents::selected(population, &indices[..settings]);
        let solution = Parents::selected(population, &indices[..solutions]);
        (self.inherit)(&meta, shared, controls, rng);
        self.observer.birth(&solution, &meta, controls);
        (self.breed)(&solution, controls, genome, rng);
        (self.mutate)(genome, controls, rng);
    }

    fn survive(
        &mut self,
        pool: &mut [Individual<G, Parameters>],
        old: usize,
        plan: &Plan<Parameters>,
        rng: &mut Rng,
    ) {
        self.observer.scored(&pool[old..]);
        offspring_only(pool, old, plan, rng);
    }

    fn adapt(&mut self, _: &Stats, _: &[Individual<G, Parameters>], _: &mut Plan<Parameters>) {}
}
