use evoforge::{
    Engine, Individual, Lifecycle, Parents, Plan, PlanError, Rng, RngExt,
    operators::clone_first,
    parameters::{Aggregate, Mainline, Observer, Parameters, Space},
};
use rand::SeedableRng;
use std::cell::Cell;

type Family<'a> = Parents<'a, u64, Parameters>;

fn plan(n: usize) -> Plan<Parameters> {
    Plan {
        survivors: n,
        offspring: n,
        parents: 6,
        controls: Parameters::default(),
    }
}

fn unchanged(_: &mut u64, _: &Parameters, _: &mut Rng) {}

#[test]
fn resident_selects_both_prefixes_but_new_controls_drive_this_birth() {
    let founders =
        [(2, 6, 1), (6, 2, 4)].map(|(parents, parameter_parents, tournament)| Parameters {
            parents,
            parameter_parents,
            tournament,
            ..Parameters::default()
        });
    let engine = Engine::with_controls(0, [(0u64, founders[0]), (1, founders[1])], plan(2), |g| {
        *g as f64
    });
    let fresh = Parameters {
        parents: 1,
        parameter_parents: 1,
        tournament: 8,
        splits: 7,
        strength: 3.0,
        ..Parameters::default()
    };
    let mut rng = Rng::seed_from_u64(42);
    let mut reference = rng.clone();
    let mut seen = [false; 2];
    for _ in 0..64 {
        // Fitness equals resident index. Four slots force duplicates and cap the longer prefix.
        let mut winner = |n| {
            (0..n)
                .map(|_| reference.random_range(0..2usize))
                .max()
                .unwrap()
        };
        let lead = winner(2);
        seen[lead] = true;
        let old = founders[lead];
        let mut expected = [lead; 4];
        expected[1..].fill_with(|| winner(old.tournament));
        let mut ops = Mainline::new(
            2,
            |meta: &Family, _: &Parameters, p: &mut Parameters, _: &mut Rng| {
                assert_eq!(meta.indices(), &expected[..old.parameter_parents.min(4)]);
                *p = fresh;
            },
            |solution: &Family, p: &Parameters, g: &mut u64, _: &mut Rng| {
                assert_eq!(solution.indices(), &expected[..old.parents.min(4)]);
                *g = p.splits as u64;
            },
            |g: &mut u64, p: &Parameters, _: &mut Rng| *g += p.strength as u64,
        );
        let mut genome = 0;
        let mut controls = Parameters::default();
        ops.reproduce(
            engine.population(),
            &engine.plan.controls,
            &mut [0; 4],
            &mut genome,
            &mut controls,
            &mut rng,
        );
        assert_eq!((genome, controls), (10, fresh));
    }
    assert_eq!(seen, [true; 2]);
}

#[test]
fn shared_counts_mutate_together_and_pinned_loci_stay_fixed() {
    let lo = Parameters {
        parents: 1,
        parameter_parents: 1,
        parameter_rate: 1.0,
        parameter_step: 1.0,
        ..Parameters::default()
    };
    let hi = Parameters {
        parents: 6,
        parameter_parents: 6,
        ..lo
    };
    let space = Space::new(64, &[1.5], lo, hi);
    let mut engine = Engine::with_controls(11, [(0u64, lo)], plan(128), |_| 0.0);
    let mut ops = Mainline::new(1, space.shared(Aggregate::Mean), clone_first, unchanged);
    for _ in 0..3 {
        engine.step(&mut ops).unwrap();
        assert!(engine.population().iter().any(|i| i.controls().parents > 1));
        for i in engine.population() {
            let parents = i.controls().parents;
            assert_eq!(
                *i.controls(),
                Parameters {
                    parents,
                    parameter_parents: parents,
                    ..lo
                }
            );
        }
    }
}

#[test]
fn uniform_slot_inheritance_favors_small_meta_counts_but_not_small_solution_counts() {
    let lo = Parameters {
        parents: 1,
        parameter_parents: 1,
        ..Parameters::default()
    };
    let six_meta = Parameters {
        parameter_parents: 6,
        ..lo
    };
    let six_both = Parameters {
        parents: 6,
        ..six_meta
    };
    // A one-slot lead always transmits itself. A six-slot lead has five fair mates.
    for (lo, hi, expected) in [(lo, six_meta, 17.0 / 24.0), (six_meta, six_both, 0.5)] {
        let space = Space::new(64, &[1.5], lo, hi);
        let mut engine = Engine::with_controls(17, [(0u64, lo), (1, hi)], plan(8192), |_| 0.0);
        let mut ops = Mainline::new(1, space.inherit(Aggregate::Mean), clone_first, unchanged);
        engine.step(&mut ops).unwrap();
        let small = engine
            .population()
            .iter()
            .filter(|i| i.controls() == &lo)
            .count();
        let fraction = small as f64 / engine.population().len() as f64;
        assert!((fraction - expected).abs() < 0.03, "{hi:?}: {fraction}");
    }
}

#[derive(Default)]
struct Audit {
    pending: Vec<(u64, Parameters)>,
    batches: usize,
}

impl Observer<u64> for Audit {
    fn birth(&mut self, solution: &Family, meta: &Family, child: &Parameters) {
        assert_eq!(solution.indices(), &meta.indices()[..2]);
        self.pending.push((*solution[0].genome(), *child));
    }

    fn scored(&mut self, children: &[Individual<u64, Parameters>]) {
        assert_eq!(children.len(), 13);
        assert_eq!(children.len(), self.pending.len());
        for (child, (lead, p)) in children.iter().zip(self.pending.drain(..)) {
            assert_eq!(child.controls(), &p);
            assert_eq!(*child.genome(), lead ^ p.splits as u64);
            assert_eq!(child.fitness(), *child.genome() as f64);
        }
        self.batches += 1;
    }
}

fn draw(meta: &Family, _: &Parameters, p: &mut Parameters, rng: &mut Rng) {
    *p = *meta[0].controls();
    p.splits = rng.random_range(0..64);
}

fn toggle(g: &mut u64, p: &Parameters, _: &mut Rng) {
    *g ^= p.splits as u64;
}

#[test]
fn observation_and_reservation_preserve_the_seeded_trajectory() {
    let calls = Cell::new(0);
    let make = || {
        let mut config = plan(4);
        config.offspring = 13;
        config.controls.parameter_parents = 4;
        Engine::new(73, 0..4u64, config, |g| {
            calls.set(calls.get() + 1);
            *g as f64
        })
    };
    let mut baseline = make();
    let mut watched = make();
    let mut reserved = make();
    reserved.reserve(128, 32);
    assert_eq!(calls.get(), 12);
    let mut plain = Mainline::new(2, draw, clone_first, toggle);
    let mut observed = Mainline::new(2, draw, clone_first, toggle).observe(Audit::default());
    for batch in 1..=5 {
        let stats = baseline.step(&mut plain).unwrap();
        assert_eq!(watched.step(&mut observed), Ok(stats));
        assert_eq!(reserved.step(&mut plain), Ok(stats));
        assert_eq!(observed.observer.batches, batch);
        assert_eq!(watched.population(), baseline.population());
        assert_eq!(reserved.population(), baseline.population());
        assert_eq!(calls.get(), 3 * (4 + 13 * batch));
    }
}

#[test]
fn offspring_only_shortfall_fails_before_reproduction() {
    let mut config = plan(2);
    config.offspring = 1;
    let mut engine = Engine::new(1, [0u64], config, |_| 0.0);
    let before = engine.stats();
    let mut ops = Mainline::new(1, draw, clone_first, toggle).observe(Audit::default());
    assert_eq!(engine.step(&mut ops), Err(PlanError::NotEnoughOffspring));
    assert_eq!(engine.stats(), before);
    assert!(ops.observer.pending.is_empty());
}
