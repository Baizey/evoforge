use evoforge::{Engine, Individual, Operators, Parents, Plan, PlanError, Rng, Stats, operators::*};

fn plan() -> Plan<Rates> {
    Plan {
        survivors: 2,
        offspring: 6,
        parents: 2,
        controls: Rates {
            mutation: 0.125,
            tournament: 2,
            crossover: 1.0,
        },
    }
}

fn onemax(bits: &u64) -> f64 {
    bits.count_ones() as f64
}

#[test]
fn custom_genome_and_controls_change_between_generations() {
    #[derive(Debug, Clone, PartialEq)]
    struct Genome(Vec<u8>);
    #[derive(Debug, Clone)]
    struct Settings {
        step: u8,
    }

    let plan = Plan {
        survivors: 1,
        offspring: 1,
        parents: 3,
        controls: Settings { step: 1 },
    };
    let initial = (1..=3).map(|i| (Genome(vec![i]), Settings { step: i }));
    let mut engine =
        Engine::with_controls(19, initial, plan, |g| g.0.iter().map(|&x| x as f64).sum());
    let mut ops = Operators {
        select: |_: &[Individual<Genome, Settings>], drawn: &[usize], _: &Settings, _: &mut Rng| {
            Some(drawn.len())
        },
        inherit: |p: &Parents<Genome, Settings>, k: &Settings, out: &mut Settings, _: &mut Rng| {
            out.step = p.iter().map(|i| i.controls().step).sum::<u8>() + k.step;
        },
        breed: |p: &Parents<Genome, Settings>, _: &Settings, out: &mut Genome, _: &mut Rng| {
            out.0.clear();
            for i in p.iter() {
                out.0.extend_from_slice(&i.genome().0);
            }
        },
        mutate: |g: &mut Genome, k: &Settings, _: &mut Rng| g.0.push(k.step),
        survive: offspring_only,
        adapt: |_: &Stats, _: &[Individual<Genome, Settings>], plan: &mut Plan<Settings>| {
            plan.parents = 1;
            plan.survivors = 4;
            plan.offspring = 4;
            plan.controls.step += 1;
        },
    };
    let stats = engine.step(&mut ops).unwrap();
    assert_eq!(stats.evaluations, 4);
    assert_eq!(engine.population().len(), 1);
    assert_eq!(engine.best_ever().genome().0, [1, 2, 3, 7]);
    engine.step(&mut ops).unwrap();
    assert_eq!(engine.population().len(), 4);
    for child in engine.population() {
        assert_eq!(child.genome().0, [1, 2, 3, 7, 9]);
        assert_eq!(child.controls().step, 9);
    }
}

#[test]
fn invalid_plans_fail_before_sampling_or_evaluation() {
    let mut engine = Engine::new(1, [1, 2], plan(), onemax);
    let mut ops = Operators {
        select: tournament,
        inherit: global,
        breed: uniform_bits,
        mutate: flip_bits,
        survive: elitist,
        adapt: fixed,
    };
    let before = engine.stats();
    for (parents, offspring, survivors, error) in [
        (0, 3, 1, PlanError::NoParents),
        (2, 0, 2, PlanError::NoOffspring),
        (1, 2, 0, PlanError::InvalidSurvivors),
        (1, 2, 5, PlanError::InvalidSurvivors),
        (1, usize::MAX, 1, PlanError::PopulationOverflow),
        (1, usize::MAX / 2, 1, PlanError::PopulationOverflow),
        (usize::MAX, 1, 1, PlanError::PopulationOverflow),
    ] {
        engine.plan = Plan {
            survivors,
            offspring,
            parents,
            ..plan()
        };
        assert_eq!(engine.step(&mut ops), Err(error));
        assert_eq!(engine.stats(), before);
    }
    engine.plan = plan();
    let mut clean = Engine::new(1, [1, 2], plan(), onemax);
    engine.step(&mut ops).unwrap();
    clean.step(&mut ops).unwrap();
    assert_eq!(engine.population(), clean.population());
}

#[test]
fn non_elitist_replacement_distinguishes_progress_and_record() {
    let mut config = plan();
    config.controls.mutation = 1.0;
    let mut engine = Engine::new(0, [u64::MAX; 2], config, onemax);
    let mut ops = Operators {
        select: tournament,
        inherit: global,
        breed: clone_first,
        mutate: flip_bits,
        survive: offspring_only,
        adapt: fixed,
    };
    let first = engine.step(&mut ops).unwrap();
    assert_eq!(first.current_best, 0.0);
    assert_eq!(first.best_ever, 64.0);
    assert!(!first.improved);
    let second = engine.step(&mut ops).unwrap();
    assert!(second.improved);
    assert_eq!(second.stagnant, 2);
    assert_eq!(second.evaluations, 14);
    assert_eq!(*engine.best_ever().genome(), u64::MAX);
}

#[test]
fn one_fifth_retains_fractional_growth_and_respects_bounds() {
    let engine = Engine::new(0, [0], plan(), onemax);
    let mut stats = engine.stats();
    let mut adjust = one_fifth(2.0, 1, 4);
    let mut config = plan();
    config.offspring = 1;
    for _ in 0..4 {
        adjust(&stats, engine.population(), &mut config);
    }
    assert_eq!(config.offspring, 2);
    for _ in 0..20 {
        adjust(&stats, engine.population(), &mut config);
    }
    assert_eq!(config.offspring, 4);
    stats.improved = true;
    for _ in 0..4 {
        adjust(&stats, engine.population(), &mut config);
    }
    assert_eq!(config.offspring, 1);
}

#[test]
fn seeded_trajectories_match_including_parallel_scoring_when_enabled() {
    let mut a = Engine::new(32, [0, 1], plan(), onemax);
    let b = Engine::new(32, [0, 1], plan(), onemax);
    #[cfg(feature = "parallel")]
    let b = b.parallel();
    let mut b = b;
    let operators = || Operators {
        select: tournament,
        inherit: heritable_rate(2.0, 0.01, 0.3),
        breed: uniform_bits,
        mutate: flip_bits,
        survive: elitist,
        adapt: one_fifth(1.5, 2, 32),
    };
    let (mut left, mut right) = (operators(), operators());
    for _ in 0..40 {
        assert_eq!(a.step(&mut left), b.step(&mut right));
        assert_eq!(a.population(), b.population());
        assert_eq!(a.plan, b.plan);
        assert_eq!(a.best_ever(), b.best_ever());
        assert_eq!(a.stats().current_best, a.stats().best_ever);
        for item in a.population() {
            assert_eq!(item.fitness(), onemax(item.genome()));
            assert!((0.01..=0.3).contains(&item.controls().mutation));
        }
    }
}

#[test]
#[should_panic(expected = "fitness must not be NaN")]
fn nan_cannot_enter_survivor_ordering() {
    Engine::new(42, [1], plan(), |_| f64::NAN);
}
