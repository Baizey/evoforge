use evoforge::{
    Engine, Individual, Operators, Parents, Plan, Rng,
    experiment::{Experiment, Initial},
    operators::{fixed, offspring_only},
    parameters::{self, Aggregate, Parameters, Space},
};
use rand::SeedableRng;
use std::num::NonZeroU64;

fn bounds() -> (Parameters, Parameters) {
    (
        Parameters {
            parents: 1,
            parameter_parents: 1,
            tournament: 1,
            splits: 0,
            switch: 0.0,
            strength: 0.0,
            donor_bias: -1.0,
            parameter_bias: -1.0,
            parameter_step: 0.0,
            ..Parameters::default()
        },
        Parameters {
            parents: 6,
            parameter_parents: 6,
            tournament: 9,
            splits: 63,
            switch: 1.0,
            strength: 32.0,
            tail: 1.0,
            shape: 1,
            donor_bias: 1.0,
            independent: 1.0,
            blend: 1.0,
            parameter_bias: 1.0,
            parameter_rate: 1.0,
            parameter_step: 1.0,
        },
    )
}

// Draw the specified family in order. All winners are children; their scores
// cannot alter the sample. This isolates inheritance from selection pressure.
fn children(family: &[Parameters], aggregate: Aggregate) -> Vec<Parameters> {
    let (min, max) = bounds();
    let space = Space::new(64, &[1.5, 2.0], min, max);
    let plan = Plan {
        parents: family.len(),
        survivors: 256,
        offspring: 256,
        controls: Parameters::default(),
    };
    let initial = family
        .iter()
        .copied()
        .enumerate()
        .map(|(i, p)| (i as u64, p));
    let mut engine = Engine::with_controls(12, initial, plan, |g| *g as f64);
    let mut ops = Operators {
        select: |_: &[Individual<u64, Parameters>],
                 selected: &[usize],
                 _: &Parameters,
                 _: &mut Rng| Some(selected.len()),
        inherit: space.inherit(aggregate),
        breed: parameters::multipoint,
        mutate: space.packed(),
        survive: offspring_only,
        adapt: fixed,
    };
    engine.step(&mut ops).unwrap();
    engine.population().iter().map(|i| *i.controls()).collect()
}

#[test]
fn aggregation_and_blending_are_distinct_from_donor_choice() {
    let family = [1.0, 3.0, 12.0].map(|strength| Parameters {
        strength,
        blend: 1.0,
        ..Parameters::default()
    });
    for (mode, expected) in [
        (Aggregate::Mean, 16.0 / 3.0),
        (Aggregate::Geometric, 36f64.cbrt()),
        (Aggregate::Median, 3.0),
    ] {
        assert!(
            children(&family, mode)
                .iter()
                .all(|p| (p.strength - expected).abs() < 1e-10)
        );
    }
    let even = children(&family[1..], Aggregate::Median);
    assert!(even.iter().all(|p| p.strength == 7.5));
    let mut mixed = family;
    mixed[0].blend = 0.5;
    mixed[0].parameter_bias = 1.0;
    assert!(
        children(&mixed, Aggregate::Median)
            .iter()
            .all(|p| p.strength == 7.5)
    );
}

#[test]
fn integer_midpoints_round_up_and_a_sole_locked_donor_cannot_restart() {
    let one = Parameters {
        parents: 1,
        blend: 1.0,
        ..Parameters::default()
    };
    for aggregate in [Aggregate::Mean, Aggregate::Median] {
        let brood = children(&[one, Parameters::default()], aggregate);
        assert!(brood.iter().all(|p| p.parents == 2));
    }
    for (rate, step) in [(0.0, 0.5), (0.5, 0.0)] {
        let locked = Parameters {
            parameter_parents: 1,
            parameter_rate: rate,
            parameter_step: step,
            ..one
        };
        assert!(
            children(&[locked], Aggregate::Mean)
                .iter()
                .all(|p| *p == locked)
        );
    }
}

#[test]
fn linked_donors_preserve_combinations_independent_draws_recombine_them() {
    let a = Parameters::default();
    let b = Parameters {
        strength: 8.0,
        splits: 32,
        ..a
    };
    let coupled = children(&[a, b], Aggregate::Mean);
    assert!(coupled.iter().all(|p| p == &a || p == &b));
    assert!(coupled.contains(&a) && coupled.contains(&b));
    let unlinked = children(
        &[
            Parameters {
                independent: 1.0,
                ..a
            },
            b,
        ],
        Aggregate::Mean,
    );
    assert!(unlinked.iter().any(|p| p.strength == 8.0 && p.splits == 1));
    assert!(unlinked.iter().any(|p| p.strength == 1.0 && p.splits == 32));
}

#[test]
fn the_lead_governs_transmission_not_the_chosen_donor_or_child() {
    let first = Parameters {
        parameter_bias: 1.0,
        ..Parameters::default()
    };
    let second = Parameters {
        parameter_bias: -1.0,
        parameter_rate: 1.0,
        strength: 9.0,
        ..first
    };
    assert!(
        children(&[first, second], Aggregate::Mean)
            .iter()
            .all(|p| *p == second)
    );
    let negative = Parameters {
        parameter_bias: -1.0,
        ..first
    };
    assert!(
        children(&[negative, second], Aggregate::Mean)
            .iter()
            .all(|p| *p == negative)
    );
}

#[test]
fn meta_parameters_can_vary_but_bounds_are_never_crossed() {
    let lead = Parameters {
        parameter_rate: 1.0,
        parameter_step: 1.0,
        ..Parameters::default()
    };
    let varied = children(&[lead], Aggregate::Mean);
    assert!(varied.iter().any(
        |p| p.parameter_rate != lead.parameter_rate && p.parameter_step != lead.parameter_step
    ));
    assert!(varied.iter().any(|p| p.parents > 2 && p.splits > 1));
    for p in varied {
        assert!((1..=6).contains(&p.parents) && p.splits <= 63 && p.shape <= 1);
        assert!((0.0..=32.0).contains(&p.strength));
        assert!((-1.0..=1.0).contains(&p.parameter_bias));
        assert!((0.0..=1.0).contains(&p.parameter_step));
    }
}

#[test]
fn heterogeneous_families_stop_at_their_own_arity_or_the_cap() {
    let plan = Plan {
        survivors: 100,
        offspring: 100,
        parents: 3,
        controls: Parameters::default(),
    };
    let exp = Experiment {
        target: 10.0,
        budget: 102,
        sample_every: NonZeroU64::new(1),
    };
    let mut tests = exp.run(
        [13],
        |_| {
            Initial::Individuals(vec![
                (
                    0u64,
                    Parameters {
                        parents: 1,
                        ..Parameters::default()
                    },
                ),
                (
                    0u64,
                    Parameters {
                        parents: 6,
                        ..Parameters::default()
                    },
                ),
            ])
        },
        plan,
        |g| *g as f64,
        || {
            parameters::Mainline::new(
                3,
                evoforge::operators::global,
                |p: &Parents<u64, Parameters>, _: &Parameters, child: &mut u64, _: &mut Rng| {
                    assert_eq!(p.count(), p[0].controls().parents.min(3));
                    *child = p.count() as u64;
                },
                |_: &mut u64, _: &Parameters, _: &mut Rng| {},
            )
        },
        |pop, _| pop.iter().filter(|i| *i.genome() == 1).count(),
    );
    let trial = tests.next().unwrap().unwrap();
    let sample = &trial.samples[1];
    assert!((1..100).contains(&sample.metrics));
    assert_eq!(sample.stats.previous_best, 0.0);
    assert_eq!(sample.stats.current_best, 3.0);
    assert_eq!(sample.stats.previous_mean, Some(0.0));
    assert_eq!(
        sample.stats.current_mean,
        Some((300 - 2 * sample.metrics) as f64 / 100.0)
    );
}

#[test]
fn trace_summarizes_the_live_population_and_decodes_exponents() {
    let (lo, hi) = bounds();
    let space = Space::new(64, &[1.1, 2.5], lo, hi);
    let mut trace = parameters::Trace::new(&space);
    let plan = Plan {
        survivors: 2,
        offspring: 2,
        parents: 2,
        controls: Parameters::default(),
    };
    let initial = [
        (
            9u64,
            Parameters {
                shape: 1,
                strength: 4.0,
                ..plan.controls
            },
        ),
        (1, plan.controls),
    ];
    let engine = Engine::with_controls(42, initial, plan, |g| *g as f64);
    let snapshot = trace.measure(engine.population());
    assert_eq!(snapshot.rows().count(), 16);
    assert_eq!(snapshot.fitness.min, 1.0);
    assert_eq!(snapshot.fitness.max, 9.0);
    assert_eq!(snapshot.fitness.median, 5.0);
    assert_eq!(snapshot.fitness.mean, 5.0);
    assert_eq!(snapshot.fitness.p10, 1.8);
    assert_eq!(snapshot.fitness.p90, 8.2);
    assert_eq!(snapshot.beta.mean, 1.8);
    assert_eq!(snapshot.strength.mean, 2.5);
    assert_eq!(*engine.population()[0].genome(), 9);
    assert_eq!(trace.measure(&engine.population()[..1]).fitness.median, 9.0);
}

#[test]
fn signed_loci_use_arithmetic_even_with_nonnegative_bounds() {
    let (mut lo, hi) = bounds();
    lo.donor_bias = 0.0;
    let space = Space::new(64, &[1.1, 2.5], lo, hi);
    let shared = Parameters {
        strength: 5.0,
        blend: 1.0,
        ..Parameters::default()
    };
    let plan = Plan {
        survivors: 2,
        offspring: 2,
        parents: 2,
        controls: shared,
    };
    let initial = [
        (0u64, shared),
        (
            1,
            Parameters {
                donor_bias: 1.0,
                strength: 0.0,
                ..shared
            },
        ),
    ];
    let engine = Engine::with_controls(1, initial, plan, |g| *g as f64);
    let parents = Parents::new(engine.population(), &[0, 1]);
    let mut child = shared;
    let mut rng = Rng::seed_from_u64(42);
    space.inherit(Aggregate::Geometric)(&parents, &shared, &mut child, &mut rng);
    assert_eq!(child.donor_bias, 0.5);
    assert_eq!(child.strength, 0.0);
    space.resample()(&parents, &shared, &mut child, &mut rng);
    assert_eq!(child, shared);
}

#[test]
#[should_panic(expected = "shape exceeds beta table")]
fn reject_out_of_bank_mutations_at_setup() {
    let (lo, hi) = bounds();
    Space::new(64, &[1.5], lo, hi);
}

#[test]
fn variation_in_expressed_strength_does_not_replace_the_center() {
    let (min, max) = bounds();
    let bank = Space::new(64, &[1.1, 5.0], min, max);
    let mut rng = Rng::seed_from_u64(91);
    let mut p = Parameters {
        strength: 2.5,
        ..Parameters::default()
    };
    assert_eq!(bank.probability(&p, &mut rng), 2.5 / 64.0);
    p.tail = 1.0;
    let mut counts = [0; 2];
    for (shape, count) in counts.iter_mut().enumerate() {
        p.shape = shape;
        for _ in 0..5000 {
            *count += usize::from(bank.probability(&p, &mut rng) == 3.0 / 64.0);
        }
    }
    assert!(counts[1] > counts[0] * 2);
    assert_eq!(p.strength, 2.5);
}
