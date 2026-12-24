use evoforge::{Operators, Plan, PlanError, Stats, experiment::*, operators::*};
use std::{cell::Cell, num::NonZeroU64};

fn plan() -> Plan<Rates> {
    Plan {
        survivors: 2,
        offspring: 3,
        parents: 1,
        controls: Rates {
            mutation: 0.0,
            tournament: 1,
            crossover: 0.0,
        },
    }
}

fn study() -> Experiment {
    Experiment {
        target: 1.0,
        budget: 17,
        sample_every: NonZeroU64::new(6),
    }
}

fn growing() -> impl FnMut(&Stats, &[evoforge::Individual<u64, Rates>], &mut Plan<Rates>) {
    let mut batch = 3;
    move |_, _, plan| {
        batch += 1;
        plan.offspring = batch;
    }
}

#[test]
fn full_batches_reset_and_sample_once_per_observed_boundary() {
    let starts = Cell::new(0);
    let mut runs = study().run(
        [4, 4, 5],
        |seed| {
            starts.set(starts.get() + 1);
            vec![u64::from(seed == 5); 2]
        },
        plan(),
        |g| *g as f64,
        || Operators {
            select: tournament,
            inherit: global,
            breed: clone_first,
            mutate: flip_bits,
            survive: elitist,
            adapt: growing(),
        },
        |_, plan| plan.offspring,
    );
    assert_eq!(starts.get(), 0);
    let first = runs.next().unwrap().unwrap();
    assert_eq!(starts.get(), 1);
    assert!(!first.outcome.reached);
    // Costs: 2, 5, 9, 14. The next batch of 6 cannot fit in 17.
    let trace: Vec<_> = first
        .samples
        .iter()
        .map(|s| (s.stats.evaluations, s.metrics))
        .collect();
    assert_eq!(trace, [(2, 3), (9, 5), (14, 6)]);
    assert_eq!(first, runs.next().unwrap().unwrap());
    let hit = runs.next().unwrap().unwrap();
    assert!(hit.outcome.reached);
    assert_eq!(hit.outcome.stats.generation, 0);
    assert_eq!(hit.samples.len(), 1);
    assert_eq!(hit.samples[0].stats.evaluations, 2);
    assert_eq!(hit.attainment(1.0), Some(hit.outcome));
    let censored = hit.attainment(2.0).unwrap();
    assert!(!censored.reached);
    assert_eq!(censored.stats.evaluations, 2);
}

#[test]
fn exact_budget_and_disabled_tracing_do_not_affect_search() {
    let run = |sample_every| {
        Experiment {
            sample_every,
            budget: 9,
            ..study()
        }
        .run(
            [42],
            |_| vec![0u64; 2],
            plan(),
            |g| *g as f64,
            || Operators {
                select: tournament,
                inherit: global,
                breed: clone_first,
                mutate: flip_bits,
                survive: elitist,
                adapt: growing(),
            },
            |_, _| assert!(sample_every.is_some()),
        )
        .next()
        .unwrap()
        .unwrap()
    };
    let off = run(None);
    let dense = run(NonZeroU64::new(1));
    let sparse = run(NonZeroU64::new(100));
    assert_eq!(off.outcome.stats.evaluations, 9);
    assert_eq!(off.outcome, dense.outcome);
    assert_eq!(off.outcome, sparse.outcome);
    assert!(off.samples.is_empty());
    assert_eq!(off.attainment(0.0), None);
    assert_eq!(off.attainment(1.0), None);
    assert_eq!(dense.samples.len(), 3);
    assert_eq!(sparse.samples.len(), 2);
}

#[test]
fn attainment_charges_observed_batches_without_interpolation() {
    let run = |interval| {
        Experiment {
            target: f64::INFINITY,
            budget: 10,
            sample_every: NonZeroU64::new(interval),
        }
        .run(
            [42],
            |_| vec![0u64; 2],
            plan(),
            |g| *g as f64,
            || Operators {
                select: tournament,
                inherit: global,
                breed: clone_first,
                mutate: |g: &mut u64, _: &Rates, _: &mut evoforge::Rng| *g += 1,
                survive: elitist,
                adapt: growing(),
            },
            |_, _| (),
        )
        .next()
        .unwrap()
        .unwrap()
    };
    let dense = run(1);
    let sparse = run(6);
    assert_eq!(dense.attainment(f64::NAN), None);
    assert_eq!(dense.attainment(0.0).unwrap().stats.evaluations, 2);
    let first = dense.attainment(1.0).unwrap();
    assert!(first.reached);
    assert_eq!(first.seed, 42);
    assert_eq!(first.stats.evaluations, 5);
    let last = dense.attainment(2.0).unwrap();
    assert!(last.reached);
    assert_eq!(last.stats.evaluations, 9);
    // Crossing the sampling boundary at 6 is only observed at 9.
    assert_eq!(sparse.attainment(1.0), Some(last));
    // Reaching 3 would require a batch ending at 14, beyond the cap.
    assert_eq!(sparse.attainment(3.0), Some(sparse.outcome));
    assert!(!sparse.outcome.reached);
}

#[test]
fn invalid_initial_size_does_not_spend_evaluations_and_errors_identify_seed() {
    let calls = Cell::new(0);
    let mut bad = plan();
    bad.parents = 0;
    let mut runs = study().run(
        [0, 18, 2],
        |n| vec![0u64; n as usize],
        bad,
        |_| {
            calls.set(calls.get() + 1);
            0.0
        },
        || Operators {
            select: tournament,
            inherit: global,
            breed: clone_first,
            mutate: flip_bits,
            survive: elitist,
            adapt: fixed,
        },
        |_, _| (),
    );
    for seed in [0, 18] {
        assert_eq!(
            runs.next().unwrap(),
            Err(ExperimentError::InvalidPopulation {
                seed,
                size: seed as usize,
                budget: 17,
            })
        );
    }
    assert_eq!(calls.get(), 0);
    assert_eq!(
        runs.next().unwrap(),
        Err(ExperimentError::Step {
            seed: 2,
            error: PlanError::NoParents
        })
    );
    assert_eq!(calls.get(), 2);
}

#[test]
fn successful_median_and_cost_per_success_handle_censoring() {
    let outcomes: Vec<_> = study()
        .run(
            [1, 4, 8],
            |n| vec![u64::from(n < 8); n as usize],
            plan(),
            |g| *g as f64,
            || Operators {
                select: tournament,
                inherit: global,
                breed: clone_first,
                mutate: flip_bits,
                survive: elitist,
                adapt: fixed,
            },
            |_, _| (),
        )
        .map(|trial| trial.unwrap().outcome)
        .collect();
    let summary = summarize(&outcomes);
    assert_eq!(summary.trials, 3);
    assert_eq!(summary.successes, 2);
    assert_eq!(summary.mean_restricted_evaluations, Some(22.0 / 3.0));
    assert_eq!(summary.median_evaluations, Some(2.5));
    assert_eq!(summary.evaluations_per_success, Some(11.0)); // (1 + 4 + 17) / 2
    assert_eq!(
        summarize(&outcomes[2..]).mean_restricted_evaluations,
        Some(17.0)
    );
    assert_eq!(summarize(&[]).mean_restricted_evaluations, None);
    for trials in [&outcomes[2..], &outcomes[3..]] {
        let none = summarize(trials);
        assert_eq!(none.median_evaluations, None);
        assert_eq!(none.evaluations_per_success, None);
    }
}
