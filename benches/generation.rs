use evoforge::{Engine, Operators, Plan, Rng, RngExt, operators::*};
use rand::SeedableRng;
use std::{hint::black_box, time::Instant};

fn benchmark(parents: usize, mutation: f64) {
    let mut rng = Rng::seed_from_u64(12);
    let plan = Plan {
        survivors: 64,
        offspring: 256,
        parents,
        controls: Rates {
            mutation,
            tournament: 3,
            crossover: 1.0,
        },
    };
    let initial = (0..plan.survivors).map(|_| rng.random::<u64>());
    let mut engine = Engine::new(1, initial, plan, |g| g.count_ones() as f64);
    let mut ops = Operators {
        select: tournament,
        inherit: global,
        breed: uniform_bits,
        mutate: flip_bits,
        survive: elitist,
        adapt: fixed,
    };
    for _ in 0..50 {
        engine.step(&mut ops).unwrap();
    }
    let mut samples = [0.0; 7];
    for sample in &mut samples {
        let before = engine.stats().evaluations;
        let start = Instant::now();
        for _ in 0..1000 {
            engine.step(&mut ops).unwrap();
        }
        let elapsed = start.elapsed().as_secs_f64();
        black_box(engine.population());
        *sample = (engine.stats().evaluations - before) as f64 / elapsed;
    }
    samples.sort_unstable_by(f64::total_cmp);
    println!(
        "{parents} parent(s), p={mutation:.6}: {:.2} M offspring/s, {:.1} ns/offspring",
        samples[3] / 1e6,
        1e9 / samples[3]
    );
}

fn evaluations_to_target() {
    use evoforge::experiment::{Experiment, summarize};
    let experiment = Experiment {
        target: 64.0,
        budget: 64_016,
        sample_every: None,
    };
    let plan = Plan {
        survivors: 16,
        offspring: 64,
        parents: 2,
        controls: Rates {
            mutation: 1.0 / 64.0,
            tournament: 3,
            crossover: 0.8,
        },
    };
    let trials: Vec<_> = experiment
        .run(
            0..51,
            |_| vec![0u64; 16],
            plan,
            |g| g.count_ones() as f64,
            || Operators {
                select: tournament,
                inherit: global,
                breed: uniform_bits,
                mutate: flip_bits,
                survive: elitist,
                adapt: fixed,
            },
            |_, _| (),
        )
        .map(|trial| trial.unwrap().outcome)
        .collect();
    let result = summarize(&trials);
    assert_eq!(result.successes, result.trials);
    println!(
        "OneMax from zero, 51 seeds: median {} evaluations to optimum",
        result.median_evaluations.unwrap()
    );
}

fn main() {
    benchmark(1, 0.0);
    benchmark(1, 1.0 / 64.0);
    benchmark(2, 1.0 / 64.0);
    benchmark(3, 1.0 / 64.0);
    benchmark(2, 0.15);
    evaluations_to_target();
}
