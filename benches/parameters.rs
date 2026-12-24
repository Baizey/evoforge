//! `cargo bench --bench parameters`: time births, excluding founder setup.
#[path = "../examples/support/controls.rs"]
mod controls;
use evoforge::{
    Engine, Lifecycle, Plan, Rng, RngExt,
    operators::global,
    parameters::{Aggregate::Mean, Mainline, Parameters, Space, Trace, multipoint},
};
use rand::SeedableRng;
use std::{hint::black_box, time::Instant};

type Genome = [u64; 4];
const MU: usize = 512;
const LAMBDA: usize = 1024;
const BATCHES: usize = 256;
const SEED: u64 = 1;

fn benchmark<L: Lifecycle<Genome, Parameters>>(
    name: &str,
    initial: &[Genome],
    plan: &Plan<Parameters>,
    make_ops: impl Fn() -> L,
    trace_space: Option<&Space>,
) {
    // Even the warm-up gets its own engine: never time a pre-evolved population.
    let run = || {
        let mut engine = Engine::new(SEED, initial.iter().copied(), plan.clone(), |g| {
            g.iter().map(|word| word.count_ones()).sum::<u32>() as f64
        });
        let mut ops = make_ops();
        let mut trace = trace_space.map(Trace::new);
        let start = Instant::now();
        for _ in 0..BATCHES {
            engine.step(&mut ops).unwrap();
            if let Some(trace) = &mut trace {
                black_box(trace.measure(engine.population()));
            }
        }
        let elapsed = start.elapsed();
        black_box(engine.population());
        assert_eq!(engine.stats().evaluations, (MU + BATCHES * LAMBDA) as u64);
        elapsed
    };
    run();
    let mut samples = [(); 7].map(|_| run());
    samples.sort_unstable();
    let median = samples[samples.len() / 2].as_secs_f64();
    let rate = (BATCHES * LAMBDA) as f64 / median;
    println!(
        "{name}: {:.2} M offspring/s, {:.1} ns/offspring",
        rate / 1e6,
        1e9 / rate
    );
}

fn main() {
    let mut rng = Rng::seed_from_u64(!SEED);
    let initial: Vec<Genome> = (0..MU).map(|_| rng.random()).collect();
    let space = controls::space(256, false);
    let plan = Plan {
        survivors: MU,
        offspring: LAMBDA,
        parents: controls::MAX_PARENTS,
        controls: space.seed(controls::cold()),
    };
    println!("OneMax 256, μ={MU}, λ={LAMBDA}, {BATCHES} batches, median of 7 restarts");
    let cold = || Mainline::new(3, space.inherit(Mean), multipoint, space.packed());
    let frozen = || Mainline::new(3, global, multipoint, space.packed());
    let shared = || Mainline::new(3, space.shared(Mean), multipoint, space.packed());
    benchmark("cold", &initial, &plan, cold, None);
    benchmark("frozen", &initial, &plan, frozen, None);
    benchmark("shared", &initial, &plan, shared, None);
    benchmark("cold + trace/batch", &initial, &plan, cold, Some(&space));
}
