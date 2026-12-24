use evoforge::{Engine, Operators, Plan, operators::*};

#[test]
fn steady_state_reuses_genomes_and_parent_storage() {
    let plan = Plan {
        survivors: 16,
        offspring: 32,
        parents: 3,
        controls: Rates {
            mutation: 0.8,
            tournament: 2,
            crossover: 0.0,
        },
    };
    let mut engine = Engine::new(4, vec![vec![3u8, 2, 1, 0]; 16], plan, |g| g[0] as f64);
    let mut ops = Operators {
        select: tournament,
        inherit: global,
        breed: clone_first,
        mutate: swap,
        survive: elitist,
        adapt: fixed,
    };
    engine.step(&mut ops).unwrap();
    let info = allocation_counter::measure(|| {
        for generation in 0..100 {
            engine.plan.survivors = if generation % 2 == 0 { 4 } else { 16 };
            engine.plan.parents = 1 + generation % 3;
            engine.step(&mut ops).unwrap();
        }
    });
    assert_eq!(info.count_total, 0);
}

#[test]
fn warmed_self_adaptation_and_observation_reuse_storage() {
    use evoforge::parameters::{self, Aggregate, Mainline, Parameters, Space, Trace};
    let min = Parameters {
        parents: 1,
        parameter_parents: 1,
        splits: 0,
        strength: 0.0,
        switch: 0.0,
        parameter_step: 0.0,
        ..Parameters::default()
    };
    let max = Parameters {
        parents: 5,
        parameter_parents: 5,
        splits: 127,
        strength: 8.0,
        tail: 1.0,
        shape: 1,
        independent: 1.0,
        blend: 1.0,
        parameter_rate: 1.0,
        parameter_step: 1.0,
        ..Parameters::default()
    };
    let space = Space::new(128, &[1.5, 2.0], min, max);
    let plan = Plan {
        survivors: 16,
        offspring: 32,
        parents: 5,
        controls: space.seed(max),
    };
    let mut engine = Engine::new(42, [[0u64; 2]; 16], plan, |g| g[0].count_ones() as f64);
    let mut trace = Trace::new(&space);
    let mut ops = Mainline::new(
        3,
        space.inherit(Aggregate::Median),
        parameters::multipoint,
        space.packed(),
    );
    engine.step(&mut ops).unwrap();
    trace.measure(engine.population());
    let info = allocation_counter::measure(|| {
        for _ in 0..100 {
            engine.step(&mut ops).unwrap();
            std::hint::black_box(trace.measure(engine.population()));
        }
    });
    assert_eq!(info.count_total, 0);
}

#[test]
fn moving_heavy_tail_and_packed_flips_allocate_only_at_setup() {
    use rand::SeedableRng;
    let mut rng = evoforge::Rng::seed_from_u64(31);
    let mut genome = [0u64; 64];
    let mut rates = Rates {
        mutation: 0.0,
        tournament: 1,
        crossover: 0.0,
    };
    let tail = HeavyTail::new(4096, 1.5);
    let info = allocation_counter::measure(|| {
        for x in 1..=2048 {
            rates.mutation = tail.rate(x, &mut rng);
            flip_words(&mut genome, &rates, &mut rng);
        }
        std::hint::black_box(&genome);
    });
    assert_eq!(info.count_total, 0);
}
