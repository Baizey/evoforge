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
