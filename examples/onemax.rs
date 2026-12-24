use evoforge::{Engine, Operators, Plan, Rng, RngExt, operators::*};
use rand::SeedableRng;

fn main() -> Result<(), evoforge::PlanError> {
    let mut rng = Rng::seed_from_u64(17);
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
    let initial = (0..plan.survivors).map(|_| rng.random::<u64>());
    let mut engine = Engine::new(42, initial, plan, |bits| bits.count_ones() as f64);
    let mut ops = Operators {
        select: tournament,
        inherit: global,
        breed: uniform_bits,
        mutate: flip_bits,
        survive: offspring_only,
        adapt: fixed,
    };
    while engine.stats().best_ever < 64.0 && engine.stats().generation < 1000 {
        engine.step(&mut ops)?;
    }
    println!("OneMax: {:?}", engine.stats());
    Ok(())
}
