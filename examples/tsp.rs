use evoforge::{Engine, Operators, Parents, Plan, Rng, RngExt, operators::*};
use rand::{SeedableRng, seq::SliceRandom};
use std::array;

const N: usize = 32;
type Tour = [usize; N];

// Keep a prefix, then visit the remaining cities in the other parent's order.
fn ordered(parents: &Parents<Tour, Rates>, rates: &Rates, child: &mut Tour, rng: &mut Rng) {
    if parents.count() == 1 || !rng.random_bool(rates.crossover) {
        clone_first(parents, rates, child, rng);
        return;
    }
    let cut = rng.random_range(1..N);
    let mut seen = [false; N];
    child[..cut].copy_from_slice(&parents[0].genome()[..cut]);
    for &city in &child[..cut] {
        seen[city] = true;
    }
    let remaining = parents[1].genome().iter().filter(|&&city| !seen[city]);
    for (slot, &city) in child[cut..].iter_mut().zip(remaining) {
        *slot = city;
    }
}

fn main() -> Result<(), evoforge::PlanError> {
    let mut rng = Rng::seed_from_u64(101);
    let cities: [(f64, f64); N] = array::from_fn(|_| rng.random());
    let distances: [[f64; N]; N] = cities.map(|(x, y)| cities.map(|(u, v)| (x - u).hypot(y - v)));
    let initial = (0..64).map(|_| {
        let mut tour: Tour = array::from_fn(|i| i);
        tour.shuffle(&mut rng);
        tour
    });
    let plan = Plan {
        survivors: 64,
        offspring: 128,
        parents: 2,
        controls: Rates {
            mutation: 0.6,
            tournament: 3,
            crossover: 0.85,
        },
    };
    // The engine maximizes, so score the negative closed-tour length.
    let mut engine = Engine::new(35, initial, plan, |tour| {
        -(0..N)
            .map(|i| distances[tour[i]][tour[(i + 1) % N]])
            .sum::<f64>()
    });
    let mut ops = Operators {
        select: tournament,
        inherit: global,
        breed: ordered,
        mutate: swap,
        survive: offspring_only,
        adapt: fixed,
    };
    while engine.stats().stagnant < 100 && engine.stats().generation < 2000 {
        engine.step(&mut ops)?;
    }
    println!(
        "Tour length {:.4} after {} evaluations: {:?}",
        -engine.stats().best_ever,
        engine.stats().evaluations,
        engine.best_ever().genome()
    );
    Ok(())
}

#[test]
fn breeding_and_mutation_preserve_permutations() {
    let plan = Plan {
        survivors: 16,
        offspring: 16,
        parents: 2,
        controls: Rates {
            mutation: 1.0,
            tournament: 1,
            crossover: 1.0,
        },
    };
    let sorted: Tour = array::from_fn(|i| i);
    let mut engine = Engine::new(42, [sorted; 16], plan, |_| 0.0);
    let mut ops = Operators {
        select: tournament,
        inherit: global,
        breed: ordered,
        mutate: swap,
        survive: offspring_only,
        adapt: fixed,
    };
    for _ in 0..50 {
        engine.step(&mut ops).unwrap();
        for individual in engine.population() {
            let mut tour = *individual.genome();
            tour.sort_unstable();
            assert_eq!(tour, sorted);
        }
    }
}
