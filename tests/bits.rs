use evoforge::{Engine, Individual, Operators, Plan, Rng, operators::*};
use rand::SeedableRng;

fn rates(p: f64) -> Rates {
    Rates {
        mutation: p,
        tournament: 1,
        crossover: 1.0,
    }
}

#[test]
fn independent_flip_rates_cover_sparse_dense_and_boundary_cases() {
    let mut rng = Rng::seed_from_u64(42);
    for p in (0..=64).map(|k| k as f64 / 64.0).chain([0.15, 0.83]) {
        let mut flips = 0;
        let mut adjacent = 0;
        for _ in 0..20_000 {
            let mut word = 0;
            flip_bits(&mut word, &rates(p), &mut rng);
            if p == 0.0 {
                assert_eq!(word, 0);
            }
            if p == 1.0 {
                assert_eq!(word, u64::MAX);
            }
            flips += word.count_ones();
            adjacent += (word & word.rotate_left(1)).count_ones();
        }
        let trials = 20_000.0 * 64.0;
        assert!((flips as f64 / trials - p).abs() < 0.003);
        assert!((adjacent as f64 / trials - p * p).abs() < 0.003);
    }
}

#[test]
fn uniform_crossover_uses_all_donors_without_bias() {
    for n in 1..=6 {
        for source in 0..n {
            let plan = Plan {
                survivors: 2048,
                offspring: 2048,
                parents: n,
                controls: rates(0.0),
            };
            let initial = (0..n).map(|i| if i == source { u64::MAX } else { 0 });
            let mut engine = Engine::new(7, initial, plan, |_| 0.0);
            let mut ops = Operators {
                select: |_: &[Individual<u64, Rates>], drawn: &[usize], _: &Rates, _: &mut Rng| {
                    Some(drawn.len())
                },
                inherit: global,
                breed: uniform_bits,
                mutate: flip_bits,
                survive: offspring_only,
                adapt: fixed,
            };
            engine.step(&mut ops).unwrap();
            let ones: u32 = engine
                .population()
                .iter()
                .map(|i| i.genome().count_ones())
                .sum();
            let fraction = ones as f64 / (2048.0 * 64.0);
            assert!((fraction - 1.0 / n as f64).abs() < 0.006);
        }
    }
}
