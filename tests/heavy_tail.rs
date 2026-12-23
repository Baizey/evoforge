use evoforge::{Engine, Operators, Plan, Rng, operators::*};
use rand::SeedableRng;

fn rates(mutation: f64) -> Rates {
    Rates {
        mutation,
        tournament: 1,
        crossover: 0.0,
    }
}

#[test]
fn moving_center_matches_normalized_weights_including_edges() {
    let mut rng = Rng::seed_from_u64(834);
    for (n, beta) in [(2, 1.5), (11, 0.5), (64, 1.5), (65, 2.5)] {
        let dist = HeavyTail::new(n, beta);
        let max = n / 2;
        let mut counts = vec![vec![0; max]; max];
        let trials = 40_000;
        for _ in 0..trials {
            for (i, row) in counts.iter_mut().enumerate() {
                row[dist.sample(i + 1, &mut rng) - 1] += 1;
            }
        }
        for (i, row) in counts.iter().enumerate() {
            let weight = |j| (1.0 + i.abs_diff(j) as f64).powf(-beta);
            let norm = (0..max).map(weight).sum::<f64>();
            for (j, &count) in row.iter().enumerate() {
                let p = weight(j) / norm;
                let expected = p * trials as f64;
                let tolerance = 6.0 * (expected * (1.0 - p)).sqrt() + 2.0;
                assert!(
                    (count as f64 - expected).abs() <= tolerance,
                    "n={n} center={} k={}",
                    i + 1,
                    j + 1
                );
            }
        }
    }
}

#[test]
fn packed_mutation_is_binomial_not_exactly_k_or_with_replacement() {
    const N: usize = 4096;
    let mut rng = Rng::seed_from_u64(555);
    for k in [1, 4, 63, 64, 128, 2048] {
        let mut words = [0; N / 64];
        let p = k as f64 / N as f64;
        let mut total = 0.0;
        let mut squared = 0.0;
        let mut first_word = 0.0;
        let mut last_word = 0.0;
        let trials = 10_000;
        for _ in 0..trials {
            words.fill(0);
            flip_words(&mut words, &rates(p), &mut rng);
            let flips = words.iter().map(|w| w.count_ones()).sum::<u32>() as f64;
            total += flips;
            squared += (flips - k as f64).powi(2);
            first_word += words[0].count_ones() as f64;
            last_word += words[words.len() - 1].count_ones() as f64;
        }
        let variance = k as f64 * (1.0 - p);
        let count = trials as f64;
        assert!((total / count - k as f64).abs() < 6.0 * (variance / count).sqrt());
        assert!((squared / count / variance - 1.0).abs() < 0.1);
        for edge in [first_word, last_word] {
            assert!((edge - 64.0 * count * p).abs() < 6.0 * (64.0 * count * p * (1.0 - p)).sqrt());
        }
    }
}

#[test]
fn offspring_keep_the_draw_as_their_own_strategy() {
    let plan = Plan {
        survivors: 64,
        offspring: 64,
        parents: 1,
        controls: rates(1.0 / 64.0),
    };
    let mut engine = Engine::new(1, [0u64; 64], plan, |_| 0.0);
    let mut seen_non_initial = false;
    let mut ops = Operators {
        select: tournament,
        inherit: heavy_tail_rate(64, 1.5, |parents, _| {
            let x = (parents[0].controls().mutation * 64.0) as usize;
            seen_non_initial |= x != 1;
            x
        }),
        breed: clone_first,
        mutate: flip_bits,
        survive: offspring_only,
        adapt: fixed,
    };
    for _ in 0..3 {
        engine.step(&mut ops).unwrap();
        for item in engine.population() {
            let k = item.controls().mutation * 64.0;
            assert!((1.0..=32.0).contains(&k) && k.fract() == 0.0);
        }
    }
    drop(ops);
    assert!(seen_non_initial);
}

#[test]
#[should_panic(expected = "mutation center")]
fn rejects_zero_center() {
    HeavyTail::new(64, 1.5).sample(0, &mut Rng::seed_from_u64(1));
}
