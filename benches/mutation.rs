use evoforge::{Rng, operators::*};
use rand::SeedableRng;
use std::{hint::black_box, time::Instant};

fn benchmark(label: &str, count: usize, mut run: impl FnMut(usize, &mut Rng)) {
    let mut rng = Rng::seed_from_u64(42);
    for i in 0..1000 {
        run(i, &mut rng);
    }
    let mut samples = [0.0; 7];
    for sample in &mut samples {
        let start = Instant::now();
        for i in 0..count {
            run(i, &mut rng);
        }
        *sample = start.elapsed().as_secs_f64() * 1e9 / count as f64;
    }
    samples.sort_unstable_by(f64::total_cmp);
    println!("{label}: {:.2} ns/child", samples[3]);
}

fn main() {
    let mut rates = Rates {
        mutation: 1.0 / 64.0,
        tournament: 2,
        crossover: 0.0,
    };
    let mut bits = 0;
    let dist = HeavyTail::new(64, 1.5);
    for (label, moving) in [
        ("64-bit heavy tail, x=1", false),
        ("64-bit heavy tail, moving x", true),
    ] {
        benchmark(label, 500_000, |i, rng| {
            let x = if moving { 1 + i % 32 } else { 1 };
            rates.mutation = dist.rate(x, rng);
            flip_bits(&mut bits, &rates, rng);
            black_box(bits);
        });
    }
    let large = HeavyTail::new(65_536, 1.5);
    let mut words = [0u64; 1024];
    for (name, sparse) in [
        ("65536-bit whole-word scan", false),
        ("65536-bit hybrid", true),
    ] {
        // Use the identical strength series even when flip kernels consume different draws.
        let mut strengths = Rng::seed_from_u64(318);
        benchmark(name, 10_000, |_, rng| {
            rates.mutation = large.rate(1, &mut strengths);
            if sparse {
                flip_words(&mut words, &rates, rng);
            } else {
                for word in &mut words {
                    flip_bits(word, &rates, rng);
                }
            }
            black_box(&words);
        });
    }
    benchmark(
        "65536-bit strength draw only, moving x",
        500_000,
        |i, rng| {
            black_box(large.sample(1 + i % 32768, rng));
        },
    );
}
