/// Hierarchical If and Only If on a nonempty power-of-two number of words.
/// Bits are ordered least significant first within each word.
pub fn score(words: &[u64]) -> f64 {
    assert!(words.len().is_power_of_two());
    let mut total = words.len() * 64; // Every single bit scores one.
    let mut run = 0;
    for (i, &word) in words.iter().enumerate() {
        total += within_word(word);

        // Only a run of identical, homogeneous words can score above 64 bits.
        if word != 0 && word != u64::MAX {
            run = 0;
            continue;
        }
        if run > 0 && word == words[i - 1] {
            run += 1;
        } else {
            run = 1;
        }
        let mut width = 2;
        while width <= run && (i + 1).is_multiple_of(width) {
            total += width * 64;
            width *= 2;
        }
    }
    total as f64
}

fn within_word(word: u64) -> usize {
    // Each flag marks the start of an all-zero or all-one block. Merge two
    // adjacent halves, then count only starts aligned to the new block size.
    let mut zeros = !word;
    let mut ones = word;
    let mut total = 0;
    for (half, starts) in [
        (1, 0x5555_5555_5555_5555),
        (2, 0x1111_1111_1111_1111),
        (4, 0x0101_0101_0101_0101),
        (8, 0x0001_0001_0001_0001),
        (16, 0x0000_0001_0000_0001),
        (32, 1),
    ] {
        zeros &= zeros >> half;
        ones &= ones >> half;
        total += ((zeros | ones) & starts).count_ones() as usize * (2 * half);
    }
    total
}

/// Maximum HIFF score: every bit contributes once per hierarchy level.
pub fn optimum(n_bits: usize) -> f64 {
    assert!(n_bits.is_power_of_two());
    n_bits as f64 * f64::from(n_bits.ilog2() + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng, rngs::SmallRng};

    fn reference(words: &[u64]) -> f64 {
        let bits: Vec<_> = words
            .iter()
            .flat_map(|&word| (0..64).map(move |bit| (word >> bit) & 1))
            .collect();
        let mut total = 0;
        let mut width = 1;
        while width <= bits.len() {
            for block in bits.chunks_exact(width) {
                if block.iter().all(|&bit| bit == block[0]) {
                    total += width;
                }
            }
            width *= 2;
        }
        total as f64
    }

    #[test]
    fn homogeneous_genomes_reach_the_optimum() {
        for count in [1, 2, 4, 8, 16, 32] {
            let best = optimum(64 * count);
            assert_eq!(score(&vec![0; count]), best);
            assert_eq!(score(&vec![u64::MAX; count]), best);
        }
        assert_eq!(optimum(64), 448.0);
        assert_eq!(score(&[0xaaaa_aaaa_aaaa_aaaa]), 64.0);
    }

    #[test]
    fn matches_reference_and_is_complement_invariant() {
        let mut rng = SmallRng::seed_from_u64(42);
        for count in [1, 2, 4, 8, 16, 32] {
            for _ in 0..100 {
                // Include pure words often enough to exercise multiword blocks.
                let mut words: Vec<u64> = (0..count)
                    .map(|_| match rng.random_range(0..3) {
                        0 => 0,
                        1 => u64::MAX,
                        _ => rng.random(),
                    })
                    .collect();
                let expected = reference(&words);
                assert_eq!(score(&words), expected);
                for word in &mut words {
                    *word = !*word;
                }
                assert_eq!(score(&words), expected);
            }
        }
    }
}
