use super::{Parameters, donor};
use crate::{Parents, Rng, RngExt};

/// A packed genome with all bits active, least-significant bit of word zero first.
pub trait Packed {
    fn words(&self) -> &[u64];
    fn words_mut(&mut self) -> &mut [u64];
}

impl Packed for u64 {
    fn words(&self) -> &[u64] {
        std::slice::from_ref(self)
    }

    fn words_mut(&mut self) -> &mut [u64] {
        std::slice::from_mut(self)
    }
}

impl<const N: usize> Packed for [u64; N] {
    fn words(&self) -> &[u64] {
        self
    }

    fn words_mut(&mut self) -> &mut [u64] {
        self
    }
}

impl Packed for Vec<u64> {
    fn words(&self) -> &[u64] {
        self
    }

    fn words_mut(&mut self) -> &mut [u64] {
        self
    }
}

/// Cross equal-length packed genomes at uniformly sampled interior boundaries.
/// One parent or zero splits copies the first parent. Otherwise choose a donor
/// for the first bit and switch to a different donor with probability `switch`
/// at each split. With no bias, splitting at every bit and setting `switch` to
/// (m - 1) / m for m parents gives independent uniform donors.
pub fn multipoint<G: Packed>(
    parents: &Parents<G, Parameters>,
    controls: &Parameters,
    child: &mut G,
    rng: &mut Rng,
) {
    let words = child.words_mut();
    if parents.count() == 1 || controls.splits == 0 || words.is_empty() {
        words.copy_from_slice(parents[0].genome().words());
        return;
    }

    let last = words.len().checked_mul(64).expect("packed genome too long") - 1;
    let splits = controls.splits.min(last);
    let bias = controls.donor_bias;
    let m = parents.count() as f64;
    let independent = controls.switch == (m - 1.0) / m || controls.switch == 1.0 - 1.0 / m;
    if splits == last && independent && bias == 0.0 {
        for (i, word) in words.iter_mut().enumerate() {
            *word = crate::operators::uniform_word(
                parents.count(),
                |j| parents[j].genome().words()[i],
                rng,
            );
        }
        return;
    }

    let mut current = donor(parents, bias, None, rng);
    let mut source = parents[current].genome().words();
    if controls.switch == 0.0 {
        words.copy_from_slice(source);
        return;
    }

    // Use the recycled child as a bitset, then consume each word's boundaries
    // before overwriting it. A mark at bit i starts a new segment at bit i.
    mark_splits(words, last, splits, rng);
    for (i, word) in words.iter_mut().enumerate() {
        let mut cuts = *word;
        let mut bits = source[i];
        while cuts != 0 {
            let mask = u64::MAX << cuts.trailing_zeros();
            cuts &= cuts - 1;
            if rng.random_bool(controls.switch) {
                current = donor(parents, bias, Some(current), rng);
                source = parents[current].genome().words();
                bits = (bits & !mask) | (source[i] & mask);
            }
        }
        *word = bits;
    }
}

/// Multipoint crossover on slices of whole genes, e.g. real coordinates.
/// All genomes must have the same length. This does not preserve permutations.
/// Reuses a boundary bitset rather than allocating a vector of segments per birth.
pub fn multipoint_slice<T: Copy, G: AsRef<[T]> + AsMut<[T]>>(
    length: usize,
) -> impl FnMut(&Parents<G, Parameters>, &Parameters, &mut G, &mut Rng) {
    let mut marks = vec![0; length.div_ceil(64)];
    move |parents, p, child, rng| {
        let out = child.as_mut();
        assert_eq!(out.len(), length);
        if parents.count() == 1 || p.splits == 0 || length < 2 {
            out.copy_from_slice(parents[0].genome().as_ref());
            return;
        }
        let mut current = donor(parents, p.donor_bias, None, rng);
        let mut start = 0;
        if p.switch != 0.0 {
            mark_splits(&mut marks, length - 1, p.splits.min(length - 1), rng);
            for (i, &word) in marks.iter().enumerate() {
                let mut cuts = word;
                while cuts != 0 {
                    let end = 64 * i + cuts.trailing_zeros() as usize;
                    cuts &= cuts - 1;
                    if rng.random_bool(p.switch) {
                        out[start..end]
                            .copy_from_slice(&parents[current].genome().as_ref()[start..end]);
                        current = donor(parents, p.donor_bias, Some(current), rng);
                        start = end;
                    }
                }
            }
        }
        out[start..].copy_from_slice(&parents[current].genome().as_ref()[start..]);
    }
}

fn mark_splits(words: &mut [u64], last: usize, splits: usize, rng: &mut Rng) {
    // Floyd's sampling algorithm on 1..=last. For dense splits, sample the
    // complement instead. In either case a changed bit means already drawn.
    let draws = splits.min(last - splits);
    let initial = if draws == splits { 0 } else { u64::MAX };
    words.fill(initial);
    words[0] &= !1;
    words[last / 64] &= u64::MAX >> (63 - last % 64);
    for end in last - draws + 1..=last {
        let bit = rng.random_range(1..=end);
        let taken = (words[bit / 64] ^ initial) & (1 << (bit % 64)) != 0;
        let bit = if taken { end } else { bit };
        words[bit / 64] ^= 1 << (bit % 64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Engine, Plan};
    use rand::SeedableRng;

    fn engine<G: Clone, const N: usize>(
        genomes: [G; N],
    ) -> Engine<G, Parameters, impl Fn(&G) -> f64> {
        let plan = Plan {
            survivors: N,
            offspring: 1,
            parents: N,
            controls: Parameters::default(),
        };
        Engine::new(0, genomes, plan, |_| 0.0)
    }

    fn controls(splits: usize, switch: f64) -> Parameters {
        Parameters {
            splits,
            switch,
            ..Parameters::default()
        }
    }

    #[test]
    fn cloning_overwrites_recycled_words_in_draw_order() {
        let engine = engine([vec![1, 2], vec![3, 4]]);
        let mut rng = Rng::seed_from_u64(7);
        let mut child = vec![0; 2];
        let both = Parents::new(engine.population(), &[1, 0]);
        multipoint(&both, &controls(0, 1.0), &mut child, &mut rng);
        assert_eq!(child, [3, 4]);
        let one = Parents::new(engine.population(), &[0]);
        multipoint(&one, &controls(127, 1.0), &mut child, &mut rng);
        assert_eq!(child, [1, 2]);

        let mut seen = [false; 2];
        for _ in 0..64 {
            multipoint(&both, &controls(127, 0.0), &mut child, &mut rng);
            match child.as_slice() {
                [3, 4] => seen[0] = true,
                [1, 2] => seen[1] = true,
                _ => panic!("switched donors with switch = 0"),
            }
        }
        assert_eq!(seen, [true; 2]);
    }

    #[test]
    fn splits_are_distinct_and_include_word_boundaries() {
        let engine = engine([[0u64; 2], [u64::MAX; 2]]);
        let parents = Parents::new(engine.population(), &[0, 1]);
        let mut rng = Rng::seed_from_u64(13);
        let mut child = [0; 2];
        let mut seen = 0u128;
        for splits in [1, 2, 63, 64, 126, 127, usize::MAX] {
            let trials = if splits == 1 { 4096 } else { 64 };
            for _ in 0..trials {
                multipoint(&parents, &controls(splits, 1.0), &mut child, &mut rng);
                let bits = u128::from(child[0]) | (u128::from(child[1]) << 64);
                let changes = (bits ^ (bits >> 1)) & (u128::MAX >> 1);
                assert_eq!(changes.count_ones() as usize, splits.min(127));
                if splits == 1 {
                    seen |= changes;
                }
            }
        }
        assert_eq!(seen, u128::MAX >> 1);
    }

    #[test]
    fn whole_gene_splits_mask_padding_and_reuse_the_bitset() {
        let mut rng = Rng::seed_from_u64(700);
        for n in [0usize, 1, 2, 31, 32, 63, 64, 65, 103, 128, 129] {
            let engine = engine([vec![0u8; n], vec![1; n]]);
            let parents = Parents::new(engine.population(), &[0, 1]);
            let mut cross = multipoint_slice(n);
            let mut child = vec![2; n];
            for k in [n, n / 2, 1, 0, usize::MAX] {
                cross(&parents, &controls(k, 1.0), &mut child, &mut rng);
                assert!(child.iter().all(|&x| x <= 1));
                assert_eq!(
                    child.windows(2).filter(|x| x[0] != x[1]).count(),
                    k.min(n.saturating_sub(1))
                );
            }
        }
    }

    #[test]
    fn full_splitting_can_draw_independent_uniform_donors() {
        let mut rng = Rng::seed_from_u64(42);
        for indices in [&[0, 1][..], &[0, 1, 2][..]] {
            let p = 1.0 / indices.len() as f64;
            let controls = controls(63, 1.0 - p);
            for &source in indices {
                let mut genomes = [0; 3];
                genomes[source] = u64::MAX;
                let engine = engine(genomes);
                let parents = Parents::new(engine.population(), indices);
                let mut ones = 0;
                let mut pairs = 0;
                let mut child = 0;
                for _ in 0..2048 {
                    multipoint(&parents, &controls, &mut child, &mut rng);
                    ones += child.count_ones();
                    pairs += (child & (child >> 1)).count_ones();
                }
                assert!((ones as f64 / (2048.0 * 64.0) - p).abs() < 0.01);
                assert!((pairs as f64 / (2048.0 * 63.0) - p * p).abs() < 0.01);
            }
        }
    }
}
