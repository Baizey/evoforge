// The last two Hamming weights before the optimum are worse than the plateau.
pub fn jump3(bits: &u64) -> f64 {
    let ones = bits.count_ones();
    match ones {
        62 | 63 => (64 - ones) as f64,
        _ => (ones + 3) as f64,
    }
}
