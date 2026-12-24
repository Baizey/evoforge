//! Shared cold-start fixture, not a learned recommendation.
use evoforge::parameters::{Parameters, Space};

pub const MAX_PARENTS: usize = 6;
const BETAS: [f64; 4] = [1.1, 1.5, 2.0, 3.0];

pub fn cold() -> Parameters {
    Parameters {
        parents: 2,
        tournament: 3,
        splits: 4,
        switch: 0.8,
        strength: 1.0,
        tail: 0.1,
        shape: 1,
        independent: 0.2,
        parameter_rate: 0.12,
        parameter_step: 0.15,
        ..Parameters::default()
    }
}

pub fn space(size: usize, pin_bias: bool) -> Space {
    // Neutral initialization is different from disabling variation.
    let (low_bias, high_bias) = if pin_bias { (0.0, 0.0) } else { (-1.0, 1.0) };
    let low = Parameters {
        parents: 1,
        parameter_parents: 1,
        tournament: 1,
        splits: 0,
        switch: 0.0,
        strength: 0.0,
        donor_bias: low_bias,
        parameter_bias: low_bias,
        parameter_step: 0.0,
        ..Parameters::default()
    };
    let high = Parameters {
        parents: MAX_PARENTS,
        parameter_parents: MAX_PARENTS,
        tournament: 8,
        splits: 32.min(size - 1),
        switch: 1.0,
        strength: 8.0,
        donor_bias: high_bias,
        parameter_bias: high_bias,
        tail: 1.0,
        shape: BETAS.len() - 1,
        independent: 1.0,
        blend: 1.0,
        parameter_rate: 0.5,
        parameter_step: 0.5,
    };
    Space::new(size, &BETAS, low, high)
}
