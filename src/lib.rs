#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod engine;
pub mod operators;

pub use engine::*;
pub use rand::{RngExt, rngs::SmallRng as Rng};
