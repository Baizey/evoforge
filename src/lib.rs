#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod engine;
pub mod experiment;
pub mod operators;
pub mod parameters;

pub use engine::*;
pub use rand::{RngExt, rngs::SmallRng as Rng};
