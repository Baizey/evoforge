use super::{Parameters, Space};
use crate::Individual;

/// Distribution among current survivors, not accumulated over time. Percentiles
/// interpolate linearly between adjacent order statistics at q * (n - 1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Distribution {
    pub min: f64,
    pub p10: f64,
    pub median: f64,
    pub mean: f64,
    pub p90: f64,
    pub max: f64,
}

macro_rules! snapshot {
    ($($field:ident),*) => {
        /// Fitness, every locus in the transmission schema and the actual
        /// exponent corresponding to each individual's shape index.
        #[derive(Debug, Clone, PartialEq)]
        pub struct Snapshot {
            pub fitness: Distribution,
            $(pub $field: Distribution,)*
            pub beta: Distribution,
        }
        impl Snapshot {
            pub fn rows(&self) -> impl Iterator<Item=(&'static str, Distribution)> {
                [("fitness", self.fitness), $((stringify!($field), self.$field),)* ("beta", self.beta)].into_iter()
            }
        }
        impl Trace<'_> {
            pub fn measure<G>(&mut self, population: &[Individual<G, Parameters>]) -> Snapshot {
                assert!(!population.is_empty());
                let tails = &self.space.tails;
                Snapshot {
                    fitness: self.summarize(population.iter().map(Individual::fitness)),
                    $($field: self.summarize(population.iter().map(|i| i.controls().$field as f64)),)*
                    beta: self.summarize(population.iter().map(|i| tails[i.controls().shape].0)),
                }
            }
        }
    };
}
fields!(snapshot);

/// Opt-in observer. Uses a single reusable column of scratch space, never
/// reorders the population and consumes no random numbers. Call at sample time.
pub struct Trace<'a> {
    space: &'a Space,
    scratch: Vec<f64>,
}

impl<'a> Trace<'a> {
    pub fn new(space: &'a Space) -> Self {
        Self {
            space,
            scratch: Vec::new(),
        }
    }

    fn summarize(&mut self, values: impl Iterator<Item = f64>) -> Distribution {
        let column = &mut self.scratch;
        column.clear();
        column.extend(values);
        let mean = column.iter().sum::<f64>() / column.len() as f64;
        column.sort_unstable_by(f64::total_cmp);
        let last = column.len() - 1;
        let quantile = |q: f64| {
            let index = q * last as f64;
            let a = column[index.floor() as usize];
            let b = column[index.ceil() as usize];
            if a == b {
                a
            } else {
                a * (1.0 - index.fract()) + b * index.fract()
            }
        };
        Distribution {
            min: column[0],
            p10: quantile(0.1),
            median: quantile(0.5),
            mean,
            p90: quantile(0.9),
            max: column[last],
        }
    }
}
