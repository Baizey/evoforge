//! Matched searches with no parent carry-over. Optional CSV goes to stdout.
#[path = "support/controls.rs"]
mod controls;
#[path = "support/hiff.rs"]
mod hiff;
use controls::{MAX_PARENTS, cold, space};

use evoforge::{
    Parents, Plan, Rng, RngExt,
    experiment::{Experiment, Trial, summarize},
    operators::global,
    parameters::{self, Aggregate, Parameters, Snapshot, Trace},
};
use rand::SeedableRng;
use std::{
    io::{self, Write},
    num::NonZeroU64,
};

const WORDS: usize = 4;
const BITS: usize = 64 * WORDS;
const MU: usize = 512;
type Genome = [u64; WORDS];

fn population(seed: u64) -> Vec<Genome> {
    let mut rng = Rng::seed_from_u64(!seed);
    (0..MU).map(|_| rng.random()).collect()
}

fn write_trace(
    csv: &mut impl Write,
    name: &str,
    pin_bias: bool,
    trial: &Trial<Snapshot>,
) -> io::Result<()> {
    for sample in &trial.samples {
        let stats = sample.stats;
        let delta_best = stats.current_best - stats.previous_best;
        let delta_mean = stats.current_mean.unwrap() - stats.previous_mean.unwrap();
        for (metric, d) in sample.metrics.rows() {
            writeln!(
                csv,
                "{name},{},{},{},{},{metric},{},{},{},{},{},{},{delta_best},{delta_mean},{},{pin_bias}",
                trial.outcome.seed,
                stats.generation,
                stats.evaluations,
                sample.population,
                d.min,
                d.p10,
                d.median,
                d.mean,
                d.p90,
                d.max,
                stats.best_ever
            )?;
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1).peekable();
    let pin_bias = args.next_if(|arg| arg == "--pin-bias").is_some();
    let seeds = args
        .next()
        .as_deref()
        .unwrap_or("16")
        .parse::<NonZeroU64>()?
        .get();
    let budget = args.next().as_deref().unwrap_or("262656").parse()?;
    let sample_every = args
        .next()
        .map(|arg| arg.parse::<NonZeroU64>())
        .transpose()?;
    if args.next().is_some() {
        return Err("usage: hiff [--pin-bias] [seeds [budget [csv_interval]]]".into());
    }
    let mut csv = io::BufWriter::new(io::stdout().lock());
    if sample_every.is_some() {
        writeln!(
            csv,
            "run,seed,generation,evaluations,population,metric,min,p10,median,mean,p90,max,delta_best,delta_mean,record,pin_bias"
        )?;
    }
    let experiment = Experiment {
        target: hiff::optimum(BITS),
        budget,
        sample_every,
    };
    #[derive(Clone, Copy)]
    enum Treatment {
        Fixed,
        Resampled,
        Shared,
        Mainline,
    }
    use Treatment::*;
    let space = space(BITS, pin_bias);
    for (name, treatment) in [
        ("fixed", Fixed),
        ("resampled", Resampled),
        ("shared", Shared),
        ("evolving", Mainline),
    ] {
        let plan = Plan {
            survivors: MU,
            offspring: 2 * MU,
            parents: MAX_PARENTS,
            controls: space.seed(cold()),
        };
        let mut trace = Trace::new(&space);
        let trials = experiment.run(
            0..seeds,
            population,
            plan,
            |g: &Genome| hiff::score(g),
            || {
                let mut inherit = space.inherit(Aggregate::Mean);
                let mut shared = space.shared(Aggregate::Mean);
                let mut reset = space.resample();
                let transmit = move |p: &Parents<Genome, Parameters>,
                                     plan: &Parameters,
                                     out: &mut Parameters,
                                     rng: &mut Rng| {
                    match treatment {
                        Fixed => global(p, plan, out, rng),
                        Resampled => reset(p, plan, out, rng),
                        Shared => shared(p, plan, out, rng),
                        Mainline => inherit(p, plan, out, rng),
                    }
                };
                parameters::Mainline::new(3, transmit, parameters::multipoint, space.packed())
            },
            |population, _| trace.measure(population),
        );
        let mut outcomes = Vec::new();
        for trial in trials {
            let trial = trial?;
            outcomes.push(trial.outcome);
            if sample_every.is_some() {
                write_trace(&mut csv, name, pin_bias, &trial)?;
            }
        }
        let summary = summarize(&outcomes);
        let average = |get: fn(&evoforge::Stats) -> f64| {
            outcomes.iter().map(|o| get(&o.stats)).sum::<f64>() / seeds as f64
        };
        let current = average(|s| s.current_best);
        let mean = average(|s| s.current_mean.unwrap());
        let record = average(|s| s.best_ever);
        eprintln!(
            "{name}: {}/{seeds} solved; mean of terminal population means {mean:.1}, live maxima {current:.1}, records {record:.1}/{}",
            summary.successes, experiment.target
        );
    }
    csv.flush()?;
    Ok(())
}
