mod support;

use evoforge::{
    Individual, Operators, Parents, Plan, Rng, RngExt, Stats,
    experiment::{Experiment, ExperimentError, Trial, summarize},
    operators::*,
};
use rand::{SeedableRng, seq::SliceRandom};
use std::{
    env,
    error::Error,
    io::{self, Write},
    num::NonZeroU64,
};

const MU: usize = 8;

fn initialize(seed: u64) -> Vec<u64> {
    // Distinct from the engine's stream. All treatments start with the same genomes.
    let mut rng = Rng::seed_from_u64(!seed);
    (0..MU).map(|_| rng.random()).collect()
}

struct Metrics {
    diversity: f64,
    mean_rate: f64,
    next_lambda: usize,
}

fn measure(population: &[Individual<u64, Rates>], next: &Plan<Rates>) -> Metrics {
    let mut distance = 0u64;
    let mut sum = 0.0;
    for (i, a) in population.iter().enumerate() {
        sum += a.controls().mutation;
        for b in &population[..i] {
            distance += (a.genome() ^ b.genome()).count_ones() as u64;
        }
    }
    let n = population.len();
    let pairs = n * (n - 1) / 2;
    Metrics {
        diversity: distance as f64 / (64 * pairs.max(1)) as f64,
        mean_rate: sum / n as f64,
        next_lambda: next.offspring,
    }
}

// Equal-fitness survival on a plateau must not depend on parent/offspring order.
fn unbiased_elitist(
    pool: &mut [Individual<u64, Rates>],
    old: usize,
    plan: &Plan<Rates>,
    rng: &mut Rng,
) {
    pool.shuffle(rng);
    elitist(pool, old, plan, rng);
}

#[derive(Default)]
struct Endpoint {
    count: usize,
    diversity: f64,
    mutation: f64,
}

impl Endpoint {
    fn add(&mut self, metrics: &Metrics) {
        self.count += 1;
        self.diversity += metrics.diversity;
        self.mutation += metrics.mean_rate;
    }

    fn means(&self) -> String {
        if self.count == 0 {
            return "-".into();
        }
        format!(
            "{:.4}/{:.4}",
            self.diversity / self.count as f64,
            self.mutation / self.count as f64
        )
    }
}

fn display(value: Option<f64>) -> String {
    value.map_or_else(|| "-".into(), |x| format!("{x:.1}"))
}

fn trials(
    experiment: Experiment,
    runs: u64,
    fitness: fn(&u64) -> f64,
    adaptive: bool,
    inherited: bool,
) -> impl Iterator<Item = Result<Trial<Metrics>, ExperimentError>> {
    let plan = Plan {
        survivors: MU,
        offspring: 16,
        parents: 1,
        controls: Rates {
            mutation: 1.0 / 64.0,
            tournament: 2,
            crossover: 0.0,
        },
    };
    experiment.run(
        0..runs,
        initialize,
        plan,
        fitness,
        move || {
            let mut adjust = one_fifth(2.0, 8, 256);
            let mut inherit = heritable_rate(1.5, 0.5 / 64.0, 6.0 / 64.0);
            Operators {
                select: tournament,
                inherit: move |p: &Parents<u64, Rates>,
                               base: &Rates,
                               out: &mut Rates,
                               rng: &mut Rng| {
                    if inherited {
                        inherit(p, base, out, rng);
                    } else {
                        global(p, base, out, rng);
                    }
                },
                breed: clone_first,
                mutate: flip_bits,
                survive: unbiased_elitist,
                adapt: move |stats: &Stats, next: &mut Plan<Rates>| {
                    if adaptive {
                        adjust(stats, next);
                    }
                },
            }
        },
        measure,
    )
}

fn write_trace(
    csv: &mut impl Write,
    problem: &str,
    name: &str,
    trial: &Trial<Metrics>,
) -> io::Result<()> {
    let outcome = trial.outcome;
    for sample in &trial.samples {
        let s = sample.stats;
        let metrics = &sample.metrics;
        let terminal = s.generation == outcome.stats.generation;
        writeln!(
            csv,
            "{problem},{name},{},{},{},{},{},{},{},{},{},{terminal},{}",
            outcome.seed,
            s.generation,
            s.evaluations,
            s.current_best,
            s.best_ever,
            sample.population,
            metrics.next_lambda,
            metrics.mean_rate,
            metrics.diversity,
            terminal && outcome.reached
        )?;
    }

    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let runs = args
        .next()
        .as_deref()
        .unwrap_or("200")
        .parse::<NonZeroU64>()?
        .get();
    let budget = args.next().as_deref().unwrap_or("100000").parse()?;
    let interval = args.next().map(|x| x.parse::<NonZeroU64>()).transpose()?;
    if args.next().is_some() {
        return Err("usage: compare [seeds [budget [csv_interval]]]".into());
    }
    let mut csv = io::BufWriter::new(io::stdout().lock());
    if interval.is_some() {
        writeln!(
            csv,
            "problem,treatment,seed,generation,evaluations,current_best,best_ever,population,next_lambda,mean_mutation,diversity,terminal,reached"
        )?;
    }
    eprintln!("Seeds: 0..{runs}, budget: {budget} evaluations per run");
    eprintln!("Terminal means: diversity/mutation, split by outcome");
    eprintln!(
        "{:<8} {:<12} {:>7} {:>12} {:>13} {:>15} {:>15}",
        "problem",
        "treatment",
        "solved",
        "median hit",
        "evals/success",
        "solved end",
        "unsolved end"
    );
    for (problem, target, fitness) in [
        (
            "OneMax",
            64.0,
            (|g: &u64| g.count_ones() as f64) as fn(&u64) -> f64,
        ),
        ("Jump3", 67.0, support::jump3),
    ] {
        // Without CSV, only the endpoints are needed for the summary.
        let experiment = Experiment {
            target,
            budget,
            sample_every: interval.or(Some(NonZeroU64::MAX)),
        };
        for (name, adaptive, inherited) in [
            ("fixed", false, false),
            ("adaptive", true, false),
            ("heritable", false, true),
            ("both", true, true),
        ] {
            let mut outcomes = Vec::new();
            let mut solved = Endpoint::default();
            let mut unsolved = Endpoint::default();
            for trial in trials(experiment, runs, fitness, adaptive, inherited) {
                let trial = trial?;
                let outcome = trial.outcome;
                outcomes.push(outcome);
                let group = if outcome.reached {
                    &mut solved
                } else {
                    &mut unsolved
                };
                group.add(&trial.samples.last().unwrap().metrics);
                if interval.is_some() {
                    write_trace(&mut csv, problem, name, &trial)?;
                }
            }
            let summary = summarize(&outcomes);
            eprintln!(
                "{problem:<8} {name:<12} {:>7} {:>12} {:>13} {:>15} {:>15}",
                summary.successes,
                display(summary.median_evaluations),
                display(summary.evaluations_per_success),
                solved.means(),
                unsolved.means()
            );
        }
    }
    csv.flush()?;
    Ok(())
}

#[test]
fn equal_starts_and_terminal_csv_for_budget_exhaustion() {
    let experiment = Experiment {
        target: 67.0,
        budget: MU as u64,
        sample_every: NonZeroU64::new(1),
    };
    let mut fixed = trials(experiment, 2, support::jump3, false, false);
    for paired in trials(experiment, 2, support::jump3, true, true) {
        let baseline = fixed.next().unwrap().unwrap();
        let paired = paired.unwrap();
        assert_eq!(paired.outcome, baseline.outcome);
        assert_eq!(
            paired.samples[0].metrics.diversity,
            baseline.samples[0].metrics.diversity
        );
        let mut csv = Vec::new();
        write_trace(&mut csv, "Jump3", "both", &paired).unwrap();
        let line = String::from_utf8(csv).unwrap();
        assert_eq!(line.lines().count(), 1);
        assert!(line.ends_with(",true,false\n"));
    }
}
