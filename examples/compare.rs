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

fn homogeneous(_: u64) -> Vec<u64> {
    // Jump(64, 3)'s local optimum. All genomes and initial strategies agree.
    vec![u64::MAX >> 3; MU]
}

#[derive(Clone, Copy)]
enum Mutation {
    Fixed,
    Heritable,
    Heavy,
    InheritedHeavy,
}

struct Metrics {
    diversity: f64,
    mean_rate: f64,
    strength_sd: f64,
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
    let mean_rate = sum / n as f64;
    let variance = population
        .iter()
        .map(|i| (i.controls().mutation - mean_rate).powi(2))
        .sum::<f64>()
        / n as f64;
    Metrics {
        strength_sd: variance.sqrt() * 64.0,
        diversity: distance as f64 / (64 * pairs.max(1)) as f64,
        mean_rate,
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
    strength_sd: f64,
}

impl Endpoint {
    fn add(&mut self, metrics: &Metrics) {
        self.count += 1;
        self.diversity += metrics.diversity;
        self.mutation += metrics.mean_rate;
        self.strength_sd += metrics.strength_sd;
    }

    fn means(&self) -> String {
        if self.count == 0 {
            return "-".into();
        }
        format!(
            "{:.4}/{:.4}/{:.3}",
            self.diversity / self.count as f64,
            self.mutation / self.count as f64,
            self.strength_sd / self.count as f64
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
    initial: fn(u64) -> Vec<u64>,
    adaptive: bool,
    mutation: Mutation,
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
        initial,
        plan,
        fitness,
        move || {
            let mut adjust = one_fifth(2.0, 8, 256);
            let mut inherit = heritable_rate(1.5, 0.5 / 64.0, 6.0 / 64.0);
            let mut heavy =
                matches!(mutation, Mutation::Heavy | Mutation::InheritedHeavy).then(|| {
                    heavy_tail_rate(64, 1.5, move |parents: &Parents<u64, Rates>, _| {
                        if matches!(mutation, Mutation::InheritedHeavy) {
                            (parents[0].controls().mutation * 64.0) as usize
                        } else {
                            1
                        }
                    })
                });
            Operators {
                select: tournament,
                inherit: move |p: &Parents<u64, Rates>,
                               base: &Rates,
                               out: &mut Rates,
                               rng: &mut Rng| {
                    if let Some(draw) = &mut heavy {
                        draw(p, base, out, rng);
                    } else if matches!(mutation, Mutation::Heritable) {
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
            "{problem},{name},{},{},{},{},{},{},{},{},{},{},{},{terminal},{}",
            outcome.seed,
            s.generation,
            s.evaluations,
            s.current_best,
            s.best_ever,
            sample.population,
            metrics.next_lambda,
            metrics.mean_rate,
            metrics.diversity,
            metrics.strength_sd,
            s.stagnant,
            terminal && outcome.reached
        )?;
    }

    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1).peekable();
    let plateau = args.next_if(|arg| arg == "--plateau").is_some();
    let runs = args
        .next()
        .as_deref()
        .unwrap_or("200")
        .parse::<NonZeroU64>()?
        .get();
    let budget = args.next().as_deref().unwrap_or("100000").parse()?;
    let interval = args.next().map(|x| x.parse::<NonZeroU64>()).transpose()?;
    if args.next().is_some() {
        return Err("usage: compare [--plateau] [seeds [budget [csv_interval]]]".into());
    }
    let mut csv = io::BufWriter::new(io::stdout().lock());
    if interval.is_some() {
        writeln!(
            csv,
            "problem,treatment,seed,generation,evaluations,current_best,best_ever,population,next_lambda,mean_mutation,diversity,strength_sd,stagnant,terminal,reached"
        )?;
    }
    eprintln!("Seeds: 0..{runs}, budget: {budget} evaluations per run");
    eprintln!(
        "Terminal means: genome diversity / mutation probability / SD of n*p, split by outcome"
    );
    eprintln!(
        "{:<8} {:<12} {:>7} {:>12} {:>13} {:>22} {:>22}",
        "problem",
        "treatment",
        "solved",
        "median hit",
        "evals/success",
        "solved end",
        "unsolved end"
    );
    let (initial, first, treatments) = if plateau {
        (
            homogeneous as fn(u64) -> Vec<u64>,
            ("Flat", 1.0, (|_: &u64| 0.0) as fn(&u64) -> f64),
            [
                ("fixed", false, Mutation::Fixed),
                ("heritable", false, Mutation::Heritable),
                ("heavy", false, Mutation::Heavy),
                ("heavy-endo", false, Mutation::InheritedHeavy),
            ],
        )
    } else {
        (
            initialize as fn(u64) -> Vec<u64>,
            (
                "OneMax",
                64.0,
                (|g: &u64| g.count_ones() as f64) as fn(&u64) -> f64,
            ),
            [
                ("fixed", false, Mutation::Fixed),
                ("adaptive", true, Mutation::Fixed),
                ("heritable", false, Mutation::Heritable),
                ("both", true, Mutation::Heritable),
            ],
        )
    };
    for (problem, target, fitness) in [first, ("Jump3", 67.0, support::jump3)] {
        // Without CSV, only the endpoints are needed for the summary.
        let experiment = Experiment {
            target,
            budget,
            sample_every: interval.or(Some(NonZeroU64::MAX)),
        };
        for (name, adaptive, mutation) in treatments {
            let mut outcomes = Vec::new();
            let mut solved = Endpoint::default();
            let mut unsolved = Endpoint::default();
            for trial in trials(experiment, runs, fitness, initial, adaptive, mutation) {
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
                "{problem:<8} {name:<12} {:>7} {:>12} {:>13} {:>22} {:>22}",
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
fn neutral_drift_starts_with_identical_genomes_and_rates() {
    let experiment = Experiment {
        target: 1.0,
        budget: 1032,
        sample_every: NonZeroU64::new(1),
    };
    let trial = trials(
        experiment,
        1,
        |_| 0.0,
        homogeneous,
        false,
        Mutation::InheritedHeavy,
    )
    .next()
    .unwrap()
    .unwrap();
    let initial = &trial.samples[0].metrics;
    assert_eq!(initial.strength_sd, 0.0);
    assert_eq!(initial.diversity, 0.0);
    assert!(
        trial
            .samples
            .iter()
            .all(|s| s.population == MU && s.metrics.next_lambda == 16)
    );
    assert!(trial.samples.iter().any(|s| s.metrics.strength_sd > 0.0));
    assert_eq!(trial.outcome.stats.stagnant, 64);
}

#[test]
fn equal_starts_and_terminal_csv_for_budget_exhaustion() {
    let experiment = Experiment {
        target: 67.0,
        budget: MU as u64,
        sample_every: NonZeroU64::new(1),
    };
    let mut fixed = trials(
        experiment,
        2,
        support::jump3,
        initialize,
        false,
        Mutation::Fixed,
    );
    for paired in trials(
        experiment,
        2,
        support::jump3,
        initialize,
        true,
        Mutation::Heritable,
    ) {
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
