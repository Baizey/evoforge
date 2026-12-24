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

#[derive(Clone, Copy)]
struct Sizes {
    mu: usize,
    lambda: usize,
    plus: bool,
}

impl Sizes {
    fn new(mu: usize, lambda: Option<usize>, plus: bool) -> Result<Self, &'static str> {
        let lambda = lambda.unwrap_or_else(|| mu.saturating_mul(2));
        if mu == 0 || lambda == 0 || mu.checked_add(lambda).is_none() {
            return Err(
                "expected positive population and offspring counts with a representable sum",
            );
        }
        if !plus && lambda < mu {
            return Err(
                "offspring-only survival needs lambda >= mu (or explicitly opt into --plus)",
            );
        }
        Ok(Self { mu, lambda, plus })
    }
}

fn initialize(seed: u64, mu: usize) -> Vec<u64> {
    // Distinct from the engine's stream. All treatments start with the same genomes.
    let mut rng = Rng::seed_from_u64(!seed);
    (0..mu).map(|_| rng.random()).collect()
}

fn homogeneous(_: u64, mu: usize) -> Vec<u64> {
    // Jump(64, 3)'s local optimum. All genomes and initial strategies agree.
    vec![u64::MAX >> 3; mu]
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
    // Each bit separates its set carriers from its unset carriers. Their
    // product counts every unordered pair that differs at that bit exactly once.
    let mut ones = [0usize; 64];
    let mut sum = 0.0;
    for item in population {
        sum += item.controls().mutation;
        let word = *item.genome();
        for (bit, count) in ones.iter_mut().enumerate() {
            *count += ((word >> bit) & 1) as usize;
        }
    }
    let n = population.len();
    let distance = ones
        .into_iter()
        .map(|k| k as u128 * (n - k) as u128)
        .sum::<u128>();
    let pairs = n as u128 * (n - 1) as u128 / 2;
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
    initial: fn(u64, usize) -> Vec<u64>,
    sizes: Sizes,
    adaptive: bool,
    mutation: Mutation,
) -> impl Iterator<Item = Result<Trial<Metrics>, ExperimentError>> {
    let plan = Plan {
        survivors: sizes.mu,
        offspring: sizes.lambda,
        parents: 1,
        controls: Rates {
            mutation: 1.0 / 64.0,
            tournament: 2,
            crossover: 0.0,
        },
    };
    experiment.run(
        0..runs,
        move |seed| initial(seed, sizes.mu),
        plan,
        fitness,
        move || {
            let mut adjust = one_fifth(
                2.0,
                (sizes.lambda / 2).max(if sizes.plus { 1 } else { sizes.mu }),
                sizes.lambda.saturating_mul(16),
            );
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
                survive: move |pool: &mut [Individual<u64, Rates>],
                               old: usize,
                               plan: &Plan<Rates>,
                               rng: &mut Rng| {
                    if sizes.plus {
                        unbiased_elitist(pool, old, plan, rng);
                    } else {
                        offspring_only(pool, old, plan, rng);
                    }
                },
                adapt: move |stats: &Stats,
                             survivors: &[Individual<u64, Rates>],
                             next: &mut Plan<Rates>| {
                    if adaptive {
                        adjust(stats, survivors, next);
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
    plus: bool,
    trial: &Trial<Metrics>,
) -> io::Result<()> {
    let outcome = trial.outcome;
    for sample in &trial.samples {
        let s = sample.stats;
        let metrics = &sample.metrics;
        let terminal = s.generation == outcome.stats.generation;
        writeln!(
            csv,
            "{problem},{name},{plus},{},{},{},{},{},{},{},{},{},{},{},{terminal},{}",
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
    let mut plateau = false;
    let mut plus = false;
    let mut mu = None;
    let mut lambda = None;
    while let Some(flag) = args.next_if(|arg| arg.starts_with("--")) {
        match flag.as_str() {
            "--plateau" => plateau = true,
            "--plus" => plus = true,
            "--mu" => mu = Some(args.next().ok_or("missing --mu count")?.parse()?),
            "--lambda" => lambda = Some(args.next().ok_or("missing --lambda count")?.parse()?),
            _ => return Err(format!("unknown argument {flag}").into()),
        }
    }
    let sizes = Sizes::new(mu.unwrap_or(if plateau { 512 } else { 8 }), lambda, plus)?;
    let runs = args
        .next()
        .as_deref()
        .unwrap_or("200")
        .parse::<NonZeroU64>()?
        .get();
    let budget = args.next().as_deref().unwrap_or("100000").parse()?;
    let interval = args.next().map(|x| x.parse::<NonZeroU64>()).transpose()?;
    if args.next().is_some() {
        return Err(
            "usage: compare [--plateau] [--plus] [--mu N] [--lambda N] [seeds [budget [csv_interval]]]"
                .into(),
        );
    }
    if sizes.mu as u64 > budget {
        return Err("initial population exceeds evaluation budget".into());
    }
    let mut csv = io::BufWriter::new(io::stdout().lock());
    if interval.is_some() {
        writeln!(
            csv,
            "problem,treatment,plus,seed,generation,evaluations,current_best,best_ever,population,next_lambda,mean_mutation,diversity,strength_sd,stagnant,terminal,reached"
        )?;
    }
    eprintln!(
        "Seeds: 0..{runs}, budget: {budget} evaluations per run, μ={}, initial λ={}, survival={}",
        sizes.mu,
        sizes.lambda,
        if plus { "plus" } else { "offspring-only" }
    );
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
            homogeneous as fn(u64, usize) -> Vec<u64>,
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
            initialize as fn(u64, usize) -> Vec<u64>,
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
            for trial in trials(
                experiment, runs, fitness, initial, sizes, adaptive, mutation,
            ) {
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
                    write_trace(&mut csv, problem, name, plus, &trial)?;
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
fn distance_from_bit_counts_matches_exhaustive_pairs() {
    for mu in [1, 2, 8, 63, 512] {
        let genomes = initialize(123, mu);
        let mut sum = 0u64;
        for (i, a) in genomes.iter().enumerate() {
            for b in &genomes[..i] {
                sum += (a ^ b).count_ones() as u64;
            }
        }
        let expected = sum as f64 / (64 * (mu * (mu - 1) / 2).max(1)) as f64;
        let experiment = Experiment {
            target: 1.0,
            budget: mu as u64,
            sample_every: NonZeroU64::new(1),
        };
        let trial = trials(
            experiment,
            1,
            |_| 0.0,
            |_, size| initialize(123, size),
            Sizes::new(mu, None, false).unwrap(),
            false,
            Mutation::Fixed,
        )
        .next()
        .unwrap()
        .unwrap();
        assert_eq!(trial.samples[0].metrics.diversity, expected);
    }
}

#[test]
fn survivor_and_offspring_counts_are_independent() {
    assert!(Sizes::new(0, None, false).is_err());
    assert!(Sizes::new(8, Some(0), false).is_err());
    assert!(Sizes::new(usize::MAX, None, false).is_err());
    assert!(Sizes::new(4096, Some(128), false).is_err());
    let sizes = Sizes::new(4096, Some(128), true).unwrap();
    let experiment = Experiment {
        target: 1.0,
        budget: 4096 + 2 * 128,
        sample_every: NonZeroU64::new(1),
    };
    let trial = trials(
        experiment,
        1,
        |_| 0.0,
        homogeneous,
        sizes,
        false,
        Mutation::InheritedHeavy,
    )
    .next()
    .unwrap()
    .unwrap();
    assert_eq!(trial.outcome.stats.generation, 2);
    assert!(
        trial
            .samples
            .iter()
            .all(|s| s.population == 4096 && s.metrics.next_lambda == 128)
    );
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
        Sizes::new(8, None, false).unwrap(),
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
            .all(|s| s.population == 8 && s.metrics.next_lambda == 16)
    );
    assert!(trial.samples.iter().any(|s| s.metrics.strength_sd > 0.0));
    assert_eq!(trial.outcome.stats.stagnant, 64);
}

#[test]
fn equal_starts_and_terminal_csv_for_budget_exhaustion() {
    let experiment = Experiment {
        target: 67.0,
        budget: 8,
        sample_every: NonZeroU64::new(1),
    };
    let mut fixed = trials(
        experiment,
        2,
        support::jump3,
        initialize,
        Sizes::new(8, None, false).unwrap(),
        false,
        Mutation::Fixed,
    );
    for paired in trials(
        experiment,
        2,
        support::jump3,
        initialize,
        Sizes::new(8, None, false).unwrap(),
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
        write_trace(&mut csv, "Jump3", "both", false, &paired).unwrap();
        let line = String::from_utf8(csv).unwrap();
        assert_eq!(line.lines().count(), 1);
        assert!(line.ends_with(",true,false\n"));
    }
}
