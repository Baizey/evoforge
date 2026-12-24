# evoforge

An experimental Rust framework for evolutionary algorithms. Evolve a packed word,
a permutation, a variable-length vector, or a custom struct. The engine requires
an independently cloneable genome, not a particular gene type.

## Two genomes per individual

Each individual owns its solution, its controls and its current score. Fitness sees
only the solution. The reproduction machinery sees both genomes. The built-in
`parameters::Parameters` has 14 numeric loci. In a cold search the same
births explore solutions and reproductive settings. No objective evaluates the
settings separately, and frequent settings need not be good search policies.

| Role | Inherited values | Interpretation |
| --- | --- | --- |
| Mating | `parents`, `parameter_parents`, `tournament` | Solution and meta parent counts including the lead, draws per additional mate |
| Crossover | `splits`, `switch`, `donor_bias` | Distinct cuts, chance to change donor at a cut, fitness preference |
| Mutation | `strength`, `tail`, `shape` | Center x, probability of a power-law draw, index into the β table |
| Parameter inheritance | `independent`, `blend`, `parameter_bias` | Chance to redraw a donor per locus, weight of the family statistic, parameter donor preference |
| Parameter mutation | `parameter_rate`, `parameter_step` | Chance to perturb each locus, radius relative to its allowed range |

**Outside the individual:** the population budget (μ, λ), family-size cap, lead
selection pressure, domains, β table, family statistic and replacement policy.
A population controller can change the next plan using the surviving individuals
and before/after fitness. The HIFF study fixes those shared decisions. No
thresholds for stagnation, fitness or diversity drive parameter changes.

1. `parameters::Mainline` selects a fresh lead for each birth using an external
   tournament size. Its two counts and mate tournament determine one ordered
   family drawn with replacement. Take the first `parents` slots for the solution
   and the first `parameter_parents` slots for inheritance, both capped by
   `Plan::parents`. Both include the lead. Only draw up to the longer prefix.
   Requested slots are not distinct contributors.
2. The lead's existing transmission rules govern **all** loci, including the
   transmission rules themselves. Draw one shared donor, optionally redraw per
   locus, then blend with the arithmetic mean, geometric mean or median of the
   meta parents. Geometric aggregation uses arithmetic for signed biases. A bias of 0
   is neutral; with probability |bias| pick the best (+) or worst (−) eligible
   donor, breaking ties randomly. Bias does not reweight the family statistic.
3. Perturb each chosen value within ±step times its allowed range, then clamp.
   Integer radii are at least one for positive steps; integer results round to
   nearest (half up, so blending 1 and 2 equally gives 2). Equal bounds pin a
   locus. Zero rate or step disables perturbation, including of those controls
   themselves. With one meta parent that lineage cannot restart variation on
   its own. `Parameters::default()` has rate zero; set a positive rate and step
   and supply nontrivial bounds for cold-start discovery.
4. Breed with the child's new controls. Packed genomes use one multipoint
   operator: zero splits or one parent clones the first donor, one split with
   switching probability 1 gives single-point crossover. With m unbiased donors,
   n−1 cuts and switch = (m−1)/m give uniform crossover. The mutation operator
   then samples one probability for this birth without rewriting the center x.
   `multipoint_slice` crosses whole genes instead of bits; permutations require
   their own valid crossover. A child's counts only apply when it later leads.
5. Score offspring. **Examples default to offspring-only replacement** (λ ≥ μ).
   Equal-score ties are randomized. A historical record is kept separately;
   it cannot breed. Unchanged copies can still survive as new offspring.

These rules are not transmission-neutral. A lead requesting one meta parent
copies its own count before perturbation. A lead requesting six can lose that
locus to any of five other slots. With neutral fitness, uniform unblended
inheritance, no perturbation and a 50:50 mixture of these requests, the expected
one-meta fraction after one batch is 17/24, not 1/2. Test flat fitness before
attributing changes in parameter prevalence to solution quality.

## HIFF study and plots

~~~sh
cargo run --release --example hiff -- 32 524800
cargo run --release --example hiff -- 1 524800 1 > hiff.csv
uv run tools/plot.py hiff.csv plots --seed 0 --run evolving
uv run tools/plot.py hiff.csv plots/early --through 96
~~~

The 256-bit HIFF objective rewards homogeneous aligned blocks at each power of
two, including individual bits. Both all-zero and all-one solutions score 2,304.
The study uses μ=512, λ=1,024 and a six-parent cap. The same initial settings
are copied directly from the plan (`fixed`), perturbed afresh around that plan
(`resampled`), inherited with the two counts coupled (`shared`), or inherited
independently as two loci (`evolving`, Mainline). Resampled survivors still
express their own mating controls when leading. Inactive mutation settings in
fixed traces are placeholders. Both donor biases start at zero with bounds
[−1, 1]. Pass `--pin-bias` before the seed count to hold both at zero instead.
See `examples/support/controls.rs` for the exact bounds. Matching seeds pairs initial solutions,
not random decisions after the treatments diverge.

The optional third argument enables CSV sampling at evaluation intervals. Use
1 for every generation. Each snapshot reports min, P10, median, mean, P90 and
max across the **live** population for fitness, each locus and the decoded β.
Deltas compare consecutive generations even when sampling less often. They are
zero at initialization. The historical record is not a survivor statistic.
The CSV includes `pin_bias`; plot one setting per file. The horizontal axis is
founders plus births. `--through` filters generations before plotting.
`parameters::Trace` reuses a single scratch column; exact percentiles require
sorting only at sample times. Without tracing the engine still records the best
and mean before and after each generation. Plots require Matplotlib, not the
Rust engine. Output: `fitness.png` and `parameters.png`.

## Other examples

~~~sh
cargo run --release --example onemax  # Count set bits
cargo run --release --example jump    # Cross a fitness valley with adaptive μ, λ and mutation
cargo run --release --example tsp     # Minimize a closed tour through 32 cities
cargo bench --bench generation
~~~

## Baseline comparisons

~~~sh
cargo run --release --example compare                       # 200 matched seeds, 100000 evaluations each
cargo run --release --example compare -- 1000 100000         # change seed count and cap
cargo run --release --example compare -- 200 100000 1024 > traces.csv
~~~

The comparison crosses two independent settings on OneMax and Jump(64, 3):

| Treatment | Offspring per generation (λ) | Mutation probability per bit |
| --- | --- | --- |
| fixed | 16 | 1/64 |
| adaptive | one-fifth rule, 8–256 | 1/64 |
| heritable | 16 | inherited, multiplied or divided by 1.5 |
| both | one-fifth rule, 8–256 | inherited, multiplied or divided by 1.5 |

By default, each treatment starts with the same eight random genomes per seed, λ = 16 and
mutation probability 1/64. Inherited rates stay within [0.5/64, 6/64]. All use
one parent, two-way tournaments and offspring-only selection with randomized
ties. Pass `--plus` to compare with the original parent-plus-offspring baseline. Matching
initial conditions does not force identical random draws after strategies diverge.

The table goes to stderr. **Median hit** counts only solved runs. **Evaluations
per success** includes the cost of unsuccessful attempts. A dash means there
were no observations for that statistic. Terminal diversity and mutation are
averaged separately for solved and unsolved trials, not at a common time.
Diversity is the mean fraction of differing bits across distinct pairs of survivors.

The optional third argument enables CSV on stdout. Samples record initialization,
the first completed generation crossing each evaluation interval, and termination.
Use interval 1 for every generation. Costs include the initial population and
entire batches; the last batch is skipped if it would exceed the cap. Mutation
is the survivors' mean; next_lambda is the controller's next proposal. Filter on
terminal=true for one outcome per seed, problem and treatment.

For custom studies, see `experiment::Experiment::run` in `src/experiment.rs`.
Pass an initializer, plan, evaluator, fresh operator factory and measurement
function. The lazy iterator yields one trial at a time; keep just the outcomes
for `experiment::summarize`. Set `sample_every: None` to bypass measurement.
The comparison CSV marks the survival rule with `plus`.

### Measuring calibration

Compare cold adaptation against the same settings held fixed and against
settings chosen on separate training instances. Pair founder solutions and
spending on unseen instances. Record the entire tuning cost separately. A
finite grid winner is a reference, not an oracle. Report performance across
several targets and spending windows: equally useful configurations may differ,
and an early lead may reverse. Keep monitoring out of the adaptation rules.

Use a run target above all reachable scores and sample every generation to
collect a full trajectory. `Trial::attainment(target)` returns the first sampled
hit or a miss charged at actual terminal spend. Sparse samples only bound hit
cost from above. Pass these outcomes to `summarize` for both success counts
and `mean_restricted_evaluations`. Use a common cap: two methods that never
hit have the same censored cost, not necessarily comparable performance.

## Heavy-tailed mutation

Draw one strength **k per offspring**, then independently flip each bit with
probability k/n. This makes k the expected number of flips, not an exact count.
With center x = 1, the probability of k is proportional to k^(-β) for integers
1 through floor(n/2). With a movable center the weight is (1 + |k − x|)^(-β).
The baseline `Rates` experiments also support an alternative in which the draw
itself becomes the next inherited center:

~~~rust
use evoforge::operators::heavy_tail_rate;
let inherit = heavy_tail_rate::<u64>(64, 1.5, |parents, _| {
    (parents[0].controls().mutation * 64.0).round() as usize
});
~~~

In this baseline only, the sampled rate belongs to the child. Its descendants can use that value as
their center, or the callback can return 1 for a fresh draw each time. Supply
initial centers in range. No stagnation or diversity threshold is involved.

The sampler builds alias tables once in O(n) space and time, then takes expected
O(1) time per draw even when x changes. The single-word kernel handles 64 bits
in parallel. For longer packed genomes use `flip_words` with n = 64 × word count.
It skips unchanged spans for sparse rates and uses word masks for dense rates.
The mutation benchmark excludes genome cloning and fitness evaluation.

~~~sh
cargo bench --bench mutation
cargo run --release --example compare -- --plateau 1000 100000 1024 > plateau.csv
~~~

The baseline plateau study starts with 512 identical 61-one genomes and 1,024 children
per generation. It compares fixed 1/64, multiplicative inheritance, and heavy
mutation (β = 1.5) with fixed or inherited center. Flat fitness never reaches
the target: this is a neutral drift control. Jump3 rewards staying on the
plateau over falling off it, but a whole generation can still regress. CSV records both normalized genome distance and
`strength_sd`, the within-population standard deviation of n × mutation rate.
With one parent, escape from any plateau genotype has the same chance at a given
rate. This experiment does not isolate a causal benefit of genome diversity.

### Population scale

Pass `--mu` to change the survivor count and `--lambda` to set offspring count
independently. By default λ starts at 2μ. Plateau runs keep it fixed. In the
standard comparison the adaptive treatments vary λ between half the initial
value (rounded down, minimum μ or 1 with `--plus`) and 16 times the initial value.

~~~sh
# Fixed offspring count, independently of the number of survivors
cargo run --release --example compare -- --plateau --mu 512 --lambda 1024 200 102400

# Compare at equal caps, not equal generation counts
for mu in 8 64 512 4096; do
    cargo run --release --example compare -- --plateau --mu "$mu" 1000 102400
done
~~~

The initial μ evaluations count toward the cap. A fixed cap buys fewer
generations for larger batches. Compare actual spending, since a final batch
may not fit and Jump3 stops at success. When comparing spread, remember that small populations can miss
rare strengths. Genome diversity uses per-bit counts rather than enumerating
all pairs, so its work grows linearly with μ.

## Compose a lifecycle

~~~rust
use evoforge::{Engine, Plan, parameters::{self, Aggregate, Mainline, Parameters, Space}};

// Only strength, split count and the parameter mutation rate are free here.
let start = Parameters { strength: 2.0, splits: 3, parameter_rate: 0.1, ..Parameters::default() };
let low = Parameters { strength: 0.0, splits: 0, parameter_rate: 0.0, ..start };
let high = Parameters { strength: 8.0, splits: 63, parameter_rate: 0.5, ..start };
let space = Space::new(64, &[1.5], low, high);
let plan = Plan { survivors: 16, offspring: 64, parents: 2, controls: space.seed(start) };
let mut search = Engine::new(42, [0u64; 16], plan, |g| g.count_ones() as f64);
let mut ops = Mainline::new(3, space.inherit(Aggregate::Mean),
                            parameters::multipoint, space.packed());
search.reserve(80, 2); // candidate capacity and draw capacity, no extra scores
for _ in 0..100 { search.step(&mut ops).unwrap(); }
assert_eq!(search.stats().evaluations, 16 + 64 * 100);
~~~

Construct the space once. Pass each initial control vector through `Space::seed`
for bounds checking. For heterogeneous founders use `Engine::with_controls` or
return `experiment::Initial::Individuals` from the initializer. The engine is
generic over both genomes; custom settings need not use the built-in schema.

`Mainline::observe` attaches a statically dispatched `parameters::Observer`.
Match each birth's solution and meta prefixes (`Parents::indices`) with the
scored children in birth order, before survival. It receives neither mutable
candidates nor the RNG. Compare with the surviving population after `step`.
With no observer there is no per-birth log or allocation.

`Operators` implements `Lifecycle` with statically dispatched callbacks. Custom
selectors return `Some(index)` or, after the first draw, `None` to end a family.
Inheritance and breeding must overwrite recycled outputs. Custom lifecycles
can implement `validate` for preflight checks; unlike Mainline, arbitrary
callbacks cannot automatically detect that offspring-only survival needs λ ≥ μ. Fitness is stationary,
maximized, and must not return NaN. A survival operator reorders candidates with
winners first. The adaptation callback receives stats, survivors and the mutable
next plan. `improved` compares the best new child to the previous live best;
`stagnant` counts generations since a historical record. Previous and current
means are absent if the score sum is nonfinite. Termination remains external.

## Performance and reproducibility

Operators are generic functions or closures. Storage grows to the largest
candidate pool and parent list seen so far. The allocation test exercises
repeated resizing within this capacity using vector genomes. Custom operators,
variable-length genomes and new high-water marks may still allocate.

Use `--features parallel` and call `.parallel()` on a new engine to score offspring
with Rayon. Selection, breeding and mutation stay serial. Parallel scoring is
most useful when evaluations are expensive. Replay assumes deterministic
operators and fitness, the same inputs, seed, build and target; seeded sequences
are not a stable versioned contract.

`cargo bench --bench parameters` compares fresh fixed, shared and Mainline
searches and the cost of tracing every batch. Different settings change the
operators executed, so throughput differences include the resulting workload.
The generation benchmark reports median offspring throughput across seven warmed-up
samples per configuration. It separately counts evaluations to the OneMax
optimum over 51 seeds. The throughput test keeps running after convergence;
it measures generation cost, not solution quality.

## Development

~~~sh
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test && cargo test --all-features
cargo test --all-features --examples
~~~

MIT licensed. The API and algorithm behaviour are experimental.
