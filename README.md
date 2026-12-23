# evoforge

An experimental Rust framework for evolutionary algorithms. Evolve a packed word,
a permutation, a variable-length vector, or a custom struct. The engine requires
an independently cloneable genome, not a particular gene type.

## Run the examples

~~~sh
cargo run --release --example onemax  # Count set bits
cargo run --release --example jump    # Cross a fitness valley with adaptive μ, λ and mutation
cargo run --release --example tsp     # Minimize a closed tour through 32 cities
cargo bench --bench generation
~~~

## Compare strategies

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
one parent, two-way tournaments, and elitism with randomized ties. Matching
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

## Heavy-tailed mutation

Draw one strength **k per offspring**, then independently flip each bit with
probability k/n. This makes k the expected number of flips, not an exact count.
With center x = 1, the probability of k is proportional to k^(-β) for integers
1 through floor(n/2). With a movable center the weight is (1 + |k − x|)^(-β).
For example, replace the inheritance operator in the 64-bit search below with:

~~~rust
use evoforge::operators::heavy_tail_rate;
let inherit = heavy_tail_rate::<u64>(64, 1.5, |parents, _| {
    (parents[0].controls().mutation * 64.0).round() as usize
});
~~~

The sampled rate belongs to the child. Its descendants can use that value as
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

The plateau study defaults to 512 identical 61-one genomes and 1,024 children
per generation. It compares fixed 1/64, multiplicative inheritance, and heavy
mutation (β = 1.5) with fixed or inherited center. Flat fitness never reaches
the target: this is a neutral drift control. Jump3 rewards staying on the
plateau over falling off it. CSV records both normalized genome distance and
`strength_sd`, the within-population standard deviation of n × mutation rate.
With one parent, escape from any plateau genotype has the same chance at a given
rate. This experiment does not isolate a causal benefit of genome diversity.

### Population scale

Pass `--mu` to change the survivor count and `--lambda` to set offspring count
independently. By default λ starts at 2μ. Plateau runs keep it fixed. In the
standard comparison the adaptive treatments vary λ between half the initial
value (rounded down, minimum 1) and 16 times the initial value.

~~~sh
# Fixed offspring count, independently of the number of survivors
cargo run --release --example compare -- --plateau --mu 4096 --lambda 1024 200 102400

# Compare a fixed evaluation cap and then a fixed age (12 generations)
for mu in 8 64 512 4096; do
    cargo run --release --example compare -- --plateau --mu "$mu" 1000 102400
    cargo run --release --example compare -- --plateau --mu "$mu" 1000 "$((25*mu))"
done
~~~

The initial μ evaluations count toward both budgets. A fixed cap buys fewer
generations for larger batches; a fixed age spends more evaluations. For the
neutral control, all runs reach the requested age. For Jump3, solved runs
stop early. When comparing spread, remember that small populations can miss
rare strengths. Genome diversity uses per-bit counts rather than enumerating
all pairs, so its work grows linearly with μ.

## A self-adjusting search

This example maximizes the number of set bits in a 64-bit word. It combines two
independent feedback loops. Each child inherits a mutation rate from its first
parent. The population adjusts the number of offspring using the one-fifth rule.

~~~rust
use evoforge::{Engine, Operators, Plan, operators::*};

let plan = Plan {
    survivors: 16,
    offspring: 64,
    parents: 3,
    controls: Rates { mutation: 1.0 / 64.0, tournament: 3, crossover: 0.8 },
};
let mut search = Engine::new(42, [0u64; 16], plan, |g| g.count_ones() as f64);
let mut ops = Operators {
    select: tournament,
    inherit: heritable_rate(1.5, 0.005, 0.2),
    breed: uniform_bits,
    mutate: flip_bits,
    survive: elitist,
    adapt: one_fifth(2.0, 8, 256),
};
while search.stats().best_ever < 64.0 && search.stats().generation < 1000 {
    search.step(&mut ops).unwrap();
}
assert_eq!(*search.best_ever().genome(), u64::MAX);
~~~

## One generation

1. **Select** as many parents as the current plan requests. Tournament selection
   allows repeated draws. A custom selector sees the indices already drawn.
2. **Inherit** individual controls. Use `global` for the current plan, or derive
   settings from the parents. Use `Engine::with_controls` for heterogeneous seeds.
3. **Breed** into a recycled genome, then **mutate** it in place. Both see the
   child's controls. One parent suffices for cloning; there is no fixed upper
   arity. Disable mutation if a clone must remain identical.
4. **Evaluate** the λ new genomes. The evaluator is a stationary function
   returning a score to maximize. Negate costs for minimization. NaN is rejected.
5. **Survive** by moving μ winners to the front of the candidate slice. Choose
   parents plus offspring (`elitist`) or only offspring (`offspring_only`, requires
   λ ≥ μ). Survivors are not sorted. The all-time record includes discarded children.
6. **Adapt** the next plan. A stateful closure can change μ, λ, parent count and
   any fields in your own controls type. Compose rules inside the closure, as
   in `examples/jump.rs`, or use `fixed`. The outer loop owns termination.

The initial population is scored once. `Stats::improved` compares the best new
child to the previous population's best; `Stats::stagnant` counts generations
since a new all-time record. Structural plan errors are returned before the next
generation starts. Custom operators must respect their own preconditions and
fully overwrite recycled outputs. See `tests/engine.rs` for a custom genome and
heritable settings type.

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

The benchmark reports median offspring throughput across seven warmed-up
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
