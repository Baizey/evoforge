use evoforge::{Engine, Operators, Plan, operators::*};

mod support;
use support::jump3;

fn main() -> Result<(), evoforge::PlanError> {
    let plan = Plan {
        survivors: 8,
        offspring: 16,
        parents: 1,
        controls: Rates {
            mutation: 1.0 / 64.0,
            tournament: 2,
            crossover: 0.0,
        },
    };
    let mut engine = Engine::new(21, [0; 8], plan, jump3);
    let mut adjust_lambda = one_fifth(2.0, 8, 256);
    let mut ops = Operators {
        select: tournament,
        inherit: heritable_rate(1.5, 0.5 / 64.0, 6.0 / 64.0),
        breed: clone_first,
        mutate: flip_bits,
        survive: offspring_only,
        adapt: move |stats: &evoforge::Stats,
                     survivors: &[evoforge::Individual<u64, Rates>],
                     plan: &mut Plan<Rates>| {
            adjust_lambda(stats, survivors, plan);
            // Vary μ separately. Never request more new survivors than λ permits.
            plan.survivors = (plan.offspring / 4).clamp(4, 32);
        },
    };
    while engine.stats().best_ever < 67.0
        && engine.stats().evaluations + engine.plan.offspring as u64 <= 2_000_000
    {
        engine.step(&mut ops)?;
    }
    println!(
        "Jump(64, 3): {:?}, next plan: {:?}",
        engine.stats(),
        engine.plan
    );
    Ok(())
}
