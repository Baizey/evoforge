# Repository policy

Applies to all components and interfaces while the framework is experimental.

- **Data: Breakable.** No persistence or migration guarantee.
- **Contracts: Breakable.** Public APIs and formats may change without compatibility shims.
- **Behaviour: Breakable.** Algorithms, defaults and seeded trajectories may change.

Use a feature branch and pull request. Run formatting, Clippy, tests with and without parallelism, and the affected release benchmarks before merging performance changes.
