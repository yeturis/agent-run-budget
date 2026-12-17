# Agent Run Budget

Run Budget Kit is a small Rust SDK and CLI for deterministic, step-level model
selection inside multi-step agent runs. It enforces a per-task cost, latency,
and step budget before authorizing each step. It switches models only in response
to explicit success, uncertainty, or retry signals supplied by the caller.

This repository has no model client, network dependency, or automatic model
call. The CLI runs synthetic examples offline. Integrating a provider is the
caller's responsibility.

## Concepts

- `ModelCatalog` stores caller-defined cost and latency estimates.
- `SwitchPolicy` lists models in increasing rank and defines escalation and
  downgrade thresholds.
- `RunBudget` sets hard task limits.
- `Run::next_step` authorizes the next model and reserves its estimate.
- `Run::complete_step` records an explicit `StepOutcome` and updates the next
  model.

Cost values use millionths of a dollar. The catalog's latency values are
estimates, not measured model-service latency. A run rejects an authorization
when any cumulative estimate would exceed a configured limit.

## Rust SDK

```rust
use run_budget::{ModelCatalog, Run, RunBudget, StepOutcome, SwitchPolicy};

let mut run = Run::new(
    ModelCatalog::synthetic(),
    RunBudget {
        max_cost_microdollars: 100_000,
        max_latency_ms: 10_000,
        max_steps: 8,
    },
    SwitchPolicy::synthetic(),
)?;

let step = run.next_step(1_000, 300)?;
// Call the caller-owned client for step.model_id here, if desired.
let next_model = run.complete_step(
    StepOutcome::success().with_uncertainty(8_100),
)?;
# Ok::<(), run_budget::RunError>(())
```

Call `next_step` only after the caller can supply input and output token
estimates. The reservation is charged immediately. Keep estimates conservative
if those tokens can vary.

## CLI

```text
cargo run -- catalog
cargo run -- demo
cargo run -- demo --max-cost 5000 --max-latency 1000 --max-steps 4
```

The demo is deterministic and uses four synthetic outcomes. It prints each
authorized model, the resulting routing decision, and final admitted usage.

## Development

```text
cargo fmt --all -- --check
cargo test
cargo clippy --all-targets --all-features -- -D warnings
```

## Scope and evidence

This kit makes no claim about model quality or calibrated model performance.
Its catalog values, thresholds, and tests are synthetic. It has no production
benchmark, and repository tests do not demonstrate quality, cost savings, or
latency improvements in a deployed agent system. Evaluate those claims with
production inputs and provider-specific measurements before operational use.

## License

MIT. See [LICENSE](LICENSE).
