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
cargo run -- benchmark
```

The demo is deterministic and uses four synthetic outcomes. It prints each
authorized model, the resulting routing decision, and final admitted usage.

The benchmark command replays two labeled routes without making model calls:

```text
cargo run -- benchmark \
  --steps fixtures/labeled-steps.csv \
  --calibration fixtures/calibration.csv \
  --target-success-bps 8000
```

It derives the largest uncertainty threshold whose below-threshold calibration
observations meet the requested empirical success target. The fixed baseline uses
the `deep` model. The router starts with `compact` and applies the same
step-level policy used by the SDK.

The checked-in synthetic run reports:

```text
calibration threshold_bps=8500 target_bps=8000 successes=5/6 measured_bps=8333
baseline scheduled=8 attempted=8 successes=8/8 quality_bps=10000 cost_microdollars=100800 latency_ms=12000
router scheduled=8 attempted=8 successes=6/8 quality_bps=7500 cost_microdollars=22800 latency_ms=4000
comparison local_synthetic_only=true cost_delta_microdollars=-78000 latency_delta_ms=-8000 quality_delta_bps=-2500
```

Quality is always printed with both its numerator and denominator. `attempted`
is the denominator; scheduled but budget-blocked steps are not silently counted
as failures or successes. A zero-attempt rate should not be interpreted as
measured quality.

The calibration and step CSV files have fixed, validated schemas. Invalid
uncertainty values, booleans, widths, targets, and calibration sets produce an
error. Calibration is empirical threshold selection on these labels. It does
not estimate a confidence interval or guarantee out-of-sample quality.

## Development

```text
cargo fmt --all -- --check
cargo test
cargo clippy --all-targets --all-features -- -D warnings
```

## Scope and evidence

This kit makes no claim about model quality or calibrated model performance.
Its catalog values, labels, costs, latency estimates, and thresholds are
synthetic. The benchmark result above is a measured local replay of that fixture,
not a production benchmark. Repository tests do not demonstrate production
quality, cost savings, or latency improvements. Evaluate those claims with
production inputs, real provider charges, and provider-specific measurements
before operational use.

## License

MIT. See [LICENSE](LICENSE).
