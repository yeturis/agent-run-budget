use run_budget::{
    BudgetViolation, ModelCatalog, Run, RunBudget, RunError, RunState, StepOutcome, SwitchPolicy,
};

fn test_run(max_cost_microdollars: u64, max_steps: u32) -> Run {
    Run::new(
        ModelCatalog::synthetic(),
        RunBudget {
            max_cost_microdollars,
            max_latency_ms: 10_000,
            max_steps,
        },
        SwitchPolicy::synthetic(),
    )
    .unwrap()
}

#[test]
fn synthetic_run_switches_models_from_signals() {
    let mut run = test_run(50_000, 5);

    assert_eq!(run.next_step(500, 200).unwrap().model_id, "compact");
    assert_eq!(
        run.complete_step(StepOutcome::success().with_uncertainty(8_000))
            .unwrap(),
        "balanced"
    );

    assert_eq!(run.next_step(500, 200).unwrap().model_id, "balanced");
    assert_eq!(
        run.complete_step(StepOutcome::success().with_retries(1))
            .unwrap(),
        "deep"
    );

    assert_eq!(run.next_step(500, 200).unwrap().model_id, "deep");
}

#[test]
fn synthetic_run_stops_at_latency_or_cost_cap() {
    let mut run = Run::new(
        ModelCatalog::synthetic(),
        RunBudget {
            max_cost_microdollars: u64::MAX,
            max_latency_ms: 300,
            max_steps: 10,
        },
        SwitchPolicy::synthetic(),
    )
    .unwrap();

    run.next_step(1, 1).unwrap();
    run.complete_step(StepOutcome::success()).unwrap();
    assert_eq!(
        run.next_step(1, 1),
        Err(RunError::BudgetBlocked(BudgetViolation::Latency))
    );
    assert_eq!(run.state(), RunState::BudgetBlocked);
}

#[test]
fn route_and_signals_are_validated() {
    let invalid_route = SwitchPolicy {
        route: vec!["missing".to_owned()],
        uncertainty_threshold_bps: 5_000,
        retry_threshold: 1,
        certain_successes_to_downgrade: 1,
    };
    assert_eq!(
        Run::new(
            ModelCatalog::synthetic(),
            RunBudget {
                max_cost_microdollars: 1,
                max_latency_ms: 1,
                max_steps: 1,
            },
            invalid_route
        ),
        Err(RunError::UnknownModel("missing".to_owned()))
    );
}
