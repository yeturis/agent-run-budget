use run_budget::{ModelCatalog, Run, RunBudget, StepOutcome, SwitchPolicy};
use std::env;

const HELP: &str = "\
run-budget

USAGE:
    run-budget catalog
    run-budget demo [--max-cost MICRODOLLARS] [--max-latency MS] [--max-steps N]

The CLI performs offline synthetic routing only. It never calls a model.
";

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("catalog") if args.len() == 1 => print_catalog(),
        Some("demo") => run_demo(&args[1..]),
        Some("-h" | "--help") if args.len() == 1 => {
            print!("{HELP}");
            Ok(())
        }
        _ => Err(format!("invalid arguments\n\n{HELP}")),
    }
}

fn print_catalog() -> Result<(), String> {
    let catalog = ModelCatalog::synthetic();
    println!("model,rank,input_microdollars_per_1k,output_microdollars_per_1k,latency_ms");
    for model in catalog.iter() {
        println!(
            "{},{},{},{},{}",
            model.id,
            model.rank,
            model.input_cost_microdollars_per_1k,
            model.output_cost_microdollars_per_1k,
            model.estimated_latency_ms
        );
    }
    Ok(())
}

fn run_demo(args: &[String]) -> Result<(), String> {
    let mut budget = RunBudget {
        max_cost_microdollars: 100_000,
        max_latency_ms: 10_000,
        max_steps: 8,
    };
    let mut index = 0;
    while index < args.len() {
        let value = args
            .get(index + 1)
            .ok_or_else(|| format!("missing value after {}", args[index]))?;
        match args[index].as_str() {
            "--max-cost" => budget.max_cost_microdollars = parse_u64(value, "--max-cost")?,
            "--max-latency" => budget.max_latency_ms = parse_u64(value, "--max-latency")?,
            "--max-steps" => {
                budget.max_steps = value
                    .parse()
                    .map_err(|_| format!("invalid --max-steps value: {value}"))?;
            }
            option => return Err(format!("unknown option: {option}")),
        }
        index += 2;
    }

    let mut run = Run::new(ModelCatalog::synthetic(), budget, SwitchPolicy::synthetic())
        .map_err(|error| error.to_string())?;
    let outcomes = [
        StepOutcome::success().with_uncertainty(8_100),
        StepOutcome::failed().with_retries(1),
        StepOutcome::success().with_uncertainty(900),
        StepOutcome::success().with_uncertainty(700),
    ];

    for outcome in outcomes {
        match run.next_step(1_000, 300) {
            Ok(authorization) => {
                let selected = authorization.model_id.to_owned();
                println!(
                    "step={} model={} cost_microdollars={} latency_ms={}",
                    authorization.step,
                    selected,
                    authorization.estimate.cost_microdollars,
                    authorization.estimate.latency_ms
                );
                let next = run
                    .complete_step(outcome)
                    .map_err(|error| error.to_string())?;
                println!("  outcome={outcome:?} next_model={next}");
            }
            Err(error) => {
                println!("stopped: {error}");
                break;
            }
        }
    }
    println!(
        "usage cost_microdollars={} latency_ms={} steps={}",
        run.usage().cost_microdollars,
        run.usage().latency_ms,
        run.usage().steps
    );
    Ok(())
}

fn parse_u64(value: &str, option: &str) -> Result<u64, String> {
    value
        .parse()
        .map_err(|_| format!("invalid {option} value: {value}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_rejects_unknown_options() {
        let args = vec!["--unknown".to_owned(), "1".to_owned()];
        assert_eq!(run_demo(&args).unwrap_err(), "unknown option: --unknown");
    }
}
