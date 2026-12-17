use run_budget::{
    benchmark_steps, calibrate_uncertainty_threshold, BenchmarkMetrics, BenchmarkStep,
    CalibrationObservation, LabeledOutcome, ModelCatalog, Run, RunBudget, StepOutcome,
    SwitchPolicy,
};
use std::env;
use std::fs;
use std::path::Path;

const HELP: &str = "\
run-budget

USAGE:
    run-budget catalog
    run-budget demo [--max-cost MICRODOLLARS] [--max-latency MS] [--max-steps N]
    run-budget benchmark [--steps FILE] [--calibration FILE] [--target-success-bps BPS] \
[--max-cost MICRODOLLARS] [--max-latency MS] [--max-steps N]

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
        Some("benchmark") => run_benchmark(&args[1..]),
        Some("-h" | "--help") if args.len() == 1 => {
            print!("{HELP}");
            Ok(())
        }
        _ => Err(format!("invalid arguments\n\n{HELP}")),
    }
}

fn run_benchmark(args: &[String]) -> Result<(), String> {
    let mut steps_path = "fixtures/labeled-steps.csv".to_owned();
    let mut calibration_path = "fixtures/calibration.csv".to_owned();
    let mut target_success_bps = 8_000_u16;
    let mut budget = RunBudget {
        max_cost_microdollars: 1_000_000,
        max_latency_ms: 100_000,
        max_steps: 100,
    };
    let mut index = 0;
    while index < args.len() {
        let option = &args[index];
        let value = args
            .get(index + 1)
            .ok_or_else(|| format!("missing value after {option}"))?;
        match option.as_str() {
            "--steps" => steps_path = value.clone(),
            "--calibration" => calibration_path = value.clone(),
            "--target-success-bps" => target_success_bps = parse_u16(value, option)?,
            "--max-cost" => budget.max_cost_microdollars = parse_u64(value, option)?,
            "--max-latency" => budget.max_latency_ms = parse_u64(value, option)?,
            "--max-steps" => budget.max_steps = parse_u32(value, option)?,
            _ => return Err(format!("unknown option: {option}")),
        }
        index += 2;
    }

    let observations = read_calibration(Path::new(&calibration_path))?;
    let calibration = calibrate_uncertainty_threshold(&observations, target_success_bps)
        .map_err(|error| error.to_string())?;
    let steps = read_steps(Path::new(&steps_path))?;
    let mut policy = SwitchPolicy::synthetic();
    policy.uncertainty_threshold_bps = calibration.uncertainty_threshold_bps;
    let report = benchmark_steps(ModelCatalog::synthetic(), budget, policy, &steps)
        .map_err(|error| error.to_string())?;

    println!(
        "calibration threshold_bps={} target_bps={} successes={}/{} measured_bps={}",
        calibration.uncertainty_threshold_bps,
        calibration.target_success_bps,
        calibration.successes,
        calibration.denominator,
        calibration.measured_success_bps
    );
    print_benchmark_metrics("baseline", report.baseline);
    print_benchmark_metrics("router", report.router);
    println!(
        "comparison local_synthetic_only=true cost_delta_microdollars={} latency_delta_ms={} quality_delta_bps={}",
        delta(
            report.baseline.cost_microdollars,
            report.router.cost_microdollars
        ),
        delta(report.baseline.latency_ms, report.router.latency_ms),
        delta(
            u64::from(report.baseline.success_rate_bps()),
            u64::from(report.router.success_rate_bps())
        )
    );
    println!(
        "limitations=fixture labels_and_estimates_are_synthetic; no_model_calls; no_production_savings_claim"
    );
    Ok(())
}

fn print_benchmark_metrics(name: &str, metrics: BenchmarkMetrics) {
    println!(
        "{name} scheduled={} attempted={} successes={}/{} quality_bps={} cost_microdollars={} latency_ms={}",
        metrics.scheduled_steps,
        metrics.attempted_steps,
        metrics.successful_steps,
        metrics.attempted_steps,
        metrics.success_rate_bps(),
        metrics.cost_microdollars,
        metrics.latency_ms
    );
}

fn delta(baseline: u64, router: u64) -> i128 {
    i128::from(router) - i128::from(baseline)
}

fn read_calibration(path: &Path) -> Result<Vec<CalibrationObservation>, String> {
    let contents = fs::read_to_string(path).map_err(|error| {
        format!(
            "cannot read calibration fixture {}: {error}",
            path.display()
        )
    })?;
    let mut rows = contents.lines().filter(|line| !line.trim().is_empty());
    if rows.next() != Some("uncertainty_bps,succeeded") {
        return Err("calibration header must be: uncertainty_bps,succeeded".to_owned());
    }
    rows.enumerate()
        .map(|(index, line)| {
            let fields = csv_fields(line, 2, "calibration", index + 2)?;
            Ok(CalibrationObservation {
                uncertainty_bps: fields[0]
                    .parse()
                    .map_err(|_| format!("invalid calibration uncertainty at row {}", index + 2))?,
                succeeded: parse_bool(fields[1], "calibration", index + 2)?,
            })
        })
        .collect()
}

fn read_steps(path: &Path) -> Result<Vec<BenchmarkStep>, String> {
    let contents = fs::read_to_string(path)
        .map_err(|error| format!("cannot read step fixture {}: {error}", path.display()))?;
    let mut rows = contents.lines().filter(|line| !line.trim().is_empty());
    let header = "label,input_tokens,output_tokens,compact_succeeded,compact_uncertainty_bps,balanced_succeeded,balanced_uncertainty_bps,deep_succeeded,deep_uncertainty_bps";
    if rows.next() != Some(header) {
        return Err(format!("step fixture header must be: {header}"));
    }
    rows.enumerate()
        .map(|(index, line)| {
            let fields = csv_fields(line, 9, "step", index + 2)?;
            let row = index + 2;
            Ok(BenchmarkStep {
                label: fields[0].to_owned(),
                input_tokens: fields[1]
                    .parse()
                    .map_err(|_| format!("invalid input token count at step row {row}"))?,
                output_tokens: fields[2]
                    .parse()
                    .map_err(|_| format!("invalid output token count at step row {row}"))?,
                compact: parse_labeled_outcome(fields[3], fields[4], "compact", row)?,
                balanced: parse_labeled_outcome(fields[5], fields[6], "balanced", row)?,
                deep: parse_labeled_outcome(fields[7], fields[8], "deep", row)?,
            })
        })
        .collect()
}

fn csv_fields<'a>(
    line: &'a str,
    expected: usize,
    fixture: &str,
    row: usize,
) -> Result<Vec<&'a str>, String> {
    let fields = line.split(',').map(str::trim).collect::<Vec<_>>();
    if fields.len() != expected {
        return Err(format!(
            "{fixture} row {row} has {} fields; expected {expected}",
            fields.len()
        ));
    }
    Ok(fields)
}

fn parse_labeled_outcome(
    succeeded: &str,
    uncertainty_bps: &str,
    model: &str,
    row: usize,
) -> Result<LabeledOutcome, String> {
    let uncertainty_bps = uncertainty_bps
        .parse()
        .map_err(|_| format!("invalid {model} uncertainty at step row {row}"))?;
    if uncertainty_bps > 10_000 {
        return Err(format!(
            "{model} uncertainty exceeds 10000 at step row {row}"
        ));
    }
    Ok(LabeledOutcome {
        succeeded: parse_bool(succeeded, model, row)?,
        uncertainty_bps,
    })
}

fn parse_bool(value: &str, fixture: &str, row: usize) -> Result<bool, String> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(format!("invalid {fixture} boolean at row {row}: {value}")),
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

fn parse_u16(value: &str, option: &str) -> Result<u16, String> {
    value
        .parse()
        .map_err(|_| format!("invalid {option} value: {value}"))
}

fn parse_u32(value: &str, option: &str) -> Result<u32, String> {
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

    #[test]
    fn parser_rejects_invalid_boolean() {
        assert_eq!(
            parse_bool("yes", "calibration", 2).unwrap_err(),
            "invalid calibration boolean at row 2: yes"
        );
    }

    #[test]
    fn parser_rejects_invalid_step_width() {
        assert_eq!(
            csv_fields("only-one", 9, "step", 2).unwrap_err(),
            "step row 2 has 1 fields; expected 9"
        );
    }

    #[test]
    fn checked_in_synthetic_fixtures_replay() {
        assert!(run_benchmark(&[]).is_ok());
    }
}
