#![forbid(unsafe_code)]
#![deny(missing_docs)]

//! Deterministic budget and model-routing controls for multi-step agent runs.
//!
//! This crate does not call a model. A caller obtains an authorization from
//! [`Run::next_step`], performs the model call with its own client, and then
//! reports an explicit outcome with [`Run::complete_step`].

use std::collections::BTreeMap;
use std::fmt;

/// Cost and latency estimates for one model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelSpec {
    /// Stable model identifier used by a caller's model client.
    pub id: String,
    /// Catalog-local ordering value. Lower values are selected first.
    pub rank: u8,
    /// Input cost in millionths of a dollar per 1,000 tokens.
    pub input_cost_microdollars_per_1k: u64,
    /// Output cost in millionths of a dollar per 1,000 tokens.
    pub output_cost_microdollars_per_1k: u64,
    /// Deterministic latency estimate admitted for each step.
    pub estimated_latency_ms: u64,
}

impl ModelSpec {
    /// Creates a model specification.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        rank: u8,
        input_cost_microdollars_per_1k: u64,
        output_cost_microdollars_per_1k: u64,
        estimated_latency_ms: u64,
    ) -> Self {
        Self {
            id: id.into(),
            rank,
            input_cost_microdollars_per_1k,
            output_cost_microdollars_per_1k,
            estimated_latency_ms,
        }
    }

    /// Estimates the cost and latency of a step.
    pub fn estimate(
        &self,
        input_tokens: u64,
        output_tokens: u64,
    ) -> Result<StepEstimate, RunError> {
        let input = scaled_cost(input_tokens, self.input_cost_microdollars_per_1k)?;
        let output = scaled_cost(output_tokens, self.output_cost_microdollars_per_1k)?;
        let cost_microdollars = input
            .checked_add(output)
            .ok_or(RunError::ArithmeticOverflow)?;
        Ok(StepEstimate {
            input_tokens,
            output_tokens,
            cost_microdollars,
            latency_ms: self.estimated_latency_ms,
        })
    }
}

fn scaled_cost(tokens: u64, rate: u64) -> Result<u64, RunError> {
    let product = u128::from(tokens) * u128::from(rate);
    let whole = product / 1000;
    let rounded = whole + u128::from(product % 1000 != 0);
    u64::try_from(rounded).map_err(|_| RunError::ArithmeticOverflow)
}

/// A model registry keyed by stable model identifier.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ModelCatalog {
    models: BTreeMap<String, ModelSpec>,
}

impl ModelCatalog {
    /// Creates an empty catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates the small, synthetic catalog used by examples and the CLI.
    #[must_use]
    pub fn synthetic() -> Self {
        let mut catalog = Self::new();
        catalog
            .insert(ModelSpec::new("compact", 0, 1_000, 2_000, 300))
            .expect("synthetic model ids are unique");
        catalog
            .insert(ModelSpec::new("balanced", 1, 2_500, 5_000, 700))
            .expect("synthetic model ids are unique");
        catalog
            .insert(ModelSpec::new("deep", 2, 8_000, 16_000, 1_500))
            .expect("synthetic model ids are unique");
        catalog
    }

    /// Adds a model and rejects duplicate identifiers.
    pub fn insert(&mut self, model: ModelSpec) -> Result<(), RunError> {
        let id = model.id.clone();
        if self.models.contains_key(&id) {
            return Err(RunError::DuplicateModel(id));
        }
        self.models.insert(id, model);
        Ok(())
    }

    /// Returns a model by identifier.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&ModelSpec> {
        self.models.get(id)
    }

    /// Iterates over models in identifier order.
    pub fn iter(&self) -> impl Iterator<Item = &ModelSpec> {
        self.models.values()
    }
}

/// Hard limits for one task run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RunBudget {
    /// Maximum admitted cost in millionths of a dollar.
    pub max_cost_microdollars: u64,
    /// Maximum cumulative admitted latency estimate in milliseconds.
    pub max_latency_ms: u64,
    /// Maximum number of authorized steps.
    pub max_steps: u32,
}

/// Rules that react only to caller-supplied outcome signals.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SwitchPolicy {
    /// Ordered model route, from the normal starting point to higher-rank models.
    pub route: Vec<String>,
    /// Uncertainty threshold in basis points (`0..=10_000`).
    pub uncertainty_threshold_bps: u16,
    /// Escalate when the caller reports at least this many retries.
    pub retry_threshold: u16,
    /// Consecutive certain successes required before moving down one route step.
    pub certain_successes_to_downgrade: u8,
}

impl SwitchPolicy {
    /// A policy for the built-in synthetic catalog.
    #[must_use]
    pub fn synthetic() -> Self {
        Self {
            route: vec![
                "compact".to_owned(),
                "balanced".to_owned(),
                "deep".to_owned(),
            ],
            uncertainty_threshold_bps: 7_000,
            retry_threshold: 1,
            certain_successes_to_downgrade: 2,
        }
    }
}

/// A labeled uncertainty measurement used to select a routing threshold.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CalibrationObservation {
    /// Measured uncertainty in basis points.
    pub uncertainty_bps: u16,
    /// Whether the model result met the reference quality label.
    pub succeeded: bool,
}

/// Evidence for an uncertainty threshold selected from labeled observations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CalibrationReport {
    /// Selected threshold. Values at or above it are routed as uncertain.
    pub uncertainty_threshold_bps: u16,
    /// Requested minimum empirical success rate below the threshold.
    pub target_success_bps: u16,
    /// Number of observations below the selected threshold.
    pub denominator: usize,
    /// Successful observations below the selected threshold.
    pub successes: usize,
    /// Empirical success rate below the threshold, in basis points.
    pub measured_success_bps: u16,
}

/// Selects the largest threshold whose below-threshold success rate meets a target.
///
/// The result is empirical: it neither estimates confidence intervals nor
/// guarantees quality on data outside the supplied observations.
pub fn calibrate_uncertainty_threshold(
    observations: &[CalibrationObservation],
    target_success_bps: u16,
) -> Result<CalibrationReport, RunError> {
    if observations.is_empty() {
        return Err(RunError::EmptyCalibration);
    }
    if target_success_bps > 10_000
        || observations
            .iter()
            .any(|observation| observation.uncertainty_bps > 10_000)
    {
        return Err(RunError::InvalidUncertainty);
    }

    let mut candidates = observations
        .iter()
        .map(|observation| observation.uncertainty_bps)
        .collect::<Vec<_>>();
    candidates.sort_unstable();
    candidates.dedup();
    candidates.push(10_000);
    candidates.sort_unstable();
    candidates.dedup();

    candidates
        .into_iter()
        .filter_map(|threshold| {
            let (successes, denominator) = observations
                .iter()
                .filter(|observation| observation.uncertainty_bps < threshold)
                .fold(
                    (0_usize, 0_usize),
                    |(successes, denominator), observation| {
                        (
                            successes + usize::from(observation.succeeded),
                            denominator + 1,
                        )
                    },
                );
            if denominator == 0 {
                return None;
            }
            let measured_success_bps = ratio_bps(successes, denominator)?;
            (measured_success_bps >= target_success_bps).then_some(CalibrationReport {
                uncertainty_threshold_bps: threshold,
                target_success_bps,
                denominator,
                successes,
                measured_success_bps,
            })
        })
        .next_back()
        .ok_or(RunError::UnmetCalibrationTarget)
}

fn ratio_bps(numerator: usize, denominator: usize) -> Option<u16> {
    let value =
        u128::try_from(numerator).ok()?.checked_mul(10_000)? / u128::try_from(denominator).ok()?;
    u16::try_from(value).ok()
}

/// The explicit signal reported after a completed step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StepOutcome {
    /// Whether the step met the caller's step-level success criterion.
    pub succeeded: bool,
    /// Caller-measured uncertainty in basis points, or `None` when unavailable.
    pub uncertainty_bps: Option<u16>,
    /// Number of retries already attempted for this step.
    pub retry_count: u16,
}

impl StepOutcome {
    /// Creates a successful outcome without an uncertainty measurement.
    #[must_use]
    pub const fn success() -> Self {
        Self {
            succeeded: true,
            uncertainty_bps: None,
            retry_count: 0,
        }
    }

    /// Returns an outcome with an uncertainty value.
    #[must_use]
    pub const fn with_uncertainty(mut self, uncertainty_bps: u16) -> Self {
        self.uncertainty_bps = Some(uncertainty_bps);
        self
    }

    /// Returns an outcome with a retry count.
    #[must_use]
    pub const fn with_retries(mut self, retry_count: u16) -> Self {
        self.retry_count = retry_count;
        self
    }

    /// Returns a failed outcome.
    #[must_use]
    pub const fn failed() -> Self {
        Self {
            succeeded: false,
            uncertainty_bps: None,
            retry_count: 0,
        }
    }
}

/// Estimated resources reserved for an authorized step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StepEstimate {
    /// Expected input token count.
    pub input_tokens: u64,
    /// Expected output token count.
    pub output_tokens: u64,
    /// Admitted cost in millionths of a dollar.
    pub cost_microdollars: u64,
    /// Admitted latency estimate in milliseconds.
    pub latency_ms: u64,
}

/// An authorization that tells a caller which model to use.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepAuthorization {
    /// One-based step number.
    pub step: u32,
    /// Selected stable model identifier.
    pub model_id: String,
    /// Resources reserved by this authorization.
    pub estimate: StepEstimate,
}

/// Cumulative resource usage for a run.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RunUsage {
    /// Cost admitted so far in millionths of a dollar.
    pub cost_microdollars: u64,
    /// Latency estimate admitted so far in milliseconds.
    pub latency_ms: u64,
    /// Number of authorized steps.
    pub steps: u32,
}

/// The current state of a deterministic run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RunState {
    /// The run can authorize a step.
    Ready,
    /// A step is authorized and awaiting an outcome.
    StepInProgress,
    /// A step would exceed at least one hard limit.
    BudgetBlocked,
}

/// A routing error or rejected configuration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RunError {
    /// Two models have the same identifier.
    DuplicateModel(String),
    /// The policy route is empty.
    EmptyRoute,
    /// A policy route references a model absent from the catalog.
    UnknownModel(String),
    /// Route ranks are not strictly increasing.
    InvalidRoute,
    /// Uncertainty is outside the supported basis-point range.
    InvalidUncertainty,
    /// Calibration has no observations.
    EmptyCalibration,
    /// No nonempty below-threshold group met the requested success rate.
    UnmetCalibrationTarget,
    /// A benchmark policy selected a model with no labeled fixture outcome.
    InvalidBenchmarkModel(String),
    /// A numeric estimate overflowed.
    ArithmeticOverflow,
    /// The previous authorization has not received an outcome.
    StepInProgress,
    /// No step is awaiting an outcome.
    NoStepInProgress,
    /// The run has exhausted or would exceed its limits.
    BudgetBlocked(BudgetViolation),
}

impl fmt::Display for RunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateModel(id) => write!(formatter, "duplicate model: {id}"),
            Self::EmptyRoute => formatter.write_str("policy route cannot be empty"),
            Self::UnknownModel(id) => write!(formatter, "unknown model in route: {id}"),
            Self::InvalidRoute => formatter.write_str("route ranks must strictly increase"),
            Self::InvalidUncertainty => formatter.write_str("uncertainty must be 0..=10000 bps"),
            Self::EmptyCalibration => formatter.write_str("calibration cannot be empty"),
            Self::UnmetCalibrationTarget => {
                formatter.write_str("calibration target is not met by any nonempty threshold group")
            }
            Self::InvalidBenchmarkModel(id) => {
                write!(
                    formatter,
                    "benchmark has no labeled outcome for model: {id}"
                )
            }
            Self::ArithmeticOverflow => formatter.write_str("resource estimate overflowed"),
            Self::StepInProgress => formatter.write_str("a step is already in progress"),
            Self::NoStepInProgress => formatter.write_str("no step is in progress"),
            Self::BudgetBlocked(violation) => write!(formatter, "budget blocked: {violation}"),
        }
    }
}

impl std::error::Error for RunError {}

/// The first hard limit a step would exceed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BudgetViolation {
    /// The next step would exceed maximum admitted cost.
    Cost,
    /// The next step would exceed maximum admitted latency.
    Latency,
    /// No further step is permitted.
    Steps,
}

impl fmt::Display for BudgetViolation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Cost => "cost limit",
            Self::Latency => "latency limit",
            Self::Steps => "step limit",
        })
    }
}

/// A deterministic model-switching run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Run {
    catalog: ModelCatalog,
    budget: RunBudget,
    policy: SwitchPolicy,
    route_index: usize,
    certain_successes: u8,
    usage: RunUsage,
    state: RunState,
    blocked_violation: Option<BudgetViolation>,
}

impl Run {
    /// Validates configuration and creates a run.
    pub fn new(
        catalog: ModelCatalog,
        budget: RunBudget,
        policy: SwitchPolicy,
    ) -> Result<Self, RunError> {
        validate_policy(&catalog, &policy)?;
        Ok(Self {
            catalog,
            budget,
            policy,
            route_index: 0,
            certain_successes: 0,
            usage: RunUsage::default(),
            state: RunState::Ready,
            blocked_violation: None,
        })
    }

    /// Returns the current stable model identifier.
    #[must_use]
    pub fn current_model_id(&self) -> &str {
        &self.policy.route[self.route_index]
    }

    /// Returns admitted resource usage.
    #[must_use]
    pub const fn usage(&self) -> RunUsage {
        self.usage
    }

    /// Returns the run state.
    #[must_use]
    pub const fn state(&self) -> RunState {
        self.state
    }

    /// Reserves a step if all hard limits permit it.
    pub fn next_step(
        &mut self,
        input_tokens: u64,
        output_tokens: u64,
    ) -> Result<StepAuthorization, RunError> {
        if self.state == RunState::StepInProgress {
            return Err(RunError::StepInProgress);
        }
        if self.state == RunState::BudgetBlocked {
            return Err(RunError::BudgetBlocked(
                self.blocked_violation
                    .expect("blocked runs retain their budget violation"),
            ));
        }
        if self.usage.steps >= self.budget.max_steps {
            return self.block(BudgetViolation::Steps);
        }

        let model_id = self.current_model_id().to_owned();
        let model = self
            .catalog
            .get(&model_id)
            .expect("policy was validated at construction");
        let estimate = model.estimate(input_tokens, output_tokens)?;
        let next_cost = self
            .usage
            .cost_microdollars
            .checked_add(estimate.cost_microdollars)
            .ok_or(RunError::ArithmeticOverflow)?;
        let next_latency = self
            .usage
            .latency_ms
            .checked_add(estimate.latency_ms)
            .ok_or(RunError::ArithmeticOverflow)?;
        let violation = if next_cost > self.budget.max_cost_microdollars {
            Some(BudgetViolation::Cost)
        } else if next_latency > self.budget.max_latency_ms {
            Some(BudgetViolation::Latency)
        } else {
            None
        };

        if let Some(violation) = violation {
            return self.block(violation);
        }

        self.usage = RunUsage {
            cost_microdollars: next_cost,
            latency_ms: next_latency,
            steps: self.usage.steps + 1,
        };
        self.state = RunState::StepInProgress;
        Ok(StepAuthorization {
            step: self.usage.steps,
            model_id,
            estimate,
        })
    }

    fn block<T>(&mut self, violation: BudgetViolation) -> Result<T, RunError> {
        self.blocked_violation = Some(violation);
        self.state = RunState::BudgetBlocked;
        Err(RunError::BudgetBlocked(violation))
    }

    /// Records an explicit outcome and selects the model for the next step.
    pub fn complete_step(&mut self, outcome: StepOutcome) -> Result<&str, RunError> {
        if self.state != RunState::StepInProgress {
            return Err(RunError::NoStepInProgress);
        }
        if outcome.uncertainty_bps.is_some_and(|value| value > 10_000) {
            return Err(RunError::InvalidUncertainty);
        }

        let should_escalate = !outcome.succeeded
            || outcome.retry_count >= self.policy.retry_threshold
            || outcome
                .uncertainty_bps
                .is_some_and(|value| value >= self.policy.uncertainty_threshold_bps);

        if should_escalate {
            self.route_index = self
                .route_index
                .saturating_add(1)
                .min(self.policy.route.len() - 1);
            self.certain_successes = 0;
        } else if outcome.succeeded
            && outcome
                .uncertainty_bps
                .is_some_and(|value| value < self.policy.uncertainty_threshold_bps)
        {
            self.certain_successes = self.certain_successes.saturating_add(1);
            if self.route_index > 0
                && self.certain_successes >= self.policy.certain_successes_to_downgrade
            {
                self.route_index -= 1;
                self.certain_successes = 0;
            }
        } else {
            self.certain_successes = 0;
        }

        self.state = RunState::Ready;
        Ok(self.current_model_id())
    }
}

/// The labeled outcome expected from one synthetic model for a benchmark step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LabeledOutcome {
    /// Whether this model result meets the step's quality label.
    pub succeeded: bool,
    /// Measured uncertainty in basis points.
    pub uncertainty_bps: u16,
}

impl From<LabeledOutcome> for StepOutcome {
    fn from(value: LabeledOutcome) -> Self {
        StepOutcome {
            succeeded: value.succeeded,
            uncertainty_bps: Some(value.uncertainty_bps),
            retry_count: 0,
        }
    }
}

/// One labeled step in a reproducible local routing benchmark.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BenchmarkStep {
    /// Stable label printed in diagnostics.
    pub label: String,
    /// Estimated input tokens for this step.
    pub input_tokens: u64,
    /// Estimated output tokens for this step.
    pub output_tokens: u64,
    /// Fixed synthetic outcome if the compact model is selected.
    pub compact: LabeledOutcome,
    /// Fixed synthetic outcome if the balanced model is selected.
    pub balanced: LabeledOutcome,
    /// Fixed synthetic outcome if the deep model is selected.
    pub deep: LabeledOutcome,
}

impl BenchmarkStep {
    /// Returns the fixture outcome for a model in the synthetic catalog.
    #[must_use]
    pub fn outcome_for(&self, model_id: &str) -> Option<StepOutcome> {
        match model_id {
            "compact" => Some(self.compact.into()),
            "balanced" => Some(self.balanced.into()),
            "deep" => Some(self.deep.into()),
            _ => None,
        }
    }
}

/// Aggregate metrics from one benchmark route.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BenchmarkMetrics {
    /// Number of labeled steps supplied to the route.
    pub scheduled_steps: usize,
    /// Number of steps admitted and evaluated.
    pub attempted_steps: usize,
    /// Successful evaluations in `attempted_steps`.
    pub successful_steps: usize,
    /// Admitted estimated cost in millionths of a dollar.
    pub cost_microdollars: u64,
    /// Admitted estimated latency in milliseconds.
    pub latency_ms: u64,
}

impl BenchmarkMetrics {
    /// Returns quality as successes / attempted steps in basis points.
    ///
    /// Zero is returned when the route admitted no steps. Callers should inspect
    /// [`Self::attempted_steps`] as the denominator rather than treating zero as
    /// a measured quality rate.
    #[must_use]
    pub fn success_rate_bps(&self) -> u16 {
        ratio_bps(self.successful_steps, self.attempted_steps).unwrap_or(0)
    }
}

/// Baseline and routed results for the same labeled steps.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BenchmarkReport {
    /// Fixed deep-model route.
    pub baseline: BenchmarkMetrics,
    /// Step-level switching route.
    pub router: BenchmarkMetrics,
}

/// Runs an offline benchmark using caller-supplied labels and no model calls.
pub fn benchmark_steps(
    catalog: ModelCatalog,
    budget: RunBudget,
    router_policy: SwitchPolicy,
    steps: &[BenchmarkStep],
) -> Result<BenchmarkReport, RunError> {
    let baseline_policy = SwitchPolicy {
        route: vec!["deep".to_owned()],
        uncertainty_threshold_bps: 10_000,
        retry_threshold: u16::MAX,
        certain_successes_to_downgrade: 1,
    };
    let baseline = benchmark_route(catalog.clone(), budget, baseline_policy, steps)?;
    let router = benchmark_route(catalog, budget, router_policy, steps)?;
    Ok(BenchmarkReport { baseline, router })
}

fn benchmark_route(
    catalog: ModelCatalog,
    budget: RunBudget,
    policy: SwitchPolicy,
    steps: &[BenchmarkStep],
) -> Result<BenchmarkMetrics, RunError> {
    let mut run = Run::new(catalog, budget, policy)?;
    let mut attempted_steps = 0;
    let mut successful_steps = 0;

    for step in steps {
        let authorization = match run.next_step(step.input_tokens, step.output_tokens) {
            Ok(authorization) => authorization,
            Err(RunError::BudgetBlocked(_)) => break,
            Err(error) => return Err(error),
        };
        let outcome =
            step.outcome_for(&authorization.model_id)
                .ok_or(RunError::InvalidBenchmarkModel(
                    authorization.model_id.clone(),
                ))?;
        attempted_steps += 1;
        successful_steps += usize::from(outcome.succeeded);
        run.complete_step(outcome)?;
    }

    let usage = run.usage();
    Ok(BenchmarkMetrics {
        scheduled_steps: steps.len(),
        attempted_steps,
        successful_steps,
        cost_microdollars: usage.cost_microdollars,
        latency_ms: usage.latency_ms,
    })
}

fn validate_policy(catalog: &ModelCatalog, policy: &SwitchPolicy) -> Result<(), RunError> {
    if policy.route.is_empty() {
        return Err(RunError::EmptyRoute);
    }
    if policy.uncertainty_threshold_bps > 10_000 {
        return Err(RunError::InvalidUncertainty);
    }
    let mut previous_rank = None;
    for id in &policy.route {
        let model = catalog
            .get(id)
            .ok_or_else(|| RunError::UnknownModel(id.clone()))?;
        if previous_rank.is_some_and(|rank| rank >= model.rank) {
            return Err(RunError::InvalidRoute);
        }
        previous_rank = Some(model.rank);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget() -> RunBudget {
        RunBudget {
            max_cost_microdollars: 1_000_000,
            max_latency_ms: 10_000,
            max_steps: 10,
        }
    }

    #[test]
    fn escalates_only_on_explicit_signal() {
        let mut run = Run::new(
            ModelCatalog::synthetic(),
            budget(),
            SwitchPolicy::synthetic(),
        )
        .unwrap();

        assert_eq!(run.next_step(100, 100).unwrap().model_id, "compact");
        assert_eq!(
            run.complete_step(StepOutcome::success()).unwrap(),
            "compact"
        );
        assert_eq!(run.next_step(100, 100).unwrap().model_id, "compact");
        assert_eq!(
            run.complete_step(StepOutcome::success().with_uncertainty(8_000))
                .unwrap(),
            "balanced"
        );
    }

    #[test]
    fn downgrade_requires_consecutive_certain_successes() {
        let policy = SwitchPolicy {
            route: vec!["compact".to_owned(), "balanced".to_owned()],
            uncertainty_threshold_bps: 7_000,
            retry_threshold: 1,
            certain_successes_to_downgrade: 2,
        };
        let mut run = Run::new(ModelCatalog::synthetic(), budget(), policy).unwrap();
        run.next_step(1, 1).unwrap();
        run.complete_step(StepOutcome::success().with_uncertainty(8_000))
            .unwrap();
        run.next_step(1, 1).unwrap();
        run.complete_step(StepOutcome::success().with_uncertainty(1_000))
            .unwrap();
        assert_eq!(run.current_model_id(), "balanced");
        run.next_step(1, 1).unwrap();
        run.complete_step(StepOutcome::success().with_uncertainty(1_000))
            .unwrap();
        assert_eq!(run.current_model_id(), "compact");
    }

    #[test]
    fn hard_budget_is_checked_before_admission() {
        let mut run = Run::new(
            ModelCatalog::synthetic(),
            RunBudget {
                max_cost_microdollars: 300,
                max_latency_ms: 10_000,
                max_steps: 1,
            },
            SwitchPolicy::synthetic(),
        )
        .unwrap();

        let error = run.next_step(1_000, 1_000).unwrap_err();
        assert_eq!(error, RunError::BudgetBlocked(BudgetViolation::Cost));
        assert_eq!(run.usage(), RunUsage::default());
        assert_eq!(run.state(), RunState::BudgetBlocked);
        assert_eq!(
            run.next_step(1_000, 1_000),
            Err(RunError::BudgetBlocked(BudgetViolation::Cost))
        );
    }

    #[test]
    fn cost_rounding_does_not_overflow_when_the_rounded_result_fits() {
        let model = ModelSpec::new("model", 0, 1, 0, 1);
        assert_eq!(
            model.estimate(u64::MAX, 0).unwrap().cost_microdollars,
            18_446_744_073_709_552
        );
    }

    #[test]
    fn exhausted_step_budget_does_not_evaluate_an_unneeded_estimate() {
        let model = ModelSpec::new("model", 0, u64::MAX, u64::MAX, 1);
        let mut catalog = ModelCatalog::new();
        catalog.insert(model).unwrap();
        let mut run = Run::new(
            catalog,
            RunBudget {
                max_cost_microdollars: u64::MAX,
                max_latency_ms: u64::MAX,
                max_steps: 0,
            },
            SwitchPolicy {
                route: vec!["model".into()],
                uncertainty_threshold_bps: 1,
                retry_threshold: 1,
                certain_successes_to_downgrade: 1,
            },
        )
        .unwrap();

        assert_eq!(
            run.next_step(u64::MAX, u64::MAX),
            Err(RunError::BudgetBlocked(BudgetViolation::Steps))
        );
    }

    #[test]
    fn invalid_outcome_does_not_complete_step() {
        let mut run = Run::new(
            ModelCatalog::synthetic(),
            budget(),
            SwitchPolicy::synthetic(),
        )
        .unwrap();
        run.next_step(1, 1).unwrap();
        assert_eq!(
            run.complete_step(StepOutcome::success().with_uncertainty(10_001)),
            Err(RunError::InvalidUncertainty)
        );
        assert_eq!(run.state(), RunState::StepInProgress);
    }

    #[test]
    fn calibration_uses_labeled_success_denominator() {
        let observations = [
            CalibrationObservation {
                uncertainty_bps: 1_000,
                succeeded: true,
            },
            CalibrationObservation {
                uncertainty_bps: 2_000,
                succeeded: true,
            },
            CalibrationObservation {
                uncertainty_bps: 7_000,
                succeeded: false,
            },
            CalibrationObservation {
                uncertainty_bps: 9_000,
                succeeded: false,
            },
        ];

        assert_eq!(
            calibrate_uncertainty_threshold(&observations, 8_000).unwrap(),
            CalibrationReport {
                uncertainty_threshold_bps: 7_000,
                target_success_bps: 8_000,
                denominator: 2,
                successes: 2,
                measured_success_bps: 10_000,
            }
        );
    }

    #[test]
    fn calibration_rejects_invalid_or_unmet_input() {
        assert_eq!(
            calibrate_uncertainty_threshold(&[], 8_000),
            Err(RunError::EmptyCalibration)
        );
        assert_eq!(
            calibrate_uncertainty_threshold(
                &[CalibrationObservation {
                    uncertainty_bps: 1,
                    succeeded: false,
                }],
                10_001,
            ),
            Err(RunError::InvalidUncertainty)
        );
        assert_eq!(
            calibrate_uncertainty_threshold(
                &[CalibrationObservation {
                    uncertainty_bps: 1,
                    succeeded: false,
                }],
                10_000,
            ),
            Err(RunError::UnmetCalibrationTarget)
        );
    }

    #[test]
    fn policy_rejects_uncertainty_threshold_outside_basis_point_range() {
        let mut policy = SwitchPolicy::synthetic();
        policy.uncertainty_threshold_bps = 10_001;
        assert_eq!(
            Run::new(ModelCatalog::synthetic(), budget(), policy),
            Err(RunError::InvalidUncertainty)
        );
    }

    #[test]
    fn benchmark_reports_attempted_success_denominator() {
        let step = BenchmarkStep {
            label: "labeled".to_owned(),
            input_tokens: 1_000,
            output_tokens: 300,
            compact: LabeledOutcome {
                succeeded: true,
                uncertainty_bps: 1_000,
            },
            balanced: LabeledOutcome {
                succeeded: true,
                uncertainty_bps: 1_000,
            },
            deep: LabeledOutcome {
                succeeded: false,
                uncertainty_bps: 1_000,
            },
        };
        let report = benchmark_steps(
            ModelCatalog::synthetic(),
            RunBudget {
                max_cost_microdollars: 1_000_000,
                max_latency_ms: 10_000,
                max_steps: 1,
            },
            SwitchPolicy::synthetic(),
            &[step],
        )
        .unwrap();

        assert_eq!(report.baseline.attempted_steps, 1);
        assert_eq!(report.baseline.successful_steps, 0);
        assert_eq!(report.baseline.success_rate_bps(), 0);
        assert_eq!(report.router.attempted_steps, 1);
        assert_eq!(report.router.successful_steps, 1);
        assert_eq!(report.router.success_rate_bps(), 10_000);
    }
}
