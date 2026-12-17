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
    tokens
        .checked_mul(rate)
        .ok_or(RunError::ArithmeticOverflow)?
        .checked_add(999)
        .ok_or(RunError::ArithmeticOverflow)?
        .checked_div(1000)
        .ok_or(RunError::ArithmeticOverflow)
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
            return Err(RunError::BudgetBlocked(BudgetViolation::Steps));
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
        } else if self.usage.steps >= self.budget.max_steps {
            Some(BudgetViolation::Steps)
        } else {
            None
        };

        if let Some(violation) = violation {
            self.state = RunState::BudgetBlocked;
            return Err(RunError::BudgetBlocked(violation));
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
}
