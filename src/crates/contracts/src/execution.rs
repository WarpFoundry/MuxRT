//! Shared time budgets and request-local execution errors.
use std::time::Instant;

/// The slice starts at the model tick. Competitors' deadlines keep running
/// while the worker loads weights, opens the session or repays cache debt.
#[derive(Clone, Copy)]
pub struct StepBudget {
    maximum_ms: f64,
    competitor: Option<(Instant, f64)>,
}

impl StepBudget {
    pub fn from_slice(ms: std::num::NonZeroU64) -> Self {
        Self {
            maximum_ms: ms.get() as f64,
            competitor: None,
        }
    }

    pub fn with_competitor(maximum_ms: f64, competitor: Option<(Instant, f64)>) -> Self {
        Self {
            maximum_ms,
            competitor,
        }
    }

    /// A plain slice can be sent before open because its clock starts with the tick.
    pub fn has_competitor(&self) -> bool {
        self.competitor.is_some()
    }

    /// Remaining competitor allowance independent of this tick's slice.
    pub fn competitor_ms(&self) -> Option<f64> {
        self.competitor
            .map(|(at, left)| (left - at.elapsed().as_secs_f64() * 1000.).max(0.))
    }

    pub fn remaining_ms(&self) -> f64 {
        self.competitor_ms()
            .map_or(self.maximum_ms, |left| self.maximum_ms.min(left))
    }
}

/// A single request failed while the instance remains available to its other sessions.
#[derive(Debug)]
pub enum RequestFailure {
    InvalidRequest(String),
    ModelOutput(String),
}

impl RequestFailure {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::InvalidRequest(_) => "invalid_request",
            Self::ModelOutput(_) => "model_output_error",
        }
    }
}

impl std::fmt::Display for RequestFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::InvalidRequest(message) | Self::ModelOutput(message)) = self;
        f.write_str(message)
    }
}

impl std::error::Error for RequestFailure {}
