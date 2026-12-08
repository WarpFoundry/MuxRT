//! A package opts into reuse of a terminal forward measurement for exact input dimensions.
use super::{valid_input_pointer, Memory, Plan, Request};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ExecutionTier {
    pub id: String,
    pub task: String,
    pub width: usize,
    /// Exact lengths at JSON pointers. Strings use UTF-8 bytes, arrays use element count.
    pub lengths: BTreeMap<String, usize>,
    /// Includes variable or non-instrumented workspace for all inputs matching these dimensions.
    pub floor_mib: u64,
    #[serde(skip)]
    pub observed: Option<TierObservation>,
    #[serde(skip)]
    pub probe_error: Option<String>,
    #[serde(skip)]
    pub warm_rechecked: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct TierObservation {
    pub workspace: Memory,
    pub peak_mib: u64,
    pub before_mib: u64,
    pub after_mib: u64,
    pub tensor_growth_mib: u64,
    pub elapsed_ms: f64,
    pub warm_ms: Option<f64>,
}

impl ExecutionTier {
    pub fn matches(&self, job: &Request) -> bool {
        self.task == job.task
            && self.lengths.iter().all(|(pointer, expected)| {
                job.input.pointer(pointer).and_then(|v| {
                    v.as_array()
                        .map(Vec::len)
                        .or_else(|| v.as_str().map(str::len))
                }) == Some(*expected)
            })
    }
}

impl Plan {
    pub fn forget_tier_measurements(&mut self) {
        for tier in &mut self.execution_tiers {
            tier.observed = None;
            tier.probe_error = None;
            tier.warm_rechecked = false;
        }
    }

    pub fn valid_execution_tiers(&self) -> bool {
        self.execution_tiers.is_empty()
            || self
                .compute
                .first()
                .is_some_and(|d| self.valid_tiers_on_domain(d))
    }

    pub(crate) fn valid_tiers_on_domain(&self, domain: &str) -> bool {
        let mut ids = BTreeSet::new();
        if self.compute.len() != 1 || !crate::abi1::is_accelerator_domain(domain) {
            return false;
        }
        self.execution_tiers.iter().enumerate().all(|(i, tier)| {
            let max_width = self.batch.get(&tier.task).copied().unwrap_or(1);
            if tier.id.is_empty()
                || !ids.insert(&tier.id)
                || !self.tasks.contains(&tier.task)
                || !(1..=max_width).contains(&tier.width)
            {
                return false;
            }
            let declared = self
                .batch_workspace(tier.width)
                .get(domain)
                .copied()
                .unwrap_or(0);
            let previous = self.execution_tiers[..i]
                .iter()
                .filter(|other| other.task == tier.task && other.width == tier.width);
            tier.floor_mib <= declared
                && tier.lengths.keys().all(|p| valid_input_pointer(p))
                && previous.into_iter().all(|other| {
                    // Two selectors must disagree on a shared dimension to be disjoint.
                    tier.lengths
                        .iter()
                        .any(|(path, n)| other.lengths.get(path).is_some_and(|v| v != n))
                })
        })
    }

    pub fn execution_tier<'a>(
        &self,
        width: usize,
        rows: impl Iterator<Item = &'a Request> + Clone,
    ) -> Option<&ExecutionTier> {
        self.execution_tiers
            .iter()
            .find(|t| t.width == width && rows.clone().all(|r| t.matches(r)))
    }
}
