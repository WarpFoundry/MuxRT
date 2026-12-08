use super::*;
use std::time::Duration;

pub(super) struct Failure {
    at: Instant,
    count: u32,
    delay: Duration,
}

impl Failure {
    fn remaining_ms(&self) -> u64 {
        let left = self.delay.saturating_sub(self.at.elapsed());
        left.as_micros().div_ceil(1000) as u64
    }
}

impl Dispatcher {
    pub fn between_commands(&self, index: usize) -> bool {
        self.residents
            .get(&index)
            .is_some_and(|r| r.first_ack.is_some() && r.busy.is_none() && !r.maintenance)
    }

    pub(super) fn record_failure(&mut self, index: usize) {
        let count = self
            .failures
            .get(&index)
            .map_or(1, |previous| previous.count.saturating_add(1));
        let schedule = &self.catalog.restart;
        let delay = schedule
            .backoff_ms
            .get((count - 1) as usize)
            .copied()
            .unwrap_or(schedule.cooldown_ms);
        self.failures.insert(
            index,
            Failure {
                at: Instant::now(),
                count,
                delay: Duration::from_millis(delay),
            },
        );
    }

    pub(super) fn retry_ms(&self, index: usize) -> u64 {
        self.failures.get(&index).map_or(0, Failure::remaining_ms)
    }

    pub(super) fn recovery_status(&self, index: usize) -> Option<Value> {
        let failure = self.failures.get(&index)?;
        Some(json!({"consecutive_failures":failure.count,"retry_after_ms":failure.remaining_ms()}))
    }

    /// Bound sessions are settled by lost(). Evaluate alternate plans for queued work first.
    pub fn take_unroutable(&mut self) -> Vec<(String, String)> {
        self.take_unroutable_matching(None)
    }

    pub fn take_unroutable_after_loss(&mut self, plan: usize) -> Vec<(String, String)> {
        self.take_unroutable_matching(Some(plan))
    }

    fn take_unroutable_matching(&mut self, failed_plan: Option<usize>) -> Vec<(String, String)> {
        let denied: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, e)| e.bound.is_none() && e.parked.is_none())
            .filter(|(_, e)| failed_plan.is_none_or(|i| self.catalog.plans[i].accepts(&e.job)))
            .filter_map(|(id, e)| {
                self.check_routes(&e.job, &e.excluded_plans)
                    .err()
                    .map(|error| (id.clone(), error.to_string()))
            })
            .collect();
        for (id, _) in &denied {
            self.entries.remove(id);
        }
        denied
    }
}
