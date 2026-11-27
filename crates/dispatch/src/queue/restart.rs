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

/// A stream can lose its worker after the caller received an input boundary.
#[derive(Debug)]
pub struct StreamLoss {
    pub plan: String,
    pub reason: String,
}

impl std::fmt::Display for StreamLoss {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "stream lost its worker on {}: {}",
            self.plan, self.reason
        )
    }
}

impl std::error::Error for StreamLoss {}

impl Dispatcher {
    pub fn between_commands(&self, index: usize) -> bool {
        self.residents
            .get(&index)
            .is_some_and(|r| r.first_ack.is_some() && r.busy.is_none() && !r.maintenance)
    }

    pub(super) fn take_stream_loss(&mut self, id: &str) -> Option<StreamLoss> {
        let index = self.stream_losses.iter().position(|(key, _)| key == id)?;
        self.stream_losses.remove(index).map(|(_, loss)| loss)
    }

    pub(super) fn remember_stream_loss(&mut self, id: &str, index: usize, reason: &str) {
        // These one-shot receipts hold no session state or device reservation.
        if self.stream_losses.len() == 256 {
            self.stream_losses.pop_front();
        }
        self.stream_losses.push_back((
            id.to_owned(),
            StreamLoss {
                plan: self.catalog.plans[index].id.clone(),
                reason: reason.to_owned(),
            },
        ));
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

    pub(super) fn fits_alone(&self, index: usize, plan: &Plan, job: &Request) -> bool {
        plan.compatible(&self.catalog)
            && plan.accepts(job)
            && Ledger::new(&self.catalog.devices)
                .shortage(&[
                    &plan.resident_mib,
                    &plan.session_mib,
                    &plan.dispatch_workspace(
                        !self.residents.contains_key(&index),
                        plan.batch_workspace(1),
                    ),
                ])
                .is_empty()
    }

    pub(super) fn check_routes(&self, job: &Request, excluded: &BTreeSet<usize>) -> Result<()> {
        let mut earliest = None;
        for (i, p) in self
            .catalog
            .plans
            .iter()
            .enumerate()
            .filter(|(i, p)| !excluded.contains(i) && self.fits_alone(*i, p, job))
        {
            let wait = self.retry_ms(i);
            if wait == 0 {
                return Ok(());
            }
            if earliest.is_none_or(|(ms, _)| wait < ms) {
                earliest = Some((wait, &p.id));
            }
        }
        if let Some((ms, plan)) = earliest {
            bail!("instance {plan} in restart backoff; retry after {ms} ms");
        }
        for id in &job.devices {
            if let Some(device) = self.catalog.compute_devices.get(id) {
                if !device.ready && job.devices.iter().all(|d| !self.catalog.compute_ready(d)) {
                    bail!(
                        "device {id} unavailable: {}",
                        device.reason.as_deref().unwrap_or("provider not ready")
                    );
                }
            }
        }
        if let Some(plan) = job
            .plan
            .as_ref()
            .and_then(|id| self.catalog.plans.iter().find(|p| &p.id == id))
        {
            for key in &plan.compute {
                if let Some(queue) = self.catalog.compute_devices.get(key).filter(|q| !q.ready) {
                    bail!(
                        "device {key} unavailable: {}",
                        queue.reason.as_deref().unwrap_or("provider not ready")
                    );
                }
            }
        }
        let mut deployments = self
            .catalog
            .plans
            .iter()
            .filter(|p| p.compatible(&self.catalog) && p.matches_deployment(job));
        let mut mismatches = Vec::new();
        for plan in deployments.clone().filter(|p| p.tasks.contains(&job.task)) {
            let Some((path, expected)) = plan.input_mismatch(&job.input) else {
                bail!("no compatible plan fits physical device capacity");
            };
            mismatches.push(format!(
                "plan {}: {path} mismatch, expected {expected}",
                plan.id
            ));
        }
        if !mismatches.is_empty() {
            bail!("no compatible plan for input; {}", mismatches.join("; "));
        }
        if let Some(plan) = deployments.next() {
            bail!(
                "no compatible plan for task {}; plan {} supports {}",
                job.task,
                plan.id,
                plan.tasks.join(", ")
            );
        }
        bail!("no compatible plan fits physical device capacity")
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
                self.check_routes(&e.job, &e.failed_preparations)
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
