use super::*;
use contracts::QueueHealth;

#[derive(Clone, Copy, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum ProbeState {
    Pending,
    Ready,
    Unconfirmed,
    Unavailable,
}

impl ProbeState {
    fn name(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Ready => "ready",
            Self::Unconfirmed => "unconfirmed",
            Self::Unavailable => "unavailable",
        }
    }
}

/// A queue whose probe state changed. Repeated samples with the same state
/// produce none, so a failing probe that is retried every second reports once.
#[derive(Debug, PartialEq)]
pub struct ProbeTransition {
    pub queue: String,
    pub state: &'static str,
    pub reason: Option<String>,
}

impl Dispatcher {
    pub fn begin_compute_probes(&mut self) {
        for probe in self.catalog.compute_probes.values() {
            for key in &probe.queues {
                self.queue_probe_state
                    .insert(key.clone(), ProbeState::Pending);
            }
        }
    }

    pub(super) fn awaiting_queue_probe(&self, plan: &Plan) -> bool {
        plan.compute
            .iter()
            .any(|key| self.queue_probe_state.get(key) == Some(&ProbeState::Pending))
    }

    /// Only the owner of a declared queue can change its readiness. Memory-domain
    /// availability (including shared host RAM) has a separate source of truth.
    pub fn observe_queues(
        &mut self,
        provider: &str,
        sample: Result<BTreeMap<String, QueueHealth>, String>,
    ) -> Vec<ProbeTransition> {
        let mut transitions = Vec::new();
        let Some(probe) = self.catalog.compute_probes.get(provider) else {
            return transitions;
        };
        for key in &probe.queues {
            let queue = self.catalog.compute_devices.get_mut(key).unwrap();
            let (status, reason) = match &sample {
                Err(error) => (ProbeState::Unconfirmed, Some(error.clone())),
                Ok(rows) => match rows.get(key) {
                    Some(row) if row.ready => (ProbeState::Ready, None),
                    Some(row) => (
                        ProbeState::Unavailable,
                        Some(
                            row.reason
                                .clone()
                                .unwrap_or_else(|| "provider reported unavailable".into()),
                        ),
                    ),
                    None => (
                        ProbeState::Unavailable,
                        Some("queue missing from provider sample".into()),
                    ),
                },
            };
            let previous = self.queue_probe_state.insert(key.clone(), status);
            if previous != Some(status) {
                transitions.push(ProbeTransition {
                    queue: key.clone(),
                    state: status.name(),
                    reason: reason.clone(),
                });
            }
            // An unreadable probe suspends dispatch. A confirmed loss invalidates
            // all contexts that spanned the transition, even after an unreadable probe.
            if status == ProbeState::Unavailable && previous != Some(status) {
                for &index in self
                    .residents
                    .keys()
                    .filter(|&&i| self.catalog.plans[i].compute.contains(key))
                {
                    self.invalidated.entry(index).or_insert_with(|| {
                        format!("device {key} unavailable: {}", reason.as_deref().unwrap())
                    });
                }
            }
            queue.ready = status == ProbeState::Ready;
            queue.reason = reason;
        }
        transitions
    }

    pub fn device_invalidated(&self, plan: usize) -> bool {
        self.invalidated.contains_key(&plan)
    }

    /// A recovered queue can start new instances. Anything that spanned the
    /// outage must first finish its outstanding command and release its context.
    pub fn begin_device_retirements(&mut self) -> Vec<(usize, String)> {
        let mut work = Vec::new();
        for (&index, reason) in &self.invalidated {
            let resident = self.residents.get_mut(&index).unwrap();
            if resident.busy.is_none() && !resident.maintenance {
                resident.maintenance = true;
                work.push((index, reason.clone()));
            }
        }
        work
    }
}
