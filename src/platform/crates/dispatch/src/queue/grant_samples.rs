//! Physical headroom views scoped to one immutable scheduling decision.
use super::*;
use std::cell::OnceCell;

pub(super) enum GrantDecision {
    Wait,
    Checked(Vec<String>),
}

pub(super) struct GrantSamples<'a> {
    core: &'a Dispatcher,
    available: OnceCell<Memory>,
    settled: OnceCell<Memory>,
}

impl<'a> GrantSamples<'a> {
    pub(super) fn new(core: &'a Dispatcher) -> Self {
        Self {
            core,
            available: OnceCell::new(),
            settled: OnceCell::new(),
        }
    }

    pub(super) fn available(&self) -> &Memory {
        self.available
            .get_or_init(|| self.core.available_for_grants())
    }

    pub(super) fn assess(
        &self,
        ledger: &Ledger,
        required: &[&Memory],
        e: &Entry,
        traced: bool,
        refreshes: &mut BTreeMap<String, Instant>,
        mut observe: impl FnMut(AdmissionObservation<'_>),
    ) -> GrantDecision {
        let mut shortage = ledger.shortage(required);
        if self.core.unobserved_domains(required, false) {
            if traced {
                observe(AdmissionObservation::MissingMemorySample);
            }
            return GrantDecision::Wait;
        }
        // A turn executing inside a previously charged grant needs no physical
        // increment. Still reject an unknown or overdrawn logical domain.
        if shortage.is_empty() && required.iter().all(|row| row.values().all(|&mib| mib == 0)) {
            return GrantDecision::Checked(shortage);
        }
        let available = self.available();
        let eventual = || {
            self.settled
                .get_or_init(|| self.core.headroom_after_commitments())
        };
        let mut waiting_for_grant = false;
        let mut report_memory = |domain: &str, need, waiting| {
            observe(AdmissionObservation::Memory {
                domain,
                request_mib: need,
                ledger_free_mib: ledger.unreserved(domain),
                grantable_mib: available.get(domain).copied(),
                after_settlement_mib: eventual().get(domain).copied(),
                waiting_for_sample: waiting,
            })
        };
        for (device, free) in available.iter() {
            let extra = required
                .iter()
                .map(|m| m.get(device).copied().unwrap_or(0))
                .fold(0u64, u64::saturating_add);
            let pending_sample = extra > *free
                && (extra <= eventual()[device] || self.core.release_needs_observation(device));
            if pending_sample {
                waiting_for_grant = true;

                if e.job.deadline_ms.is_some() || self.core.catalog.evict_idle_fixed {
                    let release = self.core.unobserved_release(device);
                    let settlement = if extra <= eventual()[device] {
                        self.core.backing_refresh(device, e.submitted)
                    } else {
                        None
                    };
                    if let Some(after) = release.max(settlement) {
                        let marker = refreshes.entry(device.clone()).or_insert(after);
                        *marker = (*marker).max(after);
                    }
                }
            } else if extra > *free && !shortage.contains(device) {
                shortage.push(device.clone());
            }
            if traced && (extra > *free || shortage.contains(device)) {
                report_memory(device, extra, pending_sample);
            }
        }
        if traced {
            for domain in shortage.iter().filter(|d| !available.contains_key(*d)) {
                let need = required.iter().fold(0u64, |n, m| {
                    n.saturating_add(m.get(domain).copied().unwrap_or(0))
                });
                report_memory(domain, need, false);
            }
        }
        // A logical shortage alone can underestimate the next victim size.
        // Let the previous unload reach the driver sample before choosing
        // another fixed worker to retire.
        if waiting_for_grant && (shortage.is_empty() || self.core.catalog.evict_idle_fixed) {
            return GrantDecision::Wait;
        }
        GrantDecision::Checked(shortage)
    }
}
