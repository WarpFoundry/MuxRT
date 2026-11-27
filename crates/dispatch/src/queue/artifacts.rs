use super::*;

impl Dispatcher {
    pub(super) fn needs_release(&self, plan: usize) -> bool {
        !self.catalog.plans[plan].release.is_empty() && !self.prepared.contains(&plan)
    }

    pub(super) fn start_preparation(&mut self, plan: usize) -> Action {
        self.preparing.insert(plan);
        self.lifecycle.entry(plan).or_insert_with(|| json!({}))["artifacts"] =
            json!({"status":"preparing"});
        Action::Prepare { plan }
    }

    /// A receipt enables normal admission. Queued requests still own no device resources.
    pub fn finish_preparation(&mut self, plan: usize, error: Option<&str>, ms: f64) -> Vec<String> {
        self.preparing.remove(&plan);
        let state = self.lifecycle.entry(plan).or_insert_with(|| json!({}));
        let Some(reason) = error else {
            self.prepared.insert(plan);
            state["artifacts"] = json!({"status":"ready","elapsed_ms":ms});
            return Vec::new();
        };
        state["artifacts"] = json!({"status":"failed","error":reason,"elapsed_ms":ms});
        if self.pending_warm.contains(&plan) {
            self.pending_warm.retain(|&p| p != plan);
            state["prewarm"] = json!({"status":"failed","error":reason,"elapsed_ms":ms});
        }
        self.record_failure(plan);
        // A request can try another compatible release once. New requests follow the
        // plan's normal restart policy, even when its configured backoff is zero.
        for entry in self.entries.values_mut().filter(|e| {
            e.bound.is_none()
                && e.parked.as_ref().is_none_or(|h| h.plan == plan)
                && self.catalog.plans[plan].accepts(&e.job)
        }) {
            entry.failed_preparations.insert(plan);
        }
        let denied: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, e)| {
                e.bound.is_none()
                    && e.failed_preparations.contains(&plan)
                    && !self
                        .catalog
                        .plans
                        .iter()
                        .enumerate()
                        .any(|(i, p)| self.candidate(e, i, p) && self.fits_alone(i, p, &e.job))
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in &denied {
            self.entries.remove(id);
        }
        denied
    }
}
