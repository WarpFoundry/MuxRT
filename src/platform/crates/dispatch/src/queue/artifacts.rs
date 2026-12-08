use super::*;

impl Dispatcher {
    /// A resident activation owns its loaded release. Only cold routes use the
    /// store observation for admission. A queue can recover while the request
    /// waits, so readiness is checked separately when the dispatcher selects it.
    pub fn needs_release_observation(&self, plan: usize, job: &Request) -> bool {
        !self.residents.contains_key(&plan) && self.catalog.plans[plan].accepts(job)
    }

    pub fn observe_release(&mut self, plan: usize, state: ReleaseAvailability) {
        self.availability.insert(plan, state);
        if state != ReleaseAvailability::Installed && !self.residents.contains_key(&plan) {
            self.prepared.remove(&plan);
        }
    }

    /// An independent SDK may populate the store while this service waits for an origin.
    pub fn waiting_release_alternatives(&self) -> BTreeSet<usize> {
        let mut alternatives = BTreeSet::new();
        if self.preparing.is_empty() {
            return alternatives;
        }
        for entry in self.entries.values().filter(|e| e.bound.is_none()) {
            if !self
                .preparing
                .keys()
                .any(|&i| self.candidate(entry, i, &self.catalog.plans[i]))
            {
                continue;
            }
            for (&i, state) in &self.availability {
                if matches!(
                    state,
                    ReleaseAvailability::Download | ReleaseAvailability::Unavailable
                ) && !self.preparing.contains_key(&i)
                    && self.candidate(entry, i, &self.catalog.plans[i])
                {
                    alternatives.insert(i);
                }
            }
        }
        alternatives
    }

    pub(super) fn fetch_cost(&self, plan: usize, now: Instant) -> Option<f64> {
        if self.residents.contains_key(&plan) {
            return Some(0.);
        }
        match self.availability.get(&plan) {
            Some(ReleaseAvailability::Unavailable) => None,
            Some(ReleaseAvailability::Download) => {
                let ms = self.catalog.plans[plan].fetch_ms? as f64;
                let elapsed = self.preparing.get(&plan).map_or(0., |t| {
                    now.saturating_duration_since(*t).as_secs_f64() * 1000.
                });
                (elapsed <= ms).then_some(ms - elapsed)
            }
            _ => Some(0.),
        }
    }

    pub(super) fn needs_release(&self, plan: usize) -> bool {
        !self.catalog.plans[plan].release.is_empty() && !self.prepared.contains(&plan)
    }

    /// Requests whose next runnable turn may now use a newly prepared release.
    pub fn waiting_for_prepared_plan(&self, plan: usize) -> impl Iterator<Item = &str> {
        self.entries.values().filter_map(move |entry| {
            (!entry.in_step
                && !entry.input_wait
                && !entry.cancelled
                && !entry.awaiting_capture()
                && self.candidate(entry, plan, &self.catalog.plans[plan]))
                .then_some(entry.job.id.as_str())
        })
    }

    pub(super) fn start_preparation(&mut self, plan: usize) -> Action {
        self.preparing.insert(plan, Instant::now());
        self.lifecycle.entry(plan).or_insert_with(|| json!({}))["artifacts"] =
            json!({"status":"preparing"});
        Action::Prepare { plan }
    }

    /// A receipt enables normal admission. Queued requests still own no device resources.
    pub fn finish_preparation(&mut self, plan: usize, error: Option<&str>, ms: f64) -> Vec<String> {
        self.preparing.remove(&plan);
        let state = self.lifecycle.entry(plan).or_insert_with(|| json!({}));
        let Some(reason) = error else {
            self.availability
                .insert(plan, ReleaseAvailability::Installed);
            self.prepared.insert(plan);
            state["artifacts"] = json!({"status":"ready","elapsed_ms":ms});
            return Vec::new();
        };
        state["artifacts"] = json!({"status":"failed","error":reason,"elapsed_ms":ms});
        if self.pending_warm.iter().any(|p| p.plan == plan) {
            self.pending_warm.retain(|p| p.plan != plan);
            self.start_waits.remove(&plan);
            state["prewarm"] = json!({"status":"failed","error":reason,"elapsed_ms":ms});
        }
        self.record_failure(plan);
        // A request can try another compatible release once. New requests follow the
        // plan's normal restart policy, even when its configured backoff is zero.
        let affected: Vec<_> = self
            .entries
            .values_mut()
            .filter(|e| {
                e.bound.is_none()
                    && e.parked.as_ref().is_none_or(|h| h.plan == plan)
                    && self.catalog.plans[plan].accepts(&e.job)
            })
            .filter_map(|e| {
                if let std::collections::btree_map::Entry::Vacant(slot) =
                    e.excluded_plans.entry(plan)
                {
                    slot.insert(PlanExclusion::PreparationFailed);
                    Some(e.job.id.clone())
                } else {
                    None
                }
            })
            .collect();
        let denied: Vec<_> = affected
            .into_iter()
            .filter(|id| {
                let e = &self.entries[id];
                !self
                    .catalog
                    .plans
                    .iter()
                    .enumerate()
                    .any(|(i, p)| self.live_route(e, i, p) && self.fits_alone(i, p, &e.job))
            })
            .collect();
        for id in &denied {
            self.entries.remove(id);
        }
        denied
    }
}
