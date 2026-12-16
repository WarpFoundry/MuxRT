//! Apply the selected foreground action to the resource ledger and session bindings
//! before the service can dispatch another action.
use super::*;

impl Dispatcher {
    /// Timestamp the first handoff notification published for the current worker turn.
    pub fn observe_turn_yield(&mut self, plan: usize, published: Instant) {
        if let Some(resident) = self.residents.get_mut(&plan) {
            let us = published.saturating_duration_since(self.origin).as_micros();
            if resident.busy.is_some() && us >= resident.dispatched_us {
                resident.yield_requested_us.get_or_insert(us);
            }
        }
    }

    pub(super) fn reserve_dispatch(
        &mut self,
        mut a: Action,
        growth_failure: Option<String>,
    ) -> Option<Action> {
        if let Action::Park(p) = &a {
            let peak = self.begin_staging();
            let r = self.residents.get_mut(&p.plan).unwrap();
            r.maintenance = true;
            r.parking = true;
            r.staging_peak = peak;
            r.physical_release = r.charged.clone();
            r.workspace = p.peak.clone();
            r.dispatched_us = self.origin.elapsed().as_micros();
            return Some(a);
        }
        if let Action::Restore(r) = &a {
            self.admit_restore(r);
            return Some(a);
        }
        if let Action::Consolidate(m) = &mut a {
            if let Some(report) = m.targets.take() {
                self.lifecycle.entry(m.source).or_insert_with(|| json!({}))
                    ["last_replica_choice"] = report;
            }
            self.hold_relocation(
                &m.id,
                m.source,
                m.target,
                m.reservation.clone(),
                Some(m.waiting.clone()),
            );
            return Some(a);
        }
        if let Action::Step { plan, id, .. } = &a {
            if let Some(chunk) = self.entries.get_mut(id)?.pending_input.take() {
                a = Action::Input {
                    plan: *plan,
                    id: id.clone(),
                    chunk,
                };
            }
        }
        let r = self
            .residents
            .entry(a.plan())
            .or_insert_with(|| Resident::new(&self.catalog.plans[a.plan()]));
        match &a {
            Action::Park(_)
            | Action::Restore(_)
            | Action::Consolidate(_)
            | Action::Batch { .. }
            | Action::Prepare { .. }
            | Action::Prewarm { .. } => {
                unreachable!()
            }
            Action::GrowCache { domain, mib, .. } => {
                // Publish the commitment before sending the grant to the worker.
                r.reserve_growth(domain, *mib);
                r.maintenance = true;
            }
            Action::RevokePool { domain, mib, .. } => {
                r.begin_revocation(domain, *mib);
            }
            Action::TrimMemory { domain, mib, .. } | Action::TrimWeights { domain, mib, .. } => {
                r.physical_release.insert(domain.clone(), *mib);
                r.maintenance = true;
            }
            Action::Unload { .. } => {
                r.physical_release = r.charged.clone();
                r.maintenance = true;
            }
            Action::Step { plan, id, .. }
            | Action::GrowAndStep { plan, id, .. }
            | Action::RenewAndStep { plan, id, .. }
            | Action::Input { plan, id, .. }
            | Action::Cancel { plan, id } => {
                let e = self.entries.get_mut(id)?;
                e.in_step = true;
                e.begin_session_step();
                match &a {
                    Action::RenewAndStep {
                        domain,
                        object,
                        mib,
                        ..
                    } => r.reserve_object(domain, object, *mib),
                    Action::GrowAndStep { domain, mib, .. } => r.reserve_growth(domain, *mib),
                    _ => {}
                }
                if let Some(reason) = growth_failure {
                    e.failure = Some(reason);
                }
                e.first_dispatch_ms
                    .get_or_insert_with(|| e.submitted.elapsed().as_secs_f64() * 1000.);
                r.workspace = if matches!(&a, Action::Cancel { .. }) {
                    Memory::new()
                } else {
                    let p = &self.catalog.plans[*plan];
                    p.dispatch_workspace(
                        matches!(&a, Action::Step { cold: true, .. }),
                        e.workspace(p),
                    )
                    .into_owned()
                };
                r.tier_decision = None;
                r.dispatch_width = 1;
                r.stage = match &a {
                    Action::Input { chunk, .. } => Some(e.input_stage(chunk)),
                    Action::Step {
                        start, cold: false, ..
                    } => Some(e.planned_stage(start.is_some(), &self.catalog.plans[*plan])),
                    _ => None,
                };
                r.estimate_ms = r
                    .stage
                    .as_ref()
                    .and_then(|stage| self.measured.get(plan)?.estimate(stage, 1));
                r.batch_window = None;
                e.bound = Some(*plan);
                r.busy = Some(id.clone());
                r.dispatched_us = self.origin.elapsed().as_micros();
                r.yield_requested_us = None;
            }
        }
        Some(a)
    }
}
