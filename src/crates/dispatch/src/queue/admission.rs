//! Select the next admissible action against physical headroom, reservations and pending receipts.
use super::*;
use std::cell::LazyCell;

impl Dispatcher {
    pub fn next_action(&mut self) -> Option<Action> {
        self.next_action_with_observer(|_, _, _| {})
    }

    pub fn next_action_with_observer(
        &mut self,
        mut observe: impl FnMut(&str, &str, AdmissionObservation<'_>),
    ) -> Option<Action> {
        while let Some(plan) = self.pending_stop.pop_first() {
            if self
                .residents
                .get(&plan)
                .is_some_and(|r| r.busy.is_none() && !r.maintenance)
            {
                return self.reserve_dispatch(Action::Unload { plan }, None);
            }
        }
        if self.entries.is_empty() {
            return self.next_prewarm(None);
        }
        let mut refreshes = std::mem::take(&mut self.memory_refreshes);
        let now = Instant::now();
        let (ranked, has_deadlines) = self.ranked_entries(now);
        let busy = LazyCell::new(|| self.busy_queues());
        // Busy queues can rule out every route before memory admission. Build each
        // view on first use and reuse it for the rest of this scheduling decision.
        let ledger = LazyCell::new(|| self.ledger());
        let available = LazyCell::new(|| self.available_for_grants());
        let eventual = LazyCell::new(|| self.headroom_after_commitments());
        let mut action = None;
        let mut growth_failure = None;
        let mut drain = None;
        let mut new_waits = Vec::new();
        let mut placement_report = None;
        'requests: for (_, e) in ranked {
            let traced = e.job.trace && e.job.deadline_ms.is_some();
            let stage = e.next_stage();
            let mut candidates = self.ranked_plans(e, &stage, now);
            if has_deadlines {
                self.prefer_parallel_turn(e, &stage, &mut candidates, &busy, |plan| {
                    self.open_fits_now(e, plan, false, &ledger, &available)
                });
            }
            let mut trim = None;
            let awaiting_artifacts = candidates
                .iter()
                .any(|(i, _)| self.preparing.contains_key(i));
            let mut passed_install = false;
            let mut prepare = None;
            let mut possible_eviction = None;
            let mut consolidation = None;
            let mut parking = None;
            for (i, p) in candidates {
                if self.preparing.contains_key(&i) {
                    passed_install = true;
                    continue;
                }
                // A cold alternative can bypass an acquisition only if it ranks
                // ahead of it and its own release can be assembled locally.
                if awaiting_artifacts
                    && !self.residents.contains_key(&i)
                    && (passed_install
                        || !matches!(
                            self.availability.get(&i),
                            Some(
                                ReleaseAvailability::Installed
                                    | ReleaseAvailability::Local
                                    | ReleaseAvailability::Unmanaged
                            )
                        ))
                {
                    continue;
                }
                if let Some(queue) = p.compute.iter().find(|d| busy.contains(*d)) {
                    if traced {
                        observe(
                            &e.job.id,
                            &p.id,
                            AdmissionObservation::ComputeBusy { queue },
                        );
                    }
                    // A busy compute queue does not prevent installation. Prefer
                    // an immediately runnable alternative if the request has one.
                    if self.needs_release(i) && self.fits_alone(i, p, &e.job) {
                        prepare.get_or_insert(i);
                    }
                    continue;
                }
                if e.cancelled {
                    action = Some(Action::Cancel {
                        plan: i,
                        id: e.job.id.clone(),
                    });
                    break 'requests;
                }
                if !self.has_session_slot(e, i) {
                    if traced {
                        observe(&e.job.id, &p.id, AdmissionObservation::SessionLimit);
                    }
                    continue;
                }
                let cold = !self.residents.contains_key(&i);
                let restore = e
                    .parked
                    .as_ref()
                    .map(|h| h.restore(&e.job.id, p, self.residents.get(&i)));
                let calibrating = cold && p.needs_memory_profile();
                let workspace = if calibrating {
                    std::borrow::Cow::Borrowed(&p.load_work_mib)
                } else {
                    p.dispatch_workspace(
                        cold,
                        restore
                            .as_ref()
                            .map_or_else(|| e.workspace(p), |r| &r.workspace),
                    )
                };
                let mut required = vec![workspace.as_ref()];
                if let Some(r) = &restore {
                    required.push(&r.growth);
                }
                if cold {
                    required.push(&p.resident_mib);
                }
                if e.bound.is_none() && !calibrating {
                    required.push(&p.session_mib);
                }
                let mut growth = Memory::new();
                if let Some((domain, target)) = &e.cache_wait {
                    let debt = self
                        .residents
                        .get(&i)
                        .and_then(|r| r.cache_debt.get(domain))
                        .copied()
                        .unwrap_or(0);
                    if debt > *target {
                        growth.insert(domain.clone(), debt - target);
                        required.push(&growth);
                    }
                }
                let mut shortage = ledger.shortage(&required);
                if self.unobserved_domains(&required, false) {
                    if traced {
                        observe(&e.job.id, &p.id, AdmissionObservation::MissingMemorySample);
                    }
                    continue;
                }
                let mut waiting_for_grant = false;
                let mut report_memory = |domain: &str, need, waiting| {
                    observe(
                        &e.job.id,
                        &p.id,
                        AdmissionObservation::Memory {
                            domain,
                            request_mib: need,
                            ledger_free_mib: ledger.unreserved(domain),
                            grantable_mib: available.get(domain).copied(),
                            after_settlement_mib: eventual.get(domain).copied(),
                            waiting_for_sample: waiting,
                        },
                    )
                };
                for (device, free) in available.iter() {
                    let extra = required
                        .iter()
                        .map(|m| m.get(device).copied().unwrap_or(0))
                        .fold(0u64, u64::saturating_add);
                    let pending_sample = extra > *free
                        && (extra <= eventual[device] || self.release_needs_observation(device));
                    if pending_sample {
                        waiting_for_grant = true;

                        if e.job.deadline_ms.is_some() {
                            let release = self.unobserved_release(device);
                            let settlement = if extra <= eventual[device] {
                                self.backing_refresh(device, e.submitted)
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
                if shortage.is_empty() && waiting_for_grant {
                    continue;
                }
                if shortage.is_empty() {
                    if restore.is_some() && self.needs_release(i) {
                        prepare = Some(i);
                        break;
                    }
                    if restore.is_some() {
                        let peak = workspace.into_owned();
                        let mut r = restore.unwrap();
                        r.workspace = peak;
                        action = Some(Action::Restore(r));
                        break 'requests;
                    }
                    action = self
                        .optional_growth(e, i, &ledger, &available, &required)
                        .or_else(|| {
                            growth.first_key_value().map(|(d, n)| Action::GrowAndStep {
                                id: e.job.id.clone(),
                                plan: i,
                                domain: d.clone(),
                                mib: *n,
                            })
                        });
                    if action.is_some() {
                        break 'requests;
                    }
                    if let Some(wait) =
                        self.wait_for_warm_route(e, i, &stage, &ledger, &available, now)
                    {
                        if e.route_wait.is_none() {
                            new_waits.push((e.job.id.clone(), wait));
                        }
                        continue 'requests;
                    }
                    if self.needs_release(i) {
                        prepare = Some(i);
                        break;
                    }
                    action = Some(Action::Step {
                        plan: i,
                        id: e.job.id.clone(),
                        start: e.bound.is_none().then(|| e.job.clone()),
                        cold,
                    });
                    break 'requests;
                }
                if awaiting_artifacts {
                    continue;
                }
                // Another compatible plan may be waiting on a busy queue. Evicting its
                // siblings cannot make an oversized cold deployment fit this machine.
                if cold
                    && !Ledger::new(&self.catalog.devices)
                        .shortage(&required)
                        .is_empty()
                {
                    continue;
                }
                if self.needs_release(i) {
                    // Look for another route that fits before preparing a release
                    // which would require trimming or evicting an existing instance.
                    prepare.get_or_insert(i);
                    continue;
                }
                // A release on a different compute queue may still be settling in this domain.
                if shortage.iter().any(|domain| {
                    self.residents.values().any(|r| {
                        r.physical_release.get(domain).copied().unwrap_or(0) > 0
                            || r.revoking_quota(domain) > 0
                    })
                }) {
                    continue;
                }
                if trim.is_none() {
                    let deficits = shortage
                        .iter()
                        .map(|domain| {
                            let logical = ledger.deficit(domain, &required);
                            let extra = required.iter().fold(0u64, |total, amount| {
                                total.saturating_add(amount.get(domain).copied().unwrap_or(0))
                            });
                            let observed = extra
                                .saturating_sub(available.get(domain).copied().unwrap_or(u64::MAX));
                            // A stale sample after an acknowledgement cannot justify an additional trim.
                            let missing = if self.release_needs_observation(domain) {
                                logical
                            } else {
                                logical.max(observed)
                            };
                            (domain.clone(), missing)
                        })
                        .filter(|(_, missing)| *missing > 0)
                        .collect();
                    trim = self.reclaim_for(e, i, now, &deficits, &busy);
                }
                if let Some((domain, &extra_cache)) = growth.first_key_value() {
                    let resident = &self.residents[&i];
                    let single = resident.charged[domain]
                        .saturating_add(p.session_mib.get(domain).copied().unwrap_or(0))
                        .saturating_add(e.workspace(p).get(domain).copied().unwrap_or(0))
                        .saturating_add(extra_cache);
                    let missing = single.saturating_sub(self.catalog.devices[domain]);
                    if missing > 0 && resident.reclaimable.get(domain).copied().unwrap_or(0) > 0 {
                        // Reduce another object class in this same worker without revoking KV again.
                        trim = Some(resident.trim_action(i, domain, missing, true));
                    } else if missing > 0
                        && self
                            .entries
                            .values()
                            .all(|j| j.bound != Some(i) || j.cache_wait.is_some())
                    {
                        growth_failure = Some(format!("cache growth for {domain} exceeds standalone device budget by {missing} MiB"));
                        action = Some(Action::Cancel {
                            plan: i,
                            id: e.job.id.clone(),
                        });
                        break 'requests;
                    }
                }
                if possible_eviction.is_none() {
                    let idle = self.residents.iter().filter(|(k, r)| {
                        **k != i
                            && self.catalog.plans[**k].fixed_memory.is_none()
                            && r.busy.is_none()
                            && !r.maintenance
                            && !self.entries.values().any(|j| j.bound == Some(**k))
                            && shortage
                                .iter()
                                .any(|d| r.charged.get(d).copied().unwrap_or(0) > 0)
                    });
                    // Defer destructive eviction if even retiring every idle donor cannot admit this turn.
                    let mut after_eviction = (*ledger).clone();
                    for (_, donor) in idle.clone() {
                        after_eviction.release(&donor.charged);
                    }
                    if after_eviction.shortage(&required).is_empty() {
                        possible_eviction = idle
                            .min_by_key(|(j, r)| self.retirement_key(**j, r.last))
                            .map(|(&k, _)| k);
                    }
                    if let Some(owner) = possible_eviction {
                        let wait_ms = self
                            .policy
                            .keep_warm_ms(&e.job, self.last_load_ms(owner).unwrap_or(0.));
                        if self.recently_fit(&ledger, &required, &shortage, wait_ms) {
                            possible_eviction = None;
                            continue;
                        }
                    }
                }
                if self.catalog.pressure_migration
                    && trim.is_none()
                    && possible_eviction.is_none()
                    && consolidation.is_none()
                {
                    if let Some(m) = self.pressure_move(e, i, &required, &ledger, &available) {
                        let alternative = self
                            .transfer_times
                            .get(&(m.source, m.target, self.next_staging_load()))
                            .and_then(|times| {
                                let park = self.pressure_park(
                                    e,
                                    i,
                                    &required,
                                    &ledger,
                                    &available,
                                    Some(m.source),
                                )?;
                                let cost = self.placement_cost(&park, times, e, i)?;
                                Some((park, cost))
                            });
                        consolidation = Some((m, alternative));
                    } else if parking.is_none() {
                        parking = self.pressure_park(e, i, &required, &ledger, &available, None);
                    }
                }
            }
            if let Some(plan) = prepare {
                action = Some(Action::Prepare { plan });
                break;
            }
            if let Some(selected) = trim {
                if traced {
                    if let Some(observation) = AdmissionObservation::reclaim(&selected) {
                        observe(
                            &e.job.id,
                            &self.catalog.plans[selected.plan()].id,
                            observation,
                        );
                    }
                }
                action = Some(selected);
                break;
            }
            if let Some(i) = possible_eviction {
                action = Some(Action::Unload { plan: i });
                break;
            }
            if let Some((m, alternative)) = consolidation {
                if let Some((park, cost)) = alternative {
                    let checkpoint = self.policy.prefer_host_checkpoint(&e.job, &cost);
                    placement_report = Some((
                        m.source,
                        json!({"waiting_request":e.job.id,
                        "source":self.catalog.plans[m.source].id,"target":self.catalog.plans[m.target].id,
                        "staging_load":self.next_staging_load().label(),"sessions":park.sessions.len(),"move_release_ms":cost.move_release_ms,
                        "park_release_ms":cost.park_release_ms,"park_resume_ms":cost.park_resume_ms,
                        "unload_sample_ms":cost.unload_ms,"release_budget_ms":cost.release_budget_ms,
                        "selected":if checkpoint {"park"} else {"relocate"}}),
                    ));
                    if checkpoint {
                        parking = Some(park);
                    } else {
                        action = Some(Action::Consolidate(m));
                        break;
                    }
                } else {
                    action = Some(Action::Consolidate(m));
                    break;
                }
            }
            if let Some(p) = parking {
                if let Some(cost) = self.drain_before_park(&p, e) {
                    placement_report = None;
                    drain.get_or_insert((p, cost));
                    continue;
                }
                action = Some(Action::Park(p));
                break;
            }
        }
        self.memory_refreshes = refreshes;
        for (id, wait) in new_waits {
            self.entries.get_mut(&id)?.route_wait = Some(wait);
        }
        let Some(a) = action else {
            return self.next_prewarm(None);
        };
        if let Action::Step {
            plan,
            ref id,
            start: None,
            cold: false,
        } = a
        {
            let entry = &self.entries[id];
            if entry.pending_input.is_none()
                && self.policy.yield_for_start_loan(&entry.job)
                && self
                    .start_waits
                    .values()
                    .any(|w| matches!(w, prewarm::StartWait::DonorBoundary))
            {
                if let Some(loan) = self.next_prewarm(Some(plan)) {
                    return Some(loan);
                }
            }
        }
        if let Action::Prepare { plan } = a {
            return Some(self.start_preparation(plan));
        }
        let i = a.plan();
        if matches!(a, Action::Step { cold: true, .. } | Action::Restore(_))
            && !self.residents.contains_key(&i)
            && self.catalog.plans[i].needs_memory_profile()
        {
            let plan = &self.catalog.plans[i];
            let mut slot = Resident::new(plan);
            slot.maintenance = true;
            slot.prewarming = true;
            slot.workspace = plan.load_work_mib.clone();
            self.residents.insert(i, slot);
            return Some(Action::Prewarm { plan: i });
        }
        if let Some((source, report)) = placement_report {
            self.lifecycle.entry(source).or_insert_with(|| json!({}))["last_placement_choice"] =
                report;
        }
        if let Some((p, cost)) = drain {
            if matches!(&a, Action::Step { plan, id, .. } if *plan == p.plan && p.sessions.contains(id))
            {
                self.lifecycle.entry(p.plan).or_insert_with(|| json!({}))["last_drain"] = json!({"waiting_request":p.waiting,"sessions":p.sessions,"estimate_ms":cost.finish_ms,
                           "reload_ms":cost.reload_ms,"already_waited_ms":cost.waited_ms});
            }
        }
        self.reserve_dispatch(a, growth_failure)
    }
}
