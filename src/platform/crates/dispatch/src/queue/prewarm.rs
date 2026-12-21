use super::*;

#[derive(Clone, Copy)]
pub(super) struct PendingStart {
    pub(super) plan: usize,
    pub(super) explicit: bool,
    pub(super) quiet_until: Option<Instant>,
}

// Only catalog starts on a shared queue wait for the next serial request.
// No resource reservation is needed for this interval.
pub(super) fn after_turn(
    pending: &mut VecDeque<PendingStart>,
    plans: &[Plan],
    owner: usize,
    now: Instant,
    gap: std::time::Duration,
) {
    if gap.is_zero() {
        return;
    }
    let queues = &plans[owner].compute;
    let until = now.checked_add(gap);
    for start in pending {
        if !start.explicit
            && start.plan != owner
            && plans[start.plan].compute.iter().any(|q| queues.contains(q))
        {
            start.quiet_until = until;
        }
    }
}

pub(super) enum StartWait {
    Settlement,
    DonorBoundary,
    Loan { owner: usize, domain: String },
    SampleAfter(Instant, BTreeSet<String>),
}

impl Dispatcher {
    /// A user may start one plan after the scheduler is already serving other models.
    pub fn start_model(&mut self, id: &str) -> Result<Value> {
        let index = self
            .plan_position(id)
            .ok_or_else(|| anyhow::anyhow!("unknown plan {id}"))?;
        ensure!(
            self.catalog.plans[index].compatible(&self.catalog),
            "device unavailable for {id}"
        );
        ensure!(
            self.retry_ms(index) == 0,
            "instance {id} in restart backoff"
        );
        let plan = &self.catalog.plans[index];
        if !self.residents.contains_key(&index) || plan.needs_memory_profile() {
            if let Some(start) = self.pending_warm.iter_mut().find(|s| s.plan == index) {
                start.explicit = true;
                start.quiet_until = None;
            } else {
                self.pending_warm.push_back(PendingStart {
                    plan: index,
                    explicit: true,
                    quiet_until: None,
                });
                self.lifecycle.entry(index).or_insert_with(|| json!({}))["prewarm"] =
                    json!({"status":"pending"});
            }
            if !self.start_waits.contains_key(&index) {
                self.refresh_start_samples(index);
            }
        }
        Ok(json!({"plan": id, "state":self.instances()["instances"][id]["state"]}))
    }

    /// An operator can retire idle fixed instances without terminating active sessions.
    pub fn stop_model(&mut self, id: &str) -> Result<Value> {
        let i = self
            .plan_position(id)
            .ok_or_else(|| anyhow::anyhow!("unknown plan {id}"))?;
        ensure!(
            !self.preparing.contains_key(&i) && !self.pending_warm.iter().any(|s| s.plan == i),
            "model {id} is starting"
        );
        let Some(r) = self.residents.get(&i) else {
            return Ok(json!({"plan":id,"state":"unloaded"}));
        };
        ensure!(
            r.first_ack.is_some()
                && r.busy.is_none()
                && !r.maintenance
                && !self.entries.values().any(|e| e.bound == Some(i)),
            "model {id} has active work"
        );
        self.pending_stop.insert(i);
        Ok(json!({"plan":id,"state":"stopping"}))
    }

    fn refresh_start_samples(&mut self, index: usize) {
        if !self.catalog.live_probe {
            return;
        }
        let plan = &self.catalog.plans[index];
        let domains: BTreeSet<_> = plan
            .resident_mib
            .iter()
            .chain(plan.load_workspace())
            .filter(|(domain, size)| {
                **size > 0
                    && (self.domain_probes.contains_key(*domain)
                        || self.builtin_memory_domain(domain))
            })
            .map(|(domain, _)| domain.clone())
            .collect();
        if !domains.is_empty() {
            let now = Instant::now();
            for domain in &domains {
                self.memory_refreshes.insert(domain.clone(), now);
            }
            self.start_waits
                .insert(index, StartWait::SampleAfter(now, domains));
        }
    }

    pub(super) fn awaiting_start_samples(&self, index: usize) -> bool {
        matches!(self.start_waits.get(&index), Some(StartWait::SampleAfter(at, domains))
            if domains.iter().any(|d| self.last_memory_sample(d) < *at))
    }

    pub fn launch_need(&self, index: usize) -> Memory {
        let r = &self.residents[&index];
        let mut need = r.charged.clone();
        for m in std::iter::once(&r.workspace).chain(
            self.entries
                .values()
                .filter(|e| e.bound == Some(index))
                .map(|_| &self.catalog.plans[index].session_mib),
        ) {
            for (d, n) in m {
                *need.entry(d.clone()).or_default() += n;
            }
        }
        // An immediate hardware read still needs to protect outstanding promises to other workers.
        let now = Instant::now();
        for (domain, bound) in &mut need {
            if *bound > 0 {
                *bound = (*bound).max(self.commitments_at(domain, now));
            }
        }
        need
    }

    pub fn profiled(&mut self, index: usize, plan: Plan, report: Value) {
        self.remove_resident(index);
        self.catalog.plans[index] = plan.for_accounting();
        self.record_memory_profile(index, report);
    }

    pub fn record_memory_profile(&mut self, index: usize, report: Value) {
        self.lifecycle.entry(index).or_insert_with(|| json!({}))["memory_profile"] = report;
    }

    /// Allow the host to wake at the end of a quiet interval even if
    /// there is no new submission. An expired interval cannot cause a spin
    /// while waiting for other grants or a busy queue.
    pub fn next_prewarm_in(&self) -> Option<std::time::Duration> {
        if self.pending_warm.is_empty() {
            return None;
        }
        let now = Instant::now();
        self.pending_warm
            .iter()
            .filter_map(|s| s.quiet_until?.checked_duration_since(now))
            .min()
    }

    fn preparing_demand_on_queue(&self, index: usize) -> bool {
        let queues = &self.catalog.plans[index].compute;
        self.preparing.keys().any(|&other| {
            other != index
                && self
                    .availability
                    .get(&other)
                    .is_some_and(|&state| self.policy.prioritize_preparation(state))
                && self.catalog.plans[other]
                    .compute
                    .iter()
                    .any(|q| queues.contains(q))
                && self.waiting_for_prepared_plan(other).next().is_some()
        })
    }

    /// Prewarming is best effort. Preserve resident work if the list exceeds the machine budget.
    pub(super) fn next_prewarm(&mut self, yielding: Option<usize>) -> Option<Action> {
        if self.pending_warm.is_empty() || self.residents.values().any(|r| r.prewarming) {
            return None;
        }
        // Keep blocked plans in submission order while checking independent queues.
        let mut position = 0;
        while let Some(&PendingStart {
            plan: index,
            explicit,
            quiet_until,
        }) = self.pending_warm.get(position)
        {
            if yielding.is_some()
                && (!matches!(self.start_waits.get(&index), Some(StartWait::DonorBoundary))
                    || self.needs_release(index))
            {
                position += 1;
                continue;
            }
            let p = &self.catalog.plans[index];
            if self.awaiting_start_samples(index) {
                position += 1;
                continue;
            }
            if let Some(StartWait::Loan { owner, domain }) = self.start_waits.get(&index) {
                if self
                    .residents
                    .get(owner)
                    .is_some_and(|r| r.revoking_quota(domain) > 0)
                {
                    position += 1;
                    continue;
                }
            }
            if self.awaiting_queue_probe(p) {
                position += 1;
                continue;
            }
            if let Some(r) = self.residents.get(&index) {
                if r.first_ack.is_none() {
                    position += 1;
                    continue;
                }
                self.pending_warm.remove(position);
                self.start_waits.remove(&index);
                self.lifecycle.entry(index).or_insert_with(|| json!({}))["prewarm"] =
                    json!({"status":"already_loaded"});
                continue;
            }
            if self.residents.iter().any(|(i, r)| {
                (r.busy.is_some() || r.maintenance)
                    && self.catalog.plans[*i]
                        .compute
                        .iter()
                        .any(|dev| p.compute.contains(dev))
            }) {
                position += 1;
                continue;
            }
            if self.pin_blocks_restore(p) {
                position += 1;
                continue;
            }
            let transient = p.load_workspace();
            let required = [&p.resident_mib, transient];
            if self.unobserved_domains(&required, true) {
                position += 1;
                continue;
            }
            let ledger = self.ledger();
            let mut shortage = ledger.shortage(&required);
            let available = self.available_for_grants();
            for (domain, &free) in &available {
                let need = required
                    .iter()
                    .fold(0u64, |n, m| n.saturating_add(*m.get(domain).unwrap_or(&0)));
                if need > free && !shortage.contains(domain) {
                    shortage.push(domain.clone());
                }
            }
            let deficits: Memory = shortage
                .iter()
                .map(|d| {
                    let need = required
                        .iter()
                        .map(|m| m.get(d).copied().unwrap_or(0))
                        .sum::<u64>();
                    let free = available
                        .get(d)
                        .copied()
                        .unwrap_or(u64::MAX)
                        .min(ledger.unreserved(d));
                    (d.clone(), need.saturating_sub(free))
                })
                .collect();
            let compatible = p.compatible(&self.catalog);
            let pending = if compatible && !shortage.is_empty() {
                // The driver may already see an allocation in a sample taken
                // before its acknowledgement. Keep the charge, but recheck
                // with a fresh sample before permanently skipping this start.
                let now = Instant::now();
                let stale = self.catalog.live_probe
                    && shortage.iter().all(|domain| {
                        ledger.deficit(domain, &required) == 0
                            && (self.domain_probes.contains_key(domain)
                                || self.builtin_memory_domain(domain))
                            && self.unsampled_commitments_mib(domain)
                                > self.commitments_at(domain, now)
                    });
                if stale {
                    Some(headroom::CapacityWait::Sample)
                } else {
                    self.pending_capacity(&shortage, &ledger, &required)
                }
            } else {
                None
            };
            if let Some(status) = pending.and_then(|reason| match reason {
                headroom::CapacityWait::Quota => Some("waiting_quota"),
                headroom::CapacityWait::Workspace => Some("waiting_workspace"),
                headroom::CapacityWait::Release => Some("waiting_release"),
                headroom::CapacityWait::Sample => None,
            }) {
                self.start_waits.insert(index, StartWait::Settlement);
                self.lifecycle.entry(index).or_insert_with(|| json!({}))["prewarm"] =
                    json!({"status":status,"domains":shortage});
                position += 1;
                continue;
            }
            let may_borrow =
                p.fixed_memory.is_none() && explicit && compatible && !shortage.is_empty();
            let loan = if may_borrow {
                self.start_quota_loan(index, &shortage, &ledger, &required, false)
            } else {
                None
            };
            // Before redispatching a request, only service a pending loan on that queue.
            if let Some(active) = yielding {
                let on_queue = loan.as_ref().is_some_and(|(owner, _, _)| {
                    self.catalog.plans[*owner]
                        .compute
                        .iter()
                        .any(|d| self.catalog.plans[active].compute.contains(d))
                });
                if !on_queue {
                    position += 1;
                    continue;
                }
            }
            if may_borrow
                && loan.is_none()
                && self
                    .start_quota_loan(index, &shortage, &ledger, &required, true)
                    .is_some()
            {
                if self.needs_release(index) {
                    if self.preparing.contains_key(&index) {
                        position += 1;
                        continue;
                    }
                    return Some(self.start_preparation(index));
                }
                self.start_waits.insert(index, StartWait::DonorBoundary);
                self.lifecycle.entry(index).or_insert_with(|| json!({}))["prewarm"] =
                    json!({"status":"waiting_safe_point","domains":shortage});
                position += 1;
                continue;
            }
            // An actionable loan gets its post-receipt sample before model admission.
            let settled = match self.start_waits.get(&index) {
                Some(StartWait::Settlement | StartWait::Loan { .. }) => true,
                Some(StartWait::DonorBoundary) => loan.is_none(),
                _ => false,
            };
            if compatible
                && self.catalog.live_probe
                && (settled || pending == Some(headroom::CapacityWait::Sample))
            {
                self.start_waits.remove(&index);
                self.refresh_start_samples(index);
                if self.awaiting_start_samples(index) {
                    self.lifecycle.entry(index).or_insert_with(|| json!({}))["prewarm"] =
                        json!({"status":"waiting_sample"});
                }
                // Re-run admission using the post-settlement sample, if the domain has a probe.
                continue;
            }
            self.start_waits.remove(&index);
            if compatible && (shortage.is_empty() || loan.is_some()) && self.needs_release(index) {
                if self.preparing.contains_key(&index) {
                    position += 1;
                    continue;
                }
                return Some(self.start_preparation(index));
            }
            if let Some((owner, domain, mib)) = loan {
                self.residents
                    .get_mut(&owner)
                    .unwrap()
                    .begin_revocation(&domain, mib);
                self.start_waits.insert(
                    index,
                    StartWait::Loan {
                        owner,
                        domain: domain.clone(),
                    },
                );
                self.lifecycle.entry(index).or_insert_with(|| json!({}))["prewarm"] =
                    json!({"status":"waiting_quota","domains":shortage});
                return Some(Action::RevokePool {
                    plan: owner,
                    domain,
                    mib,
                });
            }
            // Installation and memory checks may run ahead of the quiet
            // interval. Do not reserve the queue or charge a resident yet.
            if compatible
                && shortage.is_empty()
                && !explicit
                && (quiet_until.is_some_and(|at| at > Instant::now())
                    || self.preparing_demand_on_queue(index))
            {
                position += 1;
                continue;
            }
            if !compatible || !shortage.is_empty() || !p.needs_memory_profile() {
                self.pending_warm.remove(position);
            }
            let status = self.lifecycle.entry(index).or_insert_with(|| json!({}));
            if !compatible {
                status["prewarm"] = json!({"status":"incompatible"});
                continue;
            }
            if !shortage.is_empty() {
                self.lifecycle.entry(index).or_insert_with(|| json!({}))["prewarm"] = json!({"status":"skipped_capacity","domains":shortage, "needed_mib":p.resident_mib,
                            "shortfall_mib":deficits});
                continue;
            }
            status["prewarm"] = json!({"status":"starting","reserved_work_mib":transient});
            let mut resident = Resident::new(p);
            resident.maintenance = true;
            resident.prewarming = true;
            resident.workspace = transient.clone();
            self.residents.insert(index, resident);
            return Some(Action::Prewarm { plan: index });
        }
        None
    }

    /// Record the startup snapshot before accounting for the first request outcome.
    pub fn record_warmup(&mut self, index: usize, report: Value) {
        let resident = self.residents.get_mut(&index).unwrap();
        // With no warmup hook, the load receipt is still the latest device operation.
        if self.catalog.plans[index].warmup.is_some() || !report.is_null() {
            resident.report_pools(&report);
        }
        resident.warmup_report = report;
    }

    pub fn ready(&mut self, index: usize, report: Value) {
        self.record_warmup(index, report.clone());
        let resident = self.residents.get_mut(&index).unwrap();
        resident.prewarming = false;
        resident.maintenance = false;
        resident.first_ack = Some(Instant::now());
        resident.last = self.tick;
        let event = &mut self.lifecycle.get_mut(&index).unwrap()["prewarm"];
        event["status"] = json!("ready");
        event["report"] = report;
    }

    pub fn instances(&self) -> Value {
        // A busy worker can own multiple sessions. Count bound requests in
        // one pass, excluding waiting requests and incoming relocation grants.
        let mut sessions = vec![(0usize, 0usize); self.catalog.plans.len()];
        for entry in self.entries.values() {
            if let Some(index) = entry.bound {
                let (bound, acknowledged) = &mut sessions[index];
                *bound += 1;
                *acknowledged += usize::from(entry.first_ack.is_some());
            }
        }
        let rows: BTreeMap<_, _> = self
            .catalog
            .plans
            .iter()
            .enumerate()
            .map(|(i, plan)| {
                let state = match self.residents.get(&i) {
                    Some(r) if r.prewarming => "starting",
                    Some(r) if r.maintenance => "maintenance",
                    Some(r) if r.starting() => "starting",
                    Some(r) if r.busy.is_some() => "busy",
                    Some(_) => "ready",
                    None if self.preparing.contains_key(&i) => "installing",
                    None if self.retry_ms(i) > 0 => "backoff",
                    None if self.pending_warm.iter().any(|p| p.plan == i) => "pending",
                    None => "unloaded",
                };
                (
                    &plan.id,
                    json!({"state":state,"bound_sessions":sessions[i].0,"acknowledged_sessions":sessions[i].1,"execution_tiers":plan.execution_tiers.iter().map(|t|(&t.id,t.probe_error.as_ref().map_or_else(||json!(&t.observed), |e|json!({"probe_error":e})))).collect::<BTreeMap<_,_>>(),"resident_mib":plan.resident_mib,"load_work_mib":plan.load_work_mib,"work_mib":plan.work_mib,"artifact_availability":self.availability.get(&i),"load_report":self.residents.get(&i).map(|r| &r.load_report),"warmup_report":self.residents.get(&i).map(|r| &r.warmup_report),"recovery":self.recovery_status(i),"lifecycle":self.lifecycle.get(&i)}),
                )
            })
            .collect();
        json!({"instances":rows})
    }
}
