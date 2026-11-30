use super::*;

pub(super) struct DomainProbe {
    pub provider: String,
    pub started: Instant,
    // No result yet, successful sample, or the latest error.
    pub result: Option<Result<(), String>>,
}

pub(super) struct SessionBacking {
    pub allocated: u64,
    pub sampled: u64,
    acknowledged: Option<Instant>,
}

impl Entry {
    pub(super) fn begin_session_step(&mut self) {
        for state in self.session_backing.values_mut() {
            state.acknowledged = None;
        }
    }

    pub(super) fn checkpoint_mib(&self, fallback: u64) -> u64 {
        self.checkpoint_staging_bytes
            .map_or(fallback, |bytes| bytes.div_ceil(MIB))
    }

    pub(super) fn report_session_resources(&mut self, plan: &Plan, report: &Value) {
        self.checkpoint_staging_bytes = report["checkpoint_staging_bytes"].as_u64();
        self.next_work_mib = report["next_work_mib"].as_object().and_then(|requested| {
            let limits = plan.batch_workspace(1);
            if self.pending_input.is_some() || requested.len() != limits.len() {
                return None;
            }
            limits
                .iter()
                .map(|(domain, limit)| {
                    let amount = requested.get(domain)?.as_u64()?;
                    (amount <= *limit).then(|| (domain.clone(), amount))
                })
                .collect()
        });
        for domain in &plan.lazy_session_domains {
            let allocated = report["session_allocated_bytes"][domain]
                .as_u64()
                .filter(|n| n.div_ceil(MIB) <= plan.session_mib[domain])
                .unwrap_or(0);
            let now = Instant::now();
            let state = self
                .session_backing
                .entry(domain.clone())
                .or_insert(SessionBacking {
                    allocated: 0,
                    sampled: 0,
                    acknowledged: Some(now),
                });
            state.allocated = allocated;
            state.sampled = state.sampled.min(allocated);
            state.acknowledged = Some(now);
        }
    }
}

// A peer on the same instance can have stable private storage while a different row executes.
fn observe_session_backing(
    entries: &mut BTreeMap<String, Entry>,
    residents: &BTreeMap<usize, Resident>,
    domain: &str,
    sample: Option<Instant>,
) {
    for entry in entries.values_mut() {
        if let Some(state) = entry.session_backing.get_mut(domain) {
            let idle = entry
                .bound
                .and_then(|i| residents.get(&i))
                .is_some_and(|r| !r.maintenance);
            state.sampled = if idle
                && state
                    .acknowledged
                    .zip(sample)
                    .is_some_and(|(ack, started)| ack < started)
            {
                state.allocated
            } else {
                0
            };
        }
    }
}

impl Resident {
    pub(super) fn begin_revocation(&mut self, domain: &str, mib: u64) {
        self.pending_revocation = Some((domain.to_owned(), mib));
        self.maintenance = true;
    }

    pub(super) fn revoking_quota(&self, domain: &str) -> u64 {
        self.pending_revocation
            .as_ref()
            .filter(|(d, _)| d == domain)
            .map_or(0, |(_, mib)| *mib)
    }

    pub(super) fn confirm_revocation(
        &mut self,
        domain: &str,
        requested: u64,
        report: &Value,
    ) -> u64 {
        let Some(pool) = self.pools.get_mut(domain) else {
            return 0;
        };
        let row = &report["resident_pool_bytes"][domain];
        let amount = report["revoked_mib"].as_u64().unwrap_or(0);
        // No credits on rejection or a reply inconsistent with the last absolute quota.
        if amount == 0
            || amount > requested
            || amount > pool.revocable_mib
            || row["quota"].as_u64() != Some(pool.quota - amount * MIB)
            || row["allocated"].as_u64() != Some(pool.allocated)
        {
            pool.revocable_mib = 0;
            return 0;
        }
        self.report_pools(report);
        *self.charged.get_mut(domain).expect("pool domain") -= amount;
        *self.cache_debt.entry(domain.to_owned()).or_default() += amount;
        amount
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum CapacityWait {
    Sample,
    Quota,
    Workspace,
    Release,
}

impl Dispatcher {
    pub(super) fn busy_queues(&self) -> BTreeSet<&String> {
        self.residents
            .iter()
            .filter(|(_, r)| r.busy.is_some() || r.maintenance)
            .flat_map(|(&i, _)| self.catalog.plans[i].compute.iter())
            .collect()
    }

    fn reclaim_donors(&self, busy: &BTreeSet<&String>) -> Vec<(&usize, &Resident)> {
        self.residents
            .iter()
            .filter(|(&plan, _)| {
                !self.invalidated.contains_key(&plan)
                    && self.catalog.plans[plan].compatible(&self.catalog)
                    && self.catalog.plans[plan]
                        .compute
                        .iter()
                        .all(|d| !busy.contains(d))
            })
            .collect()
    }

    fn quota_donor(
        donors: &[(&usize, &Resident)],
        requester: usize,
        domain: &str,
        missing: u64,
    ) -> Option<(usize, u64)> {
        donors
            .iter()
            .filter_map(|&(owner, r)| {
                let amount = missing.min(r.pools.get(domain)?.revocable_mib);
                (*owner != requester && amount > 0).then_some((*owner, amount, r.last))
            })
            .max_by_key(|(_, amount, last)| (*amount, std::cmp::Reverse(*last)))
            .map(|(owner, amount, _)| (owner, amount))
    }

    /// A manual start may borrow unused quota when that alone covers every deficient domain.
    pub(super) fn start_quota_loan(
        &self,
        requester: usize,
        shortage: &[String],
        ledger: &Ledger,
        required: &[&Memory],
        after_steps: bool,
    ) -> Option<(usize, String, u64)> {
        let busy = if after_steps {
            self.residents
                .iter()
                .filter(|(_, r)| r.maintenance)
                .flat_map(|(&i, _)| self.catalog.plans[i].compute.iter())
                .collect()
        } else {
            self.busy_queues()
        };
        let donors = self.reclaim_donors(&busy);
        let mut first = None;
        for domain in shortage {
            if self.unobserved(domain, false) {
                return None;
            }
            // A projection only keeps the request queued. Use current offers to send a loan.
            let workspace = if after_steps {
                self.residents
                    .values()
                    .filter(|r| r.busy.is_some() && !r.maintenance)
                    .filter_map(|r| r.workspace.get(domain))
                    .fold(0u64, |total, work| total.saturating_add(*work))
            } else {
                0
            };
            let mut need = ledger.deficit(domain, required).saturating_sub(workspace);
            if let Some(observed) = self.headroom.get(domain) {
                let request = required.iter().fold(0u64, |n, m| {
                    n.saturating_add(m.get(domain).copied().unwrap_or(0))
                });
                let free = observed
                    .saturating_add(workspace)
                    .saturating_sub(self.gpu_reserve(domain));
                if request > free {
                    return None;
                }
                need = need.max(
                    self.unsampled_commitments_mib(domain)
                        .saturating_sub(workspace)
                        .saturating_sub(free - request),
                );
            }
            if need == 0 {
                continue;
            }
            let unused = donors
                .iter()
                .filter_map(|(_, r)| r.pools.get(domain))
                .fold(0u64, |n, p| n.saturating_add(p.revocable_mib));
            if need > unused {
                return None;
            }
            if first.is_none() {
                let (owner, amount) = Self::quota_donor(&donors, requester, domain, need)?;
                first = Some((owner, domain.clone(), amount));
            }
        }
        first
    }

    /// Plan one receipt at a time. Each following turn sees the confirmed physical returns.
    pub(super) fn reclaim_for(
        &self,
        request: &Entry,
        requester: usize,
        now: Instant,
        deficits: &Memory,
        busy: &BTreeSet<&String>,
    ) -> Option<Action> {
        if deficits.is_empty() {
            return None;
        }
        let donors = self.reclaim_donors(busy);
        for (domain, &missing) in deficits {
            if let Some((plan, mib)) = Self::quota_donor(&donors, requester, domain, missing) {
                return Some(Action::RevokePool {
                    plan,
                    domain: domain.clone(),
                    mib,
                });
            }
        }
        let capacity = |r: &Resident, domain: &String| {
            r.reclaimable
                .get(domain)
                .copied()
                .unwrap_or(0)
                .min(r.charged.get(domain).copied().unwrap_or(0))
        };
        // Avoid destroying backing when the proposed dispatch still cannot fit another domain.
        if deficits.iter().any(|(domain, need)| {
            donors
                .iter()
                .fold(0u64, |n, (_, r)| n.saturating_add(capacity(r, domain)))
                < *need
        }) {
            return None;
        }
        let (domain, &missing) = deficits.first_key_value()?;
        let mut candidates: Vec<_> = donors
            .into_iter()
            .filter_map(|(&id, r)| {
                let amount = missing.min(capacity(r, domain));
                (amount > 0).then_some((id, r, amount))
            })
            .collect();
        let protected = self.deadline_sensitive_donors(request, requester, domain, missing, now);
        if candidates.iter().any(|(id, _, _)| !protected.contains(id)) {
            candidates.retain(|(id, _, _)| !protected.contains(id));
        }
        if candidates.iter().any(|(_, _, n)| *n == missing) {
            candidates.retain(|(_, _, n)| *n == missing);
        }
        // Preserve recency ordering for plugins without comparable estimates.
        let comparable = candidates
            .iter()
            .all(|(_, r, _)| r.reclaim_reload_ms_per_mib.contains_key(domain));
        let (id, donor, amount) = candidates.into_iter().min_by_key(|(id, r, n)| {
            let cost = if comparable {
                self.policy
                    .reclaim_cost_key(r.reclaim_reload_ms_per_mib[domain])
            } else {
                0
            };
            (cost, *id == requester, std::cmp::Reverse(*n), r.last, *id)
        })?;
        Some(donor.trim_action(id, domain, amount, id == requester))
    }

    pub(super) fn remove_resident(&mut self, plan: usize) -> Option<Resident> {
        self.wake_peer_waiters(plan);
        let resident = self.residents.remove(&plan)?;
        self.catalog.plans[plan].forget_tier_measurements();
        self.invalidated.remove(&plan);
        self.prepared.remove(&plan);
        let finished = Instant::now();
        for (domain, &size) in &resident.charged {
            if size > 0 {
                self.released_at.insert(domain.clone(), finished);
            }
        }
        Some(resident)
    }

    /// Physical domains where a timed admission needs a reading taken after this instant.
    pub fn take_memory_refreshes(&mut self) -> BTreeMap<String, Instant> {
        std::mem::take(&mut self.memory_refreshes)
    }

    pub(super) fn last_memory_sample(&self, domain: &str) -> Instant {
        self.domain_probes
            .get(domain)
            .map_or(self.probe_started, |probe| probe.started)
    }

    /// Return a watermark for a timed request waiting on backing. A probe may
    /// have run after submission but before a worker reached its safe point.
    pub(super) fn backing_refresh(&self, domain: &str, submitted: Instant) -> Option<Instant> {
        let sampled = self.last_memory_sample(domain);
        let mut latest = Some(submitted).filter(|at| *at > sampled);
        for resident in self.residents.values() {
            if resident.charged.get(domain).copied().unwrap_or(0) == 0 {
                continue;
            }
            latest = latest.max(resident.first_ack.filter(|at| *at >= sampled));
            if let Some(growth) = resident.recent_growth.get(domain) {
                latest = latest.max(growth.last_ack.filter(|at| *at >= sampled));
            }
            if let Some(pool) = resident.pools.get(domain) {
                if resident.pool_stable()
                    && pool.allocated > pool.sampled_allocated
                    && pool.acknowledged >= sampled
                {
                    latest = latest.max(Some(pool.acknowledged));
                }
            }
        }
        for entry in self.entries.values() {
            let Some(plan) = entry.bound else {
                continue;
            };
            if self.catalog.plans[plan]
                .session_mib
                .get(domain)
                .copied()
                .unwrap_or(0)
                == 0
            {
                continue;
            }
            latest = latest.max(entry.first_ack.filter(|at| *at >= sampled));
            if let Some(state) = entry.session_backing.get(domain) {
                if state.allocated / MIB > state.sampled / MIB && !self.residents[&plan].maintenance
                {
                    latest = latest.max(state.acknowledged.filter(|at| *at >= sampled));
                }
            }
        }
        latest
    }

    pub(super) fn unobserved_release(&self, domain: &str) -> Option<Instant> {
        let sampled = self.last_memory_sample(domain);
        self.released_at
            .get(domain)
            .copied()
            .filter(|ack| *ack >= sampled)
    }

    /// A low reading alone should not retire another instance before the probe can observe the first release.
    pub(super) fn release_needs_observation(&self, domain: &str) -> bool {
        self.unobserved_release(domain).is_some()
            || self
                .residents
                .values()
                .any(|r| r.physical_release.get(domain).is_some_and(|&n| n > 0))
    }

    fn longest_reload_ms(&self) -> f64 {
        self.residents
            .keys()
            .filter_map(|i| self.last_load_ms(*i))
            .fold(0., f64::max)
    }

    pub(super) fn recently_fit(
        &self,
        ledger: &Ledger,
        required: &[&Memory],
        shortage: &[String],
        wait_ms: f64,
    ) -> bool {
        wait_ms > 0.
            && shortage.iter().all(|domain| {
                let need = required.iter().fold(0u64, |s, m| {
                    s.saturating_add(m.get(domain).copied().unwrap_or(0))
                });
                // Test both readings against today's commitments. Only the observed free
                // memory would change on rebound; the live sessions still own their grants.
                let committed = self.unsampled_commitments_mib(domain);
                ledger.deficit(domain, required) == 0
                    && self
                        .headroom
                        .get(domain)
                        .is_some_and(|free| free.saturating_sub(committed) < need)
                    && self.recent_drops.get(domain).is_some_and(|drops| {
                        drops
                            .iter()
                            .rev()
                            .take_while(|(at, _)| at.elapsed().as_secs_f64() * 1000. < wait_ms)
                            .any(|(_, before)| before.saturating_sub(committed) >= need)
                    })
            })
    }

    /// Arm provider probes before admitting work. Embedded callers opt in explicitly.
    pub fn begin_memory_probes(&mut self) -> Result<()> {
        let mut probes = BTreeMap::new();
        for (provider, probe) in self.catalog.memory_probes.iter().flatten() {
            for domain in &probe.domains {
                ensure!(
                    self.catalog.devices.contains_key(domain) && !probes.contains_key(domain),
                    "unknown or multiply sampled memory domain {domain}"
                );
                probes.insert(
                    domain.clone(),
                    DomainProbe {
                        provider: provider.clone(),
                        started: Instant::now(),
                        result: None,
                    },
                );
            }
        }
        for domain in probes.keys() {
            self.headroom.insert(domain.clone(), 0);
        }
        self.domain_probes = probes;
        Ok(())
    }

    pub fn observe_provider(
        &mut self,
        provider: &str,
        started: Instant,
        sample: Result<Memory, String>,
    ) {
        let horizon = self.longest_reload_ms();
        for (domain, probe) in &mut self.domain_probes {
            if probe.provider != provider || started < probe.started {
                continue;
            }
            let observed = match &sample {
                Ok(values) => values
                    .get(domain)
                    .copied()
                    .ok_or_else(|| format!("missing {domain}")),
                Err(reason) => Err(reason.clone()),
            };
            if let Ok(free) = &observed {
                record_drop(
                    &mut self.recent_drops,
                    domain,
                    self.headroom.get(domain),
                    *free,
                    started,
                    horizon,
                );
            } else {
                self.recent_drops.remove(domain);
            }
            self.headroom
                .insert(domain.clone(), observed.as_ref().copied().unwrap_or(0));
            let sampled = observed.is_ok().then_some(started);
            for resident in self.residents.values_mut() {
                resident.observe_pool_and_growth(domain, sampled);
            }
            observe_session_backing(&mut self.entries, &self.residents, domain, sampled);
            probe.started = started;
            probe.result = Some(observed.map(|_| ()));
        }
    }

    pub(super) fn builtin_memory_domain(&self, domain: &str) -> bool {
        self.catalog.live_probe
            && self.catalog.memory_probes.is_none()
            && (domain == "cpu:0" || domain.starts_with("cuda:GPU-"))
    }

    pub fn observe_headroom(&mut self, started: Instant, mut free: Memory) {
        if started < self.probe_started {
            return;
        }
        self.probe_started = started;
        // A missing reading from the built-in sampler cannot grant a cold load
        // the entire static domain budget. A later successful read reopens it.
        for domain in self
            .catalog
            .devices
            .keys()
            .filter(|d| self.builtin_memory_domain(d))
        {
            free.entry(domain.clone()).or_default();
        }
        let horizon = self.longest_reload_ms();
        self.headroom.retain(|domain, _| {
            self.domain_probes.contains_key(domain) || free.contains_key(domain)
        });
        for (domain, mib) in free {
            if !self.domain_probes.contains_key(&domain) {
                for resident in self.residents.values_mut() {
                    resident.observe_pool_and_growth(&domain, Some(started));
                }
                observe_session_backing(&mut self.entries, &self.residents, &domain, Some(started));
                record_drop(
                    &mut self.recent_drops,
                    &domain,
                    self.headroom.get(&domain),
                    mib,
                    started,
                    horizon,
                );
                self.headroom.insert(domain, mib);
            }
        }
    }

    /// The worker explicitly kept the loan outstanding and did not start the step.
    pub fn renewal_declined(&mut self, action: &Action) -> Option<(String, Value)> {
        let Action::RenewAndStep {
            plan,
            start,
            id,
            domain,
            object,
            mib,
        } = action
        else {
            return None;
        };
        let r = self.residents.get_mut(plan).expect("resident grant owner");
        *r.charged.get_mut(domain).unwrap() -= mib;
        if let Some(pool) = r.pools.get_mut(domain) {
            pool.quota -= mib * MIB;
            let growth = r.recent_growth.get_mut(domain).unwrap();
            growth.mib -= mib;
            growth.last_ack = Some(Instant::now());
        } else {
            r.release_unreported_object(domain, object, *mib);
        }
        r.busy = None;
        r.workspace.clear();
        r.next_open_objects
            .retain(|_, hint| hint.domain != *domain || hint.object != *object);
        for entry in self.entries.values_mut().filter(|e| e.bound == Some(*plan)) {
            if entry
                .wanted_object
                .as_ref()
                .is_some_and(|h| h.domain == *domain && h.object == *object)
            {
                entry.wanted_object = None;
            }
        }
        self.lifecycle.entry(*plan).or_insert_with(|| json!({}))["last_resident_decline"] =
            json!({"domain":domain,"object":object,"returned_reservation_mib":mib});
        let e = self.entries.get_mut(id).unwrap();
        e.in_step = false;
        if start.is_some() {
            let now = Instant::now();
            let expired = e.remaining_ms(now) == Some(0.);
            if e.cancelled || expired {
                let error = if expired {
                    e.deadline_error(&self.catalog, now)
                } else {
                    json!({"error":"cancelled","error_kind":"cancelled"})
                };
                self.entries.remove(id);
                return Some((id.clone(), error));
            }
            e.bound = None;
            e.first_dispatch_ms = None;
        }
        None
    }

    /// Once the next step fits, repay an optional pool loan if that domain also has spare capacity.
    pub(super) fn optional_growth(
        &self,
        entry: &Entry,
        plan: usize,
        ledger: &Ledger,
        available: &Memory,
        required: &[&Memory],
    ) -> Option<Action> {
        if entry.pending_input.is_some() {
            return None;
        }
        let resident = self.residents.get(&plan)?;
        let spare = |domain: &str| {
            if self.unobserved(domain, false) {
                return 0;
            }
            let total = required.iter().fold(0u64, |n, row| {
                n.saturating_add(row.get(domain).copied().unwrap_or(0))
            });
            ledger
                .unreserved(domain)
                .min(available.get(domain).copied().unwrap_or(u64::MAX))
                .saturating_sub(total)
        };
        if let Some((domain, target)) = &entry.optional_cache_growth {
            let debt = resident.cache_debt.get(domain).copied().unwrap_or(0);
            let mib = debt.saturating_sub(*target);
            // The mandatory portion is already in `required`. A combined grant
            // must use the same pool and charge only the additional headroom.
            let grant = match &entry.cache_wait {
                Some((waiting_domain, minimum_target)) if waiting_domain == domain => {
                    let minimum = debt.saturating_sub(*minimum_target);
                    let extra = mib.saturating_sub(minimum).min(spare(domain));
                    minimum + extra
                }
                Some(_) => return None,
                None if mib <= spare(domain) => mib,
                None => 0,
            };
            if grant > 0 {
                return Some(Action::GrowAndStep {
                    id: entry.job.id.clone(),
                    plan,
                    domain: domain.clone(),
                    mib: grant,
                });
            }
        }
        if entry.cache_wait.is_some() {
            return None;
        }
        let ObjectDemand {
            domain,
            object,
            setup_ms,
        } = if entry.bound.is_some() {
            entry.wanted_object.as_ref()
        } else {
            resident.next_open_objects.get(&entry.job.task)
        }?;
        let now = Instant::now();
        if !self.renewal_fits_deadlines(entry, plan, *setup_ms, now) {
            return None;
        }
        let mib = *resident.object_loans.get(domain)?.get(object)?;
        // Recapture needs a higher water mark than eviction. The extra margin stays free.
        (mib.saturating_mul(2) <= spare(domain)).then(|| Action::RenewAndStep {
            start: entry.bound.is_none().then(|| entry.job.clone()),
            id: entry.job.id.clone(),
            plan,
            domain: domain.clone(),
            object: object.clone(),
            mib,
        })
    }

    pub(super) fn unobserved_domains(&self, required: &[&Memory], pending_only: bool) -> bool {
        required.iter().any(|amount| {
            amount
                .iter()
                .any(|(domain, mib)| *mib > 0 && self.unobserved(domain, pending_only))
        })
    }

    fn unobserved(&self, domain: &str, pending_only: bool) -> bool {
        self.domain_probes
            .get(domain)
            .is_some_and(|probe| match &probe.result {
                None => true,
                Some(Err(_)) => !pending_only,
                Some(Ok(())) => false,
            })
    }

    pub(super) fn gpu_reserve(&self, domain: &str) -> u64 {
        if domain.starts_with("cuda:GPU-") {
            self.catalog.gpu_reserve_mib
        } else {
            0
        }
    }

    pub(super) fn headroom_after_commitments(&self) -> Memory {
        let mut free = self.headroom.clone();
        for (d, n) in &mut free {
            *n = n.saturating_sub(self.gpu_reserve(d));
        }
        for (i, resident) in &self.residents {
            for (domain, left) in &mut free {
                let objects: u64 = resident
                    .unreported_objects
                    .get(domain)
                    .map_or(0, |o| o.values().sum());
                let pool = resident
                    .pools
                    .get(domain)
                    .map(|p| (p.quota - p.allocated).div_ceil(MIB));
                let slack = self.catalog.plans[*i].profiled_headroom(domain, pool);
                *left = left.saturating_sub(
                    objects
                        .saturating_add(pool.unwrap_or(0))
                        .max(slack.min(resident.charged.get(domain).copied().unwrap_or(0))),
                );
            }
        }
        for entry in self.entries.values() {
            if let Some(i) = entry.bound {
                let plan = &self.catalog.plans[i];
                for domain in &plan.lazy_session_domains {
                    if let Some(left) = free.get_mut(domain) {
                        let backed = entry
                            .session_backing
                            .get(domain)
                            .map_or(0, |s| s.allocated / MIB);
                        *left = left.saturating_sub(plan.session_mib[domain] - backed);
                    }
                }
            }
        }
        free
    }

    /// Each physical domain may have been sampled at a different point in a cold load.
    pub(super) fn available_for_grants(&self) -> Memory {
        self.headroom
            .iter()
            .map(|(domain, observed)| {
                (
                    domain.clone(),
                    observed
                        .saturating_sub(self.gpu_reserve(domain))
                        .saturating_sub(self.unsampled_commitments_mib(domain)),
                )
            })
            .collect()
    }

    /// A projection can keep a start queued. Only receipts and current samples grant capacity.
    pub(super) fn pending_capacity(
        &self,
        shortage: &[String],
        ledger: &Ledger,
        required: &[&Memory],
    ) -> Option<CapacityWait> {
        let mut wait = CapacityWait::Sample;
        for domain in shortage {
            if self.unobserved(domain, false) {
                return None;
            }
            let deficit = ledger.deficit(domain, required);
            let stale_release = self.catalog.live_probe
                && (self.domain_probes.contains_key(domain) || self.builtin_memory_domain(domain))
                && self.unobserved_release(domain).is_some();
            if deficit == 0 && stale_release {
                continue;
            }
            let mut quota = 0u64;
            let mut physical = 0u64;
            for resident in self.residents.values() {
                quota = quota.saturating_add(resident.revoking_quota(domain));
                if let Some(work) = resident.active_workspace().and_then(|w| w.get(domain)) {
                    physical = physical.saturating_add(*work);
                    wait = wait.max(CapacityWait::Workspace);
                }
                if let Some(&release) = resident.physical_release.get(domain) {
                    let owned = resident.charged.get(domain).copied().unwrap_or(0);
                    if release.min(owned) > 0 {
                        physical = physical.saturating_add(release.min(owned));
                        wait = CapacityWait::Release;
                    }
                }
            }
            let returning = physical.saturating_add(quota);
            if returning == 0 || deficit > returning {
                return None;
            }
            if let Some(observed) = self.headroom.get(domain).filter(|_| !stale_release) {
                let need = required.iter().fold(0u64, |n, m| {
                    n.saturating_add(m.get(domain).copied().unwrap_or(0))
                });
                // Revoking unused quota reduces commitments only. It cannot increase a driver reading.
                let other = self
                    .unsampled_commitments_mib(domain)
                    .saturating_sub(returning);
                if observed
                    .saturating_add(physical)
                    .saturating_sub(self.gpu_reserve(domain))
                    .saturating_sub(other)
                    < need
                {
                    return None;
                }
            }
            wait = wait.max(CapacityWait::Quota);
        }
        Some(wait)
    }

    fn unsampled_commitments_mib(&self, domain: &str) -> u64 {
        let started = self
            .domain_probes
            .get(domain)
            .map_or(self.probe_started, |probe| probe.started);
        self.commitments_at(domain, started)
    }

    pub(super) fn commitments_at(&self, domain: &str, started: Instant) -> u64 {
        let mut committed = 0u64;
        let mut reserve = |amount: &Memory, ack: Option<Instant>, unbacked: u64| {
            if let Some(&mib) = amount.get(domain) {
                let held = if ack.is_none_or(|at| at >= started) {
                    mib
                } else {
                    unbacked.min(mib)
                };
                committed = committed.saturating_add(held);
            }
        };
        for grant in self.relocations.values() {
            reserve(&grant.amount, None, 0);
        }
        for (i, resident) in &self.residents {
            let pending = match resident.pools.get(domain) {
                Some(pool) => (pool.quota - pool.sampled_allocated).div_ceil(MIB),
                None => {
                    resident.recent_growth.get(domain).map_or(0, |g| g.mib)
                        + resident
                            .unreported_objects
                            .get(domain)
                            .map_or(0, |objects| objects.values().sum())
                }
            };
            // A free-memory sample cannot see lazy first-forward allocations or the safety margin.
            let slack = self.catalog.plans[*i].profiled_headroom(
                domain,
                resident.pools.contains_key(domain).then_some(pending),
            );
            reserve(&resident.charged, resident.first_ack, pending.max(slack));
            if let Some(workspace) = resident.active_workspace() {
                reserve(workspace, None, 0);
            }
        }
        for entry in self.entries.values() {
            if let Some(saved) = entry.protection.as_ref().and_then(|p| p.saved.as_ref()) {
                reserve(&saved.charge, Some(saved.saved_at), 0);
            }
            if let Some(parked) = &entry.parked {
                reserve(&parked.charge, Some(parked.saved_at), 0);
            }
            if let Some(i) = entry.bound {
                let plan = &self.catalog.plans[i];
                let unbacked = if plan.lazy_session_domains.iter().any(|d| d == domain) {
                    let backed = entry
                        .session_backing
                        .get(domain)
                        .map_or(0, |s| s.sampled / MIB);
                    plan.session_mib[domain] - backed
                } else {
                    0
                };
                reserve(&plan.session_mib, entry.first_ack, unbacked);
            }
        }
        committed
    }
}

// A descending reading records the last margin that could have served a waiting request.
// Keep only the undominated drops within the longest measured reload of a resident.
fn record_drop(
    history: &mut BTreeMap<String, VecDeque<(Instant, u64)>>,
    domain: &str,
    before: Option<&u64>,
    free: u64,
    started: Instant,
    horizon_ms: f64,
) {
    if let Some(queue) = history.get_mut(domain) {
        while queue.front().is_some_and(|(at, _)| {
            started.saturating_duration_since(*at).as_secs_f64() * 1000. >= horizon_ms
        }) {
            queue.pop_front();
        }
    }
    if let Some(&old) = before.filter(|&&n| n > free && horizon_ms > 0.) {
        let queue = history.entry(domain.to_owned()).or_default();
        while queue.back().is_some_and(|(_, n)| *n <= old) {
            queue.pop_back();
        }
        queue.push_back((started, old));
    }
}
