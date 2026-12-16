//! Resident quota loans, physical reclaim and their acknowledgements.
use super::*;

impl Resident {
    // A worker restoring its cache can only lend other object classes.
    // Older workers do not identify this subset and keep the existing offer.
    pub(super) fn trim_capacity(&self, domain: &str, keep_pages: bool) -> u64 {
        let protected = if keep_pages && self.trim_memory {
            self.pools
                .get(domain)
                .map_or(0, |p| p.cache_reclaimable_mib)
        } else {
            0
        };
        self.reclaimable
            .get(domain)
            .copied()
            .unwrap_or(0)
            .min(self.charged.get(domain).copied().unwrap_or(0))
            .saturating_sub(protected)
    }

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

impl Dispatcher {
    // Only change the leader within one rank. Age advances on receipts, so an
    // older waiter wins even if the peer has an endless stream of mapped work.
    pub(super) fn prefer_mapped_peer(&self, ranked: &mut [(QueueRank, &Entry)], ledger: &Ledger) {
        let (rank, waiting) = ranked[0];
        let (Some(owner), Some((domain, target))) = (waiting.bound, &waiting.cache_wait) else {
            return;
        };
        let Some(resident) = self.residents.get(&owner) else {
            return;
        };
        let debt = resident.cache_debt.get(domain).copied().unwrap_or(0);
        let growth = debt.saturating_sub(*target);
        let work = waiting.workspace(&self.catalog.plans[owner]);
        if waiting.cancelled
            || growth == 0
            || !resident
                .pools
                .get(domain)
                .is_some_and(|p| p.restore_before_step)
            || ledger.unreserved(domain)
                >= growth.saturating_add(work.get(domain).copied().unwrap_or(0))
        {
            return;
        }
        let peer = ranked
            .iter()
            .take_while(|(r, _)| *r == rank)
            .position(|(_, e)| {
                let Some(id) = e.bound else {
                    return false;
                };
                if id == owner
                    || e.cancelled
                    || e.job.priority != waiting.job.priority
                    || e.cache_wait.is_some()
                    || e.pending_input.is_some()
                {
                    return false;
                }
                let pool = self.residents.get(&id).and_then(|r| r.pools.get(domain));
                pool.is_some_and(|p| p.restore_before_step && p.cache_reclaimable_mib > 0)
                    && ledger
                        .shortage(&[e.workspace(&self.catalog.plans[id])])
                        .is_empty()
            });
        if let Some(index) = peer {
            ranked[..=index].rotate_right(1);
        }
    }

    // A permanent grant must not make it impossible for a bound session to
    // restore its working set. Temporary competitors can retire after serving.
    pub(super) fn pin_blocks_restore(&self, plan: &Plan) -> bool {
        if self.catalog.evict_idle_fixed || plan.fixed_memory.is_none() {
            return false;
        }
        let pinned = std::cell::LazyCell::new(|| {
            resources::fixed_grant_ledger(&self.catalog, &self.residents)
        });
        self.residents.iter().any(|(&id, resident)| {
            resident.pools.iter().any(|(domain, pool)| {
                let extra = plan.resident_mib.get(domain).copied().unwrap_or(0);
                if extra == 0 || !pool.restore_before_step {
                    return false;
                }
                let donor = &self.catalog.plans[id];
                let mut bound = self
                    .entries
                    .values()
                    .filter(|e| e.bound == Some(id))
                    .peekable();
                if bound.peek().is_none() {
                    return false;
                }
                let mut work = 0;
                let mut need = resident.charged[domain]
                    .saturating_add(resident.cache_debt.get(domain).copied().unwrap_or(0));
                for entry in bound {
                    need = need.saturating_add(donor.session_mib.get(domain).copied().unwrap_or(0));
                    work = work.max(entry.workspace(donor).get(domain).copied().unwrap_or(0));
                }
                need.saturating_add(work).saturating_add(extra) > pinned.unreserved(domain)
            })
        })
    }

    /// Select only the next owner. The next decision must use the actual
    /// unload receipt and a fresh ledger, even if two owners would suffice.
    pub(super) fn idle_retirement<'a>(
        &self,
        idle: impl Iterator<Item = (&'a usize, &'a Resident)> + Clone,
        deficits: &Memory,
    ) -> Option<usize> {
        let held = |r: &Resident, d: &String| r.charged.get(d).copied().unwrap_or(0);
        let rank = |&(id, r): &(&usize, &Resident)| {
            let covered = if self.catalog.evict_idle_fixed {
                deficits
                    .iter()
                    .map(|(d, &need)| u128::from(need.min(held(r, d))))
                    .sum()
            } else {
                0u128
            };
            (std::cmp::Reverse(covered), self.retirement_key(*id, r.last))
        };
        let (&first, owner) = idle.clone().min_by_key(rank)?;
        if !self.catalog.evict_idle_fixed || deficits.len() < 2 {
            return Some(first);
        }
        let sufficient = |a: &Resident, b: &Resident| {
            deficits
                .iter()
                .all(|(d, &need)| held(a, d).saturating_add(held(b, d)) >= need)
        };
        // The largest useful contribution may strand two different
        // deficits. Prefer a complementary pair before retiring a third
        // instance. Keep the linear scan if the first choice already fits.
        if deficits.iter().all(|(d, &need)| held(owner, d) >= need)
            || idle
                .clone()
                .any(|(&id, r)| id != first && sufficient(owner, r))
        {
            return Some(first);
        }
        let total: u128 = deficits.values().copied().map(u128::from).sum();
        // At least one member of any feasible pair covers half the total.
        // Cache eligibility here so the pair search never rescans the job queue.
        let peers: Vec<_> = idle.filter(|&(&id, _)| id != first).collect();
        let mut ranked: Vec<_> = peers
            .iter()
            .copied()
            .map(|peer| (rank(&peer), peer))
            .filter(|((std::cmp::Reverse(covered), _), _)| covered * 2 >= total)
            .collect();
        ranked.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, (&id, a)) in ranked {
            if peers
                .iter()
                .any(|&(&other, b)| id != other && sufficient(a, b))
            {
                return Some(id);
            }
        }
        Some(first)
    }

    fn reclaim_donors(&self, busy: &BTreeSet<&String>) -> Vec<(&usize, &Resident)> {
        self.residents
            .iter()
            .filter(|(&plan, _)| {
                self.catalog.plans[plan].fixed_memory.is_none()
                    && !self.invalidated.contains_key(&plan)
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

    /// A live session can lend the balance when neither loans nor retiring
    /// idle residents alone would suffice. Never count an idle quota twice.
    pub(super) fn loan_before_retirement<'a>(
        &self,
        requester: usize,
        busy: &BTreeSet<&String>,
        idle: impl Iterator<Item = (&'a usize, &'a Resident)>,
        deficits: &Memory,
        required: &[&Memory],
    ) -> Option<Action> {
        let idle: BTreeMap<_, _> = idle.map(|(&id, r)| (id, r)).collect();
        let mut donors = self.reclaim_donors(busy);
        donors.retain(|&(id, r)| *id != requester && !r.pools.is_empty() && !idle.contains_key(id));
        if donors.is_empty() {
            return None;
        }
        let mut first = None;
        for (domain, &missing) in deficits {
            let mut balance = missing;
            let mut physical = self.physical_shortfall(domain, required);
            for resident in idle.values() {
                let charge = resident.charged.get(domain).copied().unwrap_or(0);
                balance = balance.saturating_sub(charge);
                let unused = resident
                    .pools
                    .get(domain)
                    .map_or(0, |p| (p.quota - p.allocated).div_ceil(MIB));
                physical = physical.saturating_sub(charge.saturating_sub(unused));
            }
            if physical > 0 {
                return None;
            }
            if balance == 0 {
                continue;
            }
            let offered = donors
                .iter()
                .filter_map(|(_, r)| r.pools.get(domain))
                .fold(0u64, |sum, p| sum.saturating_add(p.revocable_mib));
            if offered < balance {
                return None;
            }
            if first.is_none() {
                let (plan, mib) = Self::quota_donor(&donors, requester, domain, balance)?;
                first = Some(Action::RevokePool {
                    plan,
                    domain: domain.clone(),
                    mib,
                });
            }
        }
        first
    }

    fn physical_shortfall(&self, domain: &str, required: &[&Memory]) -> u64 {
        self.headroom.get(domain).map_or(0, |free| {
            if self.release_needs_observation(domain) {
                return 0;
            }
            let extra = required.iter().fold(0u64, |sum, row| {
                sum.saturating_add(row.get(domain).copied().unwrap_or(0))
            });
            extra.saturating_sub(free.saturating_sub(self.gpu_reserve(domain)))
        })
    }

    /// Plan one receipt at a time. Each following turn sees the confirmed physical returns.
    pub(super) fn reclaim_for(
        &self,
        request: &Entry,
        requester: usize,
        now: Instant,
        deficits: &Memory,
        required: &[&Memory],
        busy: &BTreeSet<&String>,
    ) -> Option<Action> {
        if deficits.is_empty() {
            return None;
        }
        let mut donors = self.reclaim_donors(busy);
        if !self.catalog.evict_idle_fixed && self.catalog.plans[requester].fixed_memory.is_some() {
            // Retire idle mandatory pools rather than lending capacity they
            // could never regain. Active sessions are guarded at admission.
            donors.retain(|(_, r)| !r.pools.values().any(|p| p.restore_before_step));
        }
        // An unused quota reduces the ledger charge but releases no physical
        // backing. Check the whole request before disturbing any donor.
        let mut loan = None;
        for (domain, &missing) in deficits {
            let physical = self.physical_shortfall(domain, required);
            let mut backing = 0u64;
            let mut combined = 0u64;
            for &(&id, resident) in &donors {
                let trim = resident.trim_capacity(domain, id == requester);
                backing = backing.saturating_add(trim);
                let quota = if id == requester {
                    0
                } else {
                    resident.pools.get(domain).map_or(0, |p| p.revocable_mib)
                };
                let charge = resident.charged.get(domain).copied().unwrap_or(0);
                combined = combined.saturating_add(trim.saturating_add(quota).min(charge));
            }
            if backing < physical || combined < missing {
                return None;
            }
            if loan.is_none() && missing > physical {
                loan = Self::quota_donor(&donors, requester, domain, missing - physical).map(
                    |(plan, mib)| Action::RevokePool {
                        plan,
                        domain: domain.clone(),
                        mib,
                    },
                );
            }
        }
        if loan.is_some() {
            return loan;
        }
        let (domain, &missing) = deficits.first_key_value()?;
        let mut candidates: Vec<_> = donors
            .into_iter()
            .filter_map(|(&id, r)| {
                let amount = missing.min(r.trim_capacity(domain, id == requester));
                (amount > 0).then_some((id, r, amount))
            })
            .collect();
        let protected = self.deadline_sensitive_donors(request, requester, domain, missing, now);
        if candidates.iter().any(|(id, _, _)| !protected.contains(id)) {
            candidates.retain(|(id, _, _)| !protected.contains(id));
        }
        let cost = |r: &Resident| {
            r.reclaim_reload_ms_per_mib
                .get(domain)
                .map(|&rate| self.policy.reclaim_cost_key(rate))
        };
        if candidates.iter().any(|(_, _, n)| *n == missing) {
            // A timed admission favors a single receipt: reconstruction rates say
            // nothing about how long multiple trim commands will delay dispatch.
            let cheaper_limit = if request.job.deadline_ms.is_some() {
                None
            } else {
                candidates
                    .iter()
                    .filter(|(_, _, n)| *n == missing)
                    .try_fold(u64::MAX, |limit, (_, r, _)| Some(limit.min(cost(r)?)))
            };
            let cheap_capacity = |limit| {
                candidates
                    .iter()
                    .filter(|(_, r, _)| cost(r).is_some_and(|key| key < limit))
                    .fold(0u64, |total, (_, _, n)| total.saturating_add(*n))
            };
            if let Some(limit) = cheaper_limit.filter(|&limit| cheap_capacity(limit) >= missing) {
                candidates.retain(|(_, r, _)| cost(r).is_some_and(|key| key < limit));
            } else {
                candidates.retain(|(_, _, n)| *n == missing);
            }
        }
        // Preserve recency ordering for plugins without comparable estimates.
        let comparable = candidates.iter().all(|(_, r, _)| cost(r).is_some());
        let (id, donor, amount) = candidates.into_iter().min_by_key(|(id, r, n)| {
            let key = if comparable { cost(r).unwrap_or(0) } else { 0 };
            (key, *id == requester, std::cmp::Reverse(*n), r.last, *id)
        })?;
        Some(donor.trim_action(id, domain, amount, id == requester))
    }
}
