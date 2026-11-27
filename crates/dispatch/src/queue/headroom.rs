use super::*;

pub(super) struct DomainProbe {
    pub provider: String,
    pub started: Instant,
    // No result yet, successful sample, or the latest error.
    pub result: Option<Result<(), String>>,
}

impl Resident {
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
    pub(super) fn remove_resident(&mut self, plan: usize) -> Option<Resident> {
        let resident = self.residents.remove(&plan)?;
        let finished = Instant::now();
        for (domain, &size) in &resident.charged {
            if size > 0 {
                self.released_at.insert(domain.clone(), finished);
            }
        }
        Some(resident)
    }

    /// A low reading alone should not retire another instance before the probe can observe the first release.
    pub(super) fn release_needs_observation(&self, domain: &str) -> bool {
        let sampled = self
            .domain_probes
            .get(domain)
            .map_or(self.probe_started, |probe| probe.started);
        self.released_at
            .get(domain)
            .is_some_and(|ack| *ack >= sampled)
            || self
                .residents
                .values()
                .any(|r| r.physical_release.get(domain).is_some_and(|&n| n > 0))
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
            self.headroom
                .insert(domain.clone(), observed.as_ref().copied().unwrap_or(0));
            for resident in self.residents.values_mut() {
                resident.clear_observed_growth(domain, started);
            }
            probe.started = started;
            probe.result = Some(observed.map(|_| ()));
        }
    }

    pub fn observe_headroom(&mut self, started: Instant, free: Memory) {
        self.probe_started = started;
        self.headroom
            .retain(|domain, _| self.domain_probes.contains_key(domain));
        for (domain, mib) in free {
            if !self.domain_probes.contains_key(&domain) {
                for resident in self.residents.values_mut() {
                    resident.clear_observed_growth(&domain, started);
                }
                self.headroom.insert(domain, mib);
            }
        }
    }

    pub(super) fn unobserved_domains(&self, required: &[&Memory], pending_only: bool) -> bool {
        required.iter().any(|amount| {
            amount.iter().any(|(domain, mib)| {
                *mib > 0
                    && self
                        .domain_probes
                        .get(domain)
                        .is_some_and(|probe| match &probe.result {
                            None => true,
                            Some(Err(_)) => !pending_only,
                            Some(Ok(())) => false,
                        })
            })
        })
    }

    // A newer probe can settle an in-flight allocation, but never an unused pool promise.
    pub(super) fn headroom_after_pool_commitments(&self) -> Memory {
        let mut free = self.headroom.clone();
        for resident in self.residents.values() {
            for (domain, pool) in &resident.pools {
                if let Some(left) = free.get_mut(domain) {
                    *left = left.saturating_sub((pool.quota - pool.allocated).div_ceil(MIB));
                }
            }
        }
        free
    }

    /// Each physical domain may have been sampled at a different point in a cold load.
    pub(super) fn available_for_grants(&self) -> Memory {
        let mut free = self.headroom.clone();
        if free.is_empty() {
            return free;
        }
        let mut reserve = |amount: &Memory, ack: Option<Instant>, resident: Option<&Resident>| {
            for (domain, mib) in amount {
                if let Some(left) = free.get_mut(domain) {
                    let started = self
                        .domain_probes
                        .get(domain)
                        .map_or(self.probe_started, |sample| sample.started);
                    let unreflected = if ack.is_none_or(|t| t >= started) {
                        *mib
                    } else {
                        resident
                            .map_or(0, |r| match r.pools.get(domain) {
                                Some(pool) => (pool.quota - pool.sampled_allocated).div_ceil(MIB),
                                None => r.recent_growth.get(domain).map_or(0, |g| g.mib),
                            })
                            .min(*mib)
                    };
                    *left = left.saturating_sub(unreflected);
                }
            }
        };
        for grant in self.relocations.values() {
            reserve(&grant.amount, None, None);
        }
        for resident in self.residents.values() {
            reserve(&resident.charged, resident.first_ack, Some(resident));
            if resident.busy.is_some() || resident.prewarming || resident.parking {
                reserve(&resident.workspace, None, None);
            }
        }
        for entry in self.entries.values() {
            if let Some(parked) = &entry.parked {
                reserve(&parked.charge, Some(parked.saved_at), None);
            }
            if let Some(i) = entry.bound {
                reserve(&self.catalog.plans[i].session_mib, entry.first_ack, None);
            }
        }
        free
    }
}
