use super::*;

enum Owner<'a> {
    Resident(usize),
    Workspace(usize),
    Host(usize, &'a str),
    Backup(usize, &'a str),
    Session(usize, &'a str),
    Transfer(&'a str, &'a relocation::Reservation),
}

/// Project only capacity that cannot become available through retirement.
/// Actual admission still charges every grant until the unload receipt.
pub(super) fn fixed_grant_ledger<'a>(
    catalog: &'a Catalog,
    residents: &BTreeMap<usize, Resident>,
) -> Ledger<'a> {
    let mut ledger = Ledger::new(&catalog.devices);
    if catalog.evict_idle_fixed {
        return ledger;
    }
    for (&index, resident) in residents {
        if catalog.plans[index].fixed_memory.is_some() {
            ledger.charge(&resident.charged);
        }
    }
    ledger
}

impl Dispatcher {
    // Admission and inspection enumerate the same owners. The hot path never serializes them.
    fn charges(&self, mut visit: impl FnMut(Owner<'_>, &Memory)) {
        for (id, grant) in &self.relocations {
            visit(Owner::Transfer(id, grant), &grant.amount);
        }
        for (&i, r) in &self.residents {
            visit(Owner::Resident(i), &r.charged);
            if let Some(workspace) = r.active_workspace() {
                visit(Owner::Workspace(i), workspace);
            }
        }
        for (id, e) in &self.entries {
            if let Some(h) = e.protection.as_ref().and_then(|p| p.saved.as_ref()) {
                visit(Owner::Backup(h.plan, id), &h.charge);
            }
            if let Some(h) = &e.parked {
                visit(Owner::Host(h.plan, id), &h.charge);
            }
            if let Some(i) = e.bound {
                visit(Owner::Session(i, id), &self.catalog.plans[i].session_mib);
            }
        }
    }

    pub(super) fn ledger(&self) -> Ledger<'_> {
        let mut ledger = Ledger::new(&self.catalog.devices);
        self.charges(|_, amount| ledger.charge(amount));
        ledger
    }

    pub fn resources(&self) -> Value {
        let mut owners = Vec::new();
        let mut ledger = Ledger::new(&self.catalog.devices);
        let plans = &self.catalog.plans;
        self.charges(|owner,amount| {
            ledger.charge(amount);
            let mut row=match owner {
                Owner::Backup(i,id)=>json!({"kind":"stream_checkpoint","plan":plans[i].id,"request":id}),
                Owner::Host(i,id)=>json!({"kind":"host_checkpoint","plan":plans[i].id,"request":id}),
                Owner::Transfer(id,grant)=>json!({"kind":"transfer","request":id,"source":plans[grant.source].id,"target":plans[grant.target].id,"peak_host_staging_ops":grant.staging_peak}),
                Owner::Resident(i)=>{
                    let mut owner = json!({"kind":"resident","plan":plans[i].id});
                    let resident = &self.residents[&i];
                    if !resident.resident_widths.is_empty() {
                        owner["batch_resident_mib"] = json!(resident.resident_widths);
                    }
                    if resident.staging_peak > 0 {
                        owner["peak_host_staging_ops"] = json!(resident.staging_peak);
                    }
                    if !resident.object_loans.is_empty() {
                        owner["released_objects_mib"] = json!(resident.object_loans);
                    }
                    if !resident.shared_session_bytes.is_empty() {
                        owner["shared_session_bytes"] = json!(resident.shared_session_bytes);
                    }
                    for (d, pool) in &resident.pools {
                        owner["resident_pool_bytes"][d] = json!({"quota":pool.quota,"allocated":pool.allocated,
                            "sampled_allocated":pool.sampled_allocated});
                        if let Some(generation) = &pool.generation {
                            owner["resident_pool_bytes"][d]["allocation_generation"] = json!(generation.id);
                        }
                        if resident.revoking_quota(d) > 0 {
                            owner["resident_pool_bytes"][d]["revocation_pending_mib"] = json!(resident.revoking_quota(d));
                        }
                        if pool.cache_reclaimable_mib > 0 {
                            owner["resident_pool_bytes"][d]["cache_reclaimable_mib"] = json!(pool.cache_reclaimable_mib);
                        }
                        if pool.revocable_mib > 0 { owner["resident_pool_bytes"][d]["revocable_mib"] = json!(pool.revocable_mib); }
                    }
                    owner
                },
                Owner::Workspace(i)=>json!({"kind":"workspace","plan":plans[i].id}),
                Owner::Session(i,id)=>{
                    let mut row = json!({"kind":"session","plan":plans[i].id,"request":id});
                    let entry = &self.entries[id];
                    if !entry.in_step && !entry.input_wait && !entry.cancelled
                        && entry.parked.is_none() && !self.relocations.contains_key(id) {
                        if let Some(next) = &entry.next_work_mib {
                            row["next_work_mib"] = json!(next);
                        }
                    }
                    for (domain, state) in &entry.session_backing {
                        row["session_allocated_bytes"][domain] = json!(state.allocated);
                        row["sampled_session_bytes"][domain] = json!(state.sampled);
                    }
                    row
                },
            };
            row["reserved_mib"]=json!(amount);
            owners.push(row);
        });
        let sampled = self.available_for_grants();
        let domains: BTreeMap<_, _> = self
            .catalog
            .devices
            .iter()
            .map(|(d, limit)| {
                let reserved = ledger.reserved(d);
                let remaining = limit.saturating_sub(reserved);
                let grantable = sampled
                    .get(d)
                    .map_or(remaining, |free| remaining.min(*free));
                let mut row = json!({"limit_mib":limit,"reserved_mib":reserved,"unreserved_mib":remaining,
                    "observed_free_mib":self.headroom.get(d),"grantable_mib":grantable});
                if self.gpu_reserve(d) > 0 { row["device_reserve_mib"] = json!(self.gpu_reserve(d)); }
                if self.headroom.contains_key(d) && self.release_needs_observation(d) {
                    row["release_awaiting_sample"] = json!(true);
                }
                if let Some(probe) = self.domain_probes.get(d) {
                    let state = match &probe.result {
                        Some(Ok(())) => "ready",
                        Some(Err(reason)) => {
                            row["probe_error"] = json!(reason);
                            "failed"
                        }
                        None => "pending",
                    };
                    if state != "ready" {
                        row["observed_free_mib"] = Value::Null;
                    }
                    row["probe_state"] = json!(state);
                    row["probe_provider"] = json!(probe.provider);
                    row["probe_age_ms"] = json!(probe.result.as_ref().map(|_| probe.started.elapsed().as_millis()));
                }
                (d, row)
            })
            .collect();
        let oldest = if self.domain_probes.is_empty() {
            (!self.headroom.is_empty()).then_some(self.probe_started)
        } else {
            self.domain_probes
                .values()
                .filter(|p| p.result.is_some())
                .map(|p| p.started)
                .min()
        };
        let mut devices = json!(self.catalog.compute_devices);
        for (key, status) in &self.queue_probe_state {
            let row = &mut devices[key];
            row["probe_state"] = json!(status);
            if *status == health::ProbeState::Pending {
                row["ready"] = json!(false);
                row["reason"] = json!("awaiting first queue sample");
            }
        }
        let (deadlines, serial) = self.deadline_report();
        json!({"domains":domains,"owners":owners,"deadlines":deadlines,"serial_deadline_queues":serial,"compute_devices":devices,"device_probe_errors":self.catalog.device_probe_errors,
            "probe_age_ms":oldest.map(|t| t.elapsed().as_millis())})
    }
}
