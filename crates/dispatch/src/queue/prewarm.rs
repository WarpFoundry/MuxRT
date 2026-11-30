use super::*;

impl Dispatcher {
    /// A user may start one plan after the scheduler is already serving other models.
    pub fn start_model(&mut self, id: &str) -> Result<Value> {
        let index = self
            .catalog
            .plans
            .iter()
            .position(|p| p.id == id)
            .ok_or_else(|| anyhow::anyhow!("unknown plan {id}"))?;
        ensure!(
            self.catalog.plans[index].compatible(&self.catalog),
            "device unavailable for {id}"
        );
        ensure!(
            self.retry_ms(index) == 0,
            "instance {id} in restart backoff"
        );
        if (!self.residents.contains_key(&index)
            || self.catalog.plans[index].memory_profile.is_some())
            && !self.pending_warm.contains(&index)
        {
            self.pending_warm.push_back(index);
            if self.catalog.live_probe {
                let now = Instant::now();
                for domain in &self.catalog.plans[index].compute {
                    if self.domain_probes.contains_key(domain)
                        || (self.catalog.memory_probes.is_none() && domain.starts_with("cuda:GPU-"))
                    {
                        self.manual_start_samples.insert(index, now);
                        self.memory_refreshes.insert(domain.clone(), now);
                    }
                }
            }
            self.lifecycle.entry(index).or_insert_with(|| json!({}))["prewarm"] =
                json!({"status":"pending"});
        }
        Ok(json!({"plan": id, "state":self.instances()["instances"][id]["state"]}))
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
        for d in &self.catalog.plans[index].compute {
            let bound = need.entry(d.clone()).or_default();
            *bound = (*bound).max(self.commitments_at(d, now));
        }
        need
    }

    pub fn profiled(&mut self, index: usize, plan: Plan, report: Value) {
        self.remove_resident(index);
        self.catalog.plans[index] = plan;
        self.record_memory_profile(index, report);
    }

    pub fn record_memory_profile(&mut self, index: usize, report: Value) {
        self.lifecycle.entry(index).or_insert_with(|| json!({}))["memory_profile"] = report;
    }

    /// Prewarming is best effort. Preserve resident work if the list exceeds the machine budget.
    pub(super) fn next_prewarm(&mut self) -> Option<Action> {
        if self.residents.values().any(|r| r.prewarming) {
            return None;
        }
        for _ in 0..self.pending_warm.len() {
            let index = *self.pending_warm.front()?;
            let p = &self.catalog.plans[index];
            if let Some(&at) = self.manual_start_samples.get(&index) {
                let pending = p.compute.iter().any(|d| {
                    (self.domain_probes.contains_key(d)
                        || (self.catalog.memory_probes.is_none() && d.starts_with("cuda:GPU-")))
                        && self.last_memory_sample(d) < at
                });
                if pending {
                    self.pending_warm.rotate_left(1);
                    continue;
                }
                self.manual_start_samples.remove(&index);
            }
            if self.awaiting_queue_probe(p) {
                self.pending_warm.rotate_left(1);
                continue;
            }
            if let Some(r) = self.residents.get(&index) {
                r.first_ack?;
                self.pending_warm.pop_front();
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
                return None;
            }
            let transient = if p.load_work_mib.is_empty() {
                p.batch_workspace(1)
            } else {
                &p.load_work_mib
            };
            let required = [&p.resident_mib, transient];
            if self.unobserved_domains(&required, true) {
                self.pending_warm.rotate_left(1);
                continue;
            }
            let mut shortage = self.ledger().shortage(&required);
            for (domain, free) in self.available_for_grants() {
                let need = required
                    .iter()
                    .fold(0u64, |n, m| n.saturating_add(*m.get(&domain).unwrap_or(&0)));
                if need > free && !shortage.contains(&domain) {
                    shortage.push(domain);
                }
            }
            if p.compatible(&self.catalog) && shortage.is_empty() && self.needs_release(index) {
                if self.preparing.contains_key(&index) {
                    self.pending_warm.rotate_left(1);
                    continue;
                }
                return Some(self.start_preparation(index));
            }
            if !p.compatible(&self.catalog) || !shortage.is_empty() || p.memory_profile.is_none() {
                self.pending_warm.pop_front();
            }
            let status = self.lifecycle.entry(index).or_insert_with(|| json!({}));
            if !p.compatible(&self.catalog) {
                status["prewarm"] = json!({"status":"incompatible"});
                continue;
            }
            if !shortage.is_empty() {
                status["prewarm"] = json!({"status":"skipped_capacity","domains":shortage});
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
        resident.report_pools(&report);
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
        let rows: BTreeMap<_, _> = self
            .catalog
            .plans
            .iter()
            .enumerate()
            .map(|(i, plan)| {
                let state = match self.residents.get(&i) {
                    Some(r) if r.prewarming => "starting",
                    Some(r) if r.maintenance => "maintenance",
                    Some(r) if r.first_ack.is_none() => "starting",
                    Some(r) if r.busy.is_some() => "busy",
                    Some(_) => "ready",
                    None if self.preparing.contains_key(&i) => "installing",
                    None if self.retry_ms(i) > 0 => "backoff",
                    None if self.pending_warm.contains(&i) => "pending",
                    None => "unloaded",
                };
                (
                    &plan.id,
                    json!({"state":state,"execution_tiers":plan.execution_tiers.iter().map(|t|(&t.id,t.probe_error.as_ref().map_or_else(||json!(&t.observed), |e|json!({"probe_error":e})))).collect::<BTreeMap<_,_>>(),"resident_mib":plan.resident_mib,"load_work_mib":plan.load_work_mib,"work_mib":plan.work_mib,"artifact_availability":self.availability.get(&i),"load_report":self.residents.get(&i).map(|r| &r.load_report),"warmup_report":self.residents.get(&i).map(|r| &r.warmup_report),"recovery":self.recovery_status(i),"lifecycle":self.lifecycle.get(&i)}),
                )
            })
            .collect();
        json!({"instances":rows})
    }
}
