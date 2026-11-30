use super::*;

impl Entry {
    // Parking can discard a batch key. The task and the next plugin-defined phase survive.
    pub(super) fn transfer_stage(&self) -> Stage {
        Stage {
            task: self.job.task.clone(),
            point: Point::Phase(self.next_phase.clone()),
        }
    }
}

pub(super) struct Reservation {
    pub(super) source: usize,
    pub(super) target: usize,
    pub(super) amount: Memory,
    pub(super) staging_peak: usize,
    dispatched_us: u128,
    waiting: Option<String>,
}

impl Dispatcher {
    /// Wait for both compute domains to reach a safe point. Keep the original
    /// owner charged while the destination builds its independent copy.
    pub fn reserve_relocation(
        &mut self,
        id: &str,
        target_id: &str,
        staging_mib: u64,
    ) -> Result<Option<(usize, usize)>> {
        let e = self
            .entries
            .get(id)
            .ok_or_else(|| anyhow::anyhow!("unknown live request {id}"))?;
        ensure!(!e.cancelled, "request cancellation pending");
        ensure!(
            !self.relocations.contains_key(id),
            "transfer already active"
        );
        let source = e
            .bound
            .ok_or_else(|| anyhow::anyhow!("session has not started"))?;
        let target = self
            .catalog
            .plans
            .iter()
            .position(|p| p.id == target_id)
            .ok_or_else(|| anyhow::anyhow!("unknown destination {target_id}"))?;
        ensure!(source != target, "already on destination");
        ensure!(
            self.catalog.plans[source].compatible(&self.catalog)
                && self.catalog.plans[target].compatible(&self.catalog)
                && !self.invalidated.contains_key(&source)
                && !self.invalidated.contains_key(&target),
            "device unavailable for migration"
        );
        let src = &self.catalog.plans[source];
        let dst = &self.catalog.plans[target];
        ensure!(
            src.model == dst.model && e.can_restore_input(target, dst),
            "destination conflicts with request constraints"
        );
        ensure!(
            self.residents.contains_key(&target),
            "destination must be resident"
        );
        if !self.at_safe_point(source) || !self.at_safe_point(target) {
            return Ok(None);
        }
        ensure!(
            contracts::snapshot_compatibility(
                &self.residents[&source].load_report,
                &self.residents[&target].load_report
            ) != Some(false),
            "incompatible snapshot protocol or group"
        );
        ensure!(
            src.revision() == dst.revision(),
            "different model artifact revisions"
        );
        ensure!(
            self.free_session_slots(target) > 0,
            "destination session limit reached"
        );
        let amount = transfer_budget(src, dst, staging_mib)
            .ok_or_else(|| anyhow::anyhow!("reservation overflow"))?;
        let shortage = self.ledger().shortage(&[&amount]);
        ensure!(
            shortage.is_empty(),
            "insufficient transfer capacity {shortage:?}"
        );
        let free = self.available_for_grants();
        ensure!(
            amount
                .iter()
                .all(|(d, n)| free.get(d).is_none_or(|f| n <= f)),
            "insufficient observed transfer headroom"
        );
        self.hold_relocation(id, source, target, amount, None);
        Ok(Some((source, target)))
    }
    pub(super) fn hold_relocation(
        &mut self,
        id: &str,
        source: usize,
        target: usize,
        amount: Memory,
        waiting: Option<String>,
    ) {
        self.residents.get_mut(&source).unwrap().maintenance = true;
        self.residents.get_mut(&target).unwrap().maintenance = true;
        let staging_peak = self.begin_staging();
        self.relocations.insert(
            id.into(),
            Reservation {
                source,
                target,
                amount,
                staging_peak,
                dispatched_us: self.origin.elapsed().as_micros(),
                waiting,
            },
        );
    }

    pub fn finish_relocation(&mut self, id: &str, restored: bool, ms: f64) {
        self.finish_relocation_with_report(id, restored, ms, &Value::Null);
    }

    pub fn finish_relocation_with_report(
        &mut self,
        id: &str,
        restored: bool,
        ms: f64,
        report: &Value,
    ) {
        self.finish_relocation_with_reports(id, restored, ms, &Value::Null, report);
    }

    pub fn finish_relocation_with_reports(
        &mut self,
        id: &str,
        restored: bool,
        ms: f64,
        source_release: &Value,
        report: &Value,
    ) {
        self.finish_measured_relocation(id, restored, ms, source_release, report, None);
    }

    /// Complete the bounded transfer and publish the supervisor's serialized directory size.
    pub fn finish_measured_relocation(
        &mut self,
        id: &str,
        restored: bool,
        ms: f64,
        source_release: &Value,
        report: &Value,
        serialized_bytes: Option<u64>,
    ) {
        let grant = self.relocations.remove(id).expect("active transfer");
        let target = self.residents.get_mut(&grant.target).unwrap();
        if restored {
            target.report_pools(report);
        } else {
            target.forget_pool_backing();
        }
        for i in [grant.source, grant.target] {
            self.residents.get_mut(&i).unwrap().maintenance = false;
        }
        if restored {
            self.transfer_times
                .entry((
                    grant.source,
                    grant.target,
                    StagingLoad::from_peak(grant.staging_peak),
                ))
                .or_default()
                .observe(self.entries[id].transfer_stage(), 1, ms);
            let source = self.residents.get_mut(&grant.source).unwrap();
            if source_release.is_null() {
                source.forget_pool_backing();
            } else {
                source.report_pools(source_release);
            }
            self.wake_peer_waiters(grant.source);
        }
        if !restored {
            if let Some(waiter) = grant.waiting.as_ref().and_then(|w| self.entries.get_mut(w)) {
                waiter.refused_moves.insert((grant.source, grant.target));
            }
        }
        let e = self.entries.get_mut(id).expect("bound transfer session");
        if restored {
            e.bound = Some(grant.target);
            e.session_backing.clear();
            e.report_session_resources(&self.catalog.plans[grant.target], report);
            e.first_ack = Some(Instant::now());
            e.batch_group = None;
            e.cache_wait = None;
            e.optional_cache_growth = None;
            e.wanted_object = None;
            for resident in [grant.source, grant.target] {
                self.residents
                    .get_mut(&resident)
                    .unwrap()
                    .reclaimable
                    .clear();
            }
        }
        e.working_ms += ms;
        if e.job.trace {
            let mut row = json!({"turn":self.tick,"phase":"relocate","tokens":0,"ms":ms,
                "dispatch_us":grant.dispatched_us,"finish_us":self.origin.elapsed().as_micros(),
                "resources":{"source":self.catalog.plans[grant.source].id,"target":self.catalog.plans[grant.target].id,
                "peak_host_staging_ops":grant.staging_peak,"waiting_request":grant.waiting,"restored":restored,"reserved_mib":grant.amount}});
            if let Some(bytes) = serialized_bytes {
                row["resources"]["serialized_bytes"] = bytes.into();
            }
            e.history.push(row);
        }
    }
}

#[derive(Clone, Debug)]
pub struct PressureMove {
    pub source: usize,
    pub target: usize,
    pub id: String,
    pub staging_mib: u64,
    pub waiting: String,
    pub(super) reservation: Memory,
    pub(super) targets: Option<Value>,
}

struct Replica {
    plan: usize,
    reservation: Memory,
    warm_key: u64,
    group_ms: Option<f64>,
}

fn transfer_budget(src: &Plan, dst: &Plan, staging_mib: u64) -> Option<Memory> {
    let mut amount = Memory::from([("cpu:0".into(), staging_mib)]);
    for m in [&dst.session_mib, &src.work_mib, &dst.work_mib] {
        for (domain, size) in m {
            let n = amount.entry(domain.clone()).or_default();
            *n = n.checked_add(*size)?;
        }
    }
    Some(amount)
}

impl Dispatcher {
    /// Compare the transient dual-copy peak and the final admission after retiring
    /// a replica. Replan after each ACK; predictions never release actual charges.
    pub(super) fn pressure_move(
        &self,
        waiting: &Entry,
        wanted: usize,
        required: &[&Memory],
        ledger: &Ledger,
        available: &Memory,
    ) -> Option<PressureMove> {
        let staging_load = self.next_staging_load();
        let mut choice = None;
        let mut best = None;
        for (&source, resident) in &self.residents {
            if self.catalog.plans[source].fixed_memory.is_some() {
                continue;
            }
            let Some(group) = resident.load_report["snapshot_group"]
                .as_str()
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            if source == wanted || !self.at_safe_point(source) {
                continue;
            }
            let rows: Vec<_> = self
                .entries
                .values()
                .filter(|e| e.bound == Some(source))
                .collect();
            let Some(first) = rows.first() else { continue };
            let rank = |e: &Entry| self.policy.rank(&e.job, self.tick - e.since);
            if rows.iter().any(|e| {
                e.cancelled
                    || e.job.id == waiting.job.id
                    || (!e.input_wait && rank(e) >= rank(waiting))
            }) {
                continue;
            }
            let src = &self.catalog.plans[source];
            let fallback = src
                .session_mib
                .values()
                .copied()
                .fold(0u64, u64::saturating_add);
            let staging_mib = first.checkpoint_mib(fallback);
            let total_staging = rows
                .iter()
                .map(|e| e.checkpoint_mib(fallback))
                .fold(0u64, u64::saturating_add);
            let mut replicas = Vec::new();
            for (&target, other) in &self.residents {
                let dst = &self.catalog.plans[target];
                if source == target
                    || self.free_session_slots(target) < rows.len()
                    || !self.at_safe_point(target)
                    || src.model != dst.model
                    || src.revision() != dst.revision()
                    || !contracts::snapshot_compatibility(&resident.load_report, &other.load_report)
                        .unwrap_or(
                            src.plugin == dst.plugin
                                && Some(group) == other.load_report["snapshot_group"].as_str(),
                        )
                    || waiting.refused_moves.contains(&(source, target))
                    || rows.iter().any(|e| !e.can_restore_input(target, dst))
                {
                    continue;
                }
                let Some(amount) = transfer_budget(src, dst, staging_mib) else {
                    continue;
                };
                let mut projection = ledger.clone();
                let mut free = available.clone();
                let fits = |l: &Ledger, f: &Memory, m: &[&Memory]| {
                    l.shortage(m).is_empty()
                        && f.iter().all(|(domain, limit)| {
                            m.iter()
                                .fold(0u64, |n, v| n.saturating_add(*v.get(domain).unwrap_or(&0)))
                                <= *limit
                        })
                };
                let mut possible = true;
                for row in &rows {
                    let budget = transfer_budget(src, dst, row.checkpoint_mib(fallback));
                    if !budget.is_some_and(|m| fits(&projection, &free, &[&m])) {
                        possible = false;
                        break;
                    }
                    projection.release(&src.session_mib);
                    projection.charge(&dst.session_mib);
                    for (d, n) in &mut free {
                        *n = n
                            .saturating_add(*src.session_mib.get(d).unwrap_or(&0))
                            .saturating_sub(*dst.session_mib.get(d).unwrap_or(&0));
                    }
                }
                if !possible {
                    continue;
                }
                projection.release(&resident.charged);
                for (d, n) in &mut free {
                    *n = n.saturating_add(*resident.charged.get(d).unwrap_or(&0));
                }
                if !fits(&projection, &free, required) {
                    continue;
                }
                let times = self.transfer_times.get(&(source, target, staging_load));
                let group_ms = times.and_then(|samples| {
                    rows.iter()
                        .map(|e| samples.estimate(&e.transfer_stage(), 1))
                        .sum::<Option<f64>>()
                });
                replicas.push(Replica {
                    plan: target,
                    reservation: amount,
                    warm_key: self.policy.plan_cost(dst, true, None),
                    group_ms,
                });
            }
            let Some(default) = replicas
                .iter()
                .enumerate()
                .min_by_key(|(_, r)| r.warm_key)
                .map(|(index, _)| index)
            else {
                continue;
            };
            // Preserve donor selection and the cold-sample fallback. Unknown timings are never zero.
            let cost = (
                total_staging,
                self.retirement_key(source, resident.last),
                replicas[default].warm_key,
            );
            if best.is_some_and(|old| old <= cost) {
                continue;
            }
            let selected = if replicas[default].group_ms.is_some() {
                replicas
                    .iter()
                    .enumerate()
                    .filter_map(|(i, r)| {
                        Some((self.policy.replica_key(r.warm_key, r.group_ms?), i))
                    })
                    .min()
                    .map_or(default, |(_, i)| i)
            } else {
                default
            };
            let targets = (waiting.job.trace && replicas.len() > 1).then(|| {
                let estimates: BTreeMap<_, _> = replicas.iter().map(|r| (&self.catalog.plans[r.plan].id, r.group_ms)).collect();
                json!({"waiting_request":waiting.job.id,"sessions":rows.len(),"default":self.catalog.plans[replicas[default].plan].id,
                    "selected":self.catalog.plans[replicas[selected].plan].id,"staging_load":staging_load.label(),"group_transfer_ms":estimates})
            });
            let replica = replicas.swap_remove(selected);
            best = Some(cost);
            choice = Some(PressureMove {
                source,
                target: replica.plan,
                id: first.job.id.clone(),
                staging_mib,
                waiting: waiting.job.id.clone(),
                reservation: replica.reservation,
                targets,
            });
        }
        choice
    }
    pub(super) fn at_safe_point(&self, i: usize) -> bool {
        self.catalog.plans[i].compatible(&self.catalog)
            && !self.invalidated.contains_key(&i)
            && self.residents.iter().all(|(j, r)| {
                (r.busy.is_none() && !r.maintenance)
                    || !self.catalog.plans[*j]
                        .compute
                        .iter()
                        .any(|d| self.catalog.plans[i].compute.contains(d))
            })
    }
}
