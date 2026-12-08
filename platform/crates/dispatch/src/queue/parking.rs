use super::*;
use crate::policy::DrainCost;
use host_state::HostCheckpoint;

#[derive(Clone, Debug)]
pub struct Park {
    pub plan: usize,
    pub sessions: Vec<String>,
    /// Largest individual image allowance in this parking operation.
    pub per_session_mib: u64,
    session_limits_mib: Vec<u64>,
    pub waiting: String,
    pub(super) peak: Memory,
}

impl Park {
    pub fn session_budgets(&self) -> impl Iterator<Item = (&String, u64)> {
        self.sessions
            .iter()
            .zip(self.session_limits_mib.iter().copied())
    }
}

#[derive(Clone, Debug)]
pub struct Restore {
    pub plan: usize,
    pub id: String,
    pub checkpoint: HostCheckpoint,
    pub boundary: Option<SavedPosition>,
    pub growth: Memory,
    pub(super) workspace: Memory,
}

pub(super) struct Parked {
    pub plan: usize,
    pub(super) checkpoint: HostCheckpoint,
    pub(super) boundary: Option<SavedPosition>,
    pub charge: Memory,
    pub saved_at: Instant,
    pub retried: bool,
    pub(super) cache_debt: Memory,
}

fn add_host(m: &mut Memory, n: u64) {
    let v = m.entry("cpu:0".into()).or_default();
    *v = v.saturating_add(n);
}

impl Parked {
    pub fn restore(&self, id: &str, plan: &Plan, resident: Option<&Resident>) -> Restore {
        let debt = resident.map_or(&plan.cache_growth_mib, |r| &r.cache_debt);
        let growth = debt
            .iter()
            .filter_map(|(d, n)| {
                let inc = n.saturating_sub(self.cache_debt.get(d).copied().unwrap_or(0));
                (inc > 0).then(|| (d.clone(), inc))
            })
            .collect();
        let mut workspace = plan.work_mib.clone();
        add_host(&mut workspace, self.charge["cpu:0"]);
        Restore {
            plan: self.plan,
            id: id.into(),
            checkpoint: self.checkpoint.clone(),
            boundary: self.boundary.clone(),
            workspace,
            growth,
        }
    }
}

impl Dispatcher {
    pub(super) fn drain_before_park(&self, park: &Park, waiting: &Entry) -> Option<DrainCost> {
        let profile = self.measured.get(&park.plan)?;
        let mut finish_ms = 0.;
        for id in &park.sessions {
            let row = &self.entries[id];
            if row.input_wait || row.cache_wait.is_some() || row.next_phase.is_none() {
                return None;
            }
            // Sum individual warm steps. A batched sample alone does not establish width-one cost.
            let ms = profile.estimate(&row.stage(false), 1)?;
            finish_ms += row.remaining_steps?.get() as f64 * ms;
        }
        let cost = DrainCost {
            finish_ms,
            reload_ms: self.last_load_ms(park.plan)?,
            waited_ms: waiting.submitted.elapsed().as_secs_f64() * 1000.,
        };
        self.policy
            .prefer_drain(&waiting.job, &cost)
            .then_some(cost)
    }

    // Park includes worker retirement. Restore observations exclude cold loading, paid once per group.
    pub(super) fn placement_cost(
        &self,
        park: &Park,
        moves: &Timings,
        waiting: &Entry,
        wanted: usize,
    ) -> Option<crate::policy::PlacementCost> {
        let events = self.lifecycle.get(&park.plan)?;
        let load = self.next_staging_load();
        let sample = &events["park_costs"][load.label()];
        let count = park.sessions.len();
        if sample["sessions"].as_u64()? != count as u64 {
            return None;
        }
        let unload_ms = events["last_unload"]["ms"]
            .as_f64()
            .or_else(|| sample["retirement_ms"].as_f64())?;
        let release_budget_ms = waiting.remaining_ms(Instant::now()).map(|left| {
            let forecast = self.costs(waiting, wanted, &waiting.next_stage());
            (left - forecast.map_or(0., |(_, horizon)| horizon)).max(0.)
        });
        let restores = self.restore_times.get(&(park.plan, load))?;
        let mut move_release_ms = unload_ms;
        let mut park_resume_ms = self.last_load_ms(park.plan)?;
        for id in &park.sessions {
            let stage = self.entries[id].transfer_stage();
            move_release_ms += moves.estimate(&stage, 1)?;
            park_resume_ms += restores.estimate(&stage, 1)?;
        }
        Some(crate::policy::PlacementCost {
            unload_ms,
            release_budget_ms,
            move_release_ms,
            park_release_ms: sample["ms"].as_f64()?,
            park_resume_ms,
        })
    }

    /// Park an entire instance atomically so a waiting request can use its residency.
    pub(super) fn pressure_park(
        &self,
        waiting: &Entry,
        wanted: usize,
        required: &[&Memory],
        ledger: &Ledger,
        free: &Memory,
        source: Option<usize>,
    ) -> Option<Park> {
        let mut best = None;
        let mut chosen = None;
        for (&i, r) in &self.residents {
            if self.catalog.plans[i].fixed_memory.is_some() {
                continue;
            }
            if source.is_some_and(|s| s != i)
                || i == wanted
                || r.load_report["host_checkpoint"] != "directory-v1"
                || waiting.refused_parks.contains(&i)
                || !self.at_safe_point(i)
            {
                continue;
            }
            let p = &self.catalog.plans[i];
            let rows: Vec<_> = self
                .entries
                .values()
                .filter(|e| e.bound == Some(i))
                .collect();
            let rank = |e: &Entry| self.policy.rank(&e.job, self.tick - e.since);
            if rows.is_empty()
                || rows.iter().any(|e| {
                    e.cancelled || e.parked.is_some() || (!e.input_wait && rank(e) >= rank(waiting))
                })
            {
                continue;
            }
            let fallback = p
                .session_mib
                .values()
                .copied()
                .fold(0, u64::saturating_add)
                .max(1);
            let limits: Vec<_> = rows.iter().map(|e| e.checkpoint_mib(fallback)).collect();
            let cap = limits.iter().copied().max().unwrap_or(0);
            // Capture holds prior images plus both the current directory and its copy.
            let mut all = 0u64;
            let mut host_peak = 0;
            for &limit in &limits {
                all = all.saturating_add(limit);
                host_peak = host_peak.max(all.saturating_add(limit));
            }
            let mut peak = p.work_mib.clone();
            add_host(&mut peak, host_peak);
            if !ledger.shortage(&[&peak]).is_empty()
                || peak.iter().any(|(d, n)| free.get(d).is_some_and(|f| n > f))
            {
                continue;
            }
            let mut after = ledger.clone();
            after.release(&r.charged);
            for _ in &rows {
                after.release(&p.session_mib);
            }
            let archive = Memory::from([("cpu:0".into(), all)]);
            after.charge(&archive);
            if !after.shortage(required).is_empty() {
                continue;
            }
            if free.iter().any(|(d, f)| {
                let need = required
                    .iter()
                    .fold(0u64, |n, m| n.saturating_add(*m.get(d).unwrap_or(&0)));
                let reclaimed = r.charged.get(d).copied().unwrap_or(0).saturating_add(
                    p.session_mib
                        .get(d)
                        .copied()
                        .unwrap_or(0)
                        .saturating_mul(rows.len() as u64),
                );
                need > f
                    .saturating_add(reclaimed)
                    .saturating_sub(*archive.get(d).unwrap_or(&0))
            }) {
                continue;
            }
            // Even after the foreground retires, the archive and the cold worker must fit together.
            let mut restore_work = p.work_mib.clone();
            add_host(&mut restore_work, cap);
            let mut resume = Ledger::new(&self.catalog.devices);
            resume.charge(&archive);
            let old_grants: Memory = p
                .cache_growth_mib
                .iter()
                .map(|(d, n)| {
                    (
                        d.clone(),
                        n.saturating_sub(*r.cache_debt.get(d).unwrap_or(&0)),
                    )
                })
                .collect();
            if !resume
                .shortage(&[
                    &p.resident_mib,
                    &p.session_mib,
                    &p.dispatch_workspace(true, &restore_work),
                    &old_grants,
                ])
                .is_empty()
            {
                continue;
            }
            let cost = (all, self.retirement_key(i, r.last));
            if best.is_none_or(|old| cost < old) {
                best = Some(cost);
                chosen = Some(Park {
                    plan: i,
                    sessions: rows.iter().map(|e| e.job.id.clone()).collect(),
                    per_session_mib: cap,
                    session_limits_mib: limits,
                    waiting: waiting.job.id.clone(),
                    peak,
                });
            }
        }
        chosen
    }

    pub fn park_rejected(&mut self, p: &Park, reason: &str) {
        let r = self.residents.get_mut(&p.plan).unwrap();
        r.physical_release.clear();
        r.parking = false;
        r.staging_peak = 0;
        r.maintenance = false;
        if let Some(e) = self.entries.get_mut(&p.waiting) {
            e.refused_parks.insert(p.plan);
        }
        self.lifecycle.entry(p.plan).or_insert_with(|| json!({}))["last_park_error"] =
            json!(reason);
    }

    pub fn parked(&mut self, p: &Park, images: Vec<HostCheckpoint>, ms: f64) {
        self.parked_with_retirement(p, images, ms, None);
    }

    pub fn parked_with_retirement(
        &mut self,
        p: &Park,
        images: Vec<HostCheckpoint>,
        ms: f64,
        retirement_ms: Option<f64>,
    ) {
        let source = self.remove_resident(p.plan).expect("parking owner");
        let finish = self.origin.elapsed().as_micros();
        let now = Instant::now();
        assert_eq!(p.sessions.len(), images.len());
        for (id, image) in p.sessions.iter().zip(images) {
            let e = self.entries.get_mut(id).unwrap();
            let bytes = image.bytes();
            e.parked = Some(Parked {
                plan: p.plan,
                checkpoint: image,
                boundary: None,
                charge: Memory::from([("cpu:0".into(), bytes.div_ceil(1 << 20))]),
                saved_at: now,
                retried: false,
                cache_debt: source.cache_debt.clone(),
            });
            e.bound = None;
            e.batch_group = None;
            e.cache_wait = None;
            e.optional_cache_growth = None;
            e.wanted_object = None;
            e.first_ack = None;
            e.checkpoint_staging_bytes = None;
            e.next_work_mib = None;
            e.session_backing.clear();
            e.working_ms += ms;
            e.since = self.tick;
            if e.job.trace {
                e.history.push(json!({"turn":self.tick,"phase":"park","tokens":0,"ms":ms,"dispatch_us":source.dispatched_us,"finish_us":finish,
                    "resources":{"plan":self.catalog.plans[p.plan].id,"waiting_request":p.waiting,"checkpoint_bytes":bytes,"peak_host_staging_ops":source.staging_peak,"reserved_mib":p.peak}}));
            }
        }
        let events = self.lifecycle.entry(p.plan).or_insert_with(|| json!({}));
        events["park_costs"][StagingLoad::from_peak(source.staging_peak).label()] =
            json!({"ms":ms,"retirement_ms":retirement_ms,"sessions":p.sessions.len()});
        events["last_park"] = json!({"ms":ms,"peak_host_staging_ops":source.staging_peak,"retirement_ms":retirement_ms,"sessions":p.sessions,"released_reservation_mib":source.charged});
    }

    pub(super) fn admit_restore(&mut self, task: &Restore) {
        let peak = self.begin_staging();
        let r = self
            .residents
            .entry(task.plan)
            .or_insert_with(|| Resident::new(&self.catalog.plans[task.plan]));
        r.staging_peak = peak;
        for (d, n) in &task.growth {
            *r.cache_debt.get_mut(d).unwrap() -= n;
            r.reserve_growth(d, *n);
        }
        r.stage = None;
        r.busy = Some(task.id.clone());
        r.workspace = task.workspace.clone();
        r.dispatched_us = self.origin.elapsed().as_micros();
        let e = self.entries.get_mut(&task.id).unwrap();
        e.bound = Some(task.plan);
        e.first_ack = None;
    }

    pub(super) fn restore_busy(&mut self, task: &Restore, owner: String, reason: String, ms: f64) {
        self.tick += 1;
        let now = Instant::now();
        let resident = self.residents.get_mut(&task.plan).unwrap();
        resident.staging_peak = 0;
        resident.busy = None;
        resident.last = self.tick;
        resident.first_ack.get_or_insert(now);
        for domain in task.growth.keys() {
            resident.recent_growth.get_mut(domain).unwrap().last_ack = Some(now);
        }
        let entry = self.entries.get_mut(&task.id).unwrap();
        entry.open_blockers.insert(task.plan);
        entry.bound = None;
        entry.working_ms += ms;
        if entry.job.trace {
            entry.history.push(json!({"turn":self.tick,"phase":"restore_wait","plan":self.catalog.plans[task.plan].id,
                "tokens":0,"ms":ms,"dispatch_us":resident.dispatched_us,"finish_us":self.origin.elapsed().as_micros(),
                "resources":{"owner":owner,"reason":reason,"checkpoint_bytes":task.checkpoint.bytes()}}));
        }
        // Unbound parked requests keep the ordinary expiry and cancellation paths.
    }

    pub fn restored(&mut self, t: &Restore, ms: f64) {
        self.restored_with_report(t, ms, &Value::Null);
    }

    pub fn restored_with_report(&mut self, t: &Restore, ms: f64, report: &Value) {
        let r = self.residents.get_mut(&t.plan).unwrap();
        let peak = std::mem::take(&mut r.staging_peak);
        let load_ms = if r.first_ack.is_none() {
            self.lifecycle
                .get(&t.plan)
                .and_then(|e| e["last_load_ms"].as_f64())
        } else {
            Some(0.)
        };
        if let Some(load) = load_ms {
            self.restore_times
                .entry((t.plan, StagingLoad::from_peak(peak)))
                .or_default()
                .observe(self.entries[&t.id].transfer_stage(), 1, (ms - load).max(0.));
        }
        self.lifecycle.entry(t.plan).or_insert_with(|| json!({}))["last_restore"] = json!({"ms":ms,"peak_host_staging_ops":peak,"restore_only_ms":load_ms.map(|load| (ms-load).max(0.))});
        r.report_pools(report);
        r.busy = None;
        r.last = self.tick;
        let now = Instant::now();
        r.first_ack.get_or_insert(now);
        for domain in t.growth.keys() {
            r.recent_growth.get_mut(domain).unwrap().last_ack = Some(now);
        }
        r.reclaimable.clear();
        let e = self.entries.get_mut(&t.id).unwrap();
        e.parked = None;
        e.open_blockers.clear();
        e.first_ack = Some(now);
        e.report_session_resources(&self.catalog.plans[t.plan], report);
        e.working_ms += ms;
        if e.job.trace {
            e.history.push(json!({"turn":self.tick,"phase":"restore","tokens":0,"ms":ms,"dispatch_us":r.dispatched_us,
                "finish_us":self.origin.elapsed().as_micros(),"resources":{"plan":self.catalog.plans[t.plan].id,"checkpoint_bytes":t.checkpoint.bytes(),"peak_host_staging_ops":peak,"cache_grant_mib":t.growth}}));
        }
    }

    pub fn drop_cancelled_checkpoints(&mut self) -> Vec<String> {
        let mut ids = Vec::new();
        self.entries.retain(|id, e| {
            if e.cancelled && e.bound.is_none() && e.parked.is_some() {
                ids.push(id.clone());
                false
            } else {
                true
            }
        });
        ids
    }
}
