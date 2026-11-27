use crate::{ledger::Ledger, policy::Policy};
use anyhow::{bail, ensure, Result};
use contracts::{Catalog, InputChunk, Memory, Plan, Progress, Request, ABI};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

struct Entry {
    job: Request,
    since: u64,
    ticket: u64,
    bound: Option<usize>,
    first_ack: Option<Instant>,
    cancelled: bool,
    failure: Option<String>,
    batch_key: Option<String>,
    input_wait: bool,
    next_input: u64,
    pending_input: Option<InputChunk>,
    cache_wait: Option<(String, u64)>,
    next_phase: Option<String>,
    submitted: Instant,
    first_dispatch_ms: Option<f64>,
    working_ms: f64,
    history: Vec<Value>,
}
impl Entry {
    fn workspace<'a>(&self, plan: &'a Plan) -> &'a Memory {
        if plan.step_batch_limit(&self.job.task) <= 1 && plan.batch.is_empty() {
            if let Some(budget) = self
                .next_phase
                .as_ref()
                .and_then(|phase| plan.phase_work_mib.get(phase))
                .filter(|m| {
                    m.iter().all(|(d, size)| {
                        plan.batch_workspace(1)
                            .get(d)
                            .is_some_and(|limit| size <= limit)
                    })
                })
            {
                return budget;
            }
        }
        plan.batch_workspace(1)
    }
}

#[derive(Default)]
struct Resident {
    dispatched_us: u128,
    first_ack: Option<Instant>,
    busy: Option<String>,
    maintenance: bool,
    charged: Memory,
    reclaimable: Memory,
    trim_memory: bool,
    cache_debt: Memory,
    workspace: Memory,
    last: u64,
}

#[derive(Clone, Debug)]
pub enum Action {
    Batch {
        plan: usize,
        jobs: Vec<Request>,
        resume: bool,
        cold: bool,
    },
    Step {
        plan: usize,
        id: String,
        start: Option<Request>,
        cold: bool,
    },
    Input {
        plan: usize,
        id: String,
        chunk: InputChunk,
    },
    Cancel {
        plan: usize,
        id: String,
    },
    GrowCache {
        plan: usize,
        domain: String,
        mib: u64,
    },
    TrimMemory {
        keep_page_quota: bool,
        plan: usize,
        domain: String,
        mib: u64,
    },
    TrimWeights {
        plan: usize,
        domain: String,
        mib: u64,
    },
    Unload {
        plan: usize,
    },
}
impl Action {
    pub fn plan(&self) -> usize {
        match self {
            Self::Batch { plan, .. }
            | Self::Step { plan, .. }
            | Self::Input { plan, .. }
            | Self::Cancel { plan, .. }
            | Self::GrowCache { plan, .. }
            | Self::TrimMemory { plan, .. }
            | Self::TrimWeights { plan, .. }
            | Self::Unload { plan } => *plan,
        }
    }
}

pub struct Dispatcher {
    pub catalog: Catalog,
    policy: Box<dyn Policy>,
    entries: BTreeMap<String, Entry>,
    residents: BTreeMap<usize, Resident>,
    tick: u64,
    sequence: u64,
    origin: Instant,
    measured: BTreeMap<usize, f64>,
    lifecycle: BTreeMap<usize, Value>,
    pub headroom: Memory,
    probe_started: Instant,
}

impl Dispatcher {
    pub fn new(catalog: Catalog, policy: Box<dyn Policy>) -> Result<Self> {
        ensure!(catalog.version == ABI, "incompatible catalog");
        let mut ids = BTreeSet::new();
        for p in &catalog.plans {
            ensure!(
                ids.insert(&p.id)
                    && catalog.plugins.contains_key(&p.plugin)
                    && !p.compute.is_empty()
                    && p.valid_batch_workspace()
                    && p.cache_growth_mib
                        .keys()
                        .all(|dev| p.resident_mib.contains_key(dev) && p.compute.contains(dev))
                    && p.phase_work_mib.values().all(|budget| budget.iter().all(
                        |(domain, size)| p.work_mib.get(domain).is_some_and(|limit| size <= limit)
                    )),
                "invalid plan {}",
                p.id
            );
        }
        Ok(Self {
            catalog,
            policy,
            entries: BTreeMap::new(),
            residents: BTreeMap::new(),
            tick: 0,
            sequence: 0,
            origin: Instant::now(),
            measured: BTreeMap::new(),
            lifecycle: BTreeMap::new(),
            headroom: Default::default(),
            probe_started: Instant::now(),
        })
    }
    pub fn add(&mut self, job: Request) -> Result<()> {
        ensure!(
            !self.entries.contains_key(&job.id),
            "duplicate live request {}",
            job.id
        );
        let empty = Ledger::new(&self.catalog.devices);
        ensure!(
            self.catalog
                .plans
                .iter()
                .any(|p| p.compatible(&self.catalog)
                    && p.accepts(&job)
                    && empty
                        .shortage(&[&p.resident_mib, &p.session_mib, p.batch_workspace(1)])
                        .is_empty()),
            "no compatible plan fits physical device capacity"
        );
        self.sequence += 1;
        self.entries.insert(
            job.id.clone(),
            Entry {
                job,
                since: self.tick,
                ticket: self.sequence,
                bound: None,
                first_ack: None,
                cancelled: false,
                failure: None,
                batch_key: None,
                input_wait: false,
                next_input: 0,
                pending_input: None,
                cache_wait: None,
                next_phase: None,
                submitted: Instant::now(),
                first_dispatch_ms: None,
                working_ms: 0.0,
                history: Vec::new(),
            },
        );
        Ok(())
    }
    pub fn append_input(&mut self, id: &str, chunk: InputChunk) -> Result<()> {
        let e = self
            .entries
            .get_mut(id)
            .ok_or_else(|| anyhow::anyhow!("unknown session {id}"))?;
        ensure!(
            e.input_wait && !e.cancelled,
            "session is not waiting for input"
        );
        ensure!(
            chunk.sequence == e.next_input,
            "expected input sequence {}",
            e.next_input
        );
        e.next_input += 1;
        e.pending_input = Some(chunk);
        e.input_wait = false;
        e.since = self.tick;
        Ok(())
    }
    pub fn input_rejected(&mut self, action: &Action) {
        if let Action::Input { plan, id, chunk } = action {
            self.residents.get_mut(plan).unwrap().busy = None;
            let e = self.entries.get_mut(id).unwrap();
            e.next_input = chunk.sequence;
            e.input_wait = true;
        }
    }
    pub fn close_input_on_eof(&mut self) {
        for e in self.entries.values_mut().filter(|e| e.input_wait) {
            e.cancelled = true;
        }
    }
    /// A bound request remains charged until its instance acknowledges cancellation.
    pub fn cancel(&mut self, id: &str) -> Result<bool> {
        let Some(e) = self.entries.get_mut(id) else {
            bail!("unknown live request {id}")
        };
        if e.bound.is_none() {
            self.entries.remove(id);
            return Ok(true);
        }
        e.cancelled = true;
        Ok(false)
    }
    fn ledger(&self) -> Ledger<'_> {
        let mut l = Ledger::new(&self.catalog.devices);
        for r in self.residents.values() {
            l.charge(&r.charged);
            if r.busy.is_some() {
                l.charge(&r.workspace);
            }
        }
        for i in self.entries.values().filter_map(|e| e.bound) {
            l.charge(&self.catalog.plans[i].session_mib);
        }
        l
    }
    pub fn observe_headroom(&mut self, started: Instant, free: Memory) {
        self.probe_started = started;
        self.headroom = free;
    }

    /// A probe can race a cold load or a session opening on another compute device.
    /// Discount grants until a sample starts after the executor's acknowledgement.
    fn available_for_grants(&self) -> Memory {
        let mut free = self.headroom.clone();
        if free.is_empty() {
            return free;
        }
        let mut reserve = |amount: &Memory| {
            for (domain, mib) in amount {
                if let Some(left) = free.get_mut(domain) {
                    *left = left.saturating_sub(*mib);
                }
            }
        };
        for resident in self.residents.values() {
            if resident
                .first_ack
                .is_none_or(|ack| ack >= self.probe_started)
            {
                reserve(&resident.charged);
            }
            if resident.busy.is_some() {
                reserve(&resident.workspace);
            }
        }
        for entry in self.entries.values() {
            if let Some(i) = entry.bound {
                if entry.first_ack.is_none_or(|ack| ack >= self.probe_started) {
                    reserve(&self.catalog.plans[i].session_mib);
                }
            }
        }
        free
    }

    /// Expire waiting requests immediately and bound sessions at their next safe point.
    pub fn expire(&mut self) -> Vec<String> {
        let mut waiting = Vec::new();
        self.entries.retain(|id, e| {
            if e.job
                .deadline_ms
                .is_some_and(|ms| e.submitted.elapsed().as_millis() >= u128::from(ms))
            {
                e.cancelled = true;
                if e.bound.is_none() {
                    waiting.push(id.clone());
                    return false;
                }
            }
            true
        });
        waiting
    }
    pub fn next_action(&mut self) -> Option<Action> {
        let mut order: Vec<_> = self
            .entries
            .values()
            .filter(|e| !e.input_wait || e.cancelled)
            .collect();
        order.sort_by_key(|e| {
            (
                std::cmp::Reverse(self.policy.rank(&e.job, self.tick - e.since)),
                e.ticket,
            )
        });
        let busy: BTreeSet<_> = self
            .residents
            .iter()
            .filter(|(_, r)| r.busy.is_some() || r.maintenance)
            .flat_map(|(&i, _)| self.catalog.plans[i].compute.iter())
            .collect();
        let ledger = self.ledger();
        let available = self.available_for_grants();
        let mut action = None;
        let mut growth_failure = None;
        'requests: for e in order {
            let mut candidates: Vec<_> = self
                .catalog
                .plans
                .iter()
                .enumerate()
                .filter(|(i, p)| {
                    p.compatible(&self.catalog)
                        && p.accepts(&e.job)
                        && e.bound.is_none_or(|owner| owner == *i)
                })
                .collect();
            candidates.sort_by_key(|(i, p)| {
                self.policy.plan_cost(
                    p,
                    self.residents.contains_key(i),
                    self.measured.get(i).copied(),
                )
            });
            let mut trim = None;
            let mut possible_eviction = None;
            for (i, p) in candidates {
                if p.compute.iter().any(|d| busy.contains(d)) {
                    continue;
                }
                if e.cancelled {
                    action = Some(Action::Cancel {
                        plan: i,
                        id: e.job.id.clone(),
                    });
                    break 'requests;
                }
                let cold = !self.residents.contains_key(&i);
                let mut required = vec![e.workspace(p)];
                if cold {
                    required.push(&p.resident_mib);
                }
                if e.bound.is_none() {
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
                if e.bound.is_none()
                    || !growth.is_empty()
                    || !p.phase_work_mib.is_empty()
                    || !p.batch_work_mib.is_empty()
                {
                    let mut waiting_for_grant = false;
                    for (device, free) in &available {
                        let extra = required
                            .iter()
                            .map(|m| m.get(device).copied().unwrap_or(0))
                            .fold(0u64, u64::saturating_add);
                        if extra > *free && extra <= self.headroom[device] {
                            waiting_for_grant = true;
                        } else if extra > *free && !shortage.contains(device) {
                            shortage.push(device.clone());
                        }
                    }
                    if shortage.is_empty() && waiting_for_grant {
                        continue;
                    }
                }
                if shortage.is_empty() {
                    if let Some((domain, &mib)) = growth.first_key_value() {
                        action = Some(Action::GrowCache {
                            plan: i,
                            domain: domain.clone(),
                            mib,
                        });
                        break 'requests;
                    }
                    action = Some(Action::Step {
                        plan: i,
                        id: e.job.id.clone(),
                        start: e.bound.is_none().then(|| e.job.clone()),
                        cold,
                    });
                    break 'requests;
                }
                if trim.is_none() && shortage.len() == 1 {
                    let domain = &shortage[0];
                    let extra = required.iter().fold(0u64, |total, amount| {
                        total.saturating_add(amount.get(domain).copied().unwrap_or(0))
                    });
                    let missing =
                        ledger
                            .deficit(domain, &required)
                            .max(extra.saturating_sub(
                                available.get(domain).copied().unwrap_or(u64::MAX),
                            ));
                    if let Some((&owner, donor)) = self
                        .residents
                        .iter()
                        .filter(|(owner, r)| {
                            **owner != i
                                && !r.maintenance
                                && r.busy.is_none()
                                && r.reclaimable.get(domain).copied().unwrap_or(0) >= missing
                                && r.charged.get(domain).copied().unwrap_or(0) >= missing
                                && self.catalog.plans[**owner]
                                    .compute
                                    .iter()
                                    .all(|d| !busy.contains(d))
                        })
                        .min_by_key(|(_, r)| r.last)
                    {
                        trim = Some(if donor.trim_memory {
                            Action::TrimMemory {
                                keep_page_quota: false,
                                plan: owner,
                                domain: domain.clone(),
                                mib: missing,
                            }
                        } else {
                            Action::TrimWeights {
                                plan: owner,
                                domain: domain.clone(),
                                mib: missing,
                            }
                        });
                    }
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
                        trim = Some(Action::TrimMemory {
                            plan: i,
                            domain: domain.clone(),
                            mib: missing,
                            keep_page_quota: true,
                        });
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
                    possible_eviction = self
                        .residents
                        .iter()
                        .filter(|(k, r)| {
                            **k != i
                                && r.busy.is_none()
                                && !r.maintenance
                                && !self.entries.values().any(|j| j.bound == Some(**k))
                                && shortage
                                    .iter()
                                    .any(|d| r.charged.get(d).copied().unwrap_or(0) > 0)
                        })
                        .min_by_key(|(j, r)| {
                            self.policy.eviction_key(&self.catalog.plans[**j], r.last)
                        })
                        .map(|(&k, _)| k);
                }
            }
            if trim.is_some() {
                action = trim;
                break;
            }
            if let Some(i) = possible_eviction {
                action = Some(Action::Unload { plan: i });
                break;
            }
        }
        let mut a = action?;
        if let Action::Step { plan, id, .. } = &a {
            if let Some(chunk) = self.entries.get_mut(id)?.pending_input.take() {
                a = Action::Input {
                    plan: *plan,
                    id: id.clone(),
                    chunk,
                };
            }
        }
        let r = self.residents.entry(a.plan()).or_insert_with(|| Resident {
            charged: self.catalog.plans[a.plan()].resident_mib.clone(),
            cache_debt: self.catalog.plans[a.plan()].cache_growth_mib.clone(),
            ..Resident::default()
        });
        match &a {
            Action::Batch { .. } => unreachable!(),
            Action::GrowCache { domain, mib, .. } => {
                // Publish the commitment before sending the grant to the worker.
                *r.charged.entry(domain.clone()).or_default() += mib;
                r.first_ack = None;
                r.maintenance = true;
            }
            Action::TrimMemory { .. } | Action::TrimWeights { .. } | Action::Unload { .. } => {
                r.maintenance = true
            }
            Action::Step { plan, id, .. }
            | Action::Input { plan, id, .. }
            | Action::Cancel { plan, id } => {
                let e = self.entries.get_mut(id)?;
                if let Some(reason) = growth_failure {
                    e.failure = Some(reason);
                }
                e.first_dispatch_ms
                    .get_or_insert_with(|| e.submitted.elapsed().as_secs_f64() * 1000.);
                r.workspace = if matches!(&a, Action::Cancel { .. }) {
                    Memory::new()
                } else {
                    e.workspace(&self.catalog.plans[*plan]).clone()
                };
                e.bound = Some(*plan);
                r.busy = Some(id.clone());
                r.dispatched_us = self.origin.elapsed().as_micros();
            }
        }
        Some(a)
    }
    pub fn coalesce(&mut self, action: Action) -> Action {
        let Action::Step {
            plan,
            id,
            start,
            cold,
        } = &action
        else {
            return action;
        };
        let first = &self.entries[id];
        let p = &self.catalog.plans[*plan];
        let resume = start.is_none();
        let limit = if resume {
            if first.batch_key.is_none() {
                return action;
            }
            p.step_batch_limit(&first.job.task)
        } else {
            p.batch.get(&first.job.task).copied().unwrap_or(1)
        };
        if limit < 2 {
            return action;
        }
        let mut peers: Vec<_> = self
            .entries
            .values()
            .filter(|e| {
                e.job.id != *id
                    && !e.cancelled
                    && e.job.priority == first.job.priority
                    && e.job.task == first.job.task
                    && if resume {
                        e.bound == Some(*plan)
                            && e.batch_key == first.batch_key
                            && !e.input_wait
                            && e.cache_wait.is_none()
                            && e.pending_input.is_none()
                    } else {
                        e.bound.is_none() && p.accepts(&e.job)
                    }
            })
            .collect();
        peers.sort_by_key(|e| e.ticket);
        let mut jobs = vec![first.job.clone()];
        let ledger = self.ledger();
        let free = self.available_for_grants();
        // next_action already reserved the first row and its workspace.
        let initial = &self.residents[plan].workspace;
        for peer in peers.into_iter().take(limit - 1) {
            let width = jobs.len() + 1;
            let mut extra = Memory::new();
            for (domain, mib) in p.batch_workspace(width) {
                extra.insert(
                    domain.clone(),
                    mib.saturating_sub(initial.get(domain).copied().unwrap_or(0)),
                );
            }
            if !resume {
                for (domain, mib) in &p.session_mib {
                    let value = extra.entry(domain.clone()).or_default();
                    *value = value.saturating_add(mib.saturating_mul(jobs.len() as u64));
                }
            }
            if !ledger.shortage(&[&extra]).is_empty()
                || extra.iter().any(|(domain, need)| {
                    free.get(domain).is_some_and(|available| need > available)
                })
            {
                break;
            }
            jobs.push(peer.job.clone());
        }
        if jobs.len() == 1 {
            return action;
        }
        self.residents.get_mut(plan).unwrap().workspace = p.batch_workspace(jobs.len()).clone();
        if !resume {
            for job in &jobs[1..] {
                let e = self.entries.get_mut(&job.id).unwrap();
                e.first_dispatch_ms = Some(e.submitted.elapsed().as_secs_f64() * 1000.);
                e.bound = Some(*plan);
            }
        }
        Action::Batch {
            plan: *plan,
            jobs,
            resume,
            cold: *cold,
        }
    }
    pub fn finish_batch(
        &mut self,
        action: &Action,
        items: Vec<Result<Progress, String>>,
        ms: f64,
    ) -> Vec<(String, Value)> {
        let Action::Batch {
            plan, jobs, cold, ..
        } = action
        else {
            return Vec::new();
        };
        let mut replies = Vec::new();
        for (job, item) in jobs.iter().zip(items) {
            self.residents.get_mut(plan).unwrap().busy = Some(job.id.clone());
            let step = Action::Step {
                plan: *plan,
                id: job.id.clone(),
                start: None,
                cold: *cold,
            };
            let (progress, error) = match item {
                Ok(p) => (p, None),
                Err(e) => (
                    Progress {
                        batch_key: None,
                        work: None,
                        input_boundary: None,
                        next_phase: None,
                        phase: "rejected".into(),
                        tokens: 0,
                        telemetry: Value::Null,
                        output: Some(Value::Null),
                    },
                    Some(e),
                ),
            };
            if let Some((id, mut answer)) = self.complete(&step, progress, ms) {
                if let Some(e) = error {
                    if answer.get("error").is_none() {
                        answer = json!({"error":e})
                    }
                }
                replies.push((id, answer));
            }
        }
        replies
    }
    pub fn loaded(&mut self, index: usize, ms: f64) {
        self.lifecycle.entry(index).or_insert_with(|| json!({}))["last_load_ms"] = json!(ms);
    }
    pub fn complete(&mut self, a: &Action, progress: Progress, ms: f64) -> Option<(String, Value)> {
        let plan = a.plan();
        self.tick += 1;
        if let Action::GrowCache { domain, mib, .. } = a {
            let r = self.residents.get_mut(&plan)?;
            *r.cache_debt.get_mut(domain)? -= mib;
            r.first_ack = Some(Instant::now());
            r.maintenance = false;
            self.lifecycle.entry(plan).or_insert_with(|| json!({}))["last_cache_grant"] = json!({"domain":domain,"granted_mib":mib,"remaining_debt_mib":r.cache_debt[domain],"ms":ms});
            return None;
        }
        if let Action::TrimMemory { domain, .. } | Action::TrimWeights { domain, .. } = a {
            let r = self.residents.get_mut(&plan)?;
            let confirmed = progress.telemetry["released_mib"]
                .as_u64()
                .unwrap_or(0)
                .min(r.reclaimable.get(domain).copied().unwrap_or(0));
            let charge = r.charged.get_mut(domain)?;
            *charge = charge.saturating_sub(confirmed);
            if matches!(a, Action::TrimMemory { .. }) {
                let pages = progress.telemetry["page_released_mib"]
                    .as_u64()
                    .unwrap_or(0);
                *r.cache_debt.entry(domain.clone()).or_default() += pages.min(confirmed);
            }
            r.reclaimable.remove(domain);
            r.maintenance = false;
            let label = if r.trim_memory {
                "last_memory_trim"
            } else {
                "last_weight_trim"
            };
            self.lifecycle.entry(plan).or_insert_with(|| json!({}))[label] = json!({"domain":domain,"ms":ms,"confirmed_mib":confirmed,"remaining_mib":charge,"report":progress.telemetry});
            return None;
        }
        if let Action::Unload { .. } = a {
            self.lifecycle.entry(plan).or_insert_with(|| json!({}))["last_unload"] =
                json!({"ms":ms,"released_reservation_mib":self.residents.get(&plan)?.charged});
            self.residents.remove(&plan);
            return None;
        }
        let resident = self.residents.get_mut(&plan)?;
        let id = resident.busy.take()?;
        resident.last = self.tick;
        let total = progress.telemetry["reclaimable_mib"].as_object();
        if let Some(values) =
            total.or_else(|| progress.telemetry["reclaimable_weight_mib"].as_object())
        {
            resident.trim_memory = total.is_some();
            resident.reclaimable = values
                .iter()
                .filter_map(|(domain, size)| {
                    Some((
                        domain.clone(),
                        size.as_u64()?.min(*resident.charged.get(domain)?),
                    ))
                })
                .collect();
        }
        resident.first_ack.get_or_insert_with(Instant::now);
        if matches!(a, Action::Step { cold: false, .. })
            && !matches!(
                progress.phase.as_str(),
                "rejected" | "cache_wait" | "split_batch"
            )
        {
            let previous = self.measured.entry(plan).or_insert(ms);
            *previous = 0.8 * *previous + 0.2 * ms;
        }
        let e = self.entries.get_mut(&id)?;
        e.first_ack.get_or_insert_with(Instant::now);
        e.cache_wait = progress.telemetry["cache_wait_domain"]
            .as_str()
            .and_then(|domain| {
                Some((
                    domain.to_owned(),
                    progress.telemetry["cache_debt_target_mib"].as_u64()?,
                ))
            });
        e.next_phase = progress.next_phase;
        e.working_ms += ms;
        e.batch_key = progress.batch_key.or_else(|| {
            (self.catalog.plans[plan].decode_batch > 1
                && progress.telemetry["decode_batch_ready"] == true)
                .then(|| "legacy_decode".into())
        });
        self.sequence += 1;
        e.ticket = self.sequence;
        e.since = self.tick;
        if e.job.trace {
            e.history.push(
                json!({"turn":self.tick,"phase":progress.phase,"tokens":progress.tokens,"work":progress.work,"ms":ms,"resources":progress.telemetry,"reserved_work_mib":resident.workspace,"dispatch_us":resident.dispatched_us,"finish_us":self.origin.elapsed().as_micros()}),
            );
        }
        let released = matches!(a, Action::Cancel { .. }) || progress.output.is_some();
        if let Some(boundary) = progress
            .input_boundary
            .filter(|_| !released && !e.cancelled)
        {
            e.input_wait = true;
            e.batch_key = None;
            return Some((
                id,
                json!({"await_input":true,"next_sequence":e.next_input,
                                    "partial":boundary.update}),
            ));
        }
        if released {
            let e = self.entries.remove(&id)?;
            // A sibling may now fit the existing pool without borrowing more memory.
            for peer in self.entries.values_mut().filter(|e| e.bound == Some(plan)) {
                peer.cache_wait = None;
            }
            let result = if e
                .job
                .deadline_ms
                .is_some_and(|ms| e.submitted.elapsed().as_millis() >= u128::from(ms))
            {
                json!({"error":"deadline exceeded"})
            } else if let Some(reason) = e.failure {
                json!({"error":reason})
            } else if e.cancelled {
                json!({"error":"cancelled"})
            } else {
                json!({"ok":progress.output,
                "plan":self.catalog.plans[plan].id,"elapsed_ms":e.submitted.elapsed().as_secs_f64()*1000.0,
                "first_dispatch_ms":e.first_dispatch_ms,"work_ms":e.working_ms,"trace":e.history})
            };
            let mut result = result;
            if e.job.trace {
                let history = self
                    .lifecycle
                    .iter()
                    .map(|(i, v)| (self.catalog.plans[*i].id.clone(), v.clone()))
                    .collect::<BTreeMap<_, _>>();
                result["instance_lifecycle"] = json!(history);
            }
            return Some((id, result));
        }
        None
    }
    /// Called only after the instance process exits and its resources are released.
    pub fn lost(&mut self, plan: usize) -> Vec<String> {
        self.residents.remove(&plan);
        let ids: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, e)| e.bound == Some(plan))
            .map(|(id, _)| id.clone())
            .collect();
        for id in &ids {
            self.entries.remove(id);
        }
        ids
    }
    pub fn idle(&self) -> bool {
        self.entries.is_empty()
    }
}
