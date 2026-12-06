mod admission;
mod observation;
pub use observation::AdmissionObservation;
mod artifacts;
mod batching;
mod deadlines;
mod turn_routes;
mod reclaim;
mod reservation;
mod routing;
pub use contracts::{RequestFailure, StepBudget};
pub use deadlines::StreamDeadline;
mod grant_samples;
mod headroom;
mod health;
mod inputs;
mod parking;
mod prewarm;
pub use parking::{Park, Restore};
mod relocation;
pub use relocation::PressureMove;
mod resources;
mod restart;
mod staging;
mod stream_checkpoint;
use crate::{
    ledger::Ledger,
    policy::Policy,
    timing::{Point, Stage, Timings},
};
use anyhow::{bail, ensure, Result};
use contracts::{
    Catalog, InputChunk, Memory, Plan, Progress, ReleaseAvailability, Request, StepBatchGroup, ABI,
};
pub use inputs::StreamLoss;
use serde_json::{json, Value};
use staging::StagingLoad;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::Arc,
    time::Instant,
};
pub use stream_checkpoint::{BoundaryCapture, BoundaryWork, SavedBoundary, SavedPosition};

type QueueRank = (bool, bool, std::cmp::Reverse<i64>);

#[derive(PartialEq, Eq)]
enum RowResult {
    Advanced,
    Failed,
    Unopened,
}

struct ObjectDemand {
    domain: String,
    object: String,
    setup_ms: Option<f64>,
}

#[derive(PartialEq, Eq)]
enum PlanExclusion {
    PreparationFailed,
    InputMismatch,
}

struct Entry {
    job: Arc<Request>,
    route_wait: Option<deadlines::RouteWait>,
    since: u64,
    ticket: u64,
    bound: Option<usize>,
    first_ack: Option<Instant>,
    checkpoint_staging_bytes: Option<u64>,
    next_work_mib: Option<Memory>,
    session_backing: BTreeMap<String, headroom::SessionBacking>,
    cancelled: bool,
    in_step: bool,
    risk_reported: bool,
    failure: Option<String>,
    batch_group: Option<StepBatchGroup>,
    input_wait: bool,
    next_input: u64,
    last_boundary_next_sequence: Option<u64>,
    protection: Option<Box<stream_checkpoint::Protection>>,
    pending_input: Option<InputChunk>,
    input_accepted_at: Option<Instant>,
    input_target_ms: Option<std::num::NonZeroU64>,
    input_slice_start_ms: f64,
    cache_wait: Option<(String, u64)>,
    optional_cache_growth: Option<(String, u64)>,
    wanted_object: Option<ObjectDemand>,
    next_phase: Option<String>,
    remaining_steps: Option<std::num::NonZeroU64>,
    submitted: Instant,
    first_dispatch_ms: Option<f64>,
    working_ms: f64,
    history: Vec<Value>,
    refused_moves: BTreeSet<(usize, usize)>,
    parked: Option<parking::Parked>,
    refused_parks: BTreeSet<usize>,
    excluded_plans: BTreeMap<usize, PlanExclusion>,
    open_blockers: BTreeSet<usize>,
}
impl Entry {
    fn can_restore_input(&self, index: usize, plan: &Plan) -> bool {
        self.excluded_plans.get(&index) != Some(&PlanExclusion::InputMismatch)
            && plan.accepts(&self.job)
    }

    fn stage(&self, opening: bool) -> Stage {
        let point = if opening {
            Point::Open
        } else if let Some(group) = &self.batch_group {
            Point::Compatible(group.clone())
        } else {
            Point::Phase(self.next_phase.clone())
        };
        Stage {
            task: self.job.task.clone(),
            point,
        }
    }
    fn input_stage(&self, chunk: &InputChunk) -> Stage {
        Stage {
            task: self.job.task.clone(),
            point: Point::Input {
                end: chunk.end,
                phase: self.next_phase.clone(),
            },
        }
    }
    fn remaining_ms(&self, now: Instant) -> Option<f64> {
        self.job.deadline_ms.map(|ms| {
            (ms as f64 - now.duration_since(self.submitted).as_secs_f64() * 1000.).max(0.)
        })
    }

    fn workspace<'a>(&'a self, plan: &'a Plan) -> &'a Memory {
        // Admit one row first. Coalescing rechecks the full multi-row bound against every domain.
        if self.bound.is_none() && self.parked.is_none() {
            return plan.opening_workspace(&self.job);
        }
        if self.bound.is_some() {
            if let Some(work) = &self.next_work_mib {
                return work;
            }
        }
        let single = plan.batch_workspace(1);
        self.next_phase
            .as_ref()
            .and_then(|phase| plan.phase_work_mib.get(phase))
            .filter(|m| {
                m.iter()
                    .all(|(d, size)| single.get(d).is_some_and(|limit| size <= limit))
            })
            .unwrap_or(single)
    }
}

#[derive(Default)]
struct GrowthCharge {
    mib: u64,
    last_ack: Option<Instant>,
}

const MIB: u64 = 1 << 20;

struct AllocationGeneration {
    id: u64,
    since: Instant,
}

struct ResidentPool {
    quota: u64,
    allocated: u64,
    sampled_allocated: u64,
    generation: Option<AllocationGeneration>,
    last_sample: Option<Instant>,
    revocable_mib: u64,
    acknowledged: Instant,
}

impl ResidentPool {
    fn forget_backing(&mut self) {
        self.allocated = 0;
        self.sampled_allocated = 0;
        self.revocable_mib = 0;
        self.generation = None;
        self.last_sample = None;
    }

    fn confirm(&mut self, bytes: u64, generation: Option<u64>, now: Instant) {
        let previous = self.generation.as_ref().map(|g| g.id);
        if generation != previous || (previous.is_some() && bytes != self.allocated) {
            self.generation = generation.map(|id| AllocationGeneration { id, since: now });
            self.sampled_allocated = 0;
        }
        self.allocated = bytes;
        self.sampled_allocated = self.sampled_allocated.min(bytes);
        // The probe already returned. The receipt now confirms continuous backing
        // from before that probe started through the end of the model operation.
        if self.last_sample.is_some_and(|at| self.covers_probe(at)) {
            self.sampled_allocated = bytes;
        }
    }

    fn covers_probe(&self, start: Instant) -> bool {
        self.generation.as_ref().is_some_and(|g| g.since < start)
    }
}

#[derive(Default)]
struct Resident {
    load_confirmed: bool,
    load_report: Value,
    warmup_report: Value,
    prewarming: bool,
    dispatched_us: u128,
    dispatch_width: usize,
    resident_widths: BTreeMap<usize, Memory>,
    estimate_ms: Option<f64>,
    stage: Option<Stage>,
    batch_window_ms: Option<f64>,
    tier_decision: Option<Value>,
    first_ack: Option<Instant>,
    busy: Option<String>,
    maintenance: bool,
    parking: bool,
    staging_peak: usize,
    charged: Memory,
    reclaimable: Memory,
    reclaim_reload_ms_per_mib: BTreeMap<String, f64>,
    physical_release: Memory,
    pending_revocation: Option<(String, u64)>,
    recent_growth: BTreeMap<String, GrowthCharge>,
    pools: BTreeMap<String, ResidentPool>,
    shared_session_bytes: Memory,
    trim_memory: bool,
    cache_debt: Memory,
    next_open_objects: BTreeMap<String, ObjectDemand>,
    object_loans: BTreeMap<String, BTreeMap<String, u64>>,
    // Grants whose worker has yet to report an inclusive pool quota and its backing.
    unreported_objects: BTreeMap<String, BTreeMap<String, u64>>,
    workspace: Memory,
    last: u64,
}

impl Resident {
    fn active_workspace(&self) -> Option<&Memory> {
        (self.busy.is_some() || self.prewarming || self.parking).then_some(&self.workspace)
    }

    fn record_reclaimable(&mut self, domain: &str, amount: &Value, rates: &Value) {
        if let Some(mib) = amount
            .as_u64()
            .zip(self.charged.get(domain))
            .map(|(n, &cap)| n.min(cap))
        {
            self.reclaimable.insert(domain.to_owned(), mib);
            if let Some(rate) = rates[domain].as_f64().filter(|v| v.is_finite() && *v >= 0.) {
                self.reclaim_reload_ms_per_mib
                    .insert(domain.to_owned(), rate);
            }
        }
    }

    fn trim_action(&self, plan: usize, domain: &str, mib: u64, keep_page_quota: bool) -> Action {
        if self.trim_memory {
            Action::TrimMemory {
                plan,
                domain: domain.to_owned(),
                mib,
                keep_page_quota,
            }
        } else {
            Action::TrimWeights {
                plan,
                domain: domain.to_owned(),
                mib,
            }
        }
    }

    fn report_pools(&mut self, report: &Value) {
        if let Some(shared) = report["shared_session_bytes"].as_object() {
            self.shared_session_bytes = shared
                .iter()
                .filter_map(|(domain, amount)| Some((domain.clone(), amount.as_u64()?)))
                .collect();
        }
        let now = Instant::now();
        let rows = &report["resident_pool_bytes"];
        for (domain, pool) in &mut self.pools {
            pool.acknowledged = now;
            if pool.generation.is_some() && rows.get(domain).is_none() {
                pool.forget_backing();
            }
        }
        let Some(domains) = rows.as_object() else {
            return;
        };
        for (domain, pool) in domains {
            let bounds = pool["quota"].as_u64().zip(pool["allocated"].as_u64());
            let Some((quota, allocated)) = bounds.filter(|(quota, allocated)| {
                allocated <= quota
                    && self
                        .charged
                        .get(domain)
                        .is_some_and(|limit| quota.div_ceil(MIB) <= *limit)
            }) else {
                if let Some(state) = self
                    .pools
                    .get_mut(domain)
                    .filter(|p| p.generation.is_some())
                {
                    state.forget_backing();
                }
                continue;
            };
            self.unreported_objects.remove(domain);
            let state = self.pools.entry(domain.clone()).or_insert(ResidentPool {
                quota,
                allocated,
                sampled_allocated: 0,
                generation: None,
                last_sample: None,
                revocable_mib: 0,
                acknowledged: now,
            });
            state.quota = quota;
            state.confirm(allocated, pool["allocation_generation"].as_u64(), now);
            state.revocable_mib = pool["revocable_mib"]
                .as_u64()
                .unwrap_or(0)
                .min((quota - allocated) / MIB);
        }
    }

    fn forget_pool_backing(&mut self) {
        self.shared_session_bytes.clear();
        for pool in self.pools.values_mut() {
            pool.forget_backing();
        }
    }

    fn release_unreported_object(&mut self, domain: &str, object: &str, mib: u64) {
        if let Some(objects) = self.unreported_objects.get_mut(domain) {
            if let Some(held) = objects.get_mut(object) {
                *held = held.saturating_sub(mib);
                if *held == 0 {
                    objects.remove(object);
                }
            }
            if objects.is_empty() {
                self.unreported_objects.remove(domain);
            }
        }
    }

    fn record_object_loans(&mut self, domain: &str, objects: &Value, mut available: u64) -> bool {
        let before = available;
        if let Some(objects) = objects.as_object() {
            for (object, amount) in objects {
                if let Some(n) = amount.as_u64().filter(|n| *n > 0 && *n <= available) {
                    *self
                        .object_loans
                        .entry(domain.to_owned())
                        .or_default()
                        .entry(object.clone())
                        .or_default() += n;
                    self.release_unreported_object(domain, object, n);
                    available -= n;
                }
            }
        }
        available != before
    }

    fn reserve_object(&mut self, domain: &str, object: &str, mib: u64) {
        if self.pools.contains_key(domain) {
            self.reserve_growth(domain, mib);
        } else {
            *self.charged.entry(domain.to_owned()).or_default() += mib;
            *self
                .unreported_objects
                .entry(domain.to_owned())
                .or_default()
                .entry(object.to_owned())
                .or_default() += mib;
        }
    }

    fn release_widths(&mut self, domain: &str, widths: &Value, mut available: u64) -> u64 {
        let Some(widths) = widths.as_array() else {
            return available;
        };
        for width in widths.iter().filter_map(Value::as_u64).map(|w| w as usize) {
            let Some(held) = self.resident_widths.get_mut(&width) else {
                continue;
            };
            let Some(&mib) = held.get(domain).filter(|m| **m <= available) else {
                continue;
            };
            held.remove(domain);
            if held.is_empty() {
                self.resident_widths.remove(&width);
            }
            self.release_unreported_object(domain, &format!("batch-width-{width}"), mib);
            available -= mib;
        }
        available
    }

    fn reserve_growth(&mut self, domain: &str, mib: u64) {
        *self.charged.entry(domain.to_owned()).or_default() += mib;
        if let Some(pool) = self.pools.get_mut(domain) {
            pool.quota = pool.quota.saturating_add(mib.saturating_mul(MIB));
        }
        let growth = self.recent_growth.entry(domain.to_owned()).or_default();
        growth.mib = growth.mib.saturating_add(mib);
        growth.last_ack = None;
    }

    fn pool_stable(&self) -> bool {
        self.busy.is_none() && !self.maintenance && !self.prewarming
    }

    fn observe_pool_and_growth(&mut self, domain: &str, sampled: Option<Instant>) {
        let stable = self.pool_stable();
        if let Some(pool) = self.pools.get_mut(domain) {
            // A probe overlapping an operation can observe a transient dip in backing.
            pool.last_sample = sampled;
            pool.sampled_allocated = if stable
                && sampled
                    .is_some_and(|start| pool.acknowledged < start || pool.covers_probe(start))
            {
                pool.allocated
            } else {
                0
            };
        }
        if self
            .recent_growth
            .get(domain)
            .and_then(|g| g.last_ack)
            .zip(sampled)
            .is_some_and(|(ack, start)| ack < start)
        {
            self.recent_growth.remove(domain);
        }
    }

    fn new(plan: &Plan) -> Self {
        Self {
            charged: plan.resident_mib.clone(),
            cache_debt: plan.cache_growth_mib.clone(),
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug)]
pub enum Action {
    Prepare {
        plan: usize,
    },
    Park(Park),
    Restore(Restore),
    Consolidate(PressureMove),
    Prewarm {
        plan: usize,
    },
    Batch {
        plan: usize,
        jobs: Vec<Arc<Request>>,
        resident_grant: Memory,
        resume: bool,
        cold: bool,
    },
    Step {
        plan: usize,
        id: String,
        start: Option<Arc<Request>>,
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
    RevokePool {
        plan: usize,
        domain: String,
        mib: u64,
    },
    RenewAndStep {
        start: Option<Arc<Request>>,
        plan: usize,
        id: String,
        domain: String,
        object: String,
        mib: u64,
    },
    GrowAndStep {
        plan: usize,
        id: String,
        domain: String,
        mib: u64,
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
            Self::Consolidate(m) => m.source,
            Self::Park(p) => p.plan,
            Self::Restore(r) => r.plan,
            Self::Prepare { plan }
            | Self::Prewarm { plan }
            | Self::Batch { plan, .. }
            | Self::Step { plan, .. }
            | Self::Input { plan, .. }
            | Self::Cancel { plan, .. }
            | Self::RevokePool { plan, .. }
            | Self::GrowAndStep { plan, .. }
            | Self::RenewAndStep { plan, .. }
            | Self::GrowCache { plan, .. }
            | Self::TrimMemory { plan, .. }
            | Self::TrimWeights { plan, .. }
            | Self::Unload { plan } => *plan,
        }
    }
}

pub struct Dispatcher {
    pub catalog: Catalog,
    plan_ids: routing::PlanIds,
    policy: Box<dyn Policy>,
    entries: BTreeMap<String, Entry>,
    stream_receipts: inputs::StreamReceipts,
    pending_stop: BTreeSet<usize>,
    pending_warm: VecDeque<prewarm::PendingStart>,
    start_waits: BTreeMap<usize, prewarm::StartWait>,
    prepared: BTreeSet<usize>,
    preparing: BTreeMap<usize, Instant>,
    availability: BTreeMap<usize, ReleaseAvailability>,
    failures: BTreeMap<usize, restart::Failure>,
    residents: BTreeMap<usize, Resident>,
    invalidated: BTreeMap<usize, String>,
    queue_probe_state: BTreeMap<String, health::ProbeState>,
    relocations: BTreeMap<String, relocation::Reservation>,
    tick: u64,
    sequence: u64,
    origin: Instant,
    measured: BTreeMap<usize, Timings>,
    transfer_times: BTreeMap<(usize, usize, StagingLoad), Timings>,
    restore_times: BTreeMap<(usize, StagingLoad), Timings>,
    lifecycle: BTreeMap<usize, Value>,
    pub headroom: Memory,
    probe_started: Instant,
    domain_probes: BTreeMap<String, headroom::DomainProbe>,
    released_at: BTreeMap<String, Instant>,
    memory_refreshes: BTreeMap<String, Instant>,
    recent_drops: BTreeMap<String, VecDeque<(Instant, u64)>>,
}

impl Dispatcher {
    pub fn new(mut catalog: Catalog, policy: Box<dyn Policy>) -> Result<Self> {
        ensure!(catalog.version == ABI, "incompatible catalog");
        for (owner, probe) in &catalog.compute_probes {
            for key in &probe.queues {
                ensure!(
                    catalog
                        .compute_devices
                        .get(key)
                        .is_some_and(|q| q.ready && &q.provider == owner),
                    "compute probe {owner} cannot monitor queue {key}"
                );
            }
        }
        let plan_ids = routing::PlanIds::new(&catalog.plans)?;
        for p in &catalog.plans {
            ensure!(
                catalog.plugins.contains_key(&p.plugin),
                "missing plugin {}",
                p.plugin
            );
            p.validate_resources(&catalog)?;
        }
        catalog.plans = catalog
            .plans
            .into_iter()
            .map(Plan::for_accounting)
            .collect();
        if catalog.max_pending_requests.is_none()
            && catalog.plans.iter().any(|p| p.fixed_memory.is_some())
        {
            catalog.max_pending_requests = std::num::NonZeroUsize::new(128);
        }
        let mut pending_warm: VecDeque<prewarm::PendingStart> = VecDeque::new();
        for id in &catalog.prewarm {
            let index = plan_ids
                .find(&catalog.plans, id)
                .ok_or_else(|| anyhow::anyhow!("unknown prewarm plan {id}"))?;
            if !pending_warm.iter().any(|p| p.plan == index) {
                pending_warm.push_back(prewarm::PendingStart {
                    plan: index,
                    explicit: false,
                });
            }
        }
        Ok(Self {
            pending_stop: BTreeSet::new(),
            pending_warm,
            start_waits: BTreeMap::new(),
            prepared: BTreeSet::new(),
            preparing: BTreeMap::new(),
            availability: BTreeMap::new(),
            failures: BTreeMap::new(),
            catalog,
            plan_ids,
            policy,
            entries: BTreeMap::new(),
            stream_receipts: Default::default(),
            residents: BTreeMap::new(),
            invalidated: BTreeMap::new(),
            queue_probe_state: BTreeMap::new(),
            relocations: BTreeMap::new(),
            tick: 0,
            sequence: 0,
            origin: Instant::now(),
            measured: BTreeMap::new(),
            transfer_times: BTreeMap::new(),
            restore_times: BTreeMap::new(),
            lifecycle: BTreeMap::new(),
            headroom: Default::default(),
            probe_started: Instant::now(),
            domain_probes: BTreeMap::new(),
            released_at: BTreeMap::new(),
            memory_refreshes: BTreeMap::new(),
            recent_drops: BTreeMap::new(),
        })
    }
    fn free_session_slots(&self, plan: usize) -> usize {
        let Some(limit) = self.catalog.plans[plan].max_sessions else {
            return usize::MAX;
        };
        let active = self
            .entries
            .values()
            .filter(|entry| entry.bound == Some(plan))
            .count();
        let incoming = self
            .relocations
            .values()
            .filter(|grant| grant.target == plan)
            .count();
        limit.get().saturating_sub(active + incoming)
    }

    fn last_load_ms(&self, plan: usize) -> Option<f64> {
        self.lifecycle.get(&plan)?.get("last_load_ms")?.as_f64()
    }
    fn retirement_key(&self, plan: usize, last: u64) -> (u64, u64) {
        self.policy
            .retirement_key(&self.catalog.plans[plan], last, self.last_load_ms(plan))
    }
    pub fn add(&mut self, job: Request) -> Result<()> {
        ensure!(
            !self.entries.contains_key(&job.id),
            "duplicate live request {}",
            job.id
        );
        self.check_routes(&job, &BTreeMap::new())?;
        if let Some(cap) = self.catalog.max_pending_requests {
            ensure!(
                self.entries.values().filter(|e| e.bound.is_none()).count() < cap.get(),
                "pending request queue full (limit {cap})"
            );
        }
        self.stream_receipts.take(&job.id);
        self.sequence += 1;
        self.entries.insert(
            job.id.clone(),
            Entry {
                protection: job.stream_checkpoint_bytes.map(|_| Box::default()),
                job: Arc::new(job),
                route_wait: None,
                since: self.tick,
                ticket: self.sequence,
                bound: None,
                first_ack: None,
                checkpoint_staging_bytes: None,
                next_work_mib: None,
                session_backing: BTreeMap::new(),
                cancelled: false,
                in_step: false,
                risk_reported: false,
                failure: None,
                batch_group: None,
                input_wait: false,
                next_input: 0,
                last_boundary_next_sequence: None,
                pending_input: None,
                input_accepted_at: None,
                input_target_ms: None,
                input_slice_start_ms: 0.,
                cache_wait: None,
                optional_cache_growth: None,
                wanted_object: None,
                next_phase: None,
                remaining_steps: None,
                submitted: Instant::now(),
                first_dispatch_ms: None,
                working_ms: 0.0,
                history: Vec::new(),
                refused_moves: BTreeSet::new(),
                parked: None,
                refused_parks: BTreeSet::new(),
                excluded_plans: BTreeMap::new(),
                open_blockers: BTreeSet::new(),
            },
        );
        Ok(())
    }
    /// A bound request remains charged until its instance acknowledges cancellation.
    pub fn cancel(&mut self, id: &str) -> Result<bool> {
        self.cancel_with_yield(id, |_| {})
    }

    pub fn cancel_with_yield(&mut self, id: &str, notify: impl FnOnce(usize)) -> Result<bool> {
        let Some(e) = self.entries.get_mut(id) else {
            bail!("unknown live request {id}")
        };
        if e.bound.is_none() {
            self.entries.remove(id);
            return Ok(true);
        }
        e.cancel_at_boundary(notify);
        Ok(false)
    }
    fn wake_peer_waiters(&mut self, plan: usize) {
        for entry in self.entries.values_mut() {
            entry.open_blockers.remove(&plan);
            if entry.bound == Some(plan) {
                entry.cache_wait = None;
            }
        }
    }

    fn has_session_owner(&self, id: &str, owner: &str, plan: usize) -> bool {
        id != owner
            && self
                .entries
                .get(owner)
                .is_some_and(|e| e.bound == Some(plan))
    }

    pub fn pending_tier(&self, a: &Action) -> Option<String> {
        let plan = &self.catalog.plans[a.plan()];
        let tier = match a {
            Action::Step {
                start: Some(job), ..
            } => plan.execution_tier(1, std::iter::once(job.as_ref())),
            Action::Batch {
                jobs,
                resume: false,
                resident_grant,
                ..
            } if resident_grant.is_empty() => {
                plan.execution_tier(jobs.len(), jobs.iter().map(AsRef::as_ref))
            }
            _ => None,
        }?;
        if tier.probe_error.is_some() {
            return None;
        }
        if let Some(measured) = &tier.observed {
            let declared = plan.batch_workspace(tier.width);
            let oversized = measured
                .workspace
                .iter()
                .any(|(domain, mib)| *mib > declared.get(domain).copied().unwrap_or(0));
            // The first forward may materialize retained tensors. Recheck once on ordinary
            // traffic, still reserving the complete prior peak for the measurement itself.
            let untimed = match a {
                Action::Step {
                    start: Some(job), ..
                } => job.deadline_ms.is_none(),
                Action::Batch { jobs, .. } => jobs.iter().all(|j| j.deadline_ms.is_none()),
                _ => false,
            };
            if tier.warm_rechecked
                || !untimed
                || !oversized
                || measured.after_mib <= measured.before_mib
            {
                return None;
            }
        }
        Some(tier.id.clone())
    }

    pub fn observe_tier(
        &mut self,
        i: usize,
        id: &str,
        sample: Result<contracts::TierObservation, String>,
    ) {
        let resident = self.residents.get(&i);
        if let Some(t) = self.catalog.plans[i]
            .execution_tiers
            .iter_mut()
            .find(|t| t.id == id)
        {
            let observation = match sample {
                Ok(observation) => observation,
                Err(error) => {
                    t.probe_error = Some(error);
                    return;
                }
            };
            if let Some(prior) = &t.observed {
                t.warm_rechecked = true;
                let retained = observation.before_mib.max(observation.after_mib);
                if prior.workspace.iter().any(|(domain, old)| {
                    observation
                        .workspace
                        .get(domain)
                        .is_some_and(|mib| mib < old)
                        && retained
                            > resident
                                .and_then(|r| r.charged.get(domain))
                                .copied()
                                .unwrap_or(0)
                }) {
                    // A smaller transient peak cannot replace storage outside the resident grant.
                    return;
                }
            }
            if let Some(decision) = self
                .residents
                .get_mut(&i)
                .and_then(|r| r.tier_decision.as_mut())
            {
                decision["observation"] = json!(&observation);
            }
            t.observed = Some(observation);
        }
    }

    fn observe_warm_tier(&mut self, plan: usize, elapsed_ms: f64) {
        let Some(decision) = &self.residents[&plan].tier_decision else {
            return;
        };
        if decision["source"] != "measured" {
            return;
        }
        let tier = self.catalog.plans[plan]
            .execution_tiers
            .iter_mut()
            .find(|t| Some(t.id.as_str()) == decision["id"].as_str());
        if let Some(sample) = tier.and_then(|t| t.observed.as_mut()) {
            sample.warm_ms = Some(
                sample
                    .warm_ms
                    .map_or(elapsed_ms, |previous| previous * 0.8 + elapsed_ms * 0.2),
            );
        }
    }

    pub fn loaded(&mut self, index: usize, ms: f64, report: Value) {
        let resident = self.residents.get_mut(&index).unwrap();
        resident.report_pools(&report);
        resident.load_report = report;
        resident.load_confirmed = true;
        self.lifecycle.entry(index).or_insert_with(|| json!({}))["last_load_ms"] = json!(ms);
    }
    fn advanced(p: &Progress) -> bool {
        p.output.is_some()
            || p.tokens > 0
            || p.work.is_some()
            || p.input_boundary.is_some()
            || p.next_phase.is_some()
            || p.batch_key.is_some()
    }
    /// The worker declined during open, before it installed session state or executed a step.
    pub fn open_declined(
        &mut self,
        a: &Action,
        reason: String,
        ms: f64,
    ) -> Option<(String, Value)> {
        self.settle_open(a, None, reason, ms)
    }

    pub fn open_busy(
        &mut self,
        a: &Action,
        owner: String,
        reason: String,
        ms: f64,
    ) -> Option<(String, Value)> {
        if let Action::Restore(task) = a {
            if !self.has_session_owner(&task.id, &owner, task.plan) {
                return self.rejected(a, reason, ms);
            }
            self.restore_busy(task, owner, reason, ms);
            return None;
        }
        self.settle_open(a, Some(owner), reason, ms)
    }

    fn settle_open(
        &mut self,
        a: &Action,
        owner: Option<String>,
        reason: String,
        ms: f64,
    ) -> Option<(String, Value)> {
        let (Action::Step {
            id, start: Some(_), ..
        }
        | Action::RenewAndStep {
            id, start: Some(_), ..
        }) = a
        else {
            return self.rejected(a, reason, ms);
        };
        let plan = a.plan();
        let (phase, error_kind, telemetry) = if let Some(peer) = owner {
            if !self.has_session_owner(id, &peer, plan) {
                return self.rejected(
                    a,
                    format!("worker named no live peer for admission: {peer}"),
                    ms,
                );
            }
            self.entries.get_mut(id)?.open_blockers.insert(plan);
            (
                "open_wait",
                "session_busy",
                json!({"reason": reason, "owner": peer}),
            )
        } else {
            self.entries
                .get_mut(id)?
                .excluded_plans
                .insert(plan, PlanExclusion::InputMismatch);
            (
                "open_declined",
                "plan_input_mismatch",
                json!({"reason": reason}),
            )
        };
        let entry = &self.entries[id];
        let rank = (entry.ticket, entry.since);
        let retry = !entry.cancelled
            && entry.remaining_ms(Instant::now()) != Some(0.)
            && self.check_routes(&entry.job, &entry.excluded_plans).is_ok();
        let progress = Progress {
            phase: phase.into(),
            telemetry,
            tokens: 0,
            output: (!retry).then_some(Value::Null),
            work: None,
            next_phase: None,
            remaining_steps: None,
            batch_key: None,
            input_boundary: None,
        };
        self.tick += 1;
        // Account for a preceding grant, elapsed time, trace, and released workspace as usual.
        let result = self.complete_row(a, progress, ms, RowResult::Unopened);
        if retry {
            let entry = self.entries.get_mut(id)?;
            entry.bound = None;
            entry.first_ack = None;
            (entry.ticket, entry.since) = rank;
            return None;
        }
        let (id, mut reply) = result?;
        if let Some(fields) = reply.as_object_mut().filter(|row| row.contains_key("ok")) {
            fields.remove("ok");
            fields.insert("error".into(), json!(reason));
            fields.insert("error_kind".into(), json!(error_kind));
        }
        Some((id, reply))
    }

    pub fn rejected(&mut self, a: &Action, error: String, ms: f64) -> Option<(String, Value)> {
        self.request_failed(a, RequestFailure::InvalidRequest(error), ms)
    }
    pub fn request_failed(
        &mut self,
        a: &Action,
        error: RequestFailure,
        ms: f64,
    ) -> Option<(String, Value)> {
        self.tick += 1;
        self.reject_row(a, error, ms)
    }
    fn reject_row(
        &mut self,
        a: &Action,
        error: RequestFailure,
        ms: f64,
    ) -> Option<(String, Value)> {
        let mut failed_boundary = None;
        if let Action::Restore(restore) = a {
            self.residents.get_mut(&restore.plan)?.staging_peak = 0;
            if let Some(position) = &restore.boundary {
                failed_boundary = Some(StreamLoss {
                    plan: self.catalog.plans[restore.plan].id.clone(),
                    reason: format!("stream checkpoint restore failed: {error}"),
                    launch_domain: None,
                    last_boundary_next_sequence: Some(position.sequence),
                    unconfirmed_input_sequence: (position.sequence
                        < self.entries[&restore.id].next_input)
                        .then_some(position.sequence),
                });
            }
        }
        let p = Progress {
            remaining_steps: None,
            phase: "rejected".into(),
            tokens: 0,
            output: Some(Value::Null),
            work: None,
            next_phase: None,
            batch_key: None,
            input_boundary: None,
            telemetry: Value::Null,
        };
        let (id, mut answer) = self.complete_row(a, p, ms, RowResult::Failed)?;
        if answer.get("error").is_none() {
            answer = failed_boundary.map_or_else(
                || json!({"error": error.to_string(),"error_kind":error.kind()}),
                |loss| loss.response(),
            );
        }
        Some((id, answer))
    }
    pub fn complete(&mut self, a: &Action, progress: Progress, ms: f64) -> Option<(String, Value)> {
        if matches!(a, Action::Step { cold: false, .. } | Action::Input { .. })
            && Self::advanced(&progress)
        {
            let index = a.plan();
            if matches!(a, Action::Step { start: Some(_), .. }) && progress.output.is_some() {
                self.observe_warm_tier(index, ms);
            }
            if let Some(stage) = self.residents.get_mut(&index)?.stage.take() {
                self.measured
                    .entry(index)
                    .or_default()
                    .observe(stage, 1, ms);
            }
        }
        self.tick += 1;
        self.complete_row(a, progress, ms, RowResult::Advanced)
    }
    fn complete_row(
        &mut self,
        a: &Action,
        progress: Progress,
        ms: f64,
        outcome: RowResult,
    ) -> Option<(String, Value)> {
        let plan = a.plan();
        let resident = self.residents.get_mut(&plan)?;
        if let Action::RevokePool { domain, mib, .. } = a {
            resident.pending_revocation = None;
            let confirmed = resident.confirm_revocation(domain, *mib, &progress.telemetry);
            if confirmed > 0 {
                self.catalog.plans[plan].forget_tier_measurements();
            }
            resident.maintenance = false;
            self.lifecycle.entry(plan).or_insert_with(|| json!({}))["last_pool_revocation"] = json!({"domain":domain,"requested_mib":mib,"revoked_mib":confirmed,"ms":ms,
                       "report":progress.telemetry});
            return None;
        }
        if outcome == RowResult::Advanced {
            resident.report_pools(&progress.telemetry);
        } else if outcome == RowResult::Failed || matches!(a, Action::RenewAndStep { .. }) {
            resident.forget_pool_backing();
        }
        if let Action::RenewAndStep {
            domain,
            object,
            mib,
            ..
        } = a
        {
            self.catalog.plans[plan].forget_tier_measurements();
            // The actor checked the grant acknowledgement before it sent the step.
            let loans = resident.object_loans.get_mut(domain)?;
            loans.remove(object);
            if loans.is_empty() {
                resident.object_loans.remove(domain);
            }
            if let Some(growth) = resident.recent_growth.get_mut(domain) {
                growth.last_ack = Some(Instant::now());
            }
            self.lifecycle.entry(plan).or_insert_with(|| json!({}))["last_resident_grant"] =
                json!({"domain":domain,"object":object,"granted_mib":mib,"grant_and_step_ms":ms});
        }
        if let Action::GrowAndStep { domain, mib, .. } | Action::GrowCache { domain, mib, .. } = a {
            let r = self.residents.get_mut(&plan)?;
            *r.cache_debt.get_mut(domain)? -= mib;
            self.catalog.plans[plan].forget_tier_measurements();
            r.recent_growth.get_mut(domain)?.last_ack = Some(Instant::now());
            r.maintenance = false;
            let mut grant = json!({"domain":domain,"granted_mib":mib,"remaining_debt_mib":r.cache_debt[domain]});
            if matches!(a, Action::GrowCache { .. }) {
                grant["ms"] = json!(ms);
            } else {
                grant["grant_and_step_ms"] = json!(ms);
            }
            self.lifecycle.entry(plan).or_insert_with(|| json!({}))["last_cache_grant"] = grant;
            if matches!(a, Action::GrowCache { .. }) {
                return None;
            }
        }
        if let Action::TrimMemory { domain, mib, .. } | Action::TrimWeights { domain, mib, .. } = a
        {
            let r = self.residents.get_mut(&plan)?;
            let confirmed = progress.telemetry["released_mib"]
                .as_u64()
                .unwrap_or(0)
                .min(r.reclaimable.get(domain).copied().unwrap_or(0))
                .min(r.charged.get(domain).copied().unwrap_or(0));
            let charge = r.charged.get_mut(domain)?;
            *charge = charge.saturating_sub(confirmed);
            let remaining = *charge;
            let cache_mib = if matches!(a, Action::TrimMemory { .. }) {
                let cache_mib = progress.telemetry["cache_released_mib"]
                    .as_u64()
                    .or_else(|| progress.telemetry["page_released_mib"].as_u64())
                    .unwrap_or(0);
                let cache_mib = cache_mib.min(confirmed);
                *r.cache_debt.entry(domain.clone()).or_default() += cache_mib;
                cache_mib
            } else {
                0
            };
            let remaining_objects = r.release_widths(
                domain,
                &progress.telemetry["released_batch_widths"],
                confirmed - cache_mib,
            );
            if r.record_object_loans(
                domain,
                &progress.telemetry["released_objects_mib"],
                remaining_objects,
            ) {
                r.next_open_objects.clear();
                // Another session may still carry demand from before this release.
                for peer in self.entries.values_mut().filter(|e| e.bound == Some(plan)) {
                    peer.wanted_object = None;
                }
            }
            r.physical_release.clear();
            if confirmed > 0 {
                self.catalog.plans[plan].forget_tier_measurements();
                self.released_at.insert(domain.clone(), Instant::now());
            }
            r.reclaimable.remove(domain);
            r.maintenance = false;
            let label = if r.trim_memory {
                "last_memory_trim"
            } else {
                "last_weight_trim"
            };
            let mut receipt = json!({"domain":domain,"ms":ms,"requested_mib":mib,"confirmed_mib":confirmed,"remaining_mib":remaining,"report":progress.telemetry});
            if let Some(rate) = r.reclaim_reload_ms_per_mib.remove(domain) {
                receipt["estimated_reload_ms_per_mib"] = json!(rate);
            }
            // A receipt may refresh the offer without another inference on this instance.
            // A zero return invalidates the previous offer until a new step reports backing.
            let field = if r.trim_memory {
                "reclaimable_mib"
            } else {
                "reclaimable_weight_mib"
            };
            if let Some(offers) = progress.telemetry[field].as_object() {
                for (offered_domain, amount) in offers {
                    // A trim can create backing on another domain (for example a host replica).
                    if offered_domain != domain || confirmed > 0 {
                        r.record_reclaimable(
                            offered_domain,
                            amount,
                            &progress.telemetry["reclaim_reload_ms_per_mib"],
                        );
                    }
                }
            }
            self.lifecycle.entry(plan).or_insert_with(|| json!({}))[label] = receipt;
            return None;
        }
        if let Action::Unload { .. } = a {
            self.lifecycle.entry(plan).or_insert_with(|| json!({}))["last_unload"] =
                json!({"ms":ms,"released_reservation_mib":self.residents.get(&plan)?.charged});
            self.remove_resident(plan);
            return None;
        }
        let resident = self.residents.get_mut(&plan)?;
        let id = resident.busy.take()?;
        resident.last = self.tick;
        let total = progress.telemetry["reclaimable_mib"].as_object();
        if let Some(values) =
            total.or_else(|| progress.telemetry["reclaimable_weight_mib"].as_object())
        {
            resident.reclaim_reload_ms_per_mib.clear();
            resident.reclaimable.clear();
            resident.trim_memory = total.is_some();
            for (domain, amount) in values {
                resident.record_reclaimable(
                    domain,
                    amount,
                    &progress.telemetry["reclaim_reload_ms_per_mib"],
                );
            }
        }
        resident.first_ack.get_or_insert_with(Instant::now);
        let e = self.entries.get_mut(&id)?;
        e.in_step = false;
        if outcome == RowResult::Advanced {
            e.open_blockers.clear();
        }
        let now = Instant::now();
        e.first_ack.get_or_insert(now);
        let deadline_expired = e.remaining_ms(now) == Some(0.);
        e.cancelled |= deadline_expired;
        e.report_session_resources(&self.catalog.plans[plan], &progress.telemetry);
        e.cache_wait = progress.telemetry["cache_wait_domain"]
            .as_str()
            .and_then(|domain| {
                Some((
                    domain.to_owned(),
                    progress.telemetry["cache_debt_target_mib"].as_u64()?,
                ))
            });
        let hint = &progress.telemetry["optional_cache_growth"];
        e.optional_cache_growth = hint["domain"]
            .as_str()
            .zip(hint["debt_target_mib"].as_u64())
            .map(|(domain, target)| (domain.to_owned(), target));
        let hint = &progress.telemetry["optional_resident_object"];
        e.wanted_object =
            hint["domain"]
                .as_str()
                .zip(hint["object"].as_str())
                .map(|(domain, object)| ObjectDemand {
                    domain: domain.to_owned(),
                    object: object.to_owned(),
                    setup_ms: hint["setup_ms"].as_f64().filter(|v| *v >= 0.),
                });
        if progress.output.is_some() && outcome != RowResult::Unopened {
            if let Some(wanted) = e.wanted_object.take() {
                resident
                    .next_open_objects
                    .insert(e.job.task.clone(), wanted);
            } else {
                resident.next_open_objects.remove(&e.job.task);
            }
        }
        e.next_phase = progress.next_phase;
        e.remaining_steps = progress.remaining_steps.and_then(std::num::NonZeroU64::new);
        e.working_ms += ms;
        e.batch_group =
            self.catalog.plans[plan].step_batch_group(progress.batch_key, &progress.telemetry);
        self.sequence += 1;
        e.ticket = self.sequence;
        // Let short cooperative steps spend one configured service slice before
        // resetting the chunk's queue age. Other requests age on every turn.
        let retain_age = e.input_target_ms.is_some()
            && self.policy.schedules_deadlines()
            && self
                .catalog
                .step_slice_ms
                .is_some_and(|slice| e.working_ms - e.input_slice_start_ms < slice.get() as f64);
        if !retain_age {
            e.since = self.tick;
            e.input_slice_start_ms = e.working_ms;
        }
        if e.job.trace {
            let mut row = json!({"turn":self.tick,"plan":self.catalog.plans[plan].id,"compute":self.catalog.plans[plan].compute,"phase":progress.phase,"tokens":progress.tokens,"work":progress.work,"ms":ms,"reserved_work_mib":resident.workspace,"batch_width":resident.dispatch_width,"estimated_step_ms":resident.estimate_ms,"batch_window_ms":resident.batch_window_ms,"dispatch_us":resident.dispatched_us,"finish_us":self.origin.elapsed().as_micros()});
            // The scheduler has consumed its resource fields. The trace now owns the report.
            row["resources"] = progress.telemetry;
            if let Action::Input { chunk, .. } = a {
                row["input_sequence"] = json!(chunk.sequence);
                if let Some(target) = e.input_target_ms {
                    row["response_target_ms"] = json!(target);
                }
                if let Some(at) = e.input_accepted_at {
                    row["input_accepted_us"] = json!(at.duration_since(self.origin).as_micros());
                }
            }
            if let Some(decision) = &resident.tier_decision {
                row["execution_tier"] = decision.clone();
            }
            if let Some(wait) = e.route_wait.take() {
                row["route_wait"] = wait.report(
                    &self.catalog,
                    self.origin + std::time::Duration::from_micros(resident.dispatched_us as u64),
                );
            }
            e.history.push(row);
        }
        let released = matches!(a, Action::Cancel { .. }) || progress.output.is_some();
        if let Some(boundary) = progress
            .input_boundary
            .filter(|_| !released && !e.cancelled)
        {
            if let Some(protection) = &mut e.protection {
                protection.pending = Some(Arc::new(boundary.update));
                e.batch_group = None;
                return None;
            }
            return Some((id, e.input_boundary_reply(boundary.update)));
        }
        if released {
            let e = self.entries.remove(&id)?;
            // A sibling may now fit the existing pool without borrowing more memory.
            if outcome != RowResult::Unopened {
                self.wake_peer_waiters(plan);
            }
            let result = if deadline_expired {
                if e.input_wait {
                    self.stream_receipts
                        .remember(&id, e.stream_deadline(&self.catalog, now, false));
                }
                e.deadline_error(&self.catalog, now)
            } else if let Some(reason) = e.failure {
                json!({"error":reason})
            } else if e.cancelled {
                json!({"error":"cancelled","error_kind":"cancelled"})
            } else {
                let mut reply = json!({"plan":self.catalog.plans[plan].id,
                    "elapsed_ms":e.submitted.elapsed().as_secs_f64()*1000.0,
                    "first_dispatch_ms":e.first_dispatch_ms,"work_ms":e.working_ms});
                reply["ok"] = progress.output.unwrap_or(Value::Null);
                reply["trace"] = Value::Array(e.history);
                reply
            };
            if outcome == RowResult::Advanced && result.get("ok").is_some() {
                self.failures.remove(&plan);
            }
            let mut result = result;
            if e.job.trace {
                result["instance_lifecycle"] = self
                    .lifecycle
                    .iter()
                    .map(|(i, v)| (self.catalog.plans[*i].id.clone(), v.clone()))
                    .collect::<serde_json::Map<_, _>>()
                    .into();
            }
            return Some((id, result));
        }
        None
    }
    /// Called only after the instance process exits and its resources are released.
    pub fn lost(&mut self, plan: usize, reason: &str, ms: f64) -> Vec<String> {
        self.lost_replies(plan, reason, ms)
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    /// Fault replies identify the last published stream boundary, including for a chunk in flight.
    pub fn lost_replies(&mut self, plan: usize, reason: &str, ms: f64) -> Vec<(String, Value)> {
        if !self.device_invalidated(plan) {
            self.record_failure(plan);
        }
        self.lifecycle.entry(plan).or_insert_with(|| json!({}))["last_failure"] =
            json!({"error":reason,"elapsed_ms":ms});
        self.release_failed_launch_or_instance(plan, reason, ms, None)
    }

    /// No worker was created. Settle its grants without charging a restart failure.
    pub fn launch_denied(
        &mut self,
        plan: usize,
        domain: &str,
        reason: &str,
        ms: f64,
    ) -> Vec<(String, Value)> {
        self.lifecycle.entry(plan).or_insert_with(|| json!({}))["last_launch_denial"] =
            json!({"domain":domain,"error":reason,"elapsed_ms":ms});
        self.release_failed_launch_or_instance(plan, reason, ms, Some(domain))
    }

    fn release_failed_launch_or_instance(
        &mut self,
        plan: usize,
        reason: &str,
        ms: f64,
        shortage: Option<&str>,
    ) -> Vec<(String, Value)> {
        let retired = self.remove_resident(plan);
        if retired.is_some_and(|r| r.prewarming) || self.pending_warm.iter().any(|p| p.plan == plan)
        {
            self.pending_warm.retain(|p| p.plan != plan);
            self.start_waits.remove(&plan);
            let event = &mut self.lifecycle.get_mut(&plan).unwrap()["prewarm"];
            event["status"] = if let Some(domain) = shortage {
                event["domains"] = json!([domain]);
                json!("skipped_capacity")
            } else {
                json!("failed")
            };
            event["error"] = json!(reason);
            event["elapsed_ms"] = json!(ms);
        }
        self.recover_streams(plan);
        // A cold worker can die before acknowledging restore. The host still owns the image.
        for e in self.entries.values_mut().filter(|e| e.bound == Some(plan)) {
            if let Some(h) = &mut e.parked {
                if !h.retried && !e.cancelled {
                    h.retried = true;
                    e.bound = None;
                }
            }
        }
        let ids: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, e)| e.bound == Some(plan))
            .map(|(id, _)| id.clone())
            .collect();
        ids.into_iter()
            .map(|id| {
                let e = self.entries.remove(&id).unwrap();
                let loss = StreamLoss {
                    plan: self.catalog.plans[plan].id.clone(),
                    reason: reason.to_owned(),
                    launch_domain: shortage.map(str::to_owned),
                    last_boundary_next_sequence: e.last_boundary_next_sequence,
                    unconfirmed_input_sequence: e
                        .last_boundary_next_sequence
                        .filter(|&seq| seq < e.next_input),
                };
                let reply = loss.response();
                if e.input_wait {
                    let now = Instant::now();
                    if e.remaining_ms(now) == Some(0.) {
                        self.stream_receipts
                            .remember(&id, e.stream_deadline(&self.catalog, now, false));
                    } else if !e.cancelled {
                        self.stream_receipts.remember(&id, loss);
                    }
                }
                (id, reply)
            })
            .collect()
    }
    pub fn idle(&self) -> bool {
        self.entries.is_empty()
            && self.invalidated.is_empty()
            && self.pending_warm.is_empty()
            && self.preparing.is_empty()
            && !self.residents.values().any(|r| r.prewarming)
    }
}
