use contracts::{Plan, ReleaseAvailability, Request};

/// Estimated serial time to finish a resident group versus the cold reload avoided.
pub struct DrainCost {
    pub finish_ms: f64,
    pub reload_ms: f64,
    pub waited_ms: f64,
}

/// Estimated milliseconds spent admitting the foreground and resuming the displaced group.
pub struct PlacementCost {
    pub move_release_ms: f64,
    pub park_release_ms: f64,
    pub park_resume_ms: f64,
    pub unload_ms: f64,
    pub release_budget_ms: Option<f64>,
}

/// Changing the policy changes the decisions, not ownership of queues or memory.
pub trait Policy: Send {
    /// May pending demand defer an optional start on the same queue?
    fn prioritize_preparation(&self, _state: ReleaseAvailability) -> bool {
        false
    }
    /// Quiet interval before an optional load takes a recently used queue.
    fn prewarm_gap(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }
    fn schedules_deadlines(&self) -> bool {
        false
    }
    /// Prefer a smaller calibrated waiting budget among simultaneous warm opens.
    fn orders_targeted_opens(&self) -> bool {
        false
    }
    /// Queue time available before requesting an optional cooperative boundary.
    fn handoff_wait_us(&self, slack_us: u64) -> u64 {
        slack_us
    }
    /// Use observed open-turn costs to order otherwise tied, co-arriving requests.
    fn orders_measured_opens(&self) -> bool {
        false
    }
    /// Allow a waiting model to borrow unused quota at a boundary of this resumable request.
    fn yield_for_start_loan(&self, _request: &Request) -> bool {
        false
    }
    /// Break equal ranks in favor of mapped work before exchanging live cache.
    fn prefer_mapped_turn(&self) -> bool {
        false
    }
    fn rank(&self, request: &Request, waiting_turns: u64) -> i64;
    /// Prefer advancing existing work when all routes already have this many runnable peers.
    fn ready_width(&self, _plan: &Plan, _job: &Request) -> Option<usize> {
        None
    }
    /// How long a recent, observation-only shortage may defer an idle eviction.
    fn keep_warm_ms(&self, _waiting: &Request, _measured_reload_ms: f64) -> f64 {
        0.
    }
    /// A resident can finish in one turn instead of displacing a live state.
    fn prefer_slot_finish(&self, _waiting: &Request, _cost: &SlotCost) -> bool {
        false
    }
    fn prefer_drain(&self, _waiting: &Request, _cost: &DrainCost) -> bool {
        false
    }
    fn prefer_host_checkpoint(&self, _waiting: &Request, _cost: &PlacementCost) -> bool {
        false
    }
    /// Rank feasible warm replicas with comparable whole-group transfer estimates.
    fn replica_key(&self, warm_key: u64, _transfer_ms: f64) -> (u64, u64) {
        (warm_key, 0)
    }
    /// Rank a comparable estimate for one pass over a MiB of displaced backing.
    fn reclaim_cost_key(&self, _reload_ms_per_mib: f64) -> u64 {
        0
    }
    /// Lower keys select earlier eviction among idle instances that actually relieve pressure.
    fn eviction_key(&self, _plan: &Plan, last_used: u64) -> (u64, u64) {
        (last_used, 0)
    }
    fn retirement_key(&self, plan: &Plan, last_used: u64, _load_ms: Option<f64>) -> (u64, u64) {
        self.eviction_key(plan, last_used)
    }
    /// Lower classes rank first. Custom policies retain their existing order by default.
    fn acquisition_class(&self, _state: Option<ReleaseAvailability>, _estimated: bool) -> u8 {
        0
    }
    /// Allow replacing step cost by comparable completed service measurements.
    fn rank_complete_service(&self) -> bool {
        false
    }
    fn route_key(
        &self,
        plan: &Plan,
        warm: bool,
        step_ms: Option<f64>,
        _load_ms: Option<f64>,
    ) -> u64 {
        self.plan_cost(plan, warm, step_ms)
    }
    fn batch_window_ms(&self, _slice: Option<f64>, _until_deadline: Option<f64>) -> Option<f64> {
        None
    }
    fn plan_cost(&self, plan: &Plan, warm: bool, measured_ms: Option<f64>) -> u64;
}
pub struct SlotCost {
    pub waited_ms: f64,
    pub finish_ms: f64,
    pub save_ms: f64,
    pub restore_ms: f64,
    pub foreground: bool,
}

pub struct Interactive;
pub struct MeasuredInteractive;
pub struct ResidentInteractive;

// All variants share priorities, aging and deadline handling.
trait InteractiveMode: Send {
    const ORDER_MEASURED_OPENS: bool;
    const PREFER_MAPPED: bool = false;
}
impl InteractiveMode for Interactive {
    const ORDER_MEASURED_OPENS: bool = false;
}
impl InteractiveMode for MeasuredInteractive {
    const ORDER_MEASURED_OPENS: bool = true;
}
impl InteractiveMode for ResidentInteractive {
    const ORDER_MEASURED_OPENS: bool = false;
    const PREFER_MAPPED: bool = true;
}
impl<T: InteractiveMode> Policy for T {
    fn prioritize_preparation(&self, state: ReleaseAvailability) -> bool {
        matches!(
            state,
            ReleaseAvailability::Local | ReleaseAvailability::Installed
        )
    }
    fn prewarm_gap(&self) -> std::time::Duration {
        // Let a serial client receive its result and submit the next turn
        // before committing the queue to a non-preemptible background load.
        // A measured client round trip between consecutive turns exceeded 4 ms.
        std::time::Duration::from_millis(8)
    }
    fn prefer_mapped_turn(&self) -> bool {
        T::PREFER_MAPPED
    }
    fn orders_targeted_opens(&self) -> bool {
        true
    }
    fn handoff_wait_us(&self, slack_us: u64) -> u64 {
        // Occupancy forecasts end at the worker receipt. Reserve a third
        // for dispatch, delivery and timing variation on interactive opens.
        slack_us - slack_us / 3
    }
    fn orders_measured_opens(&self) -> bool {
        T::ORDER_MEASURED_OPENS
    }
    fn yield_for_start_loan(&self, request: &Request) -> bool {
        request.deadline_ms.is_none() && request.priority <= 0
    }

    fn schedules_deadlines(&self) -> bool {
        true
    }
    fn ready_width(&self, plan: &Plan, job: &Request) -> Option<usize> {
        let width = plan.step_batch_limit(&job.task);
        (width > 1 && job.deadline_ms.is_none()).then_some(width)
    }

    fn keep_warm_ms(&self, waiting: &Request, measured_reload_ms: f64) -> f64 {
        if waiting.deadline_ms.is_none() {
            measured_reload_ms
        } else {
            0.
        }
    }

    fn prefer_slot_finish(&self, waiting: &Request, cost: &SlotCost) -> bool {
        // For a higher priority arrival, only charge what it would actually
        // wait for. For peers include the return transfer as well.
        let avoided = cost.save_ms + if cost.foreground { 0. } else { cost.restore_ms };
        waiting.deadline_ms.is_none() && cost.waited_ms + cost.finish_ms < avoided
    }
    fn prefer_drain(&self, waiting: &Request, cost: &DrainCost) -> bool {
        waiting.deadline_ms.is_none() && cost.waited_ms + cost.finish_ms <= cost.reload_ms
    }
    fn prefer_host_checkpoint(&self, waiting: &Request, cost: &PlacementCost) -> bool {
        let park = if waiting.deadline_ms.is_some()
            && cost
                .release_budget_ms
                .is_some_and(|slack| cost.move_release_ms > slack)
        {
            cost.park_release_ms
        } else {
            cost.park_release_ms + cost.park_resume_ms
        };
        park < cost.move_release_ms
    }
    fn batch_window_ms(&self, slice: Option<f64>, until_deadline: Option<f64>) -> Option<f64> {
        slice.into_iter().chain(until_deadline).reduce(f64::min)
    }
    fn replica_key(&self, warm_key: u64, transfer_ms: f64) -> (u64, u64) {
        ((transfer_ms * 1000.).round() as u64, warm_key)
    }
    fn reclaim_cost_key(&self, reload_ms_per_mib: f64) -> u64 {
        (reload_ms_per_mib * 1_000_000.).round() as u64
    }
    fn eviction_key(&self, plan: &Plan, last_used: u64) -> (u64, u64) {
        self.retirement_key(plan, last_used, None)
    }
    fn retirement_key(&self, plan: &Plan, last_used: u64, load_ms: Option<f64>) -> (u64, u64) {
        let reload_ms = load_ms.unwrap_or(plan.load_ms as f64);
        (
            last_used.saturating_add((reload_ms / plan.step_ms.max(1) as f64) as u64),
            last_used,
        )
    }
    fn acquisition_class(&self, state: Option<ReleaseAvailability>, estimated: bool) -> u8 {
        match state {
            Some(ReleaseAvailability::Unavailable) => 2,
            Some(ReleaseAvailability::Download) if !estimated => 1,
            _ => 0,
        }
    }
    fn rank_complete_service(&self) -> bool {
        true
    }
    fn route_key(&self, p: &Plan, warm: bool, step_ms: Option<f64>, load_ms: Option<f64>) -> u64 {
        let reload = if warm {
            0.0
        } else {
            load_ms.unwrap_or(p.load_ms as f64)
        };
        ((step_ms.unwrap_or(p.step_ms as f64) + reload) * 1000.).round() as u64
    }
    fn rank(&self, r: &Request, waited: u64) -> i64 {
        i64::from(r.priority.clamp(-32, 32)) * 8 + (waited / 4).min(i64::MAX as u64) as i64
    }
    fn plan_cost(&self, p: &Plan, warm: bool, measured_ms: Option<f64>) -> u64 {
        let step_ms = measured_ms.unwrap_or(p.step_ms as f64) as u64;
        step_ms.saturating_add(if warm { 0 } else { p.load_ms })
    }
}
pub struct RoundRobin;
impl Policy for RoundRobin {
    fn rank(&self, _: &Request, waited: u64) -> i64 {
        waited.min(i64::MAX as u64) as i64
    }
    fn plan_cost(&self, _: &Plan, warm: bool, _measured_ms: Option<f64>) -> u64 {
        u64::from(!warm)
    }
}
