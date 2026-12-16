//! Resolve competition for a worker turn using the current placement and admission state.
use super::*;

enum HandoffCheck {
    Arrival,
    WithLoadReceipts,
    QueuedOpening,
}

impl Dispatcher {
    // Resident fixed grants survive a scheduling boundary. Only cold fixed
    // candidates need this projection, shared by all routes in the scan.
    fn fixed_start_fits(&self) -> impl Fn(usize, &Plan) -> bool + '_ {
        let held = std::cell::LazyCell::new(|| {
            resources::fixed_grant_ledger(&self.catalog, &self.residents)
        });
        move |i, plan| {
            plan.fixed_memory.is_none()
                || self.residents.contains_key(&i)
                || plan
                    .resident_mib
                    .iter()
                    .all(|(d, &mib)| mib <= held.unreserved(d))
        }
    }

    pub(super) fn forecast_routes<'a, 'e>(
        &'a self,
        e: &'e Entry,
    ) -> impl Iterator<Item = (usize, &'a Plan)> + use<'a, 'e> {
        let fits = self.fixed_start_fits();
        self.candidate_routes(e).filter(move |(i, p)| fits(*i, p))
    }

    /// Select one compatible route whose current occupants can yield to the new request.
    /// A free independent route takes precedence even if it ranks below the busy one.
    pub fn yield_targets(&self, id: &str, can_signal: impl Fn(usize) -> bool) -> Vec<usize> {
        self.select_handoff(id, can_signal, HandoffCheck::Arrival)
    }

    /// The caller rechecks pending requests at each LOAD receipt. Tentative routes
    /// can therefore wait for their first confirmed owner before choosing a replica.
    pub fn yield_targets_with_load_receipts(
        &self,
        id: &str,
        can_signal: impl Fn(usize) -> bool,
    ) -> Vec<usize> {
        self.select_handoff(id, can_signal, HandoffCheck::WithLoadReceipts)
    }

    // A best-effort opening must not repeatedly shorten an aged turn.
    // Both the pre-dispatch recheck and live notifications use this clock.
    fn waited_multiple_turns(&self, entry: &Entry) -> bool {
        self.tick.saturating_sub(entry.since) >= 2
    }

    /// A waiting opening may have arrived while a different owner was busy.
    /// Recheck it after coalescing, before a new worker turn starts. Only
    /// calibrated single-queue openings can ask for this early boundary.
    pub fn queued_open_needs_yield(&self, owner: usize) -> bool {
        if !self.policy.orders_targeted_opens()
            || self
                .entries
                .values()
                .any(|e| e.in_step && e.bound == Some(owner) && self.waited_multiple_turns(e))
        {
            return false;
        }
        self.entries.values().any(|e| {
            e.bound.is_none()
                && e.parked.is_none()
                && !e.cancelled
                && e.ready_for_dispatch()
                && !self
                    .select_handoff(&e.job.id, |i| i == owner, HandoffCheck::QueuedOpening)
                    .is_empty()
        })
    }

    // Ask for a safe boundary only when a unique warm route can take
    // the opening and an ordinary turn may exhaust its waiting budget.
    fn opening_needs_handoff(
        &self,
        entry: &Entry,
        routes: &[(usize, &Plan)],
        now: Instant,
    ) -> bool {
        let [(route, plan)] = routes else {
            return false;
        };
        if !self.policy.orders_targeted_opens()
            || entry.bound.is_some()
            || entry.parked.is_some()
            || entry.cancelled
            || plan.compute.len() != 1
        {
            return false;
        }
        let Some(slack) = entry.opening_slack(plan) else {
            return false;
        };
        if !self
            .residents
            .get(route)
            .is_some_and(|r| !r.starting() && !r.maintenance && r.busy.is_none())
        {
            return false;
        }
        let waited = now.saturating_duration_since(entry.submitted).as_micros();
        let remaining = u128::from(self.policy.handoff_wait_us(slack)).saturating_sub(waited);
        self.busy_ms(plan, now.duration_since(self.origin).as_micros())
            .is_none_or(|ms| ms * 1000. > remaining as f64)
    }

    fn select_handoff(
        &self,
        id: &str,
        can_signal: impl Fn(usize) -> bool,
        check: HandoffCheck,
    ) -> Vec<usize> {
        if !self.policy.schedules_deadlines()
            || !self
                .residents
                .values()
                .any(|resident| resident.busy.is_some())
        {
            return Vec::new();
        }
        let Some(waiting) = self.entries.get(id) else {
            return Vec::new();
        };
        let now = Instant::now();
        let mut routes: Vec<_> = self.candidate_routes(waiting).collect();
        let targeted = self.opening_needs_handoff(waiting, &routes, now);
        if matches!(check, HandoffCheck::QueuedOpening) && !targeted {
            return Vec::new();
        }
        if routes.len() > 1 {
            self.rank_plans(waiting, &waiting.next_stage(), now, &mut routes);
        }
        let mut targets: Option<Vec<usize>> = None;
        let mut confirmed = false;
        let fits = self.fixed_start_fits();
        let available = std::cell::LazyCell::new(|| self.available_for_grants());
        let ledger = std::cell::LazyCell::new(|| self.ledger());
        for (route, plan) in routes {
            // Installation may proceed on a free or busy queue. Until its
            // receipt arrives, this route cannot run the waiting inference.
            if self.needs_release(route) || !self.has_session_slot(waiting, route) {
                continue;
            }
            let cold_fixed = plan.fixed_memory.is_some() && !self.residents.contains_key(&route);
            if !fits(route, plan) {
                continue;
            }
            let mut owners = self
                .residents
                .iter()
                .filter(|(owner, resident)| {
                    (resident.busy.is_some() || resident.maintenance)
                        && self.catalog.plans[**owner]
                            .compute
                            .iter()
                            .any(|d| plan.compute.contains(d))
                })
                .peekable();
            if owners.peek().is_none() {
                // Only an admissible independent route can take the new request.
                // A warm fixed replica already owns its full session and work budget.
                let cold = !self.residents.contains_key(&route);
                if waiting.bound.is_none()
                    && waiting.parked.is_none()
                    && (cold || plan.fixed_memory.is_none())
                    && !self.open_fits_now(waiting, plan, cold, &ledger, &available)
                {
                    continue;
                }
                return Vec::new();
            }
            if !confirmed {
                let mut starting = false;
                let mut blockers = Vec::new();
                for (&owner, resident) in owners {
                    if resident.maintenance
                        || !can_signal(owner)
                        || !self.can_yield_to(owner, resident, waiting, now, targeted)
                    {
                        blockers.clear();
                        break;
                    }
                    starting |= resident.starting();
                    blockers.push(owner);
                }
                // Fixed instances keep their complete grants between turns. Interrupting
                // only those owners cannot create the headroom for a cold fixed launch.
                if cold_fixed
                    && !blockers.is_empty()
                    && blockers
                        .iter()
                        .all(|&i| self.catalog.plans[i].fixed_memory.is_some())
                    && !self.open_fits_now(waiting, plan, true, &ledger, &available)
                {
                    continue;
                }
                if blockers.is_empty() {
                    continue;
                }
                if !starting {
                    // The first confirmed route can act on the hint now.
                    targets = Some(blockers);
                    confirmed = true;
                } else if let Some(pending) = &mut targets {
                    // LOAD order is unknown. Arm only owners shared by all
                    // tentative routes until an activation selects a live route.
                    if matches!(check, HandoffCheck::WithLoadReceipts) {
                        pending.retain(|owner| blockers.contains(owner));
                    }
                } else {
                    targets = Some(blockers);
                }
            }
        }
        targets.unwrap_or_default()
    }

    fn can_yield_to(
        &self,
        owner: usize,
        resident: &Resident,
        waiting: &Entry,
        now: Instant,
        targeted: bool,
    ) -> bool {
        let outranks = |active: &Entry| {
            waiting.job.id != active.job.id
                && (waiting.job.priority > active.job.priority
                    || (targeted
                        && waiting.job.priority == active.job.priority
                        && !self.waited_multiple_turns(active)
                        && active.scheduling_ms(now).is_none()
                        && active.opening_slack(&self.catalog.plans[owner]).is_none())
                    || waiting.competing_ms(active, now).is_some_and(|left| {
                        waiting.job.priority >= active.job.priority
                            && active
                                .competing_ms(waiting, now)
                                .is_none_or(|other| left < other)
                    }))
        };
        if resident.dispatch_width == 1 {
            return resident
                .busy
                .as_ref()
                .and_then(|id| self.entries.get(id))
                .is_some_and(|e| e.in_step && e.bound == Some(owner) && outranks(e));
        }
        // Every row of a batch retains its own deadline.
        let mut active = self
            .entries
            .values()
            .filter(|e| e.bound == Some(owner) && e.in_step)
            .peekable();
        active.peek().is_some() && active.all(outranks)
    }

    /// Waiters whose handoff route can change when an owner confirms its activation.
    pub fn waiting_for_handoff(&self) -> impl Iterator<Item = &str> {
        self.entries
            .values()
            .filter(|entry| !entry.cancelled && entry.ready_for_dispatch())
            .map(|entry| entry.job.id.as_str())
    }

    /// A new physical sample can make a previously blocked cold launch feasible.
    pub fn waiting_for_fixed_handoff(&self) -> impl Iterator<Item = &str> {
        self.entries.values().filter_map(|e| {
            (e.bound.is_none()
                && e.parked.is_none()
                && !e.cancelled
                && self
                    .candidate_routes(e)
                    .any(|(i, p)| p.fixed_memory.is_some() && !self.residents.contains_key(&i)))
            .then_some(e.job.id.as_str())
        })
    }

    pub fn should_yield_to(&self, index: usize, id: &str) -> bool {
        self.yield_targets(id, |_| true).contains(&index)
    }

    /// A sole new request can use an idle replica while the selected turn runs.
    /// Under a burst, leave admission to assign each seat before discounting it.
    pub(super) fn competing_margin(
        &self,
        e: &Entry,
        running: &Plan,
        left_ms: f64,
        sole_waiter: impl Fn() -> bool,
    ) -> Option<f64> {
        let pinned = e.bound.is_some() || e.parked.is_some() || e.job.plan.is_some();
        let busy = std::cell::LazyCell::new(|| self.busy_queues());
        let stage = std::cell::LazyCell::new(|| e.next_stage());
        let mut shared = false;
        let mut shortest = left_ms;
        // The same routes determine both contention and the earliest possible response.
        // Unknown response horizons leave no time to lend to the running turn.
        for (i, p) in self
            .forecast_routes(e)
            .filter(|(i, _)| self.has_session_slot(e, *i))
        {
            let finish = std::cell::LazyCell::new(|| self.costs(e, i, &stage).map(|(_, ms)| ms));
            if p.compute.iter().any(|q| running.compute.contains(q)) {
                shared = true;
            } else if !pinned
                && self.residents.contains_key(&i)
                && !self.needs_release(i)
                && p.compute.iter().all(|q| !busy.contains(q))
                && sole_waiter()
                && finish.is_some_and(|ms| ms <= left_ms)
                && self.open_fits_now(e, p, false, &self.ledger(), &self.available_for_grants())
            {
                return None;
            }
            if e.has_response_horizon() {
                if let Some(ms) = *finish {
                    shortest = shortest.min(ms);
                }
            }
        }
        shared.then_some((left_ms - shortest).max(0.))
    }
}
