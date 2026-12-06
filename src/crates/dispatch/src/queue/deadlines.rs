//! Forecast only work the plan can describe, up to the next safe point or a declared tail.
use super::*;

struct SerialMargin<'a> {
    queue: &'a str,
    cutoff: &'a str,
    turns_due: usize,
    work_ms: f64,
    slack_ms: f64,
}

struct Forecast {
    plan: usize,
    busy_ms: Option<f64>,
    point_ms: Option<f64>,
    horizon_ms: Option<f64>,
}

impl Forecast {
    // A warm turn can already occupy the whole budget even if the queued model has no timing yet.
    fn known_ms(&self) -> f64 {
        self.horizon_ms
            .or(self.point_ms)
            .or(self.busy_ms)
            .unwrap_or(0.)
    }
}

#[derive(Clone)]
pub(super) struct RouteWait {
    started: Instant,
    allowance_ms: f64,
    ready_plan: usize,
    warm_plan: usize,
    ready_ms: f64,
    warm_ms: f64,
}

impl RouteWait {
    pub(super) fn expired(&self, now: Instant) -> bool {
        now.duration_since(self.started).as_secs_f64() * 1000. >= self.allowance_ms
    }

    pub(super) fn report(&self, catalog: &Catalog, now: Instant) -> Value {
        json!({"ready":catalog.plans[self.ready_plan].id,"warm":catalog.plans[self.warm_plan].id,
               "ready_estimate_ms":self.ready_ms,"warm_step_ms":self.warm_ms,
               "estimated_busy_ms":self.allowance_ms,
               "elapsed_ms":now.duration_since(self.started).as_secs_f64()*1000.})
    }
}

/// Compact deadline result for a caller appending after an input boundary.
#[derive(Debug)]
pub struct StreamDeadline {
    pub response: Value,
}

impl std::fmt::Display for StreamDeadline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("deadline exceeded")
    }
}

impl std::error::Error for StreamDeadline {}

impl Entry {
    /// Shorten an active turn while retaining the session and its resources until completion.
    pub(super) fn cancel_at_boundary(&mut self, notify: impl FnOnce(usize)) {
        if !self.cancelled && self.in_step {
            if let Some(owner) = self.bound {
                notify(owner);
            }
        }
        self.cancelled = true;
    }

    pub(super) fn scheduling_ms(&self, now: Instant) -> Option<f64> {
        let chunk = self
            .input_target_ms
            .zip(self.input_accepted_at)
            .map(|(ms, accepted)| {
                (ms.get() as f64 - now.duration_since(accepted).as_secs_f64() * 1000.).max(0.)
            });
        self.remaining_ms(now)
            .into_iter()
            .chain(chunk)
            .reduce(f64::min)
    }

    // An equal- or lower-priority soft target cannot shorten a turn that is
    // already serving a hard deadline. A peer with its own hard limit can.
    fn competing_ms(&self, active: &Entry, now: Instant) -> Option<f64> {
        if active.job.deadline_ms.is_some() && self.job.priority <= active.job.priority {
            self.remaining_ms(now)
        } else {
            self.scheduling_ms(now)
        }
    }

    fn deadline_state(&self) -> &'static str {
        if self.parked.is_some() {
            "checkpoint"
        } else if self.in_step {
            "in_flight"
        } else if self.input_wait {
            "await_input"
        } else if self.bound.is_some() {
            "bound"
        } else {
            "queued"
        }
    }

    fn deadline_summary(&self, catalog: &Catalog, now: Instant) -> Value {
        let elapsed = now.duration_since(self.submitted).as_secs_f64() * 1000.;
        let limit = self
            .job
            .deadline_ms
            .expect("expired request has a deadline");
        let plan = self.bound.or_else(|| self.parked.as_ref().map(|h| h.plan));
        json!({"error":"deadline exceeded","error_kind":"deadline",
            "release_state":self.deadline_state(),"deadline_ms":limit,"elapsed_ms":elapsed,
            "overdue_ms":(elapsed - limit as f64).max(0.),"first_dispatch_ms":self.first_dispatch_ms,
            "work_ms":self.working_ms,"plan":plan.map(|i| &catalog.plans[i].id)})
    }

    pub(super) fn stream_deadline(
        &self,
        catalog: &Catalog,
        now: Instant,
        pending: bool,
    ) -> StreamDeadline {
        let mut response = self.deadline_summary(catalog, now);
        response["release_pending"] = json!(pending);
        StreamDeadline { response }
    }

    pub(super) fn deadline_error(&self, catalog: &Catalog, now: Instant) -> Value {
        let mut reply = self.deadline_summary(catalog, now);
        if self.job.trace {
            reply["trace"] = json!(self.history);
        }
        reply
    }

    pub(super) fn next_stage(&self) -> Stage {
        self.pending_input.as_ref().map_or_else(
            || self.stage(self.bound.is_none()),
            |chunk| self.input_stage(chunk),
        )
    }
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
                || plan.resident_mib.iter().all(|(d, &mib)| mib <= held.unreserved(d))
        }
    }

    fn forecast_routes<'a, 'e>(
        &'a self,
        e: &'e Entry,
    ) -> impl Iterator<Item = (usize, &'a Plan)> + use<'a, 'e> {
        let fits = self.fixed_start_fits();
        self.candidate_routes(e).filter(move |(i, p)| fits(*i, p))
    }

    /// Select one compatible route whose current occupants can yield to the new request.
    /// A free independent route takes precedence even if it ranks below the busy one.
    pub fn yield_targets(&self, id: &str, can_signal: impl Fn(usize) -> bool) -> Vec<usize> {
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
        let routes = self.ranked_plans(waiting, &waiting.next_stage(), now);
        let mut targets = Vec::new();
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
            if targets.is_empty() {
                let mut blockers = Vec::new();
                for (&owner, resident) in owners {
                    if resident.maintenance
                        || !can_signal(owner)
                        || !self.can_yield_to(owner, resident, waiting, now)
                    {
                        blockers.clear();
                        break;
                    }
                    blockers.push(owner);
                }
                // Fixed instances keep their complete grants between turns. Interrupting
                // only those owners cannot create the headroom for a cold fixed launch.
                if cold_fixed && !blockers.is_empty()
                    && blockers.iter().all(|&i| self.catalog.plans[i].fixed_memory.is_some())
                    && !self.open_fits_now(waiting, plan, true, &ledger, &available)
                {
                    continue;
                }
                targets = blockers;
            }
        }
        targets
    }

    fn can_yield_to(
        &self,
        owner: usize,
        resident: &Resident,
        waiting: &Entry,
        now: Instant,
    ) -> bool {
        let outranks = |active: &Entry| {
            waiting.job.id != active.job.id
                && (waiting.job.priority > active.job.priority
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

    /// A new physical sample can make a previously blocked cold launch feasible.
    pub fn waiting_for_fixed_handoff(&self) -> impl Iterator<Item = &str> {
        self.entries.values().filter_map(|e| {
            (e.bound.is_none() && e.parked.is_none() && !e.cancelled
                && self.candidate_routes(e).any(|(i, p)| {
                    p.fixed_memory.is_some() && !self.residents.contains_key(&i)
                }))
            .then_some(e.job.id.as_str())
        })
    }

    pub fn should_yield_to(&self, index: usize, id: &str) -> bool {
        self.yield_targets(id, |_| true).contains(&index)
    }

    /// Bound requests retain their reservations until the worker acknowledges a safe point.
    pub fn expire_replies(&mut self) -> Vec<(String, Value)> {
        self.expire_replies_with_yield(|_| {})
    }

    pub fn expire_replies_with_yield(
        &mut self,
        mut notify: impl FnMut(usize),
    ) -> Vec<(String, Value)> {
        let now = Instant::now();
        let mut replies = Vec::new();
        self.entries.retain(|id, e| {
            if e.remaining_ms(now) == Some(0.) {
                e.cancel_at_boundary(&mut notify);
                if e.bound.is_none() {
                    if e.input_wait {
                        self.stream_receipts
                            .remember(id, e.stream_deadline(&self.catalog, now, false));
                    }
                    replies.push((id.clone(), e.deadline_error(&self.catalog, now)));
                    return false;
                }
            }
            true
        });
        replies
    }

    pub fn next_deadline_in(&self) -> Option<std::time::Duration> {
        let now = Instant::now();
        self.entries
            .values()
            .filter(|e| !e.cancelled)
            .filter_map(|e| {
                let limit = std::time::Duration::from_millis(e.job.deadline_ms?);
                Some(limit.saturating_sub(now.duration_since(e.submitted)))
            })
            .min()
    }

    pub fn expire(&mut self) -> Vec<String> {
        self.expire_replies()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    /// Earliest estimated release of all compute queues used by this plan.
    fn busy_ms(&self, plan: &Plan, now_us: u128) -> Option<f64> {
        let mut wait = 0.0f64;
        for (&owner, active) in &self.residents {
            let p = &self.catalog.plans[owner];
            if !(active.maintenance || active.busy.is_some())
                || !p.compute.iter().any(|d| plan.compute.contains(d))
            {
                continue;
            }
            if active.maintenance || active.first_ack.is_none() || active.stage.is_none() {
                return None;
            }
            let estimate = active.estimate_ms.or_else(|| {
                (p.step_ms > 0).then_some(p.step_ms as f64 * active.dispatch_width as f64)
            })?;
            let remaining = estimate - now_us.saturating_sub(active.dispatched_us) as f64 / 1000.;
            if remaining <= 0. {
                return None;
            }
            wait = wait.max(remaining);
        }
        Some(wait)
    }

    // Optimistic forecast to the next safe point or a package-declared tail. Future queue turns and memory recovery
    // are not predictable from a plan. An unknown route cannot establish an all-routes miss.
    fn forecast(&self, e: &Entry, now_us: u128) -> Option<Forecast> {
        if e.cancelled || e.input_wait || e.parked.is_some() {
            return None;
        }
        let stage = e.next_stage();
        self.forecast_routes(e)
            .map(|(i, p)| {
                let busy_ms = self.busy_ms(p, now_us);
                let (point_ms, horizon_ms) = if e.in_step {
                    let later = e.remaining_steps.map_or(0, |n| n.get() - 1);
                    let tail = if later == 0 {
                        Some(0.)
                    } else {
                        self.step_cost(i, &stage).map(|ms| ms * later as f64)
                    };
                    (busy_ms, busy_ms.zip(tail).map(|(busy, tail)| busy + tail))
                } else if !self.residents.contains_key(&i)
                    && p.load_ms == 0
                    && self.last_load_ms(i).is_none()
                {
                    (None, None)
                } else if let Some((busy, (turn, horizon))) = busy_ms.zip(self.costs(e, i, &stage))
                {
                    (Some(busy + turn), Some(busy + horizon))
                } else {
                    (None, None)
                };
                Forecast {
                    plan: i,
                    busy_ms,
                    point_ms,
                    horizon_ms,
                }
            })
            .min_by(|a, b| a.known_ms().total_cmp(&b.known_ms()))
    }

    fn deadline_row(&self, e: &Entry, left: f64, forecast: Option<&Forecast>) -> Value {
        let status = match forecast {
            _ if left == 0. => "expired",
            Some(f) if f.known_ms() > left => "at_risk",
            Some(f) if f.horizon_ms.is_some() => "within_estimate",
            _ => "unknown",
        };
        json!({"request":e.job.id,"state":e.deadline_state(),"status":status,
            "deadline_ms":e.job.deadline_ms,"remaining_ms":left,"remaining_steps":e.remaining_steps,
            "plan":forecast.map(|f| &self.catalog.plans[f.plan].id),
            "estimated_busy_ms":forecast.and_then(|f| f.busy_ms),
            "estimated_next_point_ms":forecast.and_then(|f| f.point_ms),
            "estimated_horizon_ms":forecast.and_then(|f| f.horizon_ms)})
    }

    pub(super) fn deadline_report(&self) -> (Vec<Value>, Vec<Value>) {
        let now = Instant::now();
        let now_us = now.duration_since(self.origin).as_micros();
        let timed: Vec<_> = self
            .entries
            .values()
            .filter_map(|e| Some((e.remaining_ms(now)?, e)))
            .collect();
        let rows = timed
            .iter()
            .map(|&(left, e)| self.deadline_row(e, left, self.forecast(e, now_us).as_ref()))
            .collect();
        let queues = self
            .serial_margins(timed.into_iter())
            .into_iter()
            .map(|m| {
                json!({"queue":m.queue, "cutoff_request":m.cutoff, "turns_due":m.turns_due,
                   "estimated_work_ms":m.work_ms, "slack_ms":m.slack_ms})
            })
            .collect();
        (rows, queues)
    }

    /// Report the first predicted miss during each request's lifetime to an optional observer.
    pub fn take_deadline_risks(&mut self) -> Vec<Value> {
        let now = Instant::now();
        let now_us = now.duration_since(self.origin).as_micros();
        let risks: Vec<_> = self
            .entries
            .iter()
            .filter_map(|(id, e)| {
                let left = e.remaining_ms(now)?;
                if e.risk_reported || left <= 0. {
                    return None;
                }
                let forecast = self.forecast(e, now_us)?;
                (forecast.known_ms() > left)
                    .then(|| (id.clone(), self.deadline_row(e, left, Some(&forecast))))
            })
            .collect();
        risks
            .into_iter()
            .map(|(id, row)| {
                self.entries.get_mut(&id).unwrap().risk_reported = true;
                row
            })
            .collect()
    }

    fn step_cost(&self, i: usize, stage: &Stage) -> Option<f64> {
        let p = &self.catalog.plans[i];
        self.measured
            .get(&i)
            .and_then(|t| t.estimate(stage, 1))
            .or_else(|| (p.step_ms > 0).then_some(p.step_ms as f64))
    }

    // A tier measures opening one matching request through its terminal forward.
    // Later phases and restores keep their own step timings.
    pub(super) fn observed_turn(&self, e: &Entry, i: usize, stage: &Stage) -> Option<f64> {
        if e.bound.is_none() && e.parked.is_none() && self.residents.contains_key(&i) {
            let p = &self.catalog.plans[i];
            if let Some(sample) = p
                .execution_tier(1, std::iter::once(e.job.as_ref()))
                .and_then(|tier| tier.observed.as_ref())
            {
                return Some(sample.warm_ms.unwrap_or(sample.elapsed_ms));
            }
        }
        self.measured.get(&i).and_then(|t| t.estimate(stage, 1))
    }

    fn turn_cost(&self, e: &Entry, i: usize, stage: &Stage) -> Option<f64> {
        self.observed_turn(e, i, stage).or_else(|| {
            let ms = self.catalog.plans[i].step_ms;
            (ms > 0).then_some(ms as f64)
        })
    }

    pub(super) fn costs(&self, e: &Entry, i: usize, stage: &Stage) -> Option<(f64, f64)> {
        let warm = self.residents.contains_key(&i);
        let load = if warm {
            0.
        } else {
            self.last_load_ms(i)
                .unwrap_or(self.catalog.plans[i].load_ms as f64)
                + self.fetch_cost(i, Instant::now())?
        };
        let steps = e.remaining_steps.map_or(1, |n| n.get());
        let step = self.turn_cost(e, i, stage)?;
        Some((load + step, load + step * steps as f64))
    }

    fn cost_range(&self, e: &Entry) -> (Option<f64>, Option<f64>) {
        let stage = e.next_stage();
        let mut shortest: Option<f64> = None;
        let mut longest: Option<f64> = None;
        let mut unknown = false;
        for (i, _) in self
            .forecast_routes(e)
            .filter(|(i, _)| self.has_session_slot(e, *i))
        {
            if let Some((turn, finish)) = self.costs(e, i, &stage) {
                shortest = Some(shortest.map_or(finish, |ms| ms.min(finish)));
                longest = Some(longest.map_or(turn, |ms| ms.max(turn)));
            } else {
                unknown = true;
            }
        }
        (shortest, longest.filter(|_| !unknown))
    }

    // An append may take many steps to reach the next input boundary. A
    // single-step sample alone gives no end-to-end estimate for that response.
    fn response_cost(&self, e: &Entry) -> Option<f64> {
        if e.input_target_ms.is_some() && e.remaining_steps.is_none() {
            None
        } else {
            self.cost_range(e).0
        }
    }

    // Only charge work that every compatible route must run alone on this same queue.
    // Loading may be shared, and a later step may yield, move, or join a batch.
    fn serial_turn(&self, e: &Entry) -> Option<(&str, f64)> {
        if e.in_step || e.input_wait || e.cancelled || e.parked.is_some() {
            return None;
        }
        let stage = e.next_stage();
        let mut queue = None;
        let mut ms = f64::INFINITY;
        for (i, p) in self.forecast_routes(e) {
            let [device] = p.compute.as_slice() else {
                return None;
            };
            if queue.is_some_and(|old| old != device.as_str()) {
                return None;
            }
            let batchable = if e.bound.is_none() {
                p.batch.get(&e.job.task).copied().unwrap_or(1) > 1
            } else {
                e.batch_group.is_some()
                    && e.pending_input.is_none()
                    && p.step_batch_limit(&e.job.task) > 1
            };
            if batchable {
                return None;
            }
            queue = Some(device.as_str());
            ms = ms.min(self.turn_cost(e, i, &stage)?);
        }
        Some((queue?, ms))
    }

    /// Among already preferred warm routes, minimize the time for this turn and
    /// queued, device-bound deadline turns to all reach their next safe point.
    pub(super) fn prefer_parallel_turn(
        &self,
        e: &Entry,
        stage: &Stage,
        routes: &mut [(usize, &Plan)],
        busy: &BTreeSet<&String>,
        can_open: impl Fn(&Plan) -> bool,
    ) {
        if routes.len() < 2
            || e.job.deadline_ms.is_some()
            || e.bound.is_some()
            || e.parked.is_some()
            || e.cancelled
        {
            return;
        }
        let warm = routes
            .iter()
            .take_while(|(i, _)| self.residents.contains_key(i));
        let choices: Vec<_> = warm
            .enumerate()
            .filter_map(|(pos, &(i, p))| {
                let [queue] = p.compute.as_slice() else {
                    return None;
                };
                if busy.contains(queue)
                    || self.free_session_slots(i) == 0
                    || p.batch.get(&e.job.task).copied().unwrap_or(1) > 1
                    || !can_open(p)
                {
                    return None;
                }
                Some((pos, queue.as_str(), self.turn_cost(e, i, stage)?))
            })
            .collect();
        // Keep the policy's first choice when it uses an incomparable execution mode.
        let Some(&(0, first, _)) = choices.first() else {
            return;
        };
        if !choices.iter().any(|&(_, queue, _)| queue != first) {
            return;
        }
        let rank = self.policy.rank(&e.job, self.tick - e.since);
        let mut demand = BTreeMap::<&str, f64>::new();
        for other in self.entries.values().filter(|other| {
            other.job.deadline_ms.is_some()
                && self.policy.rank(&other.job, self.tick - other.since) >= rank
        }) {
            if let Some((queue, ms)) = self.serial_turn(other) {
                if choices.iter().any(|&(_, device, _)| device == queue) {
                    *demand.entry(queue).or_default() += ms;
                }
            }
        }
        if !demand.contains_key(first) {
            return;
        }
        let longest = demand.values().copied().fold(0., f64::max);
        let finish =
            |queue: &str, ms: f64| longest.max(ms + demand.get(queue).copied().unwrap_or(0.));
        if let Some(&(winner, _, _)) = choices
            .iter()
            .min_by(|a, b| finish(a.1, a.2).total_cmp(&finish(b.1, b.2)))
        {
            routes[..=winner].rotate_right(1);
        }
    }

    /// Minimum time left after the serial turns due by each successive deadline.
    fn serial_margins<'a>(
        &'a self,
        timed: impl ExactSizeIterator<Item = (f64, &'a Entry)>,
    ) -> Vec<SerialMargin<'a>> {
        if timed.len() < 2 {
            return Vec::new();
        }
        let mut queues = BTreeMap::<_, Vec<_>>::new();
        for (left, e) in timed {
            if let Some((queue, ms)) = self.serial_turn(e) {
                queues
                    .entry(queue)
                    .or_default()
                    .push((left, ms, e.job.id.as_str()));
            }
        }
        queues
            .into_iter()
            .filter_map(|(queue, mut turns)| {
                if turns.len() < 2 {
                    return None;
                }
                turns.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(b.2)));
                let mut used = 0.;
                turns
                    .into_iter()
                    .enumerate()
                    .map(|(i, (left, ms, id))| {
                        used += ms;
                        SerialMargin {
                            queue,
                            cutoff: id,
                            turns_due: i + 1,
                            work_ms: used,
                            slack_ms: left - used,
                        }
                    })
                    .min_by(|a, b| a.slack_ms.total_cmp(&b.slack_ms))
            })
            .collect()
    }

    fn competing_turns<'a>(
        &'a self,
        first: &'a Entry,
        plan: &'a Plan,
        now: Instant,
    ) -> impl Iterator<Item = (f64, f64, &'a Entry)> {
        let rank = self.policy.rank(&first.job, self.tick - first.since);
        self.entries.values().filter_map(move |e| {
            let left = e.competing_ms(first, now)?;
            // Aging earns the ordinary peer a turn. Its optional work must
            // still fit around a bound stream waiting for this response.
            let waiting_chunk = e.input_target_ms.is_some()
                && e.bound.is_some()
                && !e.in_step
                && first.scheduling_ms(now).is_none()
                && e.job.priority >= first.job.priority;
            if e.job.id == first.job.id
                || e.input_wait
                || e.cancelled
                || (!waiting_chunk && self.policy.rank(&e.job, self.tick - e.since) < rank)
                || !self.forecast_routes(e).any(|(i, p)| {
                    self.has_session_slot(e, i)
                        && p.compute.iter().any(|d| plan.compute.contains(d))
                })
            {
                return None;
            }
            Some((
                (left - self.response_cost(e).unwrap_or(left)).max(0.),
                left,
                e,
            ))
        })
    }

    /// A batch may absorb individual peers, so retain the owner of every margin.
    pub(super) fn competing_margins<'a>(
        &'a self,
        first: &'a Entry,
        plan: &'a Plan,
        now: Instant,
    ) -> Vec<(f64, &'a str)> {
        if !self.policy.schedules_deadlines() {
            return Vec::new();
        }
        let timed: Vec<_> = self.competing_turns(first, plan, now).collect();
        let mut margins: Vec<_> = timed
            .iter()
            .map(|&(slack, _, e)| (slack, e.job.id.as_str()))
            .collect();
        margins.extend(
            self.serial_margins(timed.iter().map(|&(_, left, e)| (left, e)))
                .into_iter()
                .map(|m| (m.slack_ms.max(0.), m.cutoff)),
        );
        margins.sort_by(|a, b| a.0.total_cmp(&b.0));
        margins
    }

    /// A single turn or rebuild only needs the smallest allowance. Once a ready
    /// peer has no slack, subsequent peers and serial queue costs cannot lower it.
    fn competing_allowance(&self, first: &Entry, plan: &Plan, now: Instant) -> Option<f64> {
        if !self.policy.schedules_deadlines() {
            return None;
        }
        let mut turns = self.competing_turns(first, plan, now);
        let (mut minimum, deadline, owner) = turns.next()?;
        if minimum == 0. {
            return Some(0.);
        }
        let Some(second) = turns.next() else {
            return Some(minimum);
        };
        let mut serial = vec![(deadline, owner)];
        for (margin, deadline, owner) in std::iter::once(second).chain(turns) {
            if margin == 0. {
                return Some(0.);
            }
            minimum = minimum.min(margin);
            serial.push((deadline, owner));
        }
        for group in self.serial_margins(serial.into_iter()) {
            minimum = minimum.min(group.slack_ms.max(0.));
        }
        Some(minimum)
    }

    /// Batched commands have their own width controller. This hint concerns a
    /// single model-owned step, including a step immediately after an input or grant.
    pub fn step_budget(&self, action: &Action) -> Option<StepBudget> {
        let id = match action {
            Action::Step { id, .. }
            | Action::Input { id, .. }
            | Action::GrowAndStep { id, .. }
            | Action::RenewAndStep { id, .. } => id,
            _ => return None,
        };
        let now = Instant::now();
        let slice_ms = self.catalog.step_slice_ms.map(|s| s.get() as f64);
        let first = self.entries.get(id)?;
        let competitor_ms =
            self.competing_allowance(first, &self.catalog.plans[action.plan()], now);
        Some(StepBudget::with_competitor(
            slice_ms.or(competitor_ms)?,
            competitor_ms.map(|left| (now, left)),
        ))
    }

    pub(super) fn step_deadline(
        &self,
        e: &Entry,
        i: usize,
        stage: &Stage,
        now: Instant,
    ) -> Option<f64> {
        let left = e.remaining_ms(now)?;
        let later = e.remaining_steps.map_or(0, |n| n.get() - 1);
        Some(if later == 0 {
            left
        } else {
            (left - later as f64 * self.step_cost(i, stage).unwrap_or(f64::INFINITY)).max(0.)
        })
    }

    /// Identify dependent sessions whose known horizon leaves insufficient time to
    /// stream the displaced backing. Input wait has no predictable next arrival.
    pub(super) fn deadline_sensitive_donors(
        &self,
        requester: &Entry,
        route: usize,
        domain: &str,
        missing: u64,
        now: Instant,
    ) -> BTreeSet<usize> {
        let mut protected = BTreeSet::new();
        if !self.policy.schedules_deadlines() {
            return protected;
        }
        let request_left = requester.remaining_ms(now).unwrap_or(f64::INFINITY);
        for e in self.entries.values() {
            let Some(left) = e.remaining_ms(now) else {
                continue;
            };
            if e.cancelled || e.parked.is_some() || left == 0. || left > request_left {
                continue;
            }
            let owner = if e.job.id == requester.job.id {
                route
            } else if let Some(bound) = e.bound {
                bound
            } else {
                // With an alternative route the waiting job does not depend on this donor.
                let mut routes = self.forecast_routes(e);
                let Some((only, _)) = routes.next() else {
                    continue;
                };
                if routes.next().is_some() {
                    continue;
                }
                only
            };
            let Some(donor) = self.residents.get(&owner) else {
                continue;
            };
            let amount = missing.min(donor.reclaimable.get(domain).copied().unwrap_or(0));
            if amount == 0 || protected.contains(&owner) {
                continue;
            }
            let fits = !e.input_wait
                && donor
                    .reclaim_reload_ms_per_mib
                    .get(domain)
                    .zip(self.costs(e, owner, &e.next_stage()))
                    .is_some_and(|(rate, (_, horizon))| {
                        let steps = e.remaining_steps.map_or(1, |n| n.get());
                        horizon + rate * amount as f64 * steps as f64 <= left
                    });
            if !fits {
                protected.insert(owner);
            }
        }
        protected
    }

    /// An optional rebuild occupies the same turn as inference.
    pub(super) fn renewal_fits_deadlines(
        &self,
        e: &Entry,
        i: usize,
        setup: Option<f64>,
        now: Instant,
    ) -> bool {
        let own = e.remaining_ms(now);
        let competitor = self.competing_allowance(e, &self.catalog.plans[i], now);
        if own.is_none() && competitor.is_none() {
            return true;
        }
        let Some((turn, horizon)) = self.costs(e, i, &e.next_stage()) else {
            return false;
        };
        setup.is_some_and(|ms| {
            own.is_none_or(|left| horizon + ms <= left)
                && competitor.is_none_or(|margin| turn + ms <= margin)
        })
    }

    /// Merge timed rows by latest start with FIFO ordinary rows in the same priority/aging cohort.
    /// Lending covers one turn. Admission is re-evaluated when the device reaches a safe point.
    pub(super) fn order_deadlines<'a>(&self, group: &mut [(QueueRank, &'a Entry)], now: Instant) {
        if group.len() < 2 || !group.iter().any(|(_, e)| e.scheduling_ms(now).is_some()) {
            return;
        }
        // A stream can also be awaiting restore. Only a hard deadline with a
        // route on one of those queues can compete with the next input turn.
        let hard_queues = std::cell::LazyCell::new(|| {
            group
                .iter()
                .filter(|(_, e)| e.job.deadline_ms.is_some())
                .flat_map(|(_, e)| self.forecast_routes(e))
                .flat_map(|(_, p)| &p.compute)
                .collect::<BTreeSet<_>>()
        });
        let mut ordinary = VecDeque::new();
        let mut timed = Vec::new();
        for &(_, e) in group.iter() {
            let mut left = e.remaining_ms(now);
            if left.is_none() && e.input_target_ms.is_some() {
                let shares_queue = !hard_queues.is_empty() && self.forecast_routes(e)
                    .any(|(_, plan)| plan.compute.iter().any(|q| hard_queues.contains(q)));
                if !shares_queue {
                    left = e.scheduling_ms(now);
                }
            }
            if let Some(left) = left {
                timed.push((left - self.response_cost(e).unwrap_or(left), left, e));
            } else {
                ordinary.push_back((self.cost_range(e).1, e));
            }
        }
        let shared = self.serial_margins(timed.iter().map(|&(_, left, e)| (left, e)));
        for (turn, e) in &mut ordinary {
            if turn.is_some_and(|ms| {
                shared.iter().any(|m| {
                    ms > m.slack_ms.max(0.)
                        && self
                            .forecast_routes(e)
                            .any(|(_, p)| p.compute.iter().any(|d| d == m.queue))
                })
            }) {
                *turn = None;
            }
        }
        timed.sort_by(|(a, left, x), (b, right, y)| {
            a.total_cmp(b)
                .then_with(|| left.total_cmp(right))
                .then_with(|| x.ticket.cmp(&y.ticket))
        });
        let mut timed = timed.into_iter().peekable();
        for (_, slot) in group {
            let lend = match (ordinary.front(), timed.peek()) {
                (Some((cost, head)), Some((margin, _, deadline))) => {
                    head.ticket < deadline.ticket && cost.is_some_and(|ms| ms <= *margin)
                }
                (Some(_), None) => true,
                _ => false,
            };
            *slot = if lend {
                ordinary.pop_front().unwrap().1
            } else {
                timed.next().unwrap().2
            };
        }
    }

    /// Consider waiting only when an immediately admissible first dispatch is predicted to miss.
    pub(super) fn wait_for_warm_route(
        &self,
        e: &Entry,
        ready: usize,
        stage: &Stage,
        now: Instant,
        open_fits: impl Fn(&Plan) -> bool,
    ) -> Option<RouteWait> {
        if !self.policy.schedules_deadlines()
            || e.bound.is_some()
            || e.parked.is_some()
            || e.route_wait.as_ref().is_some_and(|w| w.expired(now))
        {
            return None;
        }
        let left = e.remaining_ms(now)?;
        let (_, ready_ms) = self.costs(e, ready, stage)?;
        if ready_ms <= left {
            return None;
        }
        let now_us = now.duration_since(self.origin).as_micros();
        self.residents
            .iter()
            .filter_map(|(&i, r)| {
                let p = &self.catalog.plans[i];
                if i == ready
                    || r.maintenance
                    || r.first_ack.is_none()
                    || !self.candidate(e, i, p)
                    || self.free_session_slots(i) == 0
                {
                    return None;
                }
                if !open_fits(p) {
                    return None;
                }
                let busy_ms = self.busy_ms(p, now_us)?;
                let warm_ms = self.turn_cost(e, i, stage)?;
                (busy_ms > 0. && busy_ms + warm_ms <= left).then_some(RouteWait {
                    started: now,
                    allowance_ms: busy_ms,
                    ready_plan: ready,
                    warm_plan: i,
                    ready_ms,
                    warm_ms,
                })
            })
            .min_by(|a, b| (a.allowance_ms + a.warm_ms).total_cmp(&(b.allowance_ms + b.warm_ms)))
    }
}
