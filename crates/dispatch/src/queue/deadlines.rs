//! Forecast only work the plan can describe, up to the next safe point or a declared tail.
use super::*;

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

impl Entry {
    pub(super) fn next_stage(&self) -> Stage {
        self.pending_input.as_ref().map_or_else(
            || self.stage(self.bound.is_none()),
            |chunk| self.input_stage(chunk),
        )
    }
}

impl Dispatcher {
    pub(super) fn candidate(&self, entry: &Entry, i: usize, p: &Plan) -> bool {
        p.compatible(&self.catalog)
            && p.accepts(&entry.job)
            && self.retry_ms(i) == 0
            && entry.parked.as_ref().is_none_or(|h| h.plan == i)
            && entry.bound.is_none_or(|owner| owner == i)
    }

    fn step_cost(&self, i: usize, stage: &Stage) -> Option<f64> {
        let p = &self.catalog.plans[i];
        self.measured
            .get(&i)
            .and_then(|t| t.estimate(stage, 1))
            .or_else(|| (p.step_ms > 0).then_some(p.step_ms as f64))
    }

    fn costs(&self, e: &Entry, i: usize, stage: &Stage) -> Option<(f64, f64)> {
        let warm = self.residents.contains_key(&i);
        let load = if warm {
            0.
        } else {
            self.last_load_ms(i)
                .unwrap_or(self.catalog.plans[i].load_ms as f64)
        };
        let steps = e.remaining_steps.map_or(1, |n| n.get());
        let step = self.step_cost(i, stage)?;
        Some((load + step, load + step * steps as f64))
    }

    fn cost_range(&self, e: &Entry) -> (Option<f64>, Option<f64>) {
        let stage = e.next_stage();
        let mut shortest: Option<f64> = None;
        let mut longest: Option<f64> = None;
        let mut unknown = false;
        for (i, _) in self.catalog.plans.iter().enumerate().filter(|(i, p)| {
            self.candidate(e, *i, p) && (e.bound.is_some() || self.free_session_slots(*i) > 0)
        }) {
            if let Some((turn, finish)) = self.costs(e, i, &stage) {
                shortest = Some(shortest.map_or(finish, |ms| ms.min(finish)));
                longest = Some(longest.map_or(turn, |ms| ms.max(turn)));
            } else {
                unknown = true;
            }
        }
        (shortest, longest.filter(|_| !unknown))
    }

    /// Deadlines of other ready requests that can run on this compute queue.
    pub(super) fn competing_margins<'a>(
        &'a self,
        first: &Entry,
        plan: &Plan,
        now: Instant,
    ) -> Vec<(f64, &'a str)> {
        if !self.policy.schedules_deadlines() {
            return Vec::new();
        }
        let rank = self.policy.rank(&first.job, self.tick - first.since);
        let mut margins: Vec<_> = self
            .entries
            .values()
            .filter_map(|e| {
                let left = e.remaining_ms(now)?;
                if e.job.id == first.job.id
                    || e.input_wait
                    || e.cancelled
                    || self.policy.rank(&e.job, self.tick - e.since) < rank
                    || !self.catalog.plans.iter().enumerate().any(|(i, p)| {
                        self.candidate(e, i, p)
                            && p.compute.iter().any(|d| plan.compute.contains(d))
                    })
                {
                    return None;
                }
                let (finish, _) = self.cost_range(e);
                Some(((left - finish.unwrap_or(left)).max(0.), e.job.id.as_str()))
            })
            .collect();
        margins.sort_by(|a, b| a.0.total_cmp(&b.0));
        margins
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

    /// An optional rebuild occupies the same turn as inference.
    pub(super) fn renewal_fits_deadlines(
        &self,
        e: &Entry,
        i: usize,
        setup: Option<f64>,
        now: Instant,
    ) -> bool {
        let own = e.remaining_ms(now);
        let competitors = self.competing_margins(e, &self.catalog.plans[i], now);
        if own.is_none() && competitors.is_empty() {
            return true;
        }
        let Some((turn, horizon)) = self.costs(e, i, &e.next_stage()) else {
            return false;
        };
        setup.is_some_and(|ms| {
            own.is_none_or(|left| horizon + ms <= left)
                && competitors
                    .first()
                    .is_none_or(|(margin, _)| turn + ms <= *margin)
        })
    }

    /// Merge timed rows by latest start with FIFO ordinary rows in the same priority/aging cohort.
    /// Lending covers one turn. Admission is re-evaluated when the device reaches a safe point.
    pub(super) fn order_deadlines<'a>(&self, group: &mut [(QueueRank, &'a Entry)], now: Instant) {
        if group.len() < 2 || !group.iter().any(|(_, e)| e.job.deadline_ms.is_some()) {
            return;
        }
        let mut ordinary = VecDeque::new();
        let mut timed = Vec::new();
        for &(_, e) in group.iter() {
            let (finish, turn) = self.cost_range(e);
            if let Some(left) = e.remaining_ms(now) {
                timed.push((left - finish.unwrap_or(left), left, e));
            } else {
                ordinary.push_back((turn, e));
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
        ledger: &Ledger,
        available: &Memory,
        now: Instant,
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
                // Do not speculate on reclaiming memory. Require room even with the in-flight workspace charged.
                let extra = [&p.session_mib, e.workspace(p)];
                if self.unobserved_domains(&extra, false)
                    || !ledger.shortage(&extra).is_empty()
                    || available.iter().any(|(d, n)| {
                        extra[0]
                            .get(d)
                            .copied()
                            .unwrap_or(0)
                            .saturating_add(extra[1].get(d).copied().unwrap_or(0))
                            > *n
                    })
                {
                    return None;
                }
                let mut busy_ms = 0.0f64;
                for (&owner, active) in &self.residents {
                    let owner_plan = &self.catalog.plans[owner];
                    if !(active.maintenance || active.busy.is_some())
                        || !owner_plan.compute.iter().any(|d| p.compute.contains(d))
                    {
                        continue;
                    }
                    // Maintenance, cold starts and overrun dispatches have no predictable release here.
                    if active.maintenance || active.first_ack.is_none() || active.stage.is_none() {
                        return None;
                    }
                    let estimate = active.estimate_ms.or_else(|| {
                        (owner_plan.step_ms > 0)
                            .then_some(owner_plan.step_ms as f64 * active.dispatch_width as f64)
                    })?;
                    let remaining =
                        estimate - now_us.saturating_sub(active.dispatched_us) as f64 / 1000.;
                    if remaining <= 0. {
                        return None;
                    }
                    busy_ms = busy_ms.max(remaining);
                }
                let warm_ms = self.step_cost(i, stage)?;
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
