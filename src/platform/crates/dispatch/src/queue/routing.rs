//! Read-only request and plan ordering. Eligibility and costs come from the shared
//! catalog and runtime observations. Ranking does not bind a session or reserve memory.
use super::*;

/// Plan IDs are unique at validation. Standalone callers can still edit their catalog.
pub(super) struct PlanIds(BTreeMap<String, usize>);

impl PlanIds {
    pub(super) fn new(plans: &[Plan]) -> Result<Self> {
        let mut ids = BTreeMap::new();
        for (index, plan) in plans.iter().enumerate() {
            ensure!(
                ids.insert(plan.id.clone(), index).is_none(),
                "duplicate plan {}",
                plan.id
            );
        }
        Ok(Self(ids))
    }

    pub(super) fn find(&self, plans: &[Plan], id: &str) -> Option<usize> {
        self.0
            .get(id)
            .copied()
            .filter(|&i| plans.get(i).is_some_and(|p| p.id == id))
            .or_else(|| plans.iter().position(|p| p.id == id))
    }

    pub(super) fn candidates<'a>(
        &self,
        plans: &'a [Plan],
        job: &Request,
    ) -> impl Iterator<Item = (usize, &'a Plan)> {
        self.indices(plans, job).map(move |i| (i, &plans[i]))
    }

    fn indices(&self, plans: &[Plan], job: &Request) -> std::ops::Range<usize> {
        match &job.plan {
            Some(id) => self.find(plans, id).map_or(0..0, |i| i..i + 1),
            None => 0..plans.len(),
        }
    }
}

impl Entry {
    pub(super) fn service_stage(&self, plan: &Plan) -> Option<Stage> {
        let task = &self.job.task;
        let budget = self
            .job
            .input
            .pointer(plan.service_timing_budget.get(task)?)?
            .as_u64()?;
        let rows = self
            .job
            .input
            .pointer(plan.opening_timing_input.get(task)?)?
            .as_array()?
            .len();
        (budget > 0 && rows > 0).then(|| Stage {
            task: task.clone(),
            point: Point::Service { rows, budget },
        })
    }

    pub(super) fn ready_for_dispatch(&self) -> bool {
        !self.in_step && (self.cancelled || (!self.input_wait && !self.awaiting_capture()))
    }

    pub(super) fn opening_slack(&self, plan: &Plan) -> Option<u64> {
        if self.opening_served {
            return None;
        }
        let slack = plan.opening_slack_us.get(&self.job.task)?;
        plan.open_batch_expand
            .get(&self.job.task)?
            .matches(&self.job.input)
            .then_some(*slack)
    }
}

impl Dispatcher {
    /// Locate an explicit deployment plan without making an eligibility decision.
    pub fn plan_position(&self, id: &str) -> Option<usize> {
        self.plan_ids.find(&self.catalog.plans, id)
    }

    pub(super) fn single_session_fits(&self, plan: &Plan, cold: bool, job: &Request) -> bool {
        if cold && plan.needs_memory_profile() {
            return Ledger::new(&self.catalog.devices)
                .shortage(&[&plan.resident_mib, &plan.load_work_mib])
                .is_empty();
        }
        Ledger::new(&self.catalog.devices)
            .shortage(&[
                &plan.resident_mib,
                &plan.session_mib,
                &plan.dispatch_workspace(
                    cold,
                    if plan.execution_tier(1, std::iter::once(job)).is_some() {
                        plan.opening_workspace(job)
                    } else {
                        plan.batch_workspace(1)
                    },
                ),
            ])
            .is_empty()
    }

    pub(super) fn fits_alone(&self, index: usize, plan: &Plan, job: &Request) -> bool {
        plan.accepts(job)
            && plan.compatible(&self.catalog)
            && self.single_session_fits(plan, !self.residents.contains_key(&index), job)
    }

    pub(super) fn check_routes(
        &self,
        job: &Request,
        excluded: &BTreeMap<usize, PlanExclusion>,
    ) -> Result<()> {
        let mut earliest = None;
        for (i, p) in self
            .plan_ids
            .candidates(&self.catalog.plans, job)
            .filter(|(i, p)| !excluded.contains_key(i) && self.fits_alone(*i, p, job))
        {
            let wait = self.retry_ms(i);
            if wait == 0 {
                return Ok(());
            }
            if earliest.is_none_or(|(ms, _)| wait < ms) {
                earliest = Some((wait, &p.id));
            }
        }
        if let Some((ms, plan)) = earliest {
            bail!("instance {plan} in restart backoff; retry after {ms} ms");
        }
        for id in &job.devices {
            if let Some(device) = self.catalog.compute_devices.get(id) {
                if !device.ready && job.devices.iter().all(|d| !self.catalog.compute_ready(d)) {
                    bail!(
                        "device {id} unavailable: {}",
                        device.reason.as_deref().unwrap_or("provider not ready")
                    );
                }
            }
        }
        if let Some(plan) = job
            .plan
            .as_ref()
            .and_then(|id| self.plan_position(id).map(|i| &self.catalog.plans[i]))
        {
            for key in &plan.compute {
                if let Some(queue) = self.catalog.compute_devices.get(key).filter(|q| !q.ready) {
                    bail!(
                        "device {key} unavailable: {}",
                        queue.reason.as_deref().unwrap_or("provider not ready")
                    );
                }
            }
        }
        let mut deployments = self
            .catalog
            .plans
            .iter()
            .filter(|p| p.compatible(&self.catalog) && p.matches_deployment(job));
        let mut mismatches = Vec::new();
        for plan in deployments.clone().filter(|p| p.tasks.contains(&job.task)) {
            let Some(reason) = plan.input_error(job) else {
                bail!("no compatible plan fits physical device capacity");
            };
            mismatches.push(format!("plan {}: {reason}", plan.id));
        }
        if !mismatches.is_empty() {
            bail!("no compatible plan for input; {}", mismatches.join("; "));
        }
        if let Some(plan) = deployments.next() {
            bail!(
                "no compatible plan for task {}; plan {} supports {}",
                job.task,
                plan.id,
                plan.tasks.join(", ")
            );
        }
        if let Some(model) = &job.model {
            ensure!(
                self.catalog.plans.iter().any(|plan| &plan.model == model),
                "no compatible plan: model {model:?} is not deployed"
            );
        }
        bail!("no compatible plan fits physical device capacity")
    }

    /// Deny a cold plan blocked by lifetime grants. Opt-in idle retirement
    /// allows waiting for a future unload, never borrowing a live grant.
    pub fn fixed_capacity_denials(&mut self) -> Vec<(String, Value)> {
        if self.entries.is_empty()
            || !self
                .residents
                .keys()
                .any(|&i| self.catalog.plans[i].fixed_memory.is_some())
        {
            return Vec::new();
        }
        let held = std::cell::LazyCell::new(|| {
            resources::fixed_grant_ledger(&self.catalog, &self.residents)
        });
        let mut replies = Vec::new();
        self.entries.retain(|id,e| {
            if e.bound.is_some() || e.parked.is_some() || e.cancelled { return true; }
            let mut last = None;
            for (i, p) in self.plan_ids.candidates(&self.catalog.plans, &e.job).filter(|(i, p)| {
                !e.excluded_plans.contains_key(i) && p.accepts(&e.job) && p.compatible(&self.catalog)
            }) {
                if p.fixed_memory.is_none() || self.residents.contains_key(&i) { return true; }
                let shortage = held.shortage(&[&p.resident_mib]);
                if shortage.is_empty() { return true; }
                let d = &shortage[0];
                last = Some(json!({"id":id,"plan":p.id,"error_kind":"launch_capacity_denied","domain":d,
                    "needed_mib":p.resident_mib[d],"available_mib":held.unreserved(d),
                    "shortfall_mib":held.deficit(d,&[&p.resident_mib]),"error":"insufficient unreserved memory for fixed instance"}));
            }
            if let Some(reply) = last { replies.push((id.clone(),reply)); return false; }
            true
        });
        replies
    }

    pub(super) fn has_session_slot(&self, entry: &Entry, i: usize) -> bool {
        entry.bound == Some(i) || self.free_session_slots(i) > 0
    }

    pub(super) fn candidate(&self, entry: &Entry, i: usize, p: &Plan) -> bool {
        p.accepts(&entry.job)
            && (entry.bound.is_some() || !entry.open_blockers.contains(&i))
            && (!self.awaiting_start_samples(i) || self.residents.contains_key(&i))
            && self.live_route(entry, i, p)
    }

    pub(super) fn live_route(&self, entry: &Entry, i: usize, p: &Plan) -> bool {
        entry.bound.is_none_or(|owner| owner == i)
            && entry.parked.as_ref().is_none_or(|h| h.plan == i)
            && !self.awaiting_queue_probe(p)
            && !self.invalidated.contains_key(&i)
            && (p.compatible(&self.catalog) || (entry.cancelled && entry.bound == Some(i)))
            && !entry.excluded_plans.contains_key(&i)
            && self.retry_ms(i) == 0
            // A fresh cold start needs the model, session and startup workspace together.
            // Warm sessions and checkpoint restores follow their own reservation paths.
            && (entry.parked.is_some() || self.residents.contains_key(&i)
                || self.single_session_fits(p, true, &entry.job))
    }

    pub(super) fn ranked_entries(&self, now: Instant) -> (Vec<(QueueRank, &Entry)>, bool) {
        // Only a fresh open compares its execution width with runnable sessions.
        // A bound turn keeps its owner and never consults this count.
        let runnable = std::cell::LazyCell::new(|| {
            let mut counts = BTreeMap::new();
            for entry in self
                .entries
                .values()
                .filter(|e| e.ready_for_dispatch() && !e.cancelled && !e.input_wait)
            {
                if let Some(plan) = entry.bound {
                    *counts
                        .entry((plan, &entry.job.task, entry.job.priority))
                        .or_insert(0usize) += 1;
                }
            }
            counts
        });
        let mut ranked: Vec<_> = self
            .entries
            .values()
            .filter(|e| e.ready_for_dispatch())
            .map(|e| {
                // A full execution width is already waiting on every compatible route. Give it a
                // turn before opening another session, but still try the open if nobody can advance.
                let defer_open = e.bound.is_none()
                    && e.parked.is_none()
                    && self.entries.len() > 1
                    && !runnable.is_empty()
                    && self
                        .plan_ids
                        .candidates(&self.catalog.plans, &e.job)
                        .filter(|(i, plan)| self.candidate(e, *i, plan))
                        .all(|(index, plan)| {
                            self.policy.ready_width(plan, &e.job).is_some_and(|width| {
                                runnable
                                    .get(&(index, &e.job.task, e.job.priority))
                                    .copied()
                                    .unwrap_or(0)
                                    >= width
                            })
                        });
                (
                    (
                        self.policy.schedules_deadlines() && !e.cancelled,
                        defer_open,
                        std::cmp::Reverse(self.policy.rank(&e.job, self.tick - e.since)),
                    ),
                    e,
                )
            })
            .collect();
        ranked.sort_by_key(|(rank, e)| (*rank, e.ticket));
        let has_deadlines = self.policy.schedules_deadlines()
            && ranked.iter().any(|(_, e)| e.scheduling_ms(now).is_some());
        let measured_opens = self.policy.orders_measured_opens();
        let targeted = ranked.len() > 1
            && self.policy.orders_targeted_opens()
            && self
                .catalog
                .plans
                .iter()
                .any(|p| !p.opening_slack_us.is_empty());
        if (measured_opens || targeted) && ranked.len() > 1 {
            for group in ranked.chunk_by_mut(|a, b| a.0 == b.0) {
                if !has_deadlines || group.iter().all(|(_, e)| e.scheduling_ms(now).is_none()) {
                    for cohort in group.chunk_by_mut(|a, b| a.1.since == b.1.since) {
                        self.order_opens(cohort, targeted, measured_opens);
                    }
                }
            }
        }
        if has_deadlines {
            for group in ranked.chunk_by_mut(|a, b| a.0 == b.0) {
                self.order_deadlines(group, now);
            }
        }
        (ranked, has_deadlines)
    }

    // Only compare tickets for the same queue. An unresolved placement leaves the
    // cohort in arrival order. Missing timing on a known queue affects that queue alone.
    // Session slots and headroom are checked by admission when it tries each entry.
    fn order_opens(&self, cohort: &mut [(QueueRank, &Entry)], targeted: bool, measured: bool) {
        if cohort.len() < 2 {
            return;
        }
        struct Open<'a> {
            slot: usize,
            entry: &'a Entry,
            warm: bool,
            slack: Option<u64>,
            cost: Option<f64>,
        }
        let mut queues = BTreeMap::new();
        for (ticket, &(_, entry)) in cohort.iter().enumerate() {
            if entry.cancelled || entry.bound.is_some() || entry.parked.is_some() {
                return;
            }
            let mut routes = self.candidate_routes(entry);
            let Some((i, plan)) = routes.next() else {
                return;
            };
            let [device] = plan.compute.as_slice() else {
                return;
            };
            if routes.next().is_some() {
                return;
            }
            let tickets = queues.entry(device).or_insert_with(Vec::new);
            let warm = self
                .residents
                .get(&i)
                .is_some_and(|r| !r.starting() && !r.maintenance && r.busy.is_none());
            let slack = if targeted {
                entry.opening_slack(plan)
            } else {
                None
            };
            let cost = if measured && warm {
                self.observed_turn(entry, i, &entry.next_stage())
            } else {
                None
            };
            tickets.push(Open {
                slot: ticket,
                entry,
                warm,
                slack,
                cost,
            });
        }
        for mut tickets in queues.into_values().filter(|group| group.len() > 1) {
            if !tickets.iter().all(|t| t.warm) {
                continue;
            }
            let compare_cost = measured && tickets.iter().all(|t| t.cost.is_some());
            if !compare_cost && tickets.iter().all(|t| t.slack.is_none()) {
                continue;
            }
            // Keep each queue's original positions. Stable sorts preserve
            // ticket order when neither time nor slack distinguishes opens.
            let slots: Vec<_> = tickets.iter().map(|t| t.slot).collect();
            if compare_cost {
                tickets.sort_by(|a, b| a.cost.unwrap().total_cmp(&b.cost.unwrap()));
            }
            if targeted {
                tickets.sort_by_key(|t| t.slack.unwrap_or(u64::MAX));
            }
            for (slot, ticket) in slots.into_iter().zip(tickets) {
                cohort[slot].1 = ticket.entry;
            }
        }
    }

    /// Routing and deadline forecasts use the same owner or user-selected plan.
    /// An unconstrained open must still consider all compatible deployments.
    fn route_indices(&self, e: &Entry) -> std::ops::Range<usize> {
        match e.bound.or_else(|| e.parked.as_ref().map(|h| h.plan)) {
            Some(i) => i..i + 1,
            None => self.plan_ids.indices(&self.catalog.plans, &e.job),
        }
    }

    pub(super) fn candidate_routes<'a, 'e>(
        &'a self,
        e: &'e Entry,
    ) -> impl Iterator<Item = (usize, &'a Plan)> + use<'a, 'e> {
        self.route_indices(e).filter_map(move |i| {
            let p = &self.catalog.plans[i];
            self.candidate(e, i, p).then_some((i, p))
        })
    }

    pub(super) fn rank_plans(
        &self,
        e: &Entry,
        stage: &Stage,
        now: Instant,
        candidates: &mut [(usize, &Plan)],
    ) {
        // Compare like horizons only. An incomplete cohort retains step ranking.
        let service = (stage.point == Point::Open
            && e.bound.is_none()
            && e.parked.is_none()
            && e.job.deadline_ms.is_none()
            && self.policy.rank_complete_service())
        .then(|| {
            let first = candidates.first()?.1;
            let shape = e.service_stage(first)?;
            let task = &e.job.task;
            candidates
                .iter()
                .all(|(i, p)| {
                    p.model == first.model
                        && p.service_timing_budget.get(task)
                            == first.service_timing_budget.get(task)
                        && p.opening_timing_input.get(task) == first.opening_timing_input.get(task)
                        && self
                            .measured
                            .get(i)
                            .and_then(|t| t.service_median(&shape, now))
                            .is_some()
                })
                .then_some(shape)
        })
        .flatten();
        let key = |(i, p): &(usize, &Plan)| {
            let warm = self.residents.contains_key(i);
            let fetch = self.fetch_cost(*i, now);
            let load = self.last_load_ms(*i);
            let estimated_load = match fetch {
                Some(ms) if ms > 0. => Some(load.unwrap_or(p.load_ms as f64) + ms),
                _ => load,
            };
            (
                self.policy.acquisition_class(
                    if warm {
                        None
                    } else {
                        self.availability.get(i).copied()
                    },
                    fetch.is_some(),
                ),
                self.policy.route_key(
                    p,
                    warm,
                    service
                        .as_ref()
                        .and_then(|s| self.measured.get(i)?.service_median(s, now))
                        .or_else(|| self.observed_turn(e, *i, stage)),
                    estimated_load,
                ),
            )
        };
        // A pair needs only one comparison. Larger sets reuse each route's
        // acquisition and execution forecast throughout this ranking pass.
        if candidates.len() <= 2 {
            candidates.sort_by_key(key);
        } else {
            candidates.sort_by_cached_key(key);
        }
    }
}
