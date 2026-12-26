//! Apply a worker receipt to session state and publish its effects to the scheduler.
mod batch;

use super::{Action, Dispatcher, ObjectDemand, PlanExclusion, RequestFailure, StreamLoss};
use contracts::Progress;
use serde_json::{json, Value};
use std::{sync::Arc, time::Instant};

#[derive(PartialEq, Eq)]
enum RowResult {
    Advanced,
    Failed,
    Unopened,
}

struct RowReply {
    id: String,
    answer: Value,
    released_session: bool,
}

impl RowReply {
    fn into_reply(self) -> (String, Value) {
        (self.id, self.answer)
    }
}

impl Dispatcher {
    // A cooperative stop can report useful partial work. Keep its
    // accounting, but do not teach the predictor that an uninterrupted
    // turn will finish at the same boundary.
    fn timing_sample(&self, plan: usize, p: &Progress) -> bool {
        if p.output.is_none()
            && p.tokens == 0
            && p.input_boundary.is_none()
            && self
                .residents
                .get(&plan)
                .is_some_and(|r| r.yield_requested_us.is_some())
        {
            return false;
        }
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
            delta: None,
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
        let (id, mut reply) = result?.into_reply();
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
        let row = self.reject_row(a, error, ms)?;
        Some(self.finish_single_reply(a.plan(), row))
    }
    fn reject_row(&mut self, a: &Action, error: RequestFailure, ms: f64) -> Option<RowReply> {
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
            delta: None,
            input_boundary: None,
            telemetry: Value::Null,
        };
        let mut row = self.complete_row(a, p, ms, RowResult::Failed)?;
        if row.answer.get("error").is_none() {
            row.answer = failed_boundary.map_or_else(
                || json!({"error": error.to_string(),"error_kind":error.kind()}),
                |loss| loss.response(),
            );
        }
        Some(row)
    }
    pub fn complete(&mut self, a: &Action, progress: Progress, ms: f64) -> Option<(String, Value)> {
        if matches!(a, Action::Step { cold: false, .. } | Action::Input { .. })
            && self.timing_sample(a.plan(), &progress)
        {
            let index = a.plan();
            if matches!(a, Action::Step { start: Some(_), .. }) && progress.output.is_some() {
                self.observe_warm_tier(index, ms);
            }
            let resident = self.residents.get_mut(&index)?;
            if let Some(stage) = resident.stage.take() {
                if let Some(h) = resident.slots.as_mut() {
                    // Keep transfer stalls in end-to-end timings, but do not
                    // charge them again when estimating a resident final step.
                    let report = &progress.telemetry;
                    if report["state_slot"].is_object()
                        && report.get("slot_saved_bytes").is_none()
                        && report.get("slot_restored_bytes").is_none()
                        && ms > 0.
                        && ms.is_finite()
                    {
                        h.clean_turns.observe(stage.clone(), 1, ms);
                    }
                }
                self.measured
                    .entry(index)
                    .or_default()
                    .observe(stage, 1, ms);
            }
        }
        self.tick += 1;
        let row = self.complete_row(a, progress, ms, RowResult::Advanced)?;
        Some(self.finish_single_reply(a.plan(), row))
    }
    fn finish_single_reply(&mut self, plan: usize, row: RowReply) -> (String, Value) {
        if row.released_session {
            self.wake_peer_waiters(plan);
        }
        row.into_reply()
    }

    fn complete_row(
        &mut self,
        a: &Action,
        progress: Progress,
        ms: f64,
        outcome: RowResult,
    ) -> Option<RowReply> {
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
        resident.observe_slot(&id, &progress.telemetry, progress.output.is_some());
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
            // A safe point may report only partial work. Keep first-output
            // protection across those turns, but never renew it on resume.
            e.opening_served |= progress.tokens > 0
                || progress.delta.is_some()
                || progress.input_boundary.is_some();
        }
        let now = Instant::now();
        if !self.pending_warm.is_empty() {
            super::prewarm::after_turn(
                &mut self.pending_warm,
                &self.catalog.plans,
                plan,
                now,
                self.policy.prewarm_gap(),
            );
        }
        e.first_ack.get_or_insert(now);
        let deadline_expired = e.remaining_ms(now) == Some(0.);
        e.cancelled |= deadline_expired;
        // Sum successful warm single-row steps only. A transfer, mixed batch,
        // input boundary or interrupted sequence cannot supply an isolated cost.
        if e.service_sample.is_some()
            || (matches!(a, Action::Step { start: Some(_), .. })
                && self.catalog.plans[plan]
                    .service_timing_budget
                    .contains_key(&e.job.task))
        {
            e.service_sample = match a {
                Action::Step {
                    cold: false, start, ..
                } if outcome == RowResult::Advanced
                    && !e.cancelled
                    && e.failure.is_none()
                    && progress.input_boundary.is_none()
                    && ms.is_finite()
                    && ms > 0.
                    && resident.yield_requested_us.is_none() =>
                {
                    if start.is_some() && e.working_ms == 0. {
                        Some((plan, ms))
                    } else {
                        e.service_sample
                            .filter(|&(index, prev)| index == plan && prev == e.working_ms)
                            .map(|(_, prev)| (plan, prev + ms))
                    }
                }
                _ => None,
            };
            if progress.output.is_some() {
                if let Some((_, total)) = e.service_sample {
                    if let Some(stage) = e.service_stage(&self.catalog.plans[plan]) {
                        self.measured
                            .entry(plan)
                            .or_default()
                            .observe(stage, 1, total);
                    }
                }
            }
        }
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
        e.batch_offer = instance_batch::Offer::from_progress(
            &self.catalog.plans[plan],
            progress.batch_key,
            &progress.telemetry,
        );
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
            let mut row = json!({"turn":self.tick,"plan":self.catalog.plans[plan].id,"compute":self.catalog.plans[plan].compute,"phase":progress.phase,"tokens":progress.tokens,"work":progress.work,"ms":ms,"reserved_work_mib":resident.workspace,"batch_width":resident.dispatch_width,"estimated_step_ms":resident.estimate_ms,"batch_window_ms":resident.batch_window.map(|(_, ms)| ms),"dispatch_us":resident.dispatched_us,"finish_us":self.origin.elapsed().as_micros()});
            if let Some(us) = resident.yield_requested_us {
                row["yield_requested_us"] = json!(us);
            }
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
                e.batch_offer = None;
                return None;
            }
            return Some(RowReply {
                id,
                answer: e.input_boundary_reply(boundary.update),
                released_session: false,
            });
        }
        if released {
            let e = self.entries.remove(&id)?;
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
                result["request_accepted_us"] =
                    json!(e.submitted.duration_since(self.origin).as_micros());
                result["instance_lifecycle"] = self
                    .lifecycle
                    .iter()
                    .map(|(i, v)| (self.catalog.plans[*i].id.clone(), v.clone()))
                    .collect::<serde_json::Map<_, _>>()
                    .into();
            }
            return Some(RowReply {
                id,
                answer: result,
                released_session: outcome != RowResult::Unopened,
            });
        }
        // Only committed, continuing rows can publish an update. Never
        // consume the session slot or expose late output after cancellation.
        if outcome == RowResult::Advanced && !e.cancelled && e.failure.is_none() {
            if let Some(delta) = progress.delta {
                let mut answer = json!({});
                answer["delta"] = delta;
                return Some(RowReply {
                    id,
                    answer,
                    released_session: false,
                });
            }
        }
        None
    }
}
