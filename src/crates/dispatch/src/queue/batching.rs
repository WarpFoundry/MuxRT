//! Builds compatible batches within the current scheduling budget and settles per-row results.
use super::{grant_samples::GrantSamples, Action, Dispatcher, RequestFailure, RowResult};
use contracts::{Memory, Progress};
use serde_json::{json, Value};
use std::{cell::LazyCell, collections::BTreeSet, time::Instant};

impl Dispatcher {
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
            if first.batch_group.is_none() {
                return action;
            }
            p.step_batch_limit(&first.job.task)
        } else {
            p.batch
                .get(&first.job.task)
                .copied()
                .unwrap_or(1)
                .min(self.free_session_slots(*plan).saturating_add(1))
        };
        if limit < 2 && (resume || p.execution_tiers.is_empty()) {
            return action;
        }
        let mut peers: Vec<_> = self
            .entries
            .values()
            .filter(|e| {
                e.job.id != *id
                    && !e.cancelled
                    && e.parked.is_none()
                    && e.job.priority == first.job.priority
                    && e.job.task == first.job.task
                    && if resume {
                        e.bound == Some(*plan)
                            && e.batch_group == first.batch_group
                            && !e.input_wait
                            && e.cache_wait.is_none()
                            && e.pending_input.is_none()
                    } else {
                        e.bound.is_none()
                            && !e.excluded_plans.contains_key(plan)
                            && !e.open_blockers.contains(plan)
                            && p.accepts(&e.job)
                    }
            })
            .collect();
        peers.sort_by_key(|e| e.ticket);
        let eligible_width = limit.min(peers.len() + 1);
        let mut candidates = vec![&first.job];
        let mut accepted = 1;
        let mut blocked_memory = None;
        let mut blocked_time = None;
        let scan_tiers =
            !resume && (!p.execution_tiers.is_empty() || !p.batch_resident_mib.is_empty());
        let mut accepted_grant = Memory::new();
        let mut accepted_work = self.residents[plan].workspace.clone();
        let ledger = LazyCell::new(|| self.ledger());
        let samples = GrantSamples::new(self);
        // next_action already reserved the first row and its workspace.
        let initial = &self.residents[plan].workspace;
        let now = Instant::now();
        let margins = self.competing_margins(first, p, now);
        let mut selected = BTreeSet::new();
        let slice = self.catalog.batch_slice_ms.map(|ms| ms.get() as f64);
        let stage = first.stage(!resume);
        let mut deadline = self.step_deadline(first, *plan, &stage, now);
        let estimate = |width| {
            self.measured
                .get(plan)
                .and_then(|profile| profile.estimate(&stage, width))
                .or_else(|| (p.step_ms > 0).then_some(p.step_ms as f64 * width as f64))
        };
        // Loading occupies this same dispatch. The configured warm slice and a request's
        // remaining end-to-end deadline have different clocks.
        let load_ms = if *cold {
            self.last_load_ms(*plan).unwrap_or(p.load_ms as f64)
        } else {
            0.
        };
        let window = |deadline: Option<f64>| {
            self.policy
                .batch_window_ms(slice, deadline.map(|ms| (ms - load_ms).max(0.)))
        };
        let mut selected_window = window(deadline);
        for peer in peers.into_iter().take(limit - 1) {
            candidates.push(&peer.job);
            let width = candidates.len();
            let tier = (!resume)
                .then(|| p.execution_tier(width, candidates.iter().map(|r| r.as_ref())))
                .flatten();
            let measured = tier.and_then(|t| t.observed.as_ref());
            let candidate_deadline = deadline
                .into_iter()
                .chain(self.step_deadline(peer, *plan, &stage, now))
                .reduce(f64::min);
            let foreign = margins
                .iter()
                .find(|(_, id)| *id != peer.job.id && !selected.contains(id))
                .map(|(ms, _)| *ms);
            let candidate_window = window(
                candidate_deadline
                    .into_iter()
                    .chain(foreign)
                    .reduce(f64::min),
            );
            let cost = measured
                .map(|m| m.warm_ms.unwrap_or(m.elapsed_ms))
                .or_else(|| estimate(width));
            // Wider candidates contain every preceding row, including ones that
            // could not be dispatched at an intermediate width.
            selected.insert(peer.job.id.as_str());
            deadline = candidate_deadline;
            if (foreign.is_some() && cost.is_none())
                || candidate_window
                    .zip(cost)
                    .is_some_and(|(budget, ms)| ms > budget)
            {
                if !scan_tiers {
                    break;
                }
                blocked_time =
                    Some(json!({"width":width,"estimated_ms":cost,"window_ms":candidate_window}));
                continue;
            }
            let work = p.dispatch_workspace(
                *cold,
                measured.map_or_else(|| p.batch_workspace(width), |m| &m.workspace),
            );
            let mut peak = work.into_owned();
            let mut grant = Memory::new();
            if let Some(cost) = p.batch_resident_mib.get(&width).filter(|_| !resume) {
                grant = cost.clone();
                if let Some(held) = self.residents[plan].resident_widths.get(&width) {
                    grant.retain(|domain, _| !held.contains_key(domain));
                }
            }
            for (domain, amount) in &grant {
                let value = peak.entry(domain.clone()).or_default();
                *value = value.saturating_add(*amount);
            }
            let mut extra = peak.clone();
            if !resume {
                for (domain, mib) in &p.session_mib {
                    let value = extra.entry(domain.clone()).or_default();
                    *value = value.saturating_add(mib.saturating_mul((width - 1) as u64));
                }
            }
            for (domain, amount) in &mut extra {
                *amount = amount.saturating_sub(initial.get(domain).copied().unwrap_or(0));
            }
            let shortage = extra.iter().find_map(|(domain, &needed)| {
                // The first row already passed admission. A wider execution inside
                // that grant adds no claim on other instances' headroom.
                if needed == 0 {
                    return None;
                }
                let available = ledger
                    .unreserved(domain)
                    .min(samples.available().get(domain).copied().unwrap_or(u64::MAX));
                (needed > available).then_some((domain, needed, available))
            });
            if let Some((domain, needed, available)) = shortage {
                if !scan_tiers {
                    break;
                }
                blocked_memory = Some(
                    json!({"width":width,"domain":domain,"extra_needed_mib":needed,"extra_available_mib":available}),
                );
                // A larger measured tier can cost less than an unmeasured intermediate width.
                continue;
            }
            accepted = width;
            blocked_memory = None;
            blocked_time = None;
            accepted_work = peak;
            accepted_grant = grant;
            selected_window = candidate_window;
        }
        candidates.truncate(accepted);
        let tier = (!resume)
            .then(|| p.execution_tier(accepted, candidates.iter().map(|r| r.as_ref())))
            .flatten();
        let jobs: Vec<_> = candidates.into_iter().cloned().collect();
        let ms = tier
            .and_then(|t| t.observed.as_ref())
            .map(|m| m.warm_ms.unwrap_or(m.elapsed_ms))
            .or_else(|| estimate(accepted));
        let r = self.residents.get_mut(plan).unwrap();
        r.dispatch_width = accepted;
        r.estimate_ms = ms;
        r.batch_window_ms = selected_window;
        if scan_tiers {
            r.tier_decision = Some(
                json!({"id":tier.map(|t|&t.id),"width":accepted,"eligible_width":eligible_width,"source":
                if tier.is_some_and(|t|t.observed.is_some()) {"measured"} else {"declared"},
                "blocked_by_memory":blocked_memory,"blocked_by_time":blocked_time,"resident_grant_mib":accepted_grant}),
            );
        }
        if accepted == 1 {
            return action;
        }
        r.workspace = accepted_work;
        for job in &jobs[1..] {
            let e = self.entries.get_mut(&job.id).unwrap();
            e.in_step = true;
            e.begin_session_step();
            if !resume {
                e.first_dispatch_ms
                    .get_or_insert_with(|| e.submitted.elapsed().as_secs_f64() * 1000.);
                e.bound = Some(*plan);
            }
        }
        Action::Batch {
            plan: *plan,
            jobs,
            resident_grant: accepted_grant,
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
        self.finish_batch_with_report(action, items, ms, None)
    }

    pub fn finish_batch_with_report(
        &mut self,
        action: &Action,
        items: Vec<Result<Progress, String>>,
        ms: f64,
        report: Option<&Value>,
    ) -> Vec<(String, Value)> {
        let items = items
            .into_iter()
            .map(|row| row.map_err(RequestFailure::InvalidRequest))
            .collect();
        self.finish_worker_batch(action, items, ms, report)
    }

    pub fn finish_worker_batch(
        &mut self,
        action: &Action,
        items: Vec<Result<Progress, RequestFailure>>,
        ms: f64,
        report: Option<&Value>,
    ) -> Vec<(String, Value)> {
        let Action::Batch {
            plan,
            jobs,
            cold,
            resume,
            resident_grant,
        } = action
        else {
            return Vec::new();
        };
        // Coalescing reserved the grant alongside workspace before dispatch. Transfer
        // it into the instance charge on retention. Keep an ambiguous embedded
        // caller receipt charged until teardown. The service requires an explicit receipt.
        if !resident_grant.is_empty()
            && report.and_then(|v| v["batch_resident_ready"].as_bool()) != Some(false)
        {
            self.catalog.plans[*plan].forget_tier_measurements();
            let resident = self.residents.get_mut(plan).unwrap();
            resident
                .resident_widths
                .entry(jobs.len())
                .or_default()
                .extend(resident_grant.clone());
            let object = format!("batch-width-{}", jobs.len());
            for (domain, mib) in resident_grant {
                resident.reserve_object(domain, &object, *mib);
                if let Some(growth) = resident.recent_growth.get_mut(domain) {
                    growth.last_ack = Some(Instant::now());
                }
            }
        }
        if !*cold
            && resident_grant.is_empty()
            && items
                .iter()
                .all(|item| item.as_ref().is_ok_and(Self::advanced))
        {
            if !resume {
                self.observe_warm_tier(*plan, ms);
            }
            let stage = self.entries[&jobs[0].id].stage(!resume);
            self.measured
                .entry(*plan)
                .or_default()
                .observe(stage, jobs.len(), ms);
        }
        self.tick += 1;
        let any_rejected = items.iter().any(Result::is_err);
        let mut replies = Vec::new();
        for (job, item) in jobs.iter().zip(items) {
            self.residents.get_mut(plan).unwrap().busy = Some(job.id.clone());
            let step = Action::Step {
                plan: *plan,
                id: job.id.clone(),
                start: None,
                cold: *cold,
            };
            let result = match item {
                Ok(progress) => self.complete_row(&step, progress, ms, RowResult::Advanced),
                Err(error) => self.reject_row(&step, error, ms),
            };
            if let Some((id, answer)) = result {
                replies.push((id, answer));
            }
        }
        // Row-local observations cannot confirm backing after a sibling fails.
        // Only an instance-wide sample taken after the whole batch can restore the credit.
        let resident = self.residents.get_mut(plan).unwrap();
        if any_rejected {
            resident.forget_pool_backing();
        }
        if let Some(report) = report {
            resident.report_pools(report);
            if let Some(values) = report["reclaimable_mib"].as_object() {
                resident.trim_memory = true;
                for (domain, amount) in values {
                    resident.record_reclaimable(
                        domain,
                        amount,
                        &report["reclaim_reload_ms_per_mib"],
                    );
                }
            }
        }
        replies
    }
}
