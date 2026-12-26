//! Builds compatible batches within the current scheduling budget.
mod candidates;
use super::{grant_samples::GrantSamples, Action, Dispatcher};
use candidates::Candidates;
use contracts::{Memory, Request};
use serde_json::json;
use std::{borrow::Cow, sync::Arc};
use std::{cell::LazyCell, collections::BTreeSet, time::Instant};

/// Owned result of admission. Unselected peers never acquire a reservation.
struct Decision {
    jobs: Vec<Arc<Request>>,
    workspace: Memory,
    resident_grant: Memory,
    estimate_ms: Option<f64>,
    window: Option<(Instant, f64)>,
    tier: Option<serde_json::Value>,
}

impl Dispatcher {
    pub(super) fn has_resume_peers(&self, plan: usize, id: &str) -> bool {
        self.batch_candidates::<false>(plan, id, true)
            .is_some_and(|rows| !rows.peers.is_empty())
    }

    /// Read-only comparison before coalescing a freshly reserved opening.
    /// Return admitted IDs, never an executable action or a grant. This greedy
    /// preview is independent of the optional packed-round policy.
    pub fn preview_opening(&self, action: &Action) -> Option<Vec<String>> {
        let Action::Step {
            plan,
            id,
            cold,
            start: Some(request),
        } = action
        else {
            return None;
        };
        let first = self.entries.get(id)?;
        if !Arc::ptr_eq(request, &first.job)
            || first.cancelled
            || !first.in_step
            || self.residents.get(plan)?.busy.as_ref() != Some(id)
            || !self.catalog.plans[*plan]
                .open_batch_work
                .contains_key(&first.job.task)
        {
            return None;
        }
        let rows = self.batch_candidates::<true>(*plan, id, false)?;
        let decision = self.admit_batch(*plan, *cold, false, rows);
        Some(decision.jobs.iter().map(|r| r.id.clone()).collect())
    }

    pub fn coalesce(&mut self, action: Action) -> Action {
        self.coalesce_window::<false>(action)
    }

    /// Only the offline comparison host can execute the proposed ordering.
    #[cfg(feature = "opening-replay")]
    pub fn replay_opening(&mut self, action: Action) -> Action {
        self.coalesce_window::<true>(action)
    }

    fn coalesce_window<const FILL: bool>(&mut self, action: Action) -> Action {
        let Action::Step {
            plan,
            id,
            start,
            cold,
        } = &action
        else {
            return action;
        };
        let resume = start.is_none();
        let Some(rows) = self.batch_candidates::<FILL>(*plan, id, resume) else {
            return action;
        };
        // Time or memory can invalidate a whole packing proposal. Never
        // commit a partial bypass that lost its predicted round saving.
        let fallback = rows.fallback.map(|keep| Candidates {
            budget: rows.budget,
            first: rows.first,
            peers: rows.peers[..keep].to_vec(),
            fallback: None,
        });
        let proposed = rows.peers.len() + 1;
        let mut decision = self.admit_batch(*plan, *cold, resume, rows);
        if let Some(prefix) = fallback {
            if decision.jobs.len() != proposed {
                decision = self.admit_batch(*plan, *cold, resume, prefix);
            }
        }
        let Decision {
            jobs,
            workspace,
            resident_grant,
            estimate_ms,
            window,
            tier,
        } = decision;
        let r = self.residents.get_mut(plan).unwrap();
        r.dispatch_width = jobs.len();
        r.estimate_ms = estimate_ms;
        r.batch_window = window;
        r.tier_decision = tier;
        if jobs.len() == 1 {
            return action;
        }
        r.workspace = workspace;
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
            resident_grant,
            resume,
            cold: *cold,
        }
    }

    /// Compare prefixes without publishing tentative grants. An intermediate
    /// width may cost more than a wider, measured execution tier.
    fn admit_batch(&self, plan: usize, cold: bool, resume: bool, rows: Candidates<'_>) -> Decision {
        let Candidates {
            first,
            peers,
            mut budget,
            ..
        } = rows;
        let eligible_width = peers.len().min(budget.remaining()) + 1;
        let p = &self.catalog.plans[plan];
        let mut candidates = Vec::with_capacity(eligible_width);
        candidates.push(&first.job);
        let mut accepted = 1;
        let mut blocked_memory = None;
        let mut blocked_time = None;
        let scan_tiers =
            !resume && (!p.execution_tiers.is_empty() || !p.batch_resident_mib.is_empty());
        let mut accepted_grant = Memory::new();
        let mut accepted_work: Cow<'_, Memory> = Cow::Owned(Memory::new());
        let ledger = LazyCell::new(|| self.ledger());
        let samples = GrantSamples::new(self);
        let available = |domain: &str| {
            ledger
                .unreserved(domain)
                .min(samples.available().get(domain).copied().unwrap_or(u64::MAX))
        };
        // next_action already reserved the first row and its workspace.
        let initial = &self.residents[&plan].workspace;
        let now = Instant::now();
        // No expansion means no competing-row forecast. The single-step
        // budget still accounts for other deadlines at dispatch.
        let margins = if peers.is_empty() {
            Vec::new()
        } else {
            self.competing_margins(first, p, now)
        };
        let mut selected = BTreeSet::new();
        let slice = self.catalog.batch_slice_ms.map(|ms| ms.get() as f64);
        let mut stage = first.planned_stage(!resume, p);
        let mut deadline = self.step_deadline(first, plan, &stage, now);
        let estimate = |stage: &super::Stage, width| {
            self.measured
                .get(&plan)
                .and_then(|profile| profile.estimate(stage, width))
                .or_else(|| (p.step_ms > 0).then_some(p.step_ms as f64 * width as f64))
        };
        // Loading occupies this same dispatch. The configured warm slice and a request's
        // remaining end-to-end deadline have different clocks.
        let load_ms = if cold {
            self.last_load_ms(plan).unwrap_or(p.load_ms as f64)
        } else {
            0.
        };
        let window = |deadline: Option<f64>| {
            self.policy
                .batch_window_ms(slice, deadline.map(|ms| (ms - load_ms).max(0.)))
        };
        let mut selected_window = window(deadline);
        let adaptive = (resume && self.catalog.adaptive_mixed_batches)
            .then(|| self.measured.get(&plan))
            .flatten();
        let mut accepted_cost = if resume { None } else { estimate(&stage, 1) };
        for peer in peers {
            if budget.remaining() == 0 {
                break;
            }
            let Some(next_budget) = budget.including(peer) else {
                continue;
            };
            candidates.push(&peer.job);
            let width = candidates.len();
            let tier = (!resume)
                .then(|| p.execution_tier(width, candidates.iter().map(|r| r.as_ref())))
                .flatten();
            let measured = tier.and_then(|t| t.observed.as_ref());
            let peer_stage = peer.planned_stage(!resume, p);
            let candidate_deadline = deadline
                .into_iter()
                .chain(self.step_deadline(peer, plan, &peer_stage, now))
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
            // A continuation has no additional session or resident charge.
            // Its workspace depends only on width and grows monotonically.
            // Check it before changing the forecast for the accepted rows.
            let resume_work = resume.then(|| p.dispatch_workspace(cold, p.batch_workspace(width)));
            if let Some(work) = &resume_work {
                let prior = if accepted == 1 {
                    initial
                } else {
                    accepted_work.as_ref()
                };
                if work.as_ref() != prior
                    && work.iter().any(|(domain, amount)| {
                        let extra =
                            amount.saturating_sub(initial.get(domain).copied().unwrap_or(0));
                        extra > 0 && extra > available(domain)
                    })
                {
                    break;
                }
            }
            // With no time constraint, only the final resumed group needs
            // an estimate. A timed rejection must restore its prior shape.
            let defer = resume && candidate_window.is_none() && foreign.is_none();
            let previous = (resume && (!defer || adaptive.is_some()) && stage != peer_stage)
                .then(|| stage.clone());
            if let (Some(profile), Some(prefix)) = (adaptive, previous.as_ref()) {
                stage.include(peer_stage.clone(), width);
                if profile.prefer_separate(prefix, &peer_stage, &stage, width, now) {
                    candidates.pop();
                    stage = previous.unwrap();
                    continue;
                }
            } else {
                stage.include(peer_stage, width);
            }
            let cost = if defer {
                None
            } else {
                measured
                    .map(|m| m.warm_ms.unwrap_or(m.elapsed_ms))
                    .or_else(|| estimate(&stage, width))
            };
            let too_slow = (foreign.is_some() && cost.is_none())
                || candidate_window
                    .zip(cost)
                    .is_some_and(|(budget, ms)| ms > budget);
            if too_slow && resume {
                // The skipped row remains a competitor for deadline slack.
                candidates.pop();
                if let Some(old) = previous {
                    stage = old;
                }
                continue;
            }
            // Opening tiers always price a prefix, even if an intermediate
            // width is more expensive than the next one.
            budget = next_budget;
            if !margins.is_empty() {
                selected.insert(peer.job.id.as_str());
            }
            deadline = candidate_deadline;
            if too_slow {
                if !scan_tiers {
                    break;
                }
                blocked_time =
                    Some(json!({"width":width,"estimated_ms":cost,"window_ms":candidate_window}));
                continue;
            }
            if let Some(work) = resume_work {
                accepted_work = work;
            } else {
                let mut peak = p.dispatch_workspace(
                    cold,
                    measured.map_or_else(|| p.batch_workspace(width), |m| &m.workspace),
                );
                let mut grant = Memory::new();
                if let Some(cost) = p.batch_resident_mib.get(&width) {
                    grant = cost.clone();
                    if let Some(held) = self.residents[&plan].resident_widths.get(&width) {
                        grant.retain(|domain, _| !held.contains_key(domain));
                    }
                }
                for (domain, amount) in &grant {
                    let value = peak.to_mut().entry(domain.clone()).or_default();
                    *value = value.saturating_add(*amount);
                }
                let shortage = opening_shortage(&peak, &p.session_mib, width, initial, available);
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
                accepted_work = peak;
                accepted_grant = grant;
            }
            accepted = width;
            accepted_cost = cost;
            blocked_memory = None;
            blocked_time = None;
            selected_window = candidate_window;
        }
        if resume && accepted_cost.is_none() {
            accepted_cost = estimate(&stage, accepted);
        }
        candidates.truncate(accepted);
        let tier = (!resume)
            .then(|| p.execution_tier(accepted, candidates.iter().map(|r| r.as_ref())))
            .flatten();
        let jobs: Vec<_> = candidates.into_iter().cloned().collect();
        let ms = tier
            .and_then(|t| t.observed.as_ref())
            .map(|m| m.warm_ms.unwrap_or(m.elapsed_ms))
            .or(accepted_cost);
        let tier = scan_tiers.then(|| {
                json!({"id":tier.map(|t|&t.id),"width":accepted,"eligible_width":eligible_width,"source":
                if tier.is_some_and(|t|t.observed.is_some()) {"measured"} else {"declared"},
                "blocked_by_memory":blocked_memory,"blocked_by_time":blocked_time,"resident_grant_mib":accepted_grant})
        });
        Decision {
            jobs,
            workspace: accepted_work.into_owned(),
            resident_grant: accepted_grant,
            estimate_ms: ms,
            window: selected_window.map(|ms| (now, ms)),
            tier,
        }
    }
}

// Merge the two domain lists without copying the workspace for every
// tentative width. Keep the first shortage in domain order for traces.
fn opening_shortage<'a>(
    peak: &'a Memory,
    session: &'a Memory,
    width: usize,
    initial: &Memory,
    available: impl Fn(&str) -> u64,
) -> Option<(&'a str, u64, u64)> {
    let mut work = peak.iter().peekable();
    let mut state = session.iter().peekable();
    loop {
        let domain = match (work.peek(), state.peek()) {
            (Some((a, _)), Some((b, _))) => *a.min(b),
            (Some((a, _)), None) | (None, Some((a, _))) => *a,
            (None, None) => return None,
        };
        let workspace = work
            .next_if(|(key, _)| *key == domain)
            .map_or(0, |(_, v)| *v);
        let per_row = state
            .next_if(|(key, _)| *key == domain)
            .map_or(0, |(_, v)| *v);
        let needed = workspace
            .saturating_add(per_row.saturating_mul((width - 1) as u64))
            .saturating_sub(initial.get(domain).copied().unwrap_or(0));
        if needed > 0 {
            let free = available(domain);
            if needed > free {
                return Some((domain, needed, free));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_shortage_merges_shared_and_disjoint_domains_in_order() {
        let work = Memory::from([("b".into(), 7), ("c".into(), 9)]);
        let state = Memory::from([("a".into(), 2), ("b".into(), 3), ("d".into(), u64::MAX)]);
        let initial = Memory::from([("b".into(), 8), ("c".into(), 9), ("d".into(), 2)]);
        for (free, expected) in [
            (3, Some(("a", 4, 3))),
            (4, Some(("b", 5, 4))),
            (5, Some(("d", u64::MAX - 2, 5))),
            (u64::MAX, None),
        ] {
            assert_eq!(
                opening_shortage(&work, &state, 3, &initial, |domain| {
                    assert_ne!(domain, "c", "already reserved");
                    free
                }),
                expected
            );
        }
        assert_eq!(
            opening_shortage(&work, &Memory::new(), 3, &initial, |_| panic!(
                "no new claim"
            )),
            None
        );
        assert_eq!(
            opening_shortage(&work, &Memory::new(), 3, &Memory::new(), |_| 7),
            Some(("c", 9, 7))
        );
    }
}
