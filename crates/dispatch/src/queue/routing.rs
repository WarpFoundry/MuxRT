//! Read-only request and plan ordering. Eligibility and costs come from the shared
//! catalog and runtime observations. Ranking does not bind a session or reserve memory.
use super::*;

impl Dispatcher {
    pub(super) fn ranked_entries(&self, now: Instant) -> (Vec<(QueueRank, &Entry)>, bool) {
        let order: Vec<_> = self
            .entries
            .values()
            .filter(|e| e.cancelled || (!e.input_wait && !e.awaiting_capture()))
            .collect();
        let mut runnable = BTreeMap::new();
        for entry in &order {
            if let Some(plan) = entry.bound {
                if !entry.cancelled && !entry.input_wait {
                    *runnable
                        .entry((plan, &entry.job.task, entry.job.priority))
                        .or_insert(0usize) += 1;
                }
            }
        }
        let mut ranked: Vec<_> = order
            .into_iter()
            .map(|e| {
                // A full execution width is already waiting on every compatible route. Give it a
                // turn before opening another session, but still try the open if nobody can advance.
                let defer_open = !runnable.is_empty()
                    && e.bound.is_none()
                    && e.parked.is_none()
                    && self
                        .catalog
                        .plans
                        .iter()
                        .enumerate()
                        .filter(|(i, plan)| {
                            !e.excluded_plans.contains_key(i)
                                && !e.open_blockers.contains(i)
                                && plan.accepts(&e.job)
                                && plan.compatible(&self.catalog)
                        })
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
            && ranked.iter().any(|(_, e)| e.job.deadline_ms.is_some());
        if has_deadlines {
            for group in ranked.chunk_by_mut(|a, b| a.0 == b.0) {
                self.order_deadlines(group, now);
            }
        }
        (ranked, has_deadlines)
    }

    pub(super) fn ranked_plans(
        &self,
        e: &Entry,
        stage: &Stage,
        now: Instant,
    ) -> Vec<(usize, &Plan)> {
        let mut candidates: Vec<_> = self
            .catalog
            .plans
            .iter()
            .enumerate()
            .filter(|(i, p)| self.candidate(e, *i, p))
            .collect();
        candidates.sort_by_key(|(i, p)| {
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
                self.policy
                    .route_key(p, warm, self.observed_turn(e, *i, stage), estimated_load),
            )
        });
        candidates
    }
}
