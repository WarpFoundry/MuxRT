//! Form one ordered set of eligible rows. The reserved leader cannot be displaced.
//! Candidate selection cannot grant memory, bind sessions or update timing history.
use super::super::{Dispatcher, Entry};

pub(super) struct Candidates<'a> {
    pub first: &'a Entry,
    pub peers: Vec<&'a Entry>,
}

impl Dispatcher {
    pub(super) fn batch_candidates(
        &self,
        plan: usize,
        id: &str,
        resume: bool,
    ) -> Option<Candidates<'_>> {
        let first = &self.entries[id];
        let p = &self.catalog.plans[plan];

        let offer = if resume {
            Some(first.batch_offer.as_ref()?)
        } else {
            None
        };
        let limit = if resume {
            p.step_batch_limit(&first.job.task)
        } else {
            let declared = p.batch.get(&first.job.task).copied().unwrap_or(1);
            if declared > 1 {
                declared.min(self.free_session_slots(plan).saturating_add(1))
            } else {
                declared
            }
        };
        if limit < 2 && (resume || p.execution_tiers.is_empty()) {
            return None;
        }
        let mut peers: Vec<_> = self
            .entries
            .values()
            .filter(|e| {
                e.job.id != id
                    && !e.cancelled
                    && e.ready_for_dispatch()
                    && e.parked.is_none()
                    && e.job.priority == first.job.priority
                    && e.job.task == first.job.task
                    && if let Some(leader) = offer {
                        e.bound == Some(plan)
                            && e.batch_offer.as_ref().is_some_and(|peer| {
                                peer.group == leader.group
                                    && peer.work.is_some() == leader.work.is_some()
                            })
                            && e.cache_wait.is_none()
                            && e.pending_input.is_none()
                    } else {
                        e.bound.is_none()
                            && !e.excluded_plans.contains_key(&plan)
                            && !e.open_blockers.contains(&plan)
                            && p.accepts(&e.job)
                    }
            })
            .collect();
        peers.sort_by_key(|e| e.ticket);
        if let Some(mut total) = offer.and_then(|o| o.work) {
            peers.retain(|peer| {
                peer.batch_offer
                    .as_ref()
                    .and_then(|o| o.work)
                    .is_some_and(|work| total.try_include(work))
            });
        }
        peers.truncate(limit.saturating_sub(1));
        Some(Candidates { first, peers })
    }
}
