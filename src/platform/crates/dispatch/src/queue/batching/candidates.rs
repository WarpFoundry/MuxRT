//! Form one ordered set of eligible rows. The reserved leader cannot be displaced.
//! Candidate selection cannot grant memory, bind sessions or update timing history.
use super::super::{Dispatcher, Entry};

use instance_batch::{Offer, Row, Turn};

impl Row for Entry {
    fn ticket(&self) -> u64 {
        self.ticket
    }
    fn offer(&self) -> Option<&Offer> {
        self.batch_offer.as_ref()
    }
}

pub(super) struct Candidates<'a> {
    pub budget: instance_batch::Budget<'a>,
    pub first: &'a Entry,
    pub peers: Vec<&'a Entry>,
}

impl Dispatcher {
    pub(super) fn batch_candidates<const PREVIEW: bool>(
        &self,
        plan: usize,
        id: &str,
        resume: bool,
    ) -> Option<Candidates<'_>> {
        let first = &self.entries[id];
        let p = &self.catalog.plans[plan];

        let turn = if resume {
            Turn::Resume(first.batch_offer.as_ref()?)
        } else {
            Turn::Open
        };
        let expand = p
            .open_batch_expand
            .get(&first.job.task)
            .filter(|range| !resume && range.matches(&first.job.input));
        let limit = if resume {
            p.step_batch_limit(&first.job.task)
        } else {
            let declared = if expand.is_some() {
                p.step_batch_limit(&first.job.task)
            } else {
                p.initial_batch_limit(&first.job.task)
            };
            if declared > 1 {
                declared.min(self.free_session_slots(plan).saturating_add(1))
            } else {
                declared
            }
        };
        if limit < 2 && (resume || p.execution_tiers.is_empty()) {
            return None;
        }
        let eligible = self.entries.values().filter(|e| {
            e.job.id != id
                && !e.cancelled
                && e.ready_for_dispatch()
                && e.parked.is_none()
                && e.job.priority == first.job.priority
                && e.job.task == first.job.task
                && if resume {
                    e.bound == Some(plan) && e.cache_wait.is_none() && e.pending_input.is_none()
                } else {
                    e.bound.is_none()
                        && !e.excluded_plans.contains_key(&plan)
                        && !e.open_blockers.contains(&plan)
                        && p.accepts(&e.job)
                }
        });
        let (budget, mut peers) = turn.proposals(limit, eligible);
        // Preserve ticket order. A mismatched peer cannot be skipped to
        // assemble a wider opening behind it.
        if let Some(range) = expand {
            if peers.iter().any(|e| !range.matches(&e.job.input)) {
                peers.truncate(p.initial_batch_limit(&first.job.task) - 1);
            }
        }
        if !resume {
            if let Some(rule) = p.open_batch_work.get(&first.job.task) {
                if PREVIEW {
                    // Keep the live ticket window and skip only peers that exceed work.
                    let mut fits = instance_batch::opening_filter(rule);
                    let leader_fits = fits(&first.job.input);
                    peers.retain(|peer| leader_fits && fits(&peer.job.input));
                } else {
                    let inputs = std::iter::once(&first.job.input)
                        .chain(peers.iter().map(|peer| &peer.job.input));
                    peers.truncate(instance_batch::opening_width(rule, inputs).saturating_sub(1));
                }
            }
        }
        Some(Candidates {
            first,
            peers,
            budget,
        })
    }
}
