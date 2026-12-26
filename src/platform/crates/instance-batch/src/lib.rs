//! Select one instance's next batch from an immutable stream of eligible peers.
//! The caller owns readiness and resource admission. Each accepted prefix
//! stays compatible with the reserved leader when admission reduces width.
mod offer;
mod packing;
pub use offer::{opening_filter, opening_width, Offer};
pub use packing::packed_opening;

/// Rows belong to the same task, instance and priority class. The caller excludes
/// the leader and supplies each eligible row once, with a unique queue ticket.
pub trait Row {
    fn ticket(&self) -> u64;
    fn offer(&self) -> Option<&Offer>;
}

pub enum Turn<'a> {
    Open,
    Resume(&'a Offer),
}

/// Copy a tentative budget before testing time and memory. Dropping the
/// copy releases the proposed row's width, work and ceiling together.
#[derive(Clone, Copy)]
pub struct Budget<'a> {
    leader: Option<&'a Offer>,
    work: Option<offer::Work>,
    used: usize,
    limit: usize,
}

impl Budget<'_> {
    pub fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.used)
    }

    pub fn including(mut self, row: &impl Row) -> Option<Self> {
        if self.remaining() == 0 {
            return None;
        }
        self.used += 1;
        if let Some(leader) = self.leader {
            let peer = row.offer()?;
            if peer.group != leader.group
                || peer.work.is_some() != self.work.is_some()
                || peer.is_padded() != leader.is_padded()
            {
                return None;
            }
            if let Some(total) = &mut self.work {
                if !total.try_include(peer.work?, self.used) {
                    return None;
                }
            }
        }
        Some(self)
    }
}

impl<'l> Turn<'l> {
    /// Return all individually viable resume peers. Admission may pass over
    /// a slow peer, so width is charged only when a proposal is accepted.
    pub fn proposals<'a, R: Row + 'a>(
        &self,
        width: usize,
        eligible: impl Iterator<Item = &'a R>,
    ) -> (Budget<'l>, Vec<&'a R>) {
        let leader = match self {
            Self::Open => None,
            Self::Resume(o) => Some(*o),
        };
        let budget = Budget {
            leader,
            work: leader.and_then(|o| o.work),
            used: 1,
            limit: width,
        };
        if budget.remaining() == 0 {
            return (budget, Vec::new());
        }
        let mut peers = if leader.is_none() {
            opening_prefix(eligible, budget.remaining())
        } else {
            eligible
                .filter(|&row| budget.including(row).is_some())
                .collect()
        };
        peers.sort_unstable_by_key(|row| row.ticket());
        (budget, peers)
    }

    /// Width includes the leader. Only proposed peers are returned.
    pub fn peers<'a, R: Row + 'a>(
        &self,
        width: usize,
        eligible: impl Iterator<Item = &'a R>,
    ) -> Vec<&'a R> {
        let (mut budget, mut peers) = self.proposals(width, eligible);
        peers.retain(|&row| {
            if let Some(next) = budget.including(row) {
                budget = next;
                true
            } else {
                false
            }
        });
        peers
    }
}

// Openings can only admit a prefix. Keep the earliest tickets in chunks
// so a long backlog neither allocates a full peer list nor needs a full
// sort. Grow on demand even when the declared width is very large.
fn opening_prefix<'a, R: Row + 'a>(
    eligible: impl Iterator<Item = &'a R>,
    keep: usize,
) -> Vec<&'a R> {
    debug_assert!(keep > 0);
    let mut rows = Vec::new();
    let mut cutoff = None;
    let chunk = keep.saturating_mul(2);
    for row in eligible {
        if cutoff.is_some_and(|ticket| row.ticket() >= ticket) {
            continue;
        }
        rows.push(row);
        if rows.len() == chunk {
            let (_, last, _) = rows.select_nth_unstable_by_key(keep - 1, |r| r.ticket());
            cutoff = Some(last.ticket());
            rows.truncate(keep);
        }
    }
    if rows.len() > keep {
        rows.select_nth_unstable_by_key(keep, |r| r.ticket());
        rows.truncate(keep);
    }
    rows
}
