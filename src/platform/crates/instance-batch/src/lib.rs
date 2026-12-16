//! Select one instance's next batch from an immutable stream of eligible peers.
//! The caller owns readiness and resource admission. Every prefix of the proposal
//! remains compatible with the reserved leader, even if admission reduces width.
mod offer;
pub use offer::{opening_width, Offer};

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

impl Turn<'_> {
    /// Width includes the leader. Only proposed peers are returned.
    pub fn peers<'a, R: Row + 'a>(
        &self,
        width: usize,
        eligible: impl Iterator<Item = &'a R>,
    ) -> Vec<&'a R> {
        if width <= 1 {
            return Vec::new();
        }
        let mut peers: Vec<_> = eligible
            .filter(|row| match self {
                Self::Open => true,
                Self::Resume(leader) => row.offer().is_some_and(|peer| {
                    peer.group == leader.group
                        && peer.work.is_some() == leader.work.is_some()
                        && peer.is_padded() == leader.is_padded()
                }),
            })
            .collect();
        peers.sort_unstable_by_key(|row| row.ticket());
        if let Self::Resume(leader) = self {
            if let Some(mut total) = leader.work {
                let mut selected = 1;
                peers.retain(|row| {
                    let fits = selected < width
                        && row
                            .offer()
                            .and_then(|o| o.work)
                            .is_some_and(|work| total.try_include(work, selected + 1));
                    if fits {
                        selected += 1;
                    }
                    fits
                });
                return peers;
            }
        }
        peers.truncate(width - 1);
        peers
    }
}
