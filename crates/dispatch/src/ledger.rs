use contracts::Memory;

/// Derive usage from the current owners each scheduling turn. A reservation stays
/// charged during loading, running and unloading, until the executor acknowledges it.
#[derive(Clone)]
pub struct Ledger<'a> {
    capacity: &'a Memory,
    used: Memory,
}

impl<'a> Ledger<'a> {
    pub fn new(capacity: &'a Memory) -> Self {
        Self {
            capacity,
            used: Memory::new(),
        }
    }
    pub(crate) fn reserved(&self, domain: &str) -> u64 {
        self.used.get(domain).copied().unwrap_or(0)
    }
    pub(crate) fn unreserved(&self, domain: &str) -> u64 {
        self.capacity
            .get(domain)
            .copied()
            .unwrap_or(0)
            .saturating_sub(self.reserved(domain))
    }

    pub fn charge(&mut self, amount: &Memory) {
        for (id, mib) in amount {
            let total = self.used.entry(id.clone()).or_default();
            *total = total.saturating_add(*mib);
        }
    }
    /// Remove an existing owner's charge in a projected schedule.
    pub(crate) fn release(&mut self, amount: &Memory) {
        for (domain, size) in amount {
            *self
                .used
                .get_mut(domain)
                .expect("projected owner is charged") -= size;
        }
    }
    pub fn deficit(&self, domain: &str, additions: &[&Memory]) -> u64 {
        let used = self.reserved(domain);
        let projected = additions.iter().fold(used, |total, amount| {
            total.saturating_add(amount.get(domain).copied().unwrap_or(0))
        });
        projected.saturating_sub(self.capacity.get(domain).copied().unwrap_or(0))
    }
    pub fn shortage(&self, additions: &[&Memory]) -> Vec<String> {
        let mut projected = self.used.clone();
        for amount in additions {
            for (id, mib) in *amount {
                let total = projected.entry(id.clone()).or_default();
                *total = total.saturating_add(*mib);
            }
        }
        projected
            .into_iter()
            .filter_map(|(id, used)| {
                (self.capacity.get(&id).is_none_or(|limit| used > *limit)).then_some(id)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn co_resident_gpu_instances_share_one_budget() {
        let mem = |n| Memory::from([("gpu0".into(), n)]);
        let capacity = mem(300);
        let mut ledger = Ledger::new(&capacity);
        ledger.charge(&mem(120));
        ledger.charge(&mem(100));
        assert!(ledger.shortage(&[&mem(64), &mem(16)]).is_empty());
        assert_eq!(ledger.shortage(&[&mem(81)]), ["gpu0"]);
    }
}
