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
            if let Some(total) = self.used.get_mut(id) {
                *total = total.saturating_add(*mib);
            } else {
                self.used.insert(id.clone(), *mib);
            }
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
        self.projected(domain, additions)
            .saturating_sub(self.capacity.get(domain).copied().unwrap_or(0))
    }
    fn projected(&self, domain: &str, additions: &[&Memory]) -> u64 {
        additions
            .iter()
            .fold(self.reserved(domain), |total, amount| {
                total.saturating_add(amount.get(domain).copied().unwrap_or(0))
            })
    }
    pub fn shortage(&self, additions: &[&Memory]) -> Vec<String> {
        // One dispatch can add workspace, restore growth, residency, a session
        // and cache growth. Aggregate larger public submissions in a single pass.
        if additions.len() > 5 {
            let mut combined = self.clone();
            for amount in additions {
                combined.charge(amount);
            }
            return combined.shortage(&[]);
        }
        // Admission usually fits. Inspect only participating physical domains
        // and allocate names only when the caller needs a shortage report.
        let mut shortage = Vec::new();
        for domain in self
            .used
            .keys()
            .chain(additions.iter().flat_map(|m| m.keys()))
        {
            if self
                .capacity
                .get(domain)
                .is_none_or(|limit| self.projected(domain, additions) > *limit)
            {
                shortage.push(domain);
            }
        }
        shortage.sort_unstable();
        shortage.dedup();
        shortage.into_iter().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shortages_include_unknown_and_already_overdrawn_domains_once_in_order() {
        let capacity = Memory::from([("host".into(), 8), ("gpu".into(), u64::MAX)]);
        let mut ledger = Ledger::new(&capacity);
        ledger.charge(&Memory::from([
            ("host".into(), 9),
            ("gpu".into(), u64::MAX),
        ]));
        let demand = Memory::from([("unknown".into(), 0), ("host".into(), 1), ("gpu".into(), 1)]);
        assert_eq!(ledger.shortage(&[&demand, &demand]), ["host", "unknown"]);
        assert_eq!(ledger.shortage(&[]), ["host"]);
        assert_eq!(ledger.shortage(&[&demand; 128]), ["host", "unknown"]);
        let shared = Memory::from([("host".into(), 1)]);
        assert_eq!(
            Ledger::new(&capacity).shortage(&[&shared; 8]),
            Vec::<String>::new()
        );
        assert_eq!(Ledger::new(&capacity).shortage(&[&shared; 9]), ["host"]);
    }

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
