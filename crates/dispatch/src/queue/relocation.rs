use super::*;

pub(super) struct Reservation {
    source: usize,
    target: usize,
    pub(super) amount: Memory,
    dispatched_us: u128,
}

impl Dispatcher {
    /// Wait for both compute domains to reach a safe point. Keep the original
    /// owner charged while the destination builds its independent copy.
    pub fn reserve_relocation(
        &mut self,
        id: &str,
        target_id: &str,
        staging_mib: u64,
    ) -> Result<Option<(usize, usize)>> {
        let e = self
            .entries
            .get(id)
            .ok_or_else(|| anyhow::anyhow!("unknown live request {id}"))?;
        ensure!(!e.cancelled, "request cancellation pending");
        ensure!(
            !self.relocations.contains_key(id),
            "transfer already active"
        );
        let source = e
            .bound
            .ok_or_else(|| anyhow::anyhow!("session has not started"))?;
        let target = self
            .catalog
            .plans
            .iter()
            .position(|p| p.id == target_id)
            .ok_or_else(|| anyhow::anyhow!("unknown destination {target_id}"))?;
        ensure!(source != target, "already on destination");
        let src = &self.catalog.plans[source];
        let dst = &self.catalog.plans[target];
        ensure!(
            src.model == dst.model && dst.accepts(&e.job),
            "destination conflicts with request constraints"
        );
        ensure!(
            self.residents.contains_key(&target),
            "destination must be resident"
        );
        if self.residents.iter().any(|(i, r)| {
            (r.busy.is_some() || r.maintenance)
                && self.catalog.plans[*i]
                    .compute
                    .iter()
                    .any(|d| src.compute.contains(d) || dst.compute.contains(d))
        }) {
            return Ok(None);
        }
        let mut amount = Memory::from([("cpu:0".into(), staging_mib)]);
        for m in [&dst.session_mib, &src.work_mib, &dst.work_mib] {
            for (domain, size) in m {
                let n = amount.entry(domain.clone()).or_default();
                *n = n
                    .checked_add(*size)
                    .ok_or_else(|| anyhow::anyhow!("reservation overflow"))?;
            }
        }
        let shortage = self.ledger().shortage(&[&amount]);
        ensure!(
            shortage.is_empty(),
            "insufficient transfer capacity {shortage:?}"
        );
        let free = self.available_for_grants();
        ensure!(
            amount
                .iter()
                .all(|(d, n)| free.get(d).is_none_or(|f| n <= f)),
            "insufficient observed transfer headroom"
        );
        self.residents.get_mut(&source).unwrap().maintenance = true;
        self.residents.get_mut(&target).unwrap().maintenance = true;
        self.relocations.insert(
            id.into(),
            Reservation {
                source,
                target,
                amount,
                dispatched_us: self.origin.elapsed().as_micros(),
            },
        );
        Ok(Some((source, target)))
    }

    pub fn finish_relocation(&mut self, id: &str, restored: bool, ms: f64) {
        let grant = self.relocations.remove(id).expect("active transfer");
        for i in [grant.source, grant.target] {
            self.residents.get_mut(&i).unwrap().maintenance = false;
        }
        if restored {
            for peer in self
                .entries
                .values_mut()
                .filter(|e| e.bound == Some(grant.source))
            {
                peer.cache_wait = None;
            }
        }
        let e = self.entries.get_mut(id).expect("bound transfer session");
        if restored {
            e.bound = Some(grant.target);
            e.first_ack = Some(Instant::now());
            e.batch_key = None;
            e.cache_wait = None;
            for resident in [grant.source, grant.target] {
                self.residents
                    .get_mut(&resident)
                    .unwrap()
                    .reclaimable
                    .clear();
            }
        }
        e.working_ms += ms;
        if e.job.trace {
            e.history.push(json!({"turn":self.tick,"phase":"relocate","tokens":0,"ms":ms,
                "dispatch_us":grant.dispatched_us,"finish_us":self.origin.elapsed().as_micros(),
                "resources":{"source":self.catalog.plans[grant.source].id,"target":self.catalog.plans[grant.target].id,
                "restored":restored,"reserved_mib":grant.amount}}));
        }
    }
}
