use super::*;

enum Owner<'a> {
    Resident(usize),
    Workspace(usize),
    Host(usize, &'a str),
    Session(usize, &'a str),
    Transfer(&'a str, usize, usize),
}

impl Dispatcher {
    // Admission and inspection enumerate the same owners. The hot path never serializes them.
    fn charges(&self, mut visit: impl FnMut(Owner<'_>, &Memory)) {
        for (id, grant) in &self.relocations {
            visit(
                Owner::Transfer(id, grant.source, grant.target),
                &grant.amount,
            );
        }
        for (&i, r) in &self.residents {
            visit(Owner::Resident(i), &r.charged);
            if r.busy.is_some() || r.prewarming || r.parking {
                visit(Owner::Workspace(i), &r.workspace);
            }
        }
        for (id, e) in &self.entries {
            if let Some(h) = &e.parked {
                visit(Owner::Host(h.plan, id), &h.charge);
            }
            if let Some(i) = e.bound {
                visit(Owner::Session(i, id), &self.catalog.plans[i].session_mib);
            }
        }
    }

    pub(super) fn ledger(&self) -> Ledger<'_> {
        let mut ledger = Ledger::new(&self.catalog.devices);
        self.charges(|_, amount| ledger.charge(amount));
        ledger
    }

    pub fn resources(&self) -> Value {
        let mut owners = Vec::new();
        let mut ledger = Ledger::new(&self.catalog.devices);
        let plans = &self.catalog.plans;
        self.charges(|owner,amount| {
            ledger.charge(amount);
            let mut row=match owner {
                Owner::Host(i,id)=>json!({"kind":"host_checkpoint","plan":plans[i].id,"request":id}),
                Owner::Transfer(id,src,dst)=>json!({"kind":"transfer","request":id,"source":plans[src].id,"target":plans[dst].id}),
                Owner::Resident(i)=>json!({"kind":"resident","plan":plans[i].id}),
                Owner::Workspace(i)=>json!({"kind":"workspace","plan":plans[i].id}),
                Owner::Session(i,id)=>json!({"kind":"session","plan":plans[i].id,"request":id}),
            };
            row["reserved_mib"]=json!(amount);
            owners.push(row);
        });
        let sampled = self.available_for_grants();
        let domains: BTreeMap<_, _> = self
            .catalog
            .devices
            .iter()
            .map(|(d, limit)| {
                let reserved = ledger.reserved(d);
                let remaining = limit.saturating_sub(reserved);
                let grantable = sampled
                    .get(d)
                    .map_or(remaining, |free| remaining.min(*free));
                (
                    d,
                    json!({"limit_mib":limit,"reserved_mib":reserved,"unreserved_mib":remaining,
                "observed_free_mib":self.headroom.get(d),"grantable_mib":grantable}),
                )
            })
            .collect();
        json!({"domains":domains,"owners":owners,"compute_devices":self.catalog.compute_devices,"device_probe_errors":self.catalog.device_probe_errors,
            "probe_age_ms":(!self.headroom.is_empty()).then(|| self.probe_started.elapsed().as_millis())})
    }
}
