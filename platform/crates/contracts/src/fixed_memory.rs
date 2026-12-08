//! Per-instance memory envelope, expressed in physical domains rather than processor names.
use crate::{Catalog, ComputeDevice, Memory, Plan};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FixedMemory {
    /// Additional device driver/library headroom above the initialized context.
    pub outside_pool_mib: u64,
}

impl Plan {
    pub fn fixed_peak(&self) -> Memory {
        let mut peak = self.resident_mib.clone();
        let mut forward = self.work_mib.clone();
        for budget in &self.batch_work_mib {
            for (domain, amount) in budget {
                let n = forward.entry(domain.clone()).or_default();
                *n = (*n).max(*amount);
            }
        }
        let mut growth = self.cache_growth_mib.clone();
        for budget in self.batch_resident_mib.values() {
            for (domain, amount) in budget {
                let n = growth.entry(domain.clone()).or_default();
                *n = n.saturating_add(*amount);
            }
        }
        for (domain, amount) in &self.session_mib {
            let slots = self.max_sessions.map_or(1, |x| x.get()) as u64;
            let n = forward.entry(domain.clone()).or_default();
            *n = n.saturating_add(amount.saturating_mul(slots));
        }
        for (domain, amount) in self.load_workspace() {
            let n = forward.entry(domain.clone()).or_default();
            *n = (*n).max(*amount);
        }
        for (domain, amount) in growth.into_iter().chain(forward) {
            let n = peak.entry(domain).or_default();
            *n = n.saturating_add(amount);
        }
        peak
    }

    /// All private workspace and sessions fit inside the grant already charged on startup.
    /// Keep the original per-phase plan for the worker, including package-visible budgets.
    pub fn for_accounting(mut self) -> Self {
        if self.fixed_memory.is_none() || self.worker_plan.is_some() {
            return self;
        }
        self.worker_plan = Some(Box::new(self.clone()));
        self.resident_mib = self.fixed_peak();
        self.cache_growth_mib.clear();
        self.batch_resident_mib.clear();
        self.load_work_mib.clear();
        self.work_mib.clear();
        self.session_mib.clear();
        self.batch_work_mib.clear();
        self.phase_work_mib.clear();
        self.lazy_session_domains.clear();
        self.execution_tiers.clear();
        self.input_workspace.clear();
        self.profiled_headroom_mib.clear();
        self.profiled_pool_pending_mib.clear();
        self
    }

    pub fn for_worker(&self) -> &Plan {
        self.worker_plan.as_deref().unwrap_or(self)
    }
}

/// Host protocol for backing this instance's memory grant. The wire names are frozen in
/// [`crate::abi1`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryBacking {
    Unmanaged,
    /// The grant lives in an allocator pool the device provider configures on its pool domain.
    DevicePool,
    WorkerFixed,
}

impl MemoryBacking {
    pub fn fixed(pool: Option<&str>) -> Self {
        match pool {
            Some(_) => Self::DevicePool,
            None => Self::WorkerFixed,
        }
    }
}

impl ComputeDevice {
    /// The allocator domain this queue pools memory in, or `None`.
    ///
    /// A provider declares it as `pool_domain` on the queue; queues without the declaration
    /// follow the ABI 1 rule.
    pub fn pool_domain<'a>(&'a self, queue: &'a str) -> Result<Option<&'a str>> {
        let Some(value) = self.properties.get("pool_domain") else {
            return crate::abi1::legacy_pool_domain(self, queue);
        };
        if value.is_null() {
            return Ok(None);
        }
        let domain = value
            .as_str()
            .with_context(|| format!("queue {queue} pool_domain must be a string or null"))?;
        ensure!(
            self.memory_domains.iter().any(|d| d == domain),
            "queue {queue} declares pool domain {domain} outside its memory domains"
        );
        Ok(Some(domain))
    }
}

impl Catalog {
    pub fn pool_domain<'a>(&'a self, queue: &'a str) -> Result<Option<&'a str>> {
        match self.compute_devices.get(queue) {
            Some(device) => device.pool_domain(queue),
            None => Ok(crate::abi1::legacy_catalog_pool_domain(self, queue)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn queue(row: serde_json::Value) -> ComputeDevice {
        serde_json::from_value(row).unwrap()
    }

    #[test]
    fn a_declared_pool_domain_wins_over_the_abi1_rule() {
        let row = |pool| {
            queue(
                json!({"ready": true, "provider": "acme", "memory_domains": ["acme:0", "cpu:0"],
                         "pool_domain": pool}),
            )
        };
        assert_eq!(
            row(json!("acme:0")).pool_domain("q").unwrap(),
            Some("acme:0")
        );
        assert_eq!(row(json!(null)).pool_domain("q").unwrap(), None);
        assert!(row(json!("acme:1")).pool_domain("q").is_err());
        let undeclared =
            queue(json!({"ready": true, "provider": "acme", "memory_domains": ["acme:0"]}));
        assert_eq!(undeclared.pool_domain("q").unwrap(), None);
    }

    #[test]
    fn memory_backing_keeps_its_abi1_wire_names() {
        for backing in [
            MemoryBacking::Unmanaged,
            MemoryBacking::DevicePool,
            MemoryBacking::WorkerFixed,
        ] {
            let wire = serde_json::to_value(backing).unwrap();
            assert_eq!(wire, json!(backing.wire_name()));
            assert_eq!(
                serde_json::from_value::<MemoryBacking>(wire).unwrap(),
                backing
            );
        }
        assert!(serde_json::from_value::<MemoryBacking>(json!("pooled")).is_err());
    }
}
