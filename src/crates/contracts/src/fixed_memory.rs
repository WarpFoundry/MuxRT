//! Per-instance memory envelope, expressed in physical domains rather than processor names.
use crate::{Catalog, ComputeDevice, Memory, Plan};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FixedMemory {
    /// Additional CUDA driver/library headroom above the initialized context.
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

/// Host protocol for backing this instance's memory grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum MemoryBacking {
    Unmanaged,
    CudaAsyncPool,
    WorkerFixed,
}

impl MemoryBacking {
    pub fn fixed(pool: Option<&str>) -> Self {
        match pool {
            Some(_) => Self::CudaAsyncPool,
            None => Self::WorkerFixed,
        }
    }
}

impl ComputeDevice {
    pub fn cuda_pool_domain<'a>(&'a self, queue: &'a str) -> Result<Option<&'a str>> {
        if queue.starts_with("cuda:") && self.memory_domains.iter().any(|d| d == queue) {
            return Ok(Some(queue));
        }
        if self.provider != "cuda" {
            return Ok(None);
        }
        let mut domains = self
            .memory_domains
            .iter()
            .filter(|d| d.starts_with("cuda:"));
        let domain = domains
            .next()
            .context("CUDA queue has no physical CUDA pool domain")?;
        ensure!(
            domains.next().is_none(),
            "CUDA queue has ambiguous fixed pool domains"
        );
        Ok(Some(domain))
    }
}

impl Catalog {
    pub fn cuda_pool_domain<'a>(&'a self, queue: &'a str) -> Result<Option<&'a str>> {
        if let Some(device) = self.compute_devices.get(queue) {
            return device.cuda_pool_domain(queue);
        }
        // ABI 1 catalogs may have no separate compute inventory.
        Ok((queue.starts_with("cuda:") && self.devices.contains_key(queue)).then_some(queue))
    }
}
