//! Cross-process startup reservations for SDK, shared workers and calibration.
use crate::probe;
use anyhow::{ensure, Context, Result};
use contracts::{Catalog, Memory, Plan};
use rustix::fs::{flock, FlockOperation};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

pub fn startup_need(plan: &Plan) -> Memory {
    if plan.fixed_memory.is_some() {
        return plan.fixed_peak();
    }
    let mut need = plan.resident_mib.clone();
    for (d, n) in plan.load_workspace() {
        *need.entry(d.clone()).or_default() += n;
    }
    need
}

/// Cooperating launchers hold physical-domain locks through worker initialization.
pub fn launch_grant(
    cat: &Catalog,
    plan: &Plan,
    need: &Memory,
    root: &Path,
) -> Result<Vec<fs::File>> {
    let domains = launch_domains(cat, plan, need);
    let locks = launch_locks(&domains)?;
    check_free(cat, plan, root, &domains)?;
    Ok(locks)
}

pub(crate) fn launch_domains(cat: &Catalog, plan: &Plan, need: &Memory) -> Memory {
    // A compute queue can use shared host memory or several independently limited domains.
    let mut domains: Memory = need
        .iter()
        .filter(|(d, n)| **n > 0 && cat.devices.contains_key(*d))
        .map(|(d, n)| (d.clone(), *n))
        .collect();
    for d in plan.compute.iter().filter(|d| {
        d.starts_with("cuda:GPU-") && cat.devices.contains_key(*d) && cat.uses_domain(d, d)
    }) {
        domains.entry(d.clone()).or_default();
    }
    domains
}

/// The CUDA allocator takes a physical domain; a provider-owned worker can confirm its own backing.
pub(crate) fn fixed_cuda_domain<'a>(cat: &'a Catalog, queue: &'a str) -> Result<Option<&'a str>> {
    if queue.starts_with("cuda:")
        && cat.devices.contains_key(queue)
        && cat.uses_domain(queue, queue)
    {
        // ABI 1 catalogs may have no separate compute inventory.
        return Ok(Some(queue));
    }
    let Some(device) = cat
        .compute_devices
        .get(queue)
        .filter(|d| d.provider == "cuda")
    else {
        return Ok(None);
    };
    let mut domains = device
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

pub(super) fn domain_path(d: &str) -> Result<PathBuf> {
    // Older SDKs coordinate through this same directory. A second lock namespace
    // would let independent processes reserve the same device memory twice.
    let base = env::var_os("HOME")
        .map(|h| PathBuf::from(h).join(".cache"))
        .or_else(|| env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from))
        .context("no user directory for model launch coordination")?
        .join("edge-runtime/launch");
    fs::create_dir_all(&base)?;
    Ok(base.join(format!("{:x}", Sha256::digest(d.as_bytes()))))
}

pub(crate) fn launch_locks(domains: &Memory) -> Result<Vec<fs::File>> {
    let mut locks = Vec::new();
    // The same order applies to SDK, services and temporary profiling workers. Hardware
    // queues can be distinct while their initialization transients still share host RAM.
    let serial = domain_path("serial-initialization")?.with_extension("lock");
    let paths = std::iter::once(Ok(serial)).chain(domains.keys().map(|d| domain_path(d)));
    for path in paths {
        let path = path?;
        let lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)?;
        flock(&lock, FlockOperation::LockExclusive)?;
        locks.push(lock);
    }
    Ok(locks)
}

/// A cold launch exceeded the physical reading or configured deployment ceiling.
#[derive(Debug, Clone, Deserialize)]
pub struct LaunchDenied {
    pub domain: String,
    pub plan: String,
    #[serde(rename = "error")]
    message: String,
    pub last_boundary_next_sequence: Option<u64>,
    pub unconfirmed_input_sequence: Option<u64>,
}

impl std::fmt::Display for LaunchDenied {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for LaunchDenied {}

pub(crate) fn check_free(cat: &Catalog, plan: &Plan, root: &Path, domains: &Memory) -> Result<()> {
    let mut available = Memory::new();
    let mut fallback = domains.clone();
    for provider in cat.memory_probes.iter().flat_map(|p| p.values()) {
        if provider.domains.iter().any(|d| fallback.contains_key(d)) {
            let sample: Memory = probe::provider_sample(&provider.command, "launch memory", root)?;
            for d in &provider.domains {
                if fallback.remove(d).is_some() {
                    let free = sample
                        .get(d)
                        .with_context(|| format!("missing current free memory for {d}"))?;
                    available.insert(d.clone(), *free);
                }
            }
        }
    }
    available.extend(probe::available(&fallback));
    for (d, &n) in domains {
        let gpu = d.starts_with("cuda:GPU-");
        let budget = cat.devices.get(d).copied().unwrap_or(0);
        let kind = if gpu { "GPU" } else { "memory" };
        let reserve = if gpu { cat.gpu_reserve_mib } else { 0 };
        let (held, pending) = crate::launch_leases::outstanding(d)?;
        let own = startup_need(plan).get(d).copied().unwrap_or(0);
        let required = n.max(own.saturating_add(pending));
        let logical = held.saturating_add(own);
        let reading = if let Some(&free) = available.get(d) {
            if logical <= budget && n <= budget && reserve <= free && required <= free - reserve {
                continue;
            }
            format!(", free {free} MiB, reserve {reserve} MiB, fixed grants {held} MiB, outstanding {pending} MiB, shortfall {} MiB", required.saturating_sub(free.saturating_sub(reserve)).max(logical.max(n).saturating_sub(budget)))
        } else {
            // Older catalogs can describe a device solely by its static capacity.
            ensure!(!gpu && d != "cpu:0", "missing current free memory for {d}");
            if logical <= budget && n <= budget {
                continue;
            }
            String::new()
        };
        return Err(LaunchDenied {
            domain: d.clone(),
            plan: plan.id.clone(),
            last_boundary_next_sequence: None,
            unconfirmed_input_sequence: None,
            message: format!("{kind} admission denied for {} on {d}: need {n} MiB{reading}, device budget {budget} MiB", plan.id),
        }.into());
    }
    Ok(())
}
