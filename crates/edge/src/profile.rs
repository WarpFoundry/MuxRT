//! Device profiling uses the same isolated worker, weights, warmup and task ABI as inference.
use crate::{install, journal::Journal, probe, worker::Peer, worker_log::WorkerLog};
use anyhow::{ensure, Context, Result};
use contracts::{Catalog, Memory, Plan};
use rustix::fs::{flock, FlockOperation};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
};

const MIB: u64 = 1 << 20;

pub fn startup_need(plan: &Plan) -> Memory {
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

fn launch_domains(cat: &Catalog, plan: &Plan, need: &Memory) -> Memory {
    // A compute queue can use shared host memory or several independently limited domains.
    let mut domains: Memory = need
        .iter()
        .filter(|(d, n)| **n > 0 && cat.devices.contains_key(*d))
        .map(|(d, n)| (d.clone(), *n))
        .collect();
    for d in plan.compute.iter().filter(|d| d.starts_with("cuda:GPU-")) {
        domains.entry(d.clone()).or_default();
    }
    domains
}

fn launch_locks(domains: &Memory) -> Result<Vec<fs::File>> {
    let mut locks = Vec::new();
    for d in domains.keys() {
        let base = env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".cache"))
            .or_else(|| env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from))
            .context("no user directory for model launch coordination")?
            .join("edge-runtime/launch");
        fs::create_dir_all(&base)?;
        let path = base.join(format!("{:x}", Sha256::digest(d.as_bytes())));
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

fn check_free(cat: &Catalog, plan: &Plan, root: &Path, domains: &Memory) -> Result<()> {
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
        let reading = if let Some(&free) = available.get(d) {
            if n <= budget && reserve <= free && n <= free - reserve {
                continue;
            }
            format!(", free {free} MiB, reserve {reserve} MiB")
        } else {
            // Older catalogs can describe a device solely by its static capacity.
            ensure!(!gpu && d != "cpu:0", "missing current free memory for {d}");
            if n <= budget {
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

#[derive(Clone, Debug, Deserialize, Serialize)]
struct PoolSample {
    quota: u64,
    allocated: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Sample {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    resident_pool: Option<PoolSample>,
    driver_mib: u64,
    tensor_bytes: u64,
    reserved_bytes: u64,
    peak_reserved_bytes: u64,
    peak_tensor_bytes: u64,
    torch_version: String,
    cuda_version: String,
}
impl Sample {
    fn pending_pool_mib(&self) -> Result<u64> {
        let Some(pool) = &self.resident_pool else {
            return Ok(0);
        };
        Ok(pool
            .quota
            .checked_sub(pool.allocated)
            .context("measured resident pool allocation exceeds its quota")?
            .div_ceil(MIB))
    }

    fn peak_since(&self, before: &Sample) -> u64 {
        let overhead = |s: &Sample| s.driver_mib.saturating_sub(s.reserved_bytes / MIB);
        self.driver_mib.max(
            self.peak_reserved_bytes
                .div_ceil(MIB)
                .saturating_add(overhead(self).max(overhead(before))),
        )
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Report {
    key: String,
    pub device: String,
    pub resident_mib: u64,
    pub resident_with_pool_mib: u64,
    pub load_peak_mib: u64,
    pub forward_extra_mib: u64,
    pub cases: Vec<Value>,
    load: Sample,
    #[serde(skip)]
    reused: bool,
}

impl Report {
    pub fn receipt(&self) -> Value {
        let mut v = json!(self);
        v["source"] = json!(if self.reused { "cache" } else { "measured" });
        v
    }
}

pub fn bootstrap(plan: &Plan) -> Result<Plan> {
    let mut p = plan.clone();
    let Some(cfg) = &plan.memory_profile else {
        return Ok(p);
    };
    ensure!(
        plan.compute.len() == 1 && plan.compute[0].starts_with("cuda:GPU-"),
        "memory profile requires a single CUDA GPU"
    );
    ensure!(
        !cfg.cases.is_empty()
            && cfg.margin_percent <= 100
            && (plan.revision().is_some() || !cfg.runtime_revision.trim().is_empty()),
        "memory profile requires cases, margin 0..100, and an immutable model or runtime revision"
    );
    let mut transient = p.load_workspace().clone();
    for case in &cfg.cases {
        let w = case.inputs.len();
        ensure!(
            plan.tasks.contains(&case.task)
                && case.steps > 0
                && w > 0
                && (w == 1
                    || (case.steps == 1 && plan.batch.get(&case.task).is_some_and(|n| w <= *n))),
            "unsupported profiling task, steps or batch width for {}",
            case.task
        );
        for input in &case.inputs {
            let job: contracts::Request =
                serde_json::from_value(json!({"id":"profile","task":case.task,"input":input}))?;
            ensure!(
                plan.accepts(&job),
                "profiling input is outside the declared plan constraints for {}",
                case.task
            );
        }
        for d in plan
            .session_mib
            .keys()
            .chain(plan.batch_workspace(w).keys())
        {
            let n = plan
                .batch_workspace(w)
                .get(d)
                .copied()
                .unwrap_or(0)
                .saturating_add(
                    plan.session_mib
                        .get(d)
                        .copied()
                        .unwrap_or(0)
                        .saturating_mul(w as u64),
                );
            let v = transient.entry(d.clone()).or_default();
            *v = (*v).max(n);
        }
    }
    for (width, grant) in &plan.batch_resident_mib {
        if cfg.cases.iter().any(|case| case.inputs.len() == *width) {
            for (domain, mib) in grant {
                let n = transient.entry(domain.clone()).or_default();
                *n = n.saturating_add(*mib);
            }
        }
    }
    p.load_work_mib = transient;
    Ok(p)
}

fn cache_file(cat: &Catalog, plan: &Plan, root: &Path) -> Result<(String, PathBuf)> {
    let plugin = &cat.plugins[&plan.plugin];
    let mut hash = Sha256::new();
    hash.update(serde_json::to_vec(&(
        4,
        plan,
        plugin,
        &cat.features,
        root.canonicalize()?,
    ))?);
    for name in std::iter::once(plugin.program.as_path()).chain(plugin.args.iter().map(Path::new)) {
        if let Ok(meta) = root.join(name).metadata() {
            hash.update(serde_json::to_vec(&(meta.len(), meta.modified()?))?);
        }
    }
    if plugin.args.first().is_some_and(|arg| {
        [
            "runtime/package_worker.py",
            "small_gpu/worker.py",
            "qwen/runner.py",
        ]
        .iter()
        .any(|s| Path::new(arg).ends_with(s))
    }) {
        // Inspect installed metadata without importing torch or creating a device context.
        let command = contracts::Plugin {
            program: plugin.program.clone(),
            args: vec!["-c".into(), "import sys,json,importlib.metadata as m; print(json.dumps([sys.version,m.version('torch')]))".into()],
            env: plugin.env.clone(),
        };
        let fingerprint = probe::provider_sample::<Value>(&command, "runtime version", root).ok();
        hash.update(serde_json::to_vec(&fingerprint)?);
    }
    // A static deployment catalog can outlive a driver upgrade.
    hash.update(
        fs::read("/proc/driver/nvidia/version")
            .context("reading the active CUDA driver version")?,
    );
    let key = format!("{:x}", hash.finalize());
    let dir = env::var_os("EDGE_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(".edge-cache"));
    Ok((
        key.clone(),
        dir.join("memory-profiles").join(format!("{key}.json")),
    ))
}

pub fn cached(cat: &Catalog, plan: &Plan, root: &Path) -> Result<Option<Report>> {
    if plan.memory_profile.is_none() {
        return Ok(None);
    }
    let (key, file) = cache_file(cat, plan, root)?;
    match fs::read(file) {
        Ok(bytes) => {
            let Ok(mut r) = serde_json::from_slice::<Report>(&bytes) else {
                return Ok(None);
            };
            if r.key != key || plan.compute.first() != Some(&r.device) {
                return Ok(None);
            }
            r.reused = true;
            Ok(Some(r))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub fn apply(plan: &Plan, r: &Report) -> Plan {
    let mut p = plan.clone();
    let cfg = plan.memory_profile.as_ref().expect("profiled plan");
    let padded = |n: u64| n.saturating_mul(100 + cfg.margin_percent).div_ceil(100);
    let d = &r.device;
    // Deferred shapes can acquire persistent graph/private allocator pools after base calibration.
    let resident_floor = if !plan.execution_tiers.is_empty() && cfg.resident_floor_mib == 0 {
        plan.resident_mib.get(d).copied().unwrap_or(0)
    } else {
        cfg.resident_floor_mib
    };
    let resident = padded(r.resident_with_pool_mib).max(resident_floor);
    p.resident_mib.insert(d.clone(), resident);
    p.profiled_headroom_mib
        .insert(d.clone(), resident.saturating_sub(r.load.driver_mib));
    if let Some(pool) = &r.load.resident_pool {
        p.profiled_pool_pending_mib.insert(
            d.clone(),
            pool.quota.saturating_sub(pool.allocated).div_ceil(MIB),
        );
    }
    if p.load_work_mib.is_empty() {
        p.load_work_mib = p.batch_workspace(1).clone();
    }
    let load = p.load_work_mib.entry(d.clone()).or_default();
    *load = (*load).max(padded(r.load_peak_mib).saturating_sub(resident));
    // Keep declared bounds for workloads beyond the measured input envelopes.
    let floor = padded(r.forward_extra_mib);
    for m in std::iter::once(&mut p.work_mib)
        .chain(p.batch_work_mib.iter_mut())
        .chain(p.phase_work_mib.values_mut())
        .chain(
            p.input_workspace
                .values_mut()
                .flat_map(|v| v.tiers.iter_mut().map(|t| &mut t.work_mib)),
        )
    {
        if floor > 0 {
            let n = m.entry(d.clone()).or_default();
            *n = (*n).max(floor);
        }
    }
    p
}

fn sample(peer: &mut Peer, d: &str, reset: bool) -> Result<Sample> {
    Ok(serde_json::from_value(peer.checked(
        json!({"op":"profile_memory","domain":d,"reset":reset}),
    )?)?)
}

pub fn calibrate(
    cat: &Catalog,
    plan: &Plan,
    root: &Path,
    journal: Journal,
    managed_need: Option<&Memory>,
) -> Result<Report> {
    let initial = bootstrap(plan)?;
    let bootstrap_need = startup_need(&initial);
    let domains = launch_domains(cat, plan, managed_need.unwrap_or(&bootstrap_need));
    let _locks = launch_locks(&domains)?;
    // A concurrent launcher may have published the same profile while this one waited.
    if let Some(r) = cached(cat, plan, root)? {
        return Ok(r);
    }
    check_free(cat, plan, root, &domains)?;
    let cfg = plan
        .memory_profile
        .as_ref()
        .context("missing profile cases")?;
    let (key, file) = cache_file(cat, plan, root)?;
    let (program, installed) = install::materialize(&cat.plugins[&plan.plugin], plan, root)?;
    let mut peer = Peer::start(&program, &installed, root, WorkerLog::new(journal, plan))?;
    let d = &plan.compute[0];
    let initial = sample(&mut peer, d, true)?;
    peer.load_model(&installed)?;
    let load = sample(&mut peer, d, false)?;
    let mut report = Report {
        key,
        device: d.clone(),
        resident_mib: load.driver_mib,
        resident_with_pool_mib: load.driver_mib.saturating_add(load.pending_pool_mib()?),
        load_peak_mib: load.peak_since(&initial),
        forward_extra_mib: 0,
        reused: false,
        cases: Vec::new(),
        load,
    };
    let mut highest_forward = report.resident_mib;
    for (i, case) in cfg.cases.iter().enumerate() {
        let before = sample(&mut peer, d, true)?;
        let jobs: Vec<_> = case
            .inputs
            .iter()
            .enumerate()
            .map(|(row, input)| {
                json!({
            "id":format!("profile-{i}-{row}"),"task":case.task,"model":plan.model,"input":input})
            })
            .collect();
        let mut steps = 0;
        if jobs.len() > 1 {
            steps = 1;
            let mut command = json!({"op":"batch","requests":jobs});
            if let Some(grant) = plan.batch_resident_mib.get(&jobs.len()) {
                command["resident_grant_mib"] = json!(grant);
            }
            let rows = peer.checked(command)?;
            let rows = rows.as_array().context("invalid profiling batch reply")?;
            ensure!(
                rows.len() == jobs.len()
                    && rows
                        .iter()
                        .zip(&jobs)
                        .all(|(r, j)| r["id"] == j["id"] && !r["ok"]["output"].is_null()),
                "profiling batch failed"
            );
        } else {
            let job = &jobs[0];
            peer.checked(json!({"op":"open","request":job}))?;
            let mut done = false;
            for _ in 0..case.steps {
                let step = peer.checked(json!({"op":"tick","id":job["id"]}))?;
                ensure!(
                    step["telemetry"]["cache_wait_domain"].is_null(),
                    "dummy forward blocked on cache growth"
                );
                steps += 1;
                done = !step["output"].is_null();
                if done || !step["input_boundary"].is_null() {
                    break;
                }
            }
            if !done {
                peer.checked(json!({"op":"cancel","id":job["id"]}))?;
            }
        }
        let end = sample(&mut peer, d, false)?;
        let peak = end.peak_since(&before);
        // Persistent weights, library handles and allocator caches first touched by a forward
        // remain charged even while the instance waits for its next request.
        report.resident_mib = report.resident_mib.max(end.driver_mib);
        report.resident_with_pool_mib = report
            .resident_with_pool_mib
            .max(end.driver_mib.saturating_add(end.pending_pool_mib()?));
        highest_forward = highest_forward.max(peak);
        report
            .cases
            .push(json!({"task":case.task,"width":jobs.len(),"executed_steps":steps,"before_mib":before.driver_mib,
                "peak_mib":peak,"increase_mib":peak.saturating_sub(before.driver_mib),
                "tensor_increase_bytes":end.peak_tensor_bytes.saturating_sub(before.tensor_bytes),"sample":end}));
    }
    report.forward_extra_mib = highest_forward.saturating_sub(report.resident_mib);
    drop(peer);
    let dir = file.parent().unwrap();
    fs::create_dir_all(dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut tmp, &report)?;
    tmp.flush()?;
    tmp.persist(file)?;
    Ok(report)
}

/// One terminal user dispatch, sampled in the worker that owns its allocations.
#[cfg(feature = "scheduler")]
pub fn measure_dispatch(
    instance: &mut crate::worker::Instance,
    plan: &Plan,
    tier: &contracts::ExecutionTier,
    a: &dispatch::queue::Action,
    budget: Option<dispatch::queue::StepBudget>,
) -> Result<(
    crate::worker::Outcome,
    Option<Result<contracts::TierObservation, String>>,
)> {
    use crate::worker::Outcome;
    let domain = &plan.compute[0];
    let before = match sample(&mut instance.peer, domain, true) {
        Ok(v) => v,
        Err(e) => {
            return Ok((
                instance.process_with_budget(a, budget)?,
                Some(Err(format!("{e:#}"))),
            ))
        }
    };
    let start = std::time::Instant::now();
    let result = instance.process_with_budget(a, budget)?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
    let terminal = match &result {
        Outcome::Advanced(p) => p.output.is_some(),
        Outcome::Batch(rows) | Outcome::ReportedBatch(rows, _) => rows
            .iter()
            .all(|v| v.as_ref().is_ok_and(|p| p.output.is_some())),
        _ => false,
    };
    if !terminal {
        return Ok((result, None));
    }
    let after = match sample(&mut instance.peer, domain, false) {
        Ok(v) => v,
        Err(e) => return Ok((result, Some(Err(format!("{e:#}"))))),
    };
    let peak = after.peak_since(&before);
    let tensor_growth = after
        .peak_tensor_bytes
        .saturating_sub(before.tensor_bytes)
        .div_ceil(MIB);
    let margin = plan
        .memory_profile
        .as_ref()
        .map_or(15, |m| m.margin_percent);
    let work = peak
        .saturating_sub(before.driver_mib)
        .max(tensor_growth)
        .saturating_mul(100 + margin)
        .div_ceil(100)
        .max(tier.floor_mib);
    let mut workspace = plan.batch_workspace(tier.width).clone();
    workspace.insert(domain.clone(), work);
    Ok((
        result,
        Some(Ok(contracts::TierObservation {
            workspace,
            peak_mib: peak,
            before_mib: before.driver_mib,
            after_mib: after.driver_mib,
            tensor_growth_mib: tensor_growth,
            elapsed_ms,
            warm_ms: None,
        })),
    ))
}
