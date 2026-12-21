//! Resolve user deployment policy once, before scheduling or loading any model.
mod binding;
mod bridge;
pub use bridge::install_adapter_tools;
mod checkpoint;
mod device_binder;
mod devices;
mod fallback;
pub(crate) use devices::{
    configure_fixed_pool, driver_identity, free_memory, has_fixed_pool, process_usage,
    select_program,
};
mod index;
mod local;
mod residency;
#[cfg(feature = "scheduler")]
pub(crate) use residency::tune;
mod selection;
mod worker_launch;

use crate::Catalog;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

fn abi_json(value: &impl Serialize) -> Result<String> {
    // ABI 1 identity strings use compact ASCII JSON, including UTF-16 surrogate pairs.
    let mut canonical = String::new();
    for c in serde_json::to_string(value)?.chars() {
        if (' '..='~').contains(&c) {
            canonical.push(c)
        } else {
            for unit in c.encode_utf16(&mut [0; 2]) {
                use std::fmt::Write;
                write!(&mut canonical, "\\u{unit:04x}")?
            }
        }
    }
    Ok(canonical)
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    abi: u32,
    model: String,
    tasks: Vec<String>,
    files: Vec<String>,
    targets: BTreeMap<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quality: Option<Value>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Deployment {
    direct_stream: Option<contracts::DirectStream>,
    scheduler: Option<contracts::Scheduler>,
    #[serde(default)]
    memory_limits_mib: BTreeMap<String, std::num::NonZeroU64>,
    models: Vec<Value>,
    #[serde(default)]
    evict_idle_fixed: bool,
    step_slice_ms: Option<std::num::NonZeroU64>,
    #[serde(default)]
    offline: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Row {
    model: String,
    release_index: Option<String>,
    device: Option<String>,
    profile: Option<String>,
    revision: Option<String>,
    task: Option<String>,
    min_context: Option<u64>,
    quality: Option<contracts::Quality>,
    max_sessions: Option<u64>,
    outside_pool_mib: Option<u64>,
    worker_cpus: Option<Vec<u32>>,
    worker_python: Option<PathBuf>,
    fallback_package: Option<PathBuf>,
    fallback_python: Option<PathBuf>,
    prewarm: Option<bool>,
}
/// Resolve cloud rows against a supplied device-plugin inventory (also used by the catalog tool).
pub fn resolve_cloud(
    input: Value,
    inventory: Value,
    root: &Path,
    extension: &Value,
) -> Result<Value> {
    resolve(input, inventory, root, extension, &BTreeMap::new())
}

fn resolve(
    input: Value,
    mut inventory: Value,
    root: &Path,
    extension: &Value,
    local: &BTreeMap<PathBuf, index::Entry>,
) -> Result<Value> {
    let deployment: Deployment = serde_json::from_value(input)?;
    ensure!(!deployment.models.is_empty(), "provide at least one model");
    // Limit physical memory domains before ranking targets. Admission,
    // calibration and optional layouts all consume this same inventory.
    for (domain, limit) in deployment.memory_limits_mib {
        let capacity = inventory["devices"]
            .get_mut(&domain)
            .with_context(|| format!("unknown memory domain {domain}"))?;
        let discovered = capacity.as_u64().context("invalid domain capacity")?;
        *capacity = json!(discovered.min(limit.get()));
    }
    if let Some(stream) = deployment.direct_stream {
        inventory["direct_stream"] = json!(stream);
    }
    if let Some(scheduler) = deployment.scheduler {
        inventory["scheduler"] = json!(scheduler);
    }
    if deployment.evict_idle_fixed {
        inventory["evict_idle_fixed"] = json!(true);
    }
    if let Some(slice) = deployment.step_slice_ms {
        inventory["step_slice_ms"] = json!(slice);
    }
    let cache = std::path::absolute(crate::settings::cache_dir(root))?;
    let mut indexes = BTreeMap::new();
    let mut placements = BTreeSet::new();
    let mut groups = Vec::new();
    for mut raw in deployment.models {
        let package = if let Some(path) = raw.get("path") {
            let path = path.as_str().context("invalid model path")?;
            let entry = local
                .get(&root.join(path))
                .context("unexpected local model path")?;
            ensure!(raw.get("release_index").is_none(), "ambiguous model source");
            ensure!(
                raw.get("model")
                    .is_none_or(|name| name == &entry.spec.model),
                "model name differs from manifest"
            );
            raw.as_object_mut().unwrap().remove("path");
            raw["model"] = json!(entry.spec.model);
            Some(entry)
        } else {
            None
        };
        let mut row: Row = serde_json::from_value(raw)?;
        ensure!(
            row.profile.as_ref().is_none_or(|p| !p.trim().is_empty()),
            "empty target profile"
        );
        ensure!(
            row.min_context != Some(0) && row.max_sessions != Some(0),
            "positive context and session limits required"
        );
        ensure!(
            row.fallback_python.is_none() || row.fallback_package.is_some(),
            "fallback_python requires fallback_package"
        );
        ensure!(
            placements.insert((
                row.model.clone(),
                row.device.clone().unwrap_or_else(|| "gpu".into()),
                row.profile.clone()
            )),
            "duplicate model deployment"
        );
        ensure!(
            row.worker_python
                .as_ref()
                .is_none_or(|p| !p.to_string_lossy().trim().is_empty()),
            "worker_python must be a nonempty interpreter path"
        );
        for path in [
            &mut row.worker_python,
            &mut row.fallback_package,
            &mut row.fallback_python,
        ]
        .into_iter()
        .flatten()
        {
            *path = root.join(&*path)
        }
        let entries = if let Some(entry) = package {
            std::slice::from_ref(entry)
        } else {
            let url = row
                .release_index
                .as_ref()
                .context("missing release_index")?;
            if !indexes.contains_key(url) {
                indexes.insert(url.clone(), index::read(url, &cache, deployment.offline)?);
            }
            indexes[url].as_slice()
        };
        let choices = selection::candidates(entries, &row, &inventory, &cache, extension)?;
        groups.push((row.prewarm.unwrap_or(true), choices));
    }
    for (prewarm, cmd, plan) in selection::select(groups, &inventory)? {
        let id = plan["id"].as_str().context("missing plan id")?;
        let plugin = plan["plugin"].as_str().context("missing plugin")?;
        if let Some(previous) = inventory["plugins"].get(plugin) {
            ensure!(*previous == cmd, "conflicting worker definition {plugin}")
        }
        inventory["plugins"][plugin] = cmd;
        ensure!(
            inventory["release_resolution"].get(id).is_none(),
            "duplicate plan ID {id}"
        );
        inventory["release_resolution"][id] = json!({
            "model": plan["model"], "device": plan["compute"][0],
            "revision": plan["options"]["revision"], "route": plan["options"]["muxrt_resolution"]["route"]
        });
        if prewarm {
            inventory["prewarm"]
                .as_array_mut()
                .context("invalid prewarm inventory")?
                .push(json!(id))
        }
        inventory["plans"]
            .as_array_mut()
            .context("invalid plan inventory")?
            .push(plan);
    }
    Ok(inventory)
}

fn native_packages(input: &Value, root: &Path) -> Result<Option<BTreeMap<PathBuf, index::Entry>>> {
    let Some(rows) = input["models"].as_array() else {
        return Ok(None);
    };
    let mut packages = BTreeMap::new();
    for row in rows {
        if row.get("release_index").is_some() {
            continue;
        }
        let Some(path) = row["path"].as_str() else {
            return Ok(None);
        };
        if env::var_os("MUXRT_CATALOG_TOOL").is_some()
            || env::var_os("MUXRT_CATALOG_ADAPTERS").is_some()
        {
            return Ok(None);
        }
        let folder = root.join(path);
        if let std::collections::btree_map::Entry::Vacant(slot) = packages.entry(folder) {
            let Some(package) = local::native(slot.key())? else {
                return Ok(None);
            };
            slot.insert(package);
        }
    }
    Ok(Some(packages))
}

/// Paths inside the returned catalog are relative to the input file's directory.
pub fn load_catalog(path: &Path) -> Result<Catalog> {
    catalog(path, true)
}

fn catalog(path: &Path, finalize: bool) -> Result<Catalog> {
    let input: Value = serde_json::from_reader(fs::File::open(path)?)?;
    if input.get("plans").is_some() || input.get("models").is_none() {
        ensure!(finalize, "layout tuning requires a native deployment");
        return Ok(serde_json::from_value(input)?);
    }
    let root = path
        .canonicalize()?
        .parent()
        .context("deployment parent")?
        .to_owned();
    if let Some(packages) = native_packages(&input, &root)? {
        let (inventory, extension) = devices::discover()?;
        let mut catalog =
            serde_json::from_value(resolve(input, inventory, &root, &extension, &packages)?)?;
        if finalize {
            residency::resolve(&mut catalog, &root)?;
        }
        return Ok(catalog);
    }
    ensure!(finalize, "layout tuning requires a native deployment");
    let tool = bridge::tool("catalog.py")?;
    let mut command = if env::var_os("MUXRT_CATALOG_TOOL").is_some() {
        Command::new(tool)
    } else {
        let mut cmd = Command::new("python3");
        cmd.arg(tool);
        cmd
    };
    let out = command
        .arg("--deployment")
        .arg(path)
        .output()
        .context("start local catalog adapter")?;
    ensure!(
        out.status.success(),
        "deployment resolution failed: {}",
        String::from_utf8_lossy(&out.stderr).trim()
    );
    Ok(serde_json::from_slice(&out.stdout)?)
}
