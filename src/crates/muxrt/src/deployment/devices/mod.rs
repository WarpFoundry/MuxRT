//! Device providers own inventory, health commands and native target formats.
//!
//! The rest of the host reaches device families only through the helpers below, which look a
//! domain's family up in [`PROVIDERS`]. Vendor tools and environment names stay in the
//! provider modules.
mod cuda;
mod intel_npu;
use anyhow::{ensure, Context, Result};
use contracts::{Memory, Plugin};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// The deployment planner consumes a provider's worker contract for a supported target.
pub(super) struct NativeTarget {
    pub plugin: &'static str,
    pub worker: fn() -> std::path::PathBuf,
    pub bind: fn(&Value, &Value, &Value, &mut Value) -> Result<Option<Value>>,
}

struct Provider {
    id: &'static str,
    /// Domain family (`<family>:<device>`) of the queues this provider reports.
    family: &'static str,
    /// Placement class a row may request instead of an exact queue.
    class: &'static str,
    discover: fn(&mut Value) -> Result<()>,
    native_target: Option<fn(&Value) -> Option<NativeTarget>>,
    /// Pins a worker to one physical pool when its plan uses fixed memory.
    fixed_pool: Option<fn(&mut Plugin, &str) -> Result<()>>,
    /// Adds free MiB for the requested domains of this family.
    free_memory: Option<fn(&Memory, &mut Memory)>,
    /// Device memory each process holds in one domain, keyed by PID.
    process_usage: Option<fn(&str) -> Result<BTreeMap<u32, u64>>>,
    /// Bytes that change when the active driver changes.
    driver_identity: Option<fn() -> Result<Vec<u8>>>,
}

const PROVIDERS: &[Provider] = &[
    Provider {
        id: cuda::ID,
        family: cuda::FAMILY,
        class: "gpu",
        discover: cuda::discover,
        native_target: None,
        fixed_pool: Some(cuda::configure_pool),
        free_memory: Some(cuda::free_memory),
        process_usage: Some(cuda::process_usage),
        driver_identity: Some(cuda::driver_identity),
    },
    Provider {
        id: intel_npu::ID,
        family: intel_npu::FAMILY,
        class: "npu",
        discover: intel_npu::discover,
        native_target: Some(intel_npu::native_target),
        fixed_pool: None,
        free_memory: None,
        process_usage: None,
        driver_identity: None,
    },
];

fn family_of(domain: &str) -> Option<&'static Provider> {
    let (family, _) = domain.split_once(':')?;
    PROVIDERS.iter().find(|p| p.family == family)
}

/// The placement class of a built-in family's queue.
pub(crate) fn accelerator_class(domain: &str) -> Option<&'static str> {
    family_of(domain).map(|p| p.class)
}

/// Whether the domain's family pins fixed-memory workers to a physical pool.
pub(crate) fn has_fixed_pool(domain: &str) -> bool {
    family_of(domain).is_some_and(|p| p.fixed_pool.is_some())
}

/// Identity probes, calibration and inference must see the same fixed placement.
pub(crate) fn configure_fixed_pool(command: &mut Plugin, domain: &str) -> Result<()> {
    let configure = family_of(domain)
        .and_then(|p| p.fixed_pool)
        .with_context(|| format!("invalid fixed pool domain {domain}"))?;
    configure(command, domain)
}

/// Free MiB of the requested device domains whose family can report it.
pub(crate) fn free_memory(devices: &Memory, result: &mut Memory) {
    for provider in PROVIDERS {
        if let Some(sample) = provider.free_memory {
            if devices
                .keys()
                .any(|d| family_of(d).is_some_and(|p| p.id == provider.id))
            {
                sample(devices, result);
            }
        }
    }
}

/// Per-process device memory in a domain, or `None` when its family cannot attribute it.
pub(crate) fn process_usage(domain: &str) -> Option<Result<BTreeMap<u32, u64>>> {
    let usage = family_of(domain)?.process_usage?;
    Some(usage(domain))
}

/// Driver identity of every built-in family, in registry order.
pub(crate) fn driver_identity() -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for identity in PROVIDERS.iter().filter_map(|p| p.driver_identity) {
        bytes.extend(identity()?);
    }
    Ok(bytes)
}

pub(super) fn native_target(
    queue: &Value,
    target: &Value,
    extension: &Value,
) -> Option<NativeTarget> {
    let id = queue["provider"].as_str()?;
    // Older catalog adapters supplied only paths. Their Python registry knows the IDs.
    let legacy_overrides = extension.get("provider_overrides").is_none()
        && extension["device_plugins"]
            .as_array()
            .is_some_and(|paths| !paths.is_empty());
    if legacy_overrides || extension["provider_overrides"].get(id).is_some() {
        return None;
    }
    let provider = PROVIDERS.iter().find(|p| id == p.id)?;
    (provider.native_target?)(target)
}

pub(super) fn discover() -> Result<(Value, Value)> {
    let host_mib = crate::probe::host_memory_mib("MemTotal:").context("host memory unavailable")?;
    let mut inventory = json!({
        "version":1, "live_probe":true, "gpu_reserve_mib":128, "devices":{"cpu:0":host_mib}, "features":{},
        "compute_devices":{}, "compute_probes":{}, "plugins":{}, "plans":[], "prewarm":[]
    });
    if let Some(plugin) = crate::settings::text("DEVICE_INVENTORY") {
        let output = std::process::Command::new("timeout")
            .args(["10s", &plugin])
            .output()
            .context("start device inventory plugin")?;
        ensure!(
            output.status.success(),
            "device inventory plugin failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
        let report: Value = serde_json::from_slice(&output.stdout)?;
        for key in ["devices", "compute_devices"] {
            inventory[key] = report
                .get(key)
                .filter(|v| v.is_object())
                .with_context(|| format!("inventory requires {key}"))?
                .clone();
        }
        for key in [
            "features",
            "memory_probes",
            "compute_probes",
            "device_probe_errors",
        ] {
            if let Some(value) = report.get(key) {
                inventory[key] = value.clone()
            }
        }
        let mut extension = Value::Null;
        if let Some(overrides) = report.get("provider_overrides") {
            let entries = overrides
                .as_object()
                .context("provider_overrides must map provider IDs to entry files")?;
            for (id, file) in entries {
                ensure!(
                    !id.is_empty()
                        && file
                            .as_str()
                            .is_some_and(|p| std::path::Path::new(p).is_absolute()),
                    "device provider {id} needs an absolute entry file"
                );
            }
            extension = json!({"provider_overrides": overrides});
        }
        return Ok((inventory, extension));
    }
    for provider in PROVIDERS {
        if let Err(err) = (provider.discover)(&mut inventory) {
            inventory["device_probe_errors"][provider.id] = json!(err.to_string())
        }
    }
    Ok((inventory, Value::Null))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families_are_found_by_domain_prefix_only() {
        assert_eq!(accelerator_class("cuda:GPU-1"), Some("gpu"));
        assert_eq!(accelerator_class("npu:0000:00:0b.0"), Some("npu"));
        assert_eq!(accelerator_class("cpu:0"), None);
        assert_eq!(accelerator_class("cuda"), None);
        assert!(has_fixed_pool("cuda:GPU-1") && !has_fixed_pool("npu:0"));
        let mut plugin: Plugin = serde_json::from_value(json!({"program": "w"})).unwrap();
        assert!(configure_fixed_pool(&mut plugin, "npu:0").is_err());
        configure_fixed_pool(&mut plugin, "cuda:GPU-1").unwrap();
        assert_eq!(plugin.env["CUDA_VISIBLE_DEVICES"], "GPU-1");
        assert!(process_usage("cpu:0").is_none());
    }

    #[test]
    fn native_bindings_require_both_the_provider_and_its_target_format() {
        let queue = json!({"provider": "intel-npu"});
        let graph = json!({"provider_options": {"blob": "compiled"}});
        assert_eq!(
            native_target(&queue, &graph, &Value::Null).unwrap().plugin,
            "intel-npu"
        );
        for other in ["cuda", "external"] {
            assert!(native_target(&json!({"provider": other}), &graph, &Value::Null).is_none());
        }
        let replaced = json!({"provider_overrides": {"intel-npu": "/devices/alternative.py"}});
        assert!(native_target(&queue, &graph, &replaced).is_none());
        let unrelated = json!({"provider_overrides": {"external": "/devices/other.py"}});
        assert!(native_target(&queue, &graph, &unrelated).is_some());
        let legacy = json!({"device_plugins": ["/devices/alternative.py"]});
        assert!(native_target(&queue, &graph, &legacy).is_none());
        let batched = json!({"provider_options": {"blob":"compiled", "batch_graphs":{}}});
        assert!(native_target(&queue, &batched, &Value::Null).is_none());
        assert!(native_target(&queue, &json!({"native_worker":"program"}), &Value::Null).is_none());
    }
}
