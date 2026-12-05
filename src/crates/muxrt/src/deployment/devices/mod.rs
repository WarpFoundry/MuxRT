//! Device providers own inventory, health commands and native target formats.
mod cuda;
pub(crate) use cuda::{configure_cuda_pool, fixed_cuda_domain};
mod intel_npu;
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

/// The deployment planner consumes a provider's worker contract for a supported target.
pub(super) struct NativeTarget {
    pub plugin: &'static str,
    pub worker: fn() -> std::path::PathBuf,
    pub bind: fn(&Value, &Value, &Value, &mut Value) -> Result<Option<Value>>,
}

struct Provider {
    id: &'static str,
    discover: fn(&mut Value) -> Result<()>,
    native_target: Option<fn(&Value) -> Option<NativeTarget>>,
}

const PROVIDERS: &[Provider] = &[
    Provider {
        id: "cuda",
        discover: cuda::discover,
        native_target: None,
    },
    Provider {
        id: intel_npu::ID,
        discover: intel_npu::discover,
        native_target: Some(intel_npu::native_target),
    },
];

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
