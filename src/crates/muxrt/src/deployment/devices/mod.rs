//! Device providers own inventory, health commands and native target formats.
mod cuda;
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

pub(super) fn native_target(queue: &Value, target: &Value) -> Option<NativeTarget> {
    let provider = PROVIDERS.iter().find(|p| queue["provider"] == p.id)?;
    (provider.native_target?)(target)
}

pub fn discover() -> Result<Value> {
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
        return Ok(inventory);
    }
    for provider in PROVIDERS {
        if let Err(err) = (provider.discover)(&mut inventory) {
            inventory["device_probe_errors"][provider.id] = json!(err.to_string())
        }
    }
    Ok(inventory)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_bindings_require_both_the_provider_and_its_target_format() {
        let queue = json!({"provider": "intel-npu"});
        let graph = json!({"provider_options": {"blob": "compiled"}});
        assert_eq!(native_target(&queue, &graph).unwrap().plugin, "intel-npu");
        for other in ["cuda", "external"] {
            assert!(native_target(&json!({"provider": other}), &graph).is_none());
        }
        let batched = json!({"provider_options": {"blob":"compiled", "batch_graphs":{}}});
        assert!(native_target(&queue, &batched).is_none());
        assert!(native_target(&queue, &json!({"native_worker":"program"})).is_none());
    }
}
