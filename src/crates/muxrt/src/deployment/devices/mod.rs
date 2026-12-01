//! Native device adapters own discovery and periodic health commands.
mod cuda;
pub(super) mod intel_npu;
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

pub fn discover() -> Result<Value> {
    let memory = crate::probe::available(&[("cpu:0".to_owned(), 0)].into());
    ensure!(memory.contains_key("cpu:0"), "host memory unavailable");
    let mut inventory = json!({
        "version":1, "live_probe":true, "gpu_reserve_mib":128, "devices":memory, "features":{},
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
    for (provider, probe) in [
        ("cuda", cuda::discover as fn(&mut Value) -> Result<()>),
        ("intel-npu", intel_npu::discover),
    ] {
        if let Err(err) = probe(&mut inventory) {
            inventory["device_probe_errors"][provider] = json!(err.to_string())
        }
    }
    Ok(inventory)
}
