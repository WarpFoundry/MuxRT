//! The optional installed helper owns NVML and its watchdog. It never creates a CUDA context.
use super::*;
use std::path::{Path, PathBuf};

pub(super) fn installed() -> Option<PathBuf> {
    let path = std::env::current_exe()
        .ok()?
        .with_file_name("muxrt-cuda-probe");
    path.is_file().then_some(path)
}

pub(super) fn run(path: &Path, args: &[&str]) -> Result<Value> {
    let output = Command::new(path)
        .args(args)
        .output()
        .context("launch CUDA probe")?;
    ensure!(
        output.status.success(),
        "CUDA probe {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

pub(super) fn health(
    path: &Path,
    command: &Plugin,
) -> Option<Result<BTreeMap<String, contracts::QueueHealth>>> {
    if command.program != path || command.args != ["health"] || !command.env.is_empty() {
        return None;
    }
    Some(run(path, &["health"]).and_then(|v| Ok(serde_json::from_value(v)?)))
}

pub(super) fn register(inventory: &mut Value, path: &Path, rows: Value) -> Result<()> {
    let mut devices = Vec::new();
    for (id, row) in rows.as_object().context("invalid NVML inventory")? {
        let uuid = id.strip_prefix("cuda:").context("invalid CUDA queue")?;
        ensure!(
            uuid.starts_with("GPU-")
                && uuid.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
            "invalid CUDA UUID"
        );
        let capacity = row["capacity"].as_u64().context("missing capacity")?;
        let arch = row["arch"].as_str().context("missing CUDA architecture")?;
        let driver = row["driver"].as_str().context("missing CUDA driver")?;
        ensure!(
            capacity > 0 && arch.starts_with("sm_") && !driver.is_empty(),
            "invalid CUDA properties"
        );
        devices.push((uuid, capacity, arch, driver));
    }
    let mut queues = Vec::new();
    for (uuid, capacity, arch, driver) in devices {
        queues.push(super::register_device(
            inventory, uuid, capacity, arch, driver,
        ));
    }
    if !queues.is_empty() {
        inventory["compute_probes"]["cuda"] =
            json!({"queues":queues,"command":{"program":path,"args":["health"]}});
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queues_preserve_domains_and_pin_identity() {
        let mut inventory = json!({});
        let path = Path::new("/example/bin/muxrt-cuda-probe");
        register(
            &mut inventory,
            path,
            json!({"cuda:GPU-123":{"arch":"sm_120","capacity":15849,"driver":"595"}}),
        )
        .unwrap();
        let id = "cuda:GPU-123";
        assert_eq!(inventory["devices"][id], 15849);
        assert_eq!(
            inventory["features"][id],
            json!(["cuda", "sm_120", "driver_595"])
        );
        assert_eq!(
            inventory["compute_devices"][id]["worker_env"]["CUDA_VISIBLE_DEVICES"],
            "GPU-123"
        );
        assert_eq!(inventory["compute_devices"][id]["pool_domain"], id);
        let descriptor = &inventory["compute_probes"]["cuda"];
        assert_eq!(descriptor["queues"], json!([id]));
        assert_eq!(descriptor["command"]["program"], path.to_str().unwrap());
        assert_eq!(descriptor["command"]["args"], json!(["health"]));
    }

    #[test]
    fn malformed_inventory_cannot_partially_register() {
        let mut inventory = json!({});
        let bad = json!({"cuda:GPU-1":{"arch":"sm_120","capacity":512,"driver":"595"},
                       "cuda:GPU-2":{"arch":"sm_120","driver":"595"}});
        assert!(register(&mut inventory, Path::new("/probe"), bad).is_err());
        assert_eq!(inventory, json!({}));
    }

    #[test]
    fn only_the_exact_installed_health_query_uses_the_internal_watchdog() {
        let path = Path::new("/example/bin/muxrt-cuda-probe");
        for command in [
            json!({"program":"other","args":["health"]}),
            json!({"program":path,"args":["usage","GPU-1"]}),
            json!({"program":path,"args":["health"],"env":{"KEY":"value"}}),
        ] {
            assert!(health(path, &serde_json::from_value(command).unwrap()).is_none());
        }
    }
}
