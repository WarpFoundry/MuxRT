//! Native half of the CUDA device plugin: inventory, fixed pools and memory attribution.
use anyhow::{ensure, Context, Result};
use contracts::{Memory, Plugin};
use device_api::DeviceProvider;
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, process::Command};

pub const ID: &str = "cuda";
pub const FAMILY: &str = "cuda";

/// The CUDA device provider.
pub struct Cuda;

impl DeviceProvider for Cuda {
    fn id(&self) -> &'static str {
        ID
    }
    fn family(&self) -> &'static str {
        FAMILY
    }
    fn class(&self) -> &'static str {
        "gpu"
    }
    fn discover(&self, inventory: &mut Value) -> Result<()> {
        discover(inventory)
    }
    fn has_fixed_pool(&self) -> bool {
        true
    }
    fn configure_fixed_pool(&self, command: &mut Plugin, domain: &str) -> Result<()> {
        configure_pool(command, domain)
    }
    fn free_memory(&self, devices: &Memory, result: &mut Memory) {
        free_memory(devices, result)
    }
    fn process_usage(&self, domain: &str) -> Option<Result<BTreeMap<u32, u64>>> {
        Some(process_usage(domain))
    }
    fn driver_identity(&self) -> Result<Vec<u8>> {
        driver_identity()
    }
}
fn discover(inventory: &mut Value) -> Result<()> {
    let out = Command::new("timeout")
        .args([
            "3s",
            "nvidia-smi",
            "--query-gpu=uuid,memory.used,memory.free,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()?;
    ensure!(out.status.success(), "CUDA inventory unavailable");
    let mut queues = Vec::new();
    for line in std::str::from_utf8(&out.stdout)?.lines() {
        let cols: Vec<_> = line.split(',').map(str::trim).collect();
        let [uuid, used, free, cc, driver] = cols.as_slice() else {
            anyhow::bail!("invalid NVIDIA inventory row")
        };
        ensure!(uuid.starts_with("GPU-"), "missing CUDA UUID");
        let id = format!("cuda:{uuid}");
        let features = json!([
            "cuda",
            format!("sm_{}", cc.replace('.', "")),
            format!("driver_{driver}")
        ]);
        let used = used.parse::<u64>().context("GPU used memory")?;
        let free = free.parse::<u64>().context("GPU free memory")?;
        inventory["devices"][&id] = json!(used + free);
        inventory["features"][&id] = features.clone();
        inventory["compute_devices"][&id] = json!({"provider":"cuda","device_class":"gpu","ready":true,"worker_env":{"CUDA_VISIBLE_DEVICES":uuid},"memory_domains":[id,"cpu:0"],"pool_domain":id,"features":features});
        queues.push(id);
    }
    if !queues.is_empty() {
        inventory["compute_probes"]["cuda"] = json!({"queues":queues,"command":{"program":"sh","args":["-ec",r#"rows=$(nvidia-smi --query-gpu=uuid --format=csv,noheader,nounits)
printf '%s\n' "$rows" | awk 'BEGIN{printf "{"} /^GPU-[a-zA-Z0-9-]+$/{printf "%s\"cuda:%s\":{\"ready\":true}",sep,$1;sep=","} END{print "}"}'"#]}});
    }
    Ok(())
}

fn configure_pool(command: &mut Plugin, domain: &str) -> Result<()> {
    let uuid = domain
        .strip_prefix("cuda:")
        .context("invalid CUDA pool domain")?;
    for key in ["PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"] {
        command
            .env
            .insert(key.into(), "backend:cudaMallocAsync".into());
    }
    command
        .env
        .insert("CUDA_VISIBLE_DEVICES".into(), uuid.into());
    Ok(())
}

fn free_memory(devices: &Memory, result: &mut Memory) {
    let Ok(out) = Command::new("timeout")
        .args(["--kill-after=0.2s", "--", "2s", "nvidia-smi"])
        .args([
            "--query-gpu=uuid,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return;
    };
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if let Some((id, mib)) = line.split_once(',') {
            let name = format!("cuda:{}", id.trim());
            if let Ok(value) = mib.trim().parse() {
                if devices.contains_key(&name) {
                    result.insert(name, value);
                }
            }
        }
    }
}

fn process_usage(domain: &str) -> Result<BTreeMap<u32, u64>> {
    let uuid = domain
        .strip_prefix("cuda:")
        .context("invalid CUDA domain")?;
    let out = Command::new("nvidia-smi")
        .args([
            "-i",
            uuid,
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()?;
    ensure!(out.status.success(), "unable to read GPU process usage");
    Ok(String::from_utf8(out.stdout)?
        .lines()
        .filter_map(|line| {
            let (pid, used) = line.split_once(',')?;
            Some((pid.trim().parse().ok()?, used.trim().parse().ok()?))
        })
        .collect())
}

/// A static deployment catalog can outlive a driver upgrade.
fn driver_identity() -> Result<Vec<u8>> {
    fs::read("/proc/driver/nvidia/version").context("reading the active CUDA driver version")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fixed_pool_pins_the_worker_to_one_gpu() {
        let mut plugin: Plugin = serde_json::from_value(json!({"program": "w"})).unwrap();
        assert!(Cuda.configure_fixed_pool(&mut plugin, "npu:0").is_err());
        Cuda.configure_fixed_pool(&mut plugin, "cuda:GPU-1")
            .unwrap();
        assert_eq!(plugin.env["CUDA_VISIBLE_DEVICES"], "GPU-1");
        assert_eq!(plugin.env["PYTORCH_ALLOC_CONF"], "backend:cudaMallocAsync");
    }
}
