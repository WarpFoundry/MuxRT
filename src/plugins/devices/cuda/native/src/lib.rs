//! Native half of the CUDA device plugin: inventory, fixed pools, memory attribution, device
//! fingerprints and the generic operators that serve until a tuned program is ready.
use anyhow::{ensure, Context, Result};
use contracts::{Memory, Plugin};
use device_api::program::{DeviceFingerprint, Fingerprint, OperatorImpl, OperatorProvider};
use device_api::DeviceProvider;
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, process::Command};

mod probe;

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
    fn compute_health(
        &self,
        command: &Plugin,
    ) -> Option<Result<BTreeMap<String, contracts::QueueHealth>>> {
        probe::health(&probe::installed()?, command)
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
    fn fingerprint(&self) -> Option<&dyn DeviceFingerprint> {
        Some(self)
    }
    fn operators(&self) -> Option<&dyn OperatorProvider> {
        Some(self)
    }
}

impl DeviceFingerprint for Cuda {
    fn fingerprint(&self, domain: &str) -> Result<Fingerprint> {
        let uuid = domain
            .strip_prefix("cuda:")
            .context("invalid CUDA domain")?;
        if let Some(path) = probe::installed() {
            let fields: BTreeMap<String, String> =
                serde_json::from_value(probe::run(&path, &["fingerprint", uuid])?)?;
            return Fingerprint::new(fields);
        }
        let row = smi(&[
            "-i",
            uuid,
            "--query-gpu=name,compute_cap,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ])?;
        let summary = smi(&[])?;
        fingerprint_from(&row, &summary)
    }
}

impl OperatorProvider for Cuda {
    fn operators(&self) -> Vec<OperatorImpl> {
        let declared: Value = serde_json::from_str(OPERATORS).expect("CUDA operator declaration");
        OperatorImpl::list_from_json(&declared).expect("CUDA operator declaration")
    }
}

/// The shared device operators, which are Triton kernels that CUDA runs.
const OPERATORS: &str = include_str!("../../../muxrt-operators.json");

fn smi(args: &[&str]) -> Result<String> {
    let out = Command::new("timeout")
        .args(["3s", "nvidia-smi"])
        .args(args)
        .output()?;
    ensure!(out.status.success(), "nvidia-smi failed");
    Ok(String::from_utf8(out.stdout)?)
}

/// What a program built for this GPU depends on: the GPU model, its architecture and memory, the
/// driver, and the CUDA version the driver supports. `summary` is the plain `nvidia-smi` output.
fn fingerprint_from(row: &str, summary: &str) -> Result<Fingerprint> {
    let cols: Vec<_> = row.trim().split(',').map(str::trim).collect();
    let [name, cc, driver, memory] = cols.as_slice() else {
        anyhow::bail!("invalid NVIDIA fingerprint row {row:?}")
    };
    let cuda = summary
        .split("CUDA Version:")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .context("nvidia-smi does not report a CUDA version")?;
    Fingerprint::new([
        ("vendor", "nvidia".to_owned()),
        ("arch", format!("sm_{}", cc.replace('.', ""))),
        ("driver", driver.to_string()),
        ("runtime", format!("cuda-{cuda}")),
        ("device", name.to_string()),
        ("memory_mib", memory.to_string()),
    ])
}
fn register_device(
    inventory: &mut Value,
    uuid: &str,
    capacity: u64,
    arch: &str,
    driver: &str,
) -> String {
    let id = format!("cuda:{uuid}");
    let features = json!(["cuda", arch, format!("driver_{driver}")]);
    inventory["devices"][&id] = json!(capacity);
    inventory["features"][&id] = features.clone();
    inventory["compute_devices"][&id] = json!({"provider":"cuda","device_class":"gpu","ready":true,"worker_env":{"CUDA_VISIBLE_DEVICES":uuid},"memory_domains":[id,"cpu:0"],"pool_domain":id,"features":features});
    id
}

fn discover(inventory: &mut Value) -> Result<()> {
    if let Some(path) = probe::installed() {
        return probe::register(inventory, &path, probe::run(&path, &["inventory"])?);
    }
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
        let used = used.parse::<u64>().context("GPU used memory")?;
        let free = free.parse::<u64>().context("GPU free memory")?;
        queues.push(register_device(
            inventory,
            uuid,
            used + free,
            &format!("sm_{}", cc.replace('.', "")),
            driver,
        ));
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
    if let Some(path) = probe::installed() {
        if let Ok(sample) =
            probe::run(&path, &["free"]).and_then(|v| Ok(serde_json::from_value::<Memory>(v)?))
        {
            result.extend(
                sample
                    .into_iter()
                    .filter(|(id, _)| devices.contains_key(id)),
            );
        }
        return;
    }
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
    if let Some(path) = probe::installed() {
        return Ok(serde_json::from_value(probe::run(
            &path,
            &["usage", uuid],
        )?)?);
    }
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
    let driver = fs::read("/proc/driver/nvidia/version")
        .context("reading the active CUDA driver version")?;
    // CapturedGraph::capture_transfers changes both staging allocations
    // and replay time. Old measurements did not record this switch.
    let capture = std::env::var("MUXRT_CUDA_GRAPH_TRANSFERS").as_deref() == Ok("1");
    Ok(serde_json::to_vec(&(driver, capture))?)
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

    #[test]
    fn a_fingerprint_names_the_gpu_driver_and_cuda_version() {
        let summary =
            "| NVIDIA-SMI 595.112.07   Driver Version: 595.112.07   CUDA Version: 13.2     |";
        let print = fingerprint_from(
            "NVIDIA GeForce RTX 5060 Ti, 12.0, 595.112.07, 16311\n",
            summary,
        )
        .unwrap();
        assert_eq!(print.get("arch"), Some("sm_120"));
        assert_eq!(print.get("runtime"), Some("cuda-13.2"));
        assert_eq!(print.get("device"), Some("NVIDIA GeForce RTX 5060 Ti"));
        assert!(fingerprint_from("bad", summary).is_err());
        assert!(fingerprint_from("a, 8.9, 1, 2", "no version").is_err());
    }

    #[test]
    fn the_operator_declaration_parses() {
        let operators = OperatorProvider::operators(&Cuda);
        assert!(operators.iter().any(|o| o.contract == "paged_attn@1"));
    }
}
