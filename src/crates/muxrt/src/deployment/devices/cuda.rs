use anyhow::{ensure, Context, Result};
use contracts::{Catalog, Plugin};
use serde_json::{json, Value};
use std::process::Command;

pub fn discover(inventory: &mut Value) -> Result<()> {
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
        inventory["compute_devices"][&id] = json!({"provider":"cuda","device_class":"gpu","ready":true,"worker_env":{"CUDA_VISIBLE_DEVICES":uuid},"memory_domains":[id,"cpu:0"],"features":features});
        queues.push(id);
    }
    if !queues.is_empty() {
        inventory["compute_probes"]["cuda"] = json!({"queues":queues,"command":{"program":"sh","args":["-ec",r#"rows=$(nvidia-smi --query-gpu=uuid --format=csv,noheader,nounits)
printf '%s\n' "$rows" | awk 'BEGIN{printf "{"} /^GPU-[a-zA-Z0-9-]+$/{printf "%s\"cuda:%s\":{\"ready\":true}",sep,$1;sep=","} END{print "}"}'"#]}});
    }
    Ok(())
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

pub(crate) fn configure_cuda_pool(command: &mut Plugin, domain: &str) -> Result<()> {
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
