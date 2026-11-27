use contracts::Memory;
use std::{fs, process::Command};
pub fn available(devices: &Memory) -> Memory {
    let mut result = Memory::new();
    if devices.contains_key("cpu:0") {
        if let Ok(text) = fs::read_to_string("/proc/meminfo") {
            if let Some(kib) = text.lines().find_map(|l| {
                l.strip_prefix("MemAvailable:")?
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            }) {
                result.insert("cpu:0".into(), kib / 1024);
            }
        }
    }
    if devices.keys().any(|d| d.starts_with("cuda:")) {
        if let Ok(out) = Command::new("nvidia-smi")
            .args([
                "--query-gpu=uuid,memory.free",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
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
    }
    result
}

/// A provider emits one JSON map of physical-domain IDs to available MiB.
/// GNU timeout also bounds the lifetime of helper processes used by vendor tools.
pub fn provider_sample(
    probe: &contracts::MemoryProbe,
    root: &std::path::Path,
) -> anyhow::Result<Memory> {
    use anyhow::{bail, Context};
    use std::process::Stdio;

    let out = Command::new("timeout")
        .args(["--kill-after=0.2s", "--", "2s"])
        .arg(&probe.command.program)
        .args(&probe.command.args)
        .envs(&probe.command.env)
        .current_dir(root)
        .stdin(Stdio::null())
        .output()
        .context("launch memory probe")?;
    if !out.status.success() {
        if out.status.code() == Some(124) {
            bail!("memory probe timed out after 2s");
        }
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!(
            "memory probe {}: {}",
            out.status,
            stderr.trim().chars().take(512).collect::<String>()
        );
    }
    Ok(serde_json::from_slice(&out.stdout).context("invalid memory probe result")?)
}
