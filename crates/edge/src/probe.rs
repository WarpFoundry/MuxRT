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

/// Providers emit a JSON map keyed by their physical domains or compute queues.
/// GNU timeout also bounds the lifetime of helper processes used by vendor tools.
pub fn provider_sample<T: serde::de::DeserializeOwned>(
    command: &contracts::Plugin,
    kind: &str,
    root: &std::path::Path,
) -> anyhow::Result<T> {
    use anyhow::{bail, Context};
    use std::process::Stdio;

    let out = Command::new("timeout")
        .args(["--kill-after=0.2s", "--", "2s"])
        .arg(&command.program)
        .args(&command.args)
        .envs(&command.env)
        .current_dir(root)
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("launch {kind} probe"))?;
    if !out.status.success() {
        if out.status.code() == Some(124) {
            bail!("{kind} probe timed out after 2s");
        }
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!(
            "{kind} probe {}: {}",
            out.status,
            stderr.trim().chars().take(512).collect::<String>()
        );
    }
    Ok(serde_json::from_slice(&out.stdout)
        .with_context(|| format!("invalid {kind} probe result"))?)
}
