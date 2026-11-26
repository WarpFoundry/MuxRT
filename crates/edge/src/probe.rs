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
