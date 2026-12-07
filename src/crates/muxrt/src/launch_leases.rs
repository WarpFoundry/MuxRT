//! Same-user lifetime grants for cooperating SDKs and scheduler services.
//! Hold the launch-domain locks while inspecting or publishing these records.
use anyhow::{Context, Result};
use contracts::Memory;
use plugin_core::activation::Activation;
use rustix::fs::{flock, FlockOperation};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, io::Write, path::PathBuf, process::Command};
use tempfile::NamedTempFile;

/// One lease file. `Activation` is flattened so the stored `pid` and `birth` keys are unchanged.
#[derive(Deserialize, Serialize)]
struct Record {
    #[serde(flatten)]
    owner: Activation,
    amount: u64,
}

fn dir(domain: &str) -> Result<PathBuf> {
    Ok(super::launch::domain_path(domain)?.with_extension("leases"))
}

pub(super) fn publish(amounts: &Memory, owner: Activation) -> Result<Vec<NamedTempFile>> {
    let mut held = Vec::new();
    for (domain, &amount) in amounts.iter().filter(|(_, n)| **n > 0) {
        let path = dir(domain)?;
        fs::create_dir_all(&path)?;
        let mut file = NamedTempFile::new_in(path)?;
        flock(file.as_file(), FlockOperation::LockShared)?;
        serde_json::to_writer(&mut file, &Record { owner, amount })?;
        file.flush()?;
        held.push(file);
    }
    Ok(held)
}

fn gpu_usage(uuid: &str) -> Result<BTreeMap<u32, u64>> {
    let out = Command::new("nvidia-smi")
        .args([
            "-i",
            uuid,
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()?;
    anyhow::ensure!(out.status.success(), "unable to read GPU process usage");
    Ok(String::from_utf8(out.stdout)?
        .lines()
        .filter_map(|line| {
            let (pid, used) = line.split_once(',')?;
            Some((pid.trim().parse().ok()?, used.trim().parse().ok()?))
        })
        .collect())
}

fn private_ram(pid: u32) -> u64 {
    fs::read_to_string(format!("/proc/{pid}/smaps_rollup"))
        .ok()
        .and_then(|s| {
            s.lines().find_map(|line| {
                line.strip_prefix("Private_Dirty:")?
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
        })
        .unwrap_or(0)
        / 1024
}

/// Return total grants and the portion still absent from a physical free-memory reading.
pub(super) fn outstanding(domain: &str) -> Result<(u64, u64)> {
    let entries = match fs::read_dir(dir(domain)?) {
        Ok(rows) => rows,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((0, 0)),
        Err(e) => return Err(e.into()),
    };
    let mut held = Vec::new();
    for entry in entries {
        let path = entry?.path();
        let file = match fs::File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        };
        match flock(&file, FlockOperation::NonBlockingLockExclusive) {
            Ok(()) => {
                // The SDK/service may have died while its worker still holds device resources.
                // A live orphan keeps its grant until the kernel confirms its birth ID exited.
                let record = serde_json::from_reader::<_, Record>(file).ok();
                match record {
                    Some(row) if row.owner.is_live()? => held.push(row),
                    _ => {
                        let _ = fs::remove_file(path);
                    }
                }
                continue;
            }
            Err(rustix::io::Errno::WOULDBLOCK) => (),
            Err(e) => return Err(e.into()),
        }
        held.push(serde_json::from_reader::<_, Record>(file).context("invalid live model grant")?);
    }
    if held.is_empty() {
        return Ok((0, 0));
    }
    let gpu = domain.strip_prefix("cuda:").map(gpu_usage).transpose()?;
    let mut sum = 0u64;
    let mut pending = 0u64;
    for row in held {
        if !row.owner.is_live()? {
            continue;
        }
        let backed = if let Some(rows) = &gpu {
            rows.get(&row.owner.pid).copied().unwrap_or(0)
        } else if domain == "cpu:0" {
            private_ram(row.owner.pid)
        } else {
            0
        };
        sum = sum.saturating_add(row.amount);
        pending = pending.saturating_add(row.amount.saturating_sub(backed));
    }
    Ok((sum, pending))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Stdio;

    #[test]
    fn delayed_cleanup_after_child_exit_preserves_replacement_grant() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let domain = temp.path().display().to_string();
        let amount = Memory::from([(domain.clone(), 17)]);
        let mut old = Command::new("cat").stdin(Stdio::piped()).spawn()?;
        let previous = publish(
            &amount,
            Activation::of_live(old.id())?.context("child exited")?,
        )?;
        drop(old.stdin.take());
        old.wait()?;
        assert_eq!(outstanding(&domain)?, (0, 0));
        let current = publish(
            &amount,
            Activation::of_live(std::process::id())?.context("test process")?,
        )?;
        drop(previous);
        assert_eq!(outstanding(&domain)?, (17, 17));
        drop(current);
        assert_eq!(outstanding(&domain)?, (0, 0));
        fs::remove_dir(dir(&domain)?)?;
        Ok(())
    }

    #[test]
    fn the_lease_file_format_is_unchanged_by_the_typed_owner() {
        let owner = Activation::new(42, 9001);
        let written = serde_json::to_value(Record { owner, amount: 7 }).unwrap();
        assert_eq!(
            written,
            serde_json::json!({"pid": 42, "amount": 7, "birth": 9001})
        );
        let old: Record = serde_json::from_str(r#"{"pid":42,"amount":7,"birth":9001}"#).unwrap();
        assert_eq!((old.owner, old.amount), (owner, 7));
    }
}
