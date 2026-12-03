//! Same-user lifetime grants for cooperating SDKs and scheduler services.
//! Hold the launch-domain locks while inspecting or publishing these records.
use anyhow::{Context, Result};
use contracts::Memory;
use rustix::fs::{flock, FlockOperation};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, io::Write, path::PathBuf, process::Command};
use tempfile::NamedTempFile;

#[derive(Deserialize, Serialize)]
struct Record {
    pid: u32,
    amount: u64,
    birth: u64,
}

fn live_birth(pid: u32) -> Result<Option<u64>> {
    let stat = match fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let mut fields = stat
        .rsplit_once(')')
        .context("invalid worker process stat")?
        .1
        .split_whitespace();
    if matches!(fields.next(), Some("Z" | "X")) {
        return Ok(None);
    }
    Ok(Some(
        fields
            .nth(18)
            .context("missing worker birth time")?
            .parse()?,
    ))
}

fn dir(domain: &str) -> Result<PathBuf> {
    Ok(super::launch::domain_path(domain)?.with_extension("leases"))
}

pub(super) fn publish(amounts: &Memory, pid: u32) -> Result<Vec<NamedTempFile>> {
    let birth = live_birth(pid)?.context("worker exited before fixed grant publication")?;
    let mut held = Vec::new();
    for (domain, &amount) in amounts.iter().filter(|(_, n)| **n > 0) {
        let path = dir(domain)?;
        fs::create_dir_all(&path)?;
        let mut file = NamedTempFile::new_in(path)?;
        flock(file.as_file(), FlockOperation::LockShared)?;
        serde_json::to_writer(&mut file, &Record { pid, amount, birth })?;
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
                    Some(row) if live_birth(row.pid)? == Some(row.birth) => held.push(row),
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
        if live_birth(row.pid)? != Some(row.birth) {
            continue;
        }
        let backed = if let Some(rows) = &gpu {
            rows.get(&row.pid).copied().unwrap_or(0)
        } else if domain == "cpu:0" {
            private_ram(row.pid)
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
        let previous = publish(&amount, old.id())?;
        drop(old.stdin.take());
        old.wait()?;
        assert_eq!(outstanding(&domain)?, (0, 0));
        let current = publish(&amount, std::process::id())?;
        drop(previous);
        assert_eq!(outstanding(&domain)?, (17, 17));
        drop(current);
        assert_eq!(outstanding(&domain)?, (0, 0));
        fs::remove_dir(dir(&domain)?)?;
        Ok(())
    }
}
