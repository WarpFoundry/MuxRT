// Linux cgroup v2 counters for dedicated, single-client benchmark scopes.
// Read outside the timed window. No subprocess or CUDA context is created.
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{fs, path::PathBuf};

fn field(text: &str, key: &str) -> Result<u64> {
    let value = text.lines().find_map(|line| {
        let (name, value) = line.split_once(' ')?;
        (name == key).then_some(value.trim())
    });
    Ok(value.with_context(|| format!("missing {key}"))?.parse()?)
}

fn pressure(text: &str) -> Result<u64> {
    let some = text
        .lines()
        .find(|s| s.starts_with("some "))
        .context("missing some")?;
    Ok(some
        .split_whitespace()
        .find_map(|s| s.strip_prefix("total="))
        .context("missing PSI total")?
        .parse()?)
}

// A helper may exit or become unreadable between listing and sampling.
// Never report a partial process sum as a complete storage measurement.
fn process_io(
    sample: &mut Value,
    members: &str,
    mut read: impl FnMut(u32) -> std::io::Result<String>,
) -> Result<()> {
    let mut bytes = 0u64;
    let mut chars = 0u64;
    let mut missing = 0;
    let pids = members
        .split_whitespace()
        .map(str::parse)
        .collect::<std::result::Result<std::collections::BTreeSet<u32>, _>>()?;
    for &pid in &pids {
        match read(pid) {
            Ok(io) if !io.is_empty() => {
                bytes += field(&io, "read_bytes:")?;
                chars += field(&io, "rchar:")?;
            }
            Ok(_) => missing += 1,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::NotFound
                ) || e.raw_os_error() == Some(libc::ESRCH) =>
            {
                missing += 1
            }
            Err(e) => return Err(e.into()),
        }
    }
    sample["processes"] = pids.len().into();
    sample["missing_io"] = missing.into();
    sample["read_bytes"] = json!((missing == 0).then_some(bytes));
    sample["rchar"] = json!((missing == 0).then_some(chars));
    Ok(())
}
pub struct Scope(PathBuf);

impl Scope {
    pub fn open() -> Result<Self> {
        let membership = fs::read_to_string("/proc/self/cgroup")?;
        let path = membership
            .lines()
            .find_map(|s| s.strip_prefix("0::/"))
            .context("expected cgroup v2")?;
        ensure!(
            path.ends_with(".scope"),
            "run the probe in a dedicated scope"
        );
        Ok(Self(PathBuf::from("/sys/fs/cgroup").join(path)))
    }

    pub fn read(&self) -> Result<Value> {
        let read =
            |file: &str| fs::read_to_string(self.0.join(file)).with_context(|| file.to_owned());
        let stat = read("memory.stat")?;
        let mut sample = json!({});
        for key in [
            "anon",
            "file",
            "pgmajfault",
            "pgscan",
            "pgsteal",
            "workingset_refault_file",
            "workingset_refault_anon",
        ] {
            sample[key] = field(&stat, key)?.into();
        }
        for key in ["memory.current", "memory.swap.current"] {
            sample[key] = read(key)?.trim().parse::<u64>()?.into();
        }
        for name in ["cpu", "io", "memory"] {
            sample[format!("{name}_stall_us")] =
                pressure(&read(&format!("{name}.pressure"))?)?.into();
        }
        sample["cpu_us"] = field(&read("cpu.stat")?, "usage_usec")?.into();
        process_io(&mut sample, &read("cgroup.procs")?, |pid| {
            fs::read_to_string(format!("/proc/{pid}/io"))
        })?;
        Ok(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incomplete_process_sums_are_null() {
        let mut sample = json!({});
        for kind in [
            std::io::ErrorKind::PermissionDenied,
            std::io::ErrorKind::NotFound,
        ] {
            process_io(&mut sample, "1 2", |pid| {
                if pid == 2 {
                    Err(kind.into())
                } else {
                    Ok("read_bytes: 7\nrchar: 22".into())
                }
            })
            .unwrap();
            assert_eq!(sample["missing_io"], 1);
            assert!(sample["read_bytes"].is_null() && sample["rchar"].is_null());
        }
        process_io(&mut sample, "1 2 2", |_| {
            Ok("read_bytes: 7\nrchar: 22".into())
        })
        .unwrap();
        assert_eq!(sample["read_bytes"], 14);
        assert_eq!(sample["rchar"], 44);
    }
    #[test]
    fn counters_are_exact() {
        assert_eq!(field("file_mapped 10\nfile 12\n", "file").unwrap(), 12);
        assert_eq!(
            field("read_bytes: 4294967300\n", "read_bytes:").unwrap(),
            4294967300
        );
        assert!(field("pgscan_direct 1", "pgscan").is_err());
        assert_eq!(
            pressure("some avg10=0.00 total=101\nfull total=98").unwrap(),
            101
        );
        assert!(pressure("full total=10").is_err());
    }
}
