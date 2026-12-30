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
        let mut bytes = 0;
        let mut chars = 0;
        let mut count = 0;
        for pid in read("cgroup.procs")?.split_whitespace() {
            let io = fs::read_to_string(format!("/proc/{}/io", pid.parse::<u32>()?))?;
            bytes += field(&io, "read_bytes:")?;
            chars += field(&io, "rchar:")?;
            count += 1;
        }
        sample["processes"] = count.into();
        sample["read_bytes"] = bytes.into();
        sample["rchar"] = chars.into();
        Ok(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
