//! Linux counters for the host threads of one model worker, sampled on inspection.
use serde_json::{json, Value};
use std::{fs::File, os::unix::fs::FileExt};

pub(super) struct HostCpu {
    pid: u32,
    stat: File,
}

impl HostCpu {
    pub(super) fn open(pid: u32) -> Option<Self> {
        // Keep a handle to this process. A reused PID cannot supply counters for the old instance.
        Some(Self {
            pid,
            stat: File::open(format!("/proc/{pid}/stat")).ok()?,
        })
    }

    pub(super) fn sample(&self) -> Option<Value> {
        let mut buf = [0; 4096];
        let n = self.stat.read_at(&mut buf, 0).ok()?;
        // The command name in parentheses can contain both spaces and closing parentheses.
        let raw = String::from_utf8_lossy(&buf[..n]);
        let mut fields = raw.rsplit_once(')')?.1.split_ascii_whitespace();
        if fields.next()? == "Z" {
            return None;
        }
        let user_ticks = fields.nth(10)?.parse::<u64>().ok()?;
        let system_ticks = fields.next()?.parse::<u64>().ok()?;
        let threads = fields.nth(4)?.parse::<u64>().ok()?;
        Some(
            json!({"pid": self.pid, "threads": threads, "user_ticks": user_ticks, "system_ticks": system_ticks}),
        )
    }
}
