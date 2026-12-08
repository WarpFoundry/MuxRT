//! Identity of one launched worker.
//!
//! A pid alone can be reused by the kernel. The process start time read from
//! `/proc/<pid>/stat` distinguishes two workers that happened to share a pid.
use anyhow::{Context, Result};
use std::fs;

/// One launch of a worker process. Two activations are equal only when both the
/// pid and the kernel start time match.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Activation {
    pub pid: u32,
    pub birth: u64,
}

impl Activation {
    pub fn new(pid: u32, birth: u64) -> Self {
        Self { pid, birth }
    }

    /// Identify the live process `pid`, or `None` when it has exited or is a zombie.
    pub fn of_live(pid: u32) -> Result<Option<Self>> {
        Ok(live_birth(pid)?.map(|birth| Self { pid, birth }))
    }

    /// True while the process this activation names is still the one running under its pid.
    pub fn is_live(&self) -> Result<bool> {
        Ok(live_birth(self.pid)? == Some(self.birth))
    }
}

/// Kernel start time of `pid` in clock ticks since boot; `None` when gone or dying.
pub fn live_birth(pid: u32) -> Result<Option<u64>> {
    let stat = match fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    parse_birth(&stat)
}

fn parse_birth(stat: &str) -> Result<Option<u64>> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_pid_with_different_birth_is_a_different_activation() {
        assert_ne!(Activation::new(42, 100), Activation::new(42, 101));
        assert_eq!(Activation::new(42, 100), Activation::new(42, 100));
    }

    #[test]
    fn reused_pid_is_not_live_under_the_old_identity() {
        let me = Activation::of_live(std::process::id()).unwrap().unwrap();
        assert!(me.is_live().unwrap());
        let stale = Activation::new(me.pid, me.birth + 1);
        assert!(!stale.is_live().unwrap());
    }

    #[test]
    fn exited_process_has_no_activation() {
        // `cat` blocks on stdin, so the child is alive until the pipe closes.
        let mut child = std::process::Command::new("cat")
            .stdin(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let pid = child.id();
        let live = Activation::of_live(pid).unwrap().unwrap();
        drop(child.stdin.take());
        child.wait().unwrap();
        assert!(!live.is_live().unwrap());
        assert!(Activation::of_live(pid).unwrap().is_none());
    }

    #[test]
    fn zombie_and_dead_states_are_not_live() {
        // pid (comm with ")" inside) state ppid ... starttime is the 22nd field overall.
        let tail = "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 777 0";
        assert_eq!(
            parse_birth(&format!("1 (a) b) S {tail}")).unwrap(),
            Some(777)
        );
        assert_eq!(parse_birth(&format!("1 (a) Z {tail}")).unwrap(), None);
        assert_eq!(parse_birth(&format!("1 (a) X {tail}")).unwrap(), None);
        assert!(parse_birth("garbage").is_err());
    }
}
