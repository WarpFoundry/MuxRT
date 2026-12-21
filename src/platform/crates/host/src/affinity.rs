//! Optional CPU locality for short, serial accelerator turns. Threads
//! and worker processes created inside the scope inherit its mask.
use anyhow::Result;

#[cfg(target_os = "linux")]
mod linux {
    use anyhow::{Context, Result};
    use rustix::thread::{sched_getaffinity, sched_getcpu, sched_setaffinity, CpuSet};

    pub struct Placement(CpuSet);

    impl Drop for Placement {
        fn drop(&mut self) {
            if let Err(error) = sched_setaffinity(None, &self.0) {
                eprintln!("failed to restore service CPU affinity: {error}");
            }
        }
    }

    fn choose(allowed: &CpuSet, current: usize, capacity: impl Fn(usize) -> u64) -> Option<usize> {
        (0..CpuSet::MAX_CPU)
            .filter(|&cpu| allowed.is_set(cpu))
            .max_by_key(|&cpu| (capacity(cpu), cpu == current))
    }

    // Keep both scheduling and launch threads on one socket, with two
    // physical cores available even on SMT machines.
    fn partner(
        allowed: &CpuSet,
        first: usize,
        capacity: impl Fn(usize) -> u64,
        topology: impl Fn(usize) -> Option<(u64, u64)>,
    ) -> Option<usize> {
        let (package, core) = topology(first)?;
        (0..CpuSet::MAX_CPU)
            .filter(|&cpu| cpu != first && allowed.is_set(cpu))
            .filter(|&cpu| topology(cpu).is_some_and(|(p, c)| p == package && c != core))
            .max_by_key(|&cpu| capacity(cpu))
    }

    fn attribute(cpu: usize, field: &str) -> Option<u64> {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/{field}"))
            .ok()?
            .trim()
            .parse()
            .ok()
    }

    pub(super) fn place(pair: bool) -> Result<Option<Placement>> {
        let saved = sched_getaffinity(None).context("read service CPU affinity")?;
        let capacity = |cpu| attribute(cpu, "cpufreq/cpuinfo_max_freq").unwrap_or(0);
        let cpu = choose(&saved, sched_getcpu(), capacity)
            .context("no allowed CPU for service placement")?;
        let mut target = CpuSet::new();
        target.set(cpu);
        if pair {
            let topology = |id| {
                Some((
                    attribute(id, "topology/physical_package_id")?,
                    attribute(id, "topology/core_id")?,
                ))
            };
            let Some(other) = partner(&saved, cpu, capacity, topology) else {
                // No verified pair. Avoid collapsing several CPUs onto one.
                return Ok(None);
            };
            target.set(other);
        }
        sched_setaffinity(None, &target).context("set service CPU affinity")?;
        Ok(Some(Placement(saved)))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn respect_allowed_cpus_and_prefer_current_on_ties() {
            let mut allowed = CpuSet::new();
            assert_eq!(choose(&allowed, 3, |_| 0), None);
            allowed.set(2);
            allowed.set(7);
            assert_eq!(
                choose(&allowed, 2, |i| [0, 9, 4, 0, 0, 0, 0, 5][i]),
                Some(7)
            );
            assert_eq!(choose(&allowed, 2, |_| 0), Some(2));
            assert_eq!(choose(&allowed, 7, |_| 5), Some(7));
        }

        #[test]
        fn pair_excludes_siblings_other_sockets_and_unavailable_cpus() {
            let mut allowed = CpuSet::new();
            for cpu in [0, 1, 2, 3, 5, 6] {
                allowed.set(cpu);
            }
            let topology = |id| {
                [(0, 0), (0, 0), (1, 0), (0, 1), (0, 2), (0, 3)]
                    .get(id)
                    .copied()
            };
            let capacity = |id| [8, 9, 9, 4, 9, 6, 9][id];
            assert_eq!(partner(&allowed, 0, capacity, topology), Some(5));
            assert_eq!(partner(&allowed, 2, capacity, topology), None);
            assert_eq!(partner(&allowed, 6, capacity, topology), None);
        }

        #[test]
        fn scope_inherits_and_restores_affinity() -> Result<()> {
            let before = sched_getaffinity(None)?;
            for pair in [false, true] {
                let guard = place(pair)?;
                let active = sched_getaffinity(None)?;
                if guard.is_some() {
                    assert_eq!(active.count(), if pair { 2 } else { 1 });
                } else {
                    assert!(pair);
                    assert_eq!(active, before);
                }
                for cpu in 0..CpuSet::MAX_CPU {
                    assert!(!active.is_set(cpu) || before.is_set(cpu));
                }
                assert!(before.is_set(sched_getcpu()));
                let child = std::thread::spawn(|| sched_getaffinity(None))
                    .join()
                    .unwrap()?;
                assert_eq!(active, child);
                if !pair {
                    assert!(place(true)?.is_none());
                    assert_eq!(active, sched_getaffinity(None)?);
                }
                drop(guard);
                assert_eq!(before, sched_getaffinity(None)?);
            }
            Ok(())
        }
    }
}

#[cfg(target_os = "linux")]
use linux::Placement;
#[cfg(not(target_os = "linux"))]
type Placement = ();

pub(super) fn enter() -> Result<Option<Placement>> {
    enter_stream(None)
}

fn enter_stream(profile: Option<contracts::DirectStream>) -> Result<Option<Placement>> {
    use contracts::StreamPlacement;
    let mode = match profile {
        Some(stream) if std::env::var_os("MUXRT_CPU_PLACEMENT").is_none() => {
            match stream.cpu_placement {
                StreamPlacement::Inherit => "inherit",
                StreamPlacement::Compact => "compact",
                StreamPlacement::Pair => "pair",
            }
        }
        _ => crate::settings::cpu_placement()?,
    };
    if mode == "inherit" {
        return Ok(None);
    }
    #[cfg(target_os = "linux")]
    return linux::place(mode == "pair");
    #[cfg(not(target_os = "linux"))]
    anyhow::bail!("CPU placement requires Linux")
}

/// Run a synchronous SDK session under MUXRT_CPU_PLACEMENT (inherit, compact or pair).
/// Enter before loading the executor so the child inherits the calling thread's
/// mask. The guard restores that thread's mask on return or unwind. Existing
/// threads are unaffected. Children keep their mask, so close them in the scope.
pub fn with_cpu_placement<T>(run: impl FnOnce() -> Result<T>) -> Result<T> {
    let _placement = enter()?;
    run()
}

/// Apply the catalog's direct-stream placement before creating the executor.
/// An explicit MUXRT_CPU_PLACEMENT overrides the deployment for this invocation.
pub fn with_stream_placement<T>(
    catalog: &contracts::Catalog,
    run: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let _placement = enter_stream(catalog.direct_stream)?;
    run()
}
