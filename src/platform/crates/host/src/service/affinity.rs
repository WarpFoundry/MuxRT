//! Optional CPU locality for short, serial accelerator turns. Threads
//! and worker processes created inside the service inherit its mask.
use anyhow::{bail, Result};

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

    pub(super) fn compact() -> Result<Placement> {
        let saved = sched_getaffinity(None).context("read service CPU affinity")?;
        let cpu = choose(&saved, sched_getcpu(), |id| {
            std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{id}/cpufreq/cpuinfo_max_freq"
            ))
            .ok()
            .and_then(|text| text.trim().parse().ok())
            .unwrap_or(0)
        })
        .context("no allowed CPU for compact placement")?;
        let mut target = CpuSet::new();
        target.set(cpu);
        sched_setaffinity(None, &target).context("set compact service CPU affinity")?;
        Ok(Placement(saved))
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
        fn scope_inherits_and_restores_affinity() -> Result<()> {
            let before = sched_getaffinity(None)?;
            {
                let _guard = compact()?;
                let active = sched_getaffinity(None)?;
                assert_eq!(active.count(), 1);
                assert!(before.is_set(sched_getcpu()));
                let child = std::thread::spawn(|| sched_getaffinity(None))
                    .join()
                    .unwrap()?;
                assert_eq!(active, child);
            }
            assert_eq!(before, sched_getaffinity(None)?);
            Ok(())
        }
    }
}

#[cfg(target_os = "linux")]
use linux::Placement;
#[cfg(not(target_os = "linux"))]
type Placement = ();

pub(super) fn enter() -> Result<Option<Placement>> {
    let mode = std::env::var_os("MUXRT_CPU_PLACEMENT");
    let placement = match mode.as_deref() {
        None => None,
        Some(v) if v == "inherit" => None,
        #[cfg(target_os = "linux")]
        Some(v) if v == "compact" => Some(linux::compact()?),
        #[cfg(not(target_os = "linux"))]
        Some(v) if v == "compact" => bail!("compact CPU placement requires Linux"),
        _ => bail!("MUXRT_CPU_PLACEMENT must be inherit or compact"),
    };
    Ok(placement)
}
