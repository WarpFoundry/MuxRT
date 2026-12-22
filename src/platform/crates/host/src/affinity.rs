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

    // Rank complete same-socket pairs. The fastest logical CPU may be
    // isolated by the process mask, or its topology may be unreadable.
    // Break ties by CPU ID so separate launches get the same pair.
    fn choose_pair(
        allowed: &CpuSet,
        capacity: impl Fn(usize) -> u64,
        topology: impl Fn(usize) -> Option<(u64, u64)>,
    ) -> Option<(usize, usize)> {
        let mut cores = std::collections::BTreeMap::new();
        for cpu in (0..CpuSet::MAX_CPU).filter(|&cpu| allowed.is_set(cpu)) {
            if let Some(key) = topology(cpu) {
                let rank = (capacity(cpu), cpu);
                let best = cores.entry(key).or_insert(rank);
                *best = rank.max(*best);
            }
        }
        let mut leaders = std::collections::BTreeMap::new();
        let mut winner = None;
        for ((socket, _), rank) in cores {
            if let Some(previous) = leaders.get(&socket).copied() {
                winner = winner.max(Some((rank.max(previous), rank.min(previous))));
                leaders.insert(socket, rank.max(previous));
            } else {
                leaders.insert(socket, rank);
            }
        }
        winner.map(|((_, first), (_, second))| (first, second))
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
        let mut target = CpuSet::new();
        if pair {
            let topology = |id| {
                Some((
                    attribute(id, "topology/physical_package_id")?,
                    attribute(id, "topology/core_id")?,
                ))
            };
            let Some((cpu, other)) = choose_pair(&saved, capacity, topology) else {
                // No verified pair. Avoid collapsing several CPUs onto one.
                return Ok(None);
            };
            target.set(cpu);
            target.set(other);
        } else {
            let cpu = choose(&saved, sched_getcpu(), capacity)
                .context("no allowed CPU for service placement")?;
            target.set(cpu);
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
        fn pair_skips_siblings_isolated_cores_and_unknown_topology() {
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
            assert_eq!(choose_pair(&allowed, capacity, topology), Some((1, 5)));
            assert_eq!(choose_pair(&allowed, |_| 5, topology), Some((5, 3)));
            let mut isolated = CpuSet::new();
            for cpu in [0, 1, 2, 6] {
                isolated.set(cpu);
            }
            assert_eq!(choose_pair(&isolated, capacity, topology), None);
            // CPU 2 is the fastest, but its socket has only one allowed core.
            assert_eq!(
                choose_pair(
                    &allowed,
                    |id| if id == 2 { 10 } else { capacity(id) },
                    topology
                ),
                Some((1, 5))
            );
        }

        #[test]
        fn pair_matches_exhaustive_search_across_cpuset_restrictions() {
            let cores = [(0, 0), (0, 0), (0, 1), (1, 0), (1, 1), (1, 2)];
            let rank = |i: usize| ([7, 9, 4, 9, 8, 8][i], i);
            for mask in 0..(1 << cores.len()) {
                let mut allowed = CpuSet::new();
                let mut best = None;
                for (i, &(socket, core)) in cores.iter().enumerate() {
                    if mask & (1 << i) == 0 {
                        continue;
                    }
                    allowed.set(i);
                    for (j, &(s, c)) in cores.iter().enumerate() {
                        if mask & (1 << j) != 0 && socket == s && core != c {
                            best = best.max(Some((rank(i), rank(j))));
                        }
                    }
                }
                assert_eq!(
                    choose_pair(&allowed, |i| rank(i).0, |i| Some(cores[i])),
                    best.map(|((_, a), (_, b))| (a, b)),
                    "mask {mask}"
                );
            }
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

// A local GPU generator spends most of each turn waiting on the device.
// Keep the serial pipe handoffs on one CPU. Socket servers, mixed workloads
// and explicit placement have their own concurrency/placement requirements.
#[cfg(all(target_os = "linux", feature = "scheduler"))]
fn local_generator(catalog: &contracts::Catalog) -> bool {
    let [plan] = catalog.plans.as_slice() else {
        return false;
    };
    let [queue] = plan.compute.as_slice() else {
        return false;
    };
    plan.tasks == ["generate"]
        && plan.worker_cpus.is_empty()
        && catalog.compute_devices.get(queue).is_some_and(|d| {
            d.ready && d.properties.get("device_class").and_then(|v| v.as_str()) == Some("gpu")
        })
}

#[cfg(feature = "scheduler")]
pub(super) fn enter_service(
    _catalog: &contracts::Catalog,
    _stdio: bool,
) -> Result<Option<Placement>> {
    #[cfg(target_os = "linux")]
    if _stdio && std::env::var_os("MUXRT_CPU_PLACEMENT").is_none() && local_generator(_catalog) {
        // Placement is opportunistic in a restricted container.
        return Ok(linux::place(false).unwrap_or(None));
    }
    enter()
}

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

#[cfg(all(test, target_os = "linux", feature = "scheduler"))]
#[test]
fn automatic_locality_requires_one_unpinned_gpu_generator() {
    let mut catalog: contracts::Catalog = serde_json::from_str(include_str!(
        "../../../../../tests/fixtures/linear/catalog.json"
    ))
    .unwrap();
    let plan = &mut catalog.plans[0];
    plan.compute = vec!["queue".into()];
    plan.tasks = vec!["generate".into()];
    assert!(!local_generator(&catalog));
    catalog.compute_devices.insert(
        "queue".into(),
        serde_json::from_value(serde_json::json!({
            "ready":true, "provider":"test", "device_class":"gpu", "memory_domains":["cpu:0"]
        }))
        .unwrap(),
    );
    assert!(local_generator(&catalog));
    catalog.plans.push(catalog.plans[0].clone());
    assert!(!local_generator(&catalog));
    catalog.plans.pop();
    catalog.plans[0].worker_cpus.push(0);
    assert!(!local_generator(&catalog));
    catalog.plans[0].worker_cpus.clear();
    catalog.plans[0].compute.push("other".into());
    assert!(!local_generator(&catalog));
    catalog.plans[0].compute.pop();
    catalog.plans[0].tasks.push("embedding".into());
    assert!(!local_generator(&catalog));
    catalog.plans[0].tasks.pop();
    let queue = catalog.compute_devices.get_mut("queue").unwrap();
    queue.properties.insert("device_class".into(), "cpu".into());
    assert!(!local_generator(&catalog));
}
