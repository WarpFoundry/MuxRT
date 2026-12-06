//! Linux workers can sample the competitor cutoff after opening or appending a session.
use contracts::StepBudget;
use rustix::time::{clock_gettime, ClockId};

pub(super) fn shared_domain(worker: &str) -> bool {
    let (Ok(boot), Ok(namespace)) = (
        std::fs::read_to_string("/proc/sys/kernel/random/boot_id"),
        std::fs::read_link("/proc/self/ns/time"),
    ) else {
        return false;
    };
    worker == format!("{}/{}", boot.trim(), namespace.display())
}

pub(super) fn cutoff_ns(budget: StepBudget) -> u64 {
    // Sample the wire clock first. Time spent between samples cannot extend the deadline.
    let now = clock_gettime(ClockId::Monotonic);
    let ns = now.tv_sec as u64 * 1_000_000_000 + now.tv_nsec as u64;
    ns.saturating_add((budget.competitor_ms().expect("timed competitor") * 1_000_000.) as u64)
}
