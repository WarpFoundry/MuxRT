//! Resolve optional, equivalent worker layouts before accounting or activation.
//! The package owns each layout ID. The host sees only requirements and MiB.
use anyhow::{ensure, Result};
use contracts::{Catalog, Memory};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    id: String,
    extra_mib: u64,
    requires: Vec<String>,
}

const OFFERS: &str = "muxrt_resident_layouts";
const SELECTED: &str = "muxrt_resident_layout";

pub(super) fn resolve(cat: &mut Catalog) -> Result<()> {
    if !cat.plans.iter().any(|p| p.options.get(OFFERS).is_some()) {
        return Ok(());
    }
    let mut domains = Memory::new();
    for plan in &cat.plans {
        if plan.options.get(OFFERS).is_some() {
            if let [queue] = plan.compute.as_slice() {
                if let Some(pool) = cat.pool_domain(queue)? {
                    if let Some(&budget) = cat.devices.get(pool) {
                        domains.insert(pool.to_owned(), budget);
                    }
                }
            }
        }
    }
    // Read grants and driver availability in the same order as a cold start.
    // This snapshot never grants memory. Launch still checks the selected peak.
    let _locks = crate::launch::launch_locks(&domains)?;
    let free = crate::probe::available(&domains);
    let mut limits = Memory::new();
    for (pool, budget) in domains {
        if let Some(&available) = free.get(&pool) {
            let (held, pending) = crate::launch_leases::outstanding(&pool)?;
            let usable = available
                .saturating_sub(cat.gpu_reserve_mib)
                .saturating_sub(pending);
            limits.insert(pool, usable.min(budget.saturating_sub(held)));
        }
    }
    select(cat, limits)
}

fn select(cat: &mut Catalog, mut limits: Memory) -> Result<()> {
    // Preserve every deployed model's full base peak, including lazy instances.
    for plan in &cat.plans {
        for (domain, peak) in plan.fixed_peak() {
            if let Some(left) = limits.get_mut(&domain) {
                *left = left.saturating_sub(peak);
            }
        }
    }
    let mut candidates = Vec::new();
    for (index, plan) in cat.plans.iter().enumerate() {
        let Some(raw) = plan.options.get(OFFERS) else {
            continue;
        };
        ensure!(
            plan.options.get(SELECTED).is_none(),
            "layout already selected"
        );
        let choices: Vec<Layout> = serde_json::from_value(raw.clone())?;
        let mut ids = std::collections::BTreeSet::new();
        let mut previous = 0;
        for choice in &choices {
            ensure!(
                !choice.id.is_empty() && ids.insert(&choice.id) && choice.extra_mib > previous,
                "resident layouts require unique IDs and increasing positive costs"
            );
            previous = choice.extra_mib;
        }
        let [queue] = plan.compute.as_slice() else {
            continue;
        };
        let Some(pool) = cat.pool_domain(queue)? else {
            continue;
        };
        if plan.fixed_memory.is_none() || !plan.resident_mib.contains_key(pool) {
            continue;
        }
        let features = cat.features.get(queue);
        let mut eligible = choices
            .into_iter()
            .filter(move |c| {
                c.requires
                    .iter()
                    .all(|f| features.is_some_and(|v| v.contains(f)))
            })
            .peekable();
        if eligible.peek().is_some() {
            candidates.push((index, pool.to_owned(), eligible, 0u64));
        }
    }
    // One upgrade per instance per round, breaking ties in deployment order.
    loop {
        let mut changed = false;
        for (index, pool, choices, current) in &mut candidates {
            let Some(choice) = choices.peek() else {
                continue;
            };
            let Some(left) = limits.get_mut(pool) else {
                continue;
            };
            let delta = choice.extra_mib - *current;
            if delta > *left {
                continue;
            }
            let plan = &mut cat.plans[*index];
            plan.options[SELECTED] = json!(choice.id);
            *plan.resident_mib.entry(pool.clone()).or_default() += delta;
            *left -= delta;
            *current = choice.extra_mib;
            choices.next();
            changed = true;
        }
        if !changed {
            break;
        }
    }
    for plan in &mut cat.plans {
        if let Some(options) = plan.options.as_object_mut() {
            options.remove(OFFERS);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalog() -> Catalog {
        let mut cat: Catalog = serde_json::from_value(json!({
            "version":1,"devices":{"pool":500},"features":{"q":["fast"]},
            "compute_devices":{"q":{"provider":"test","ready":true,
                "memory_domains":["pool"],"pool_domain":"pool"}},
            "plugins":{},"plans":[{"id":"p","model":"sample","plugin":"test",
                "tasks":["test"],"compute":["q"],"max_sessions":2,
                "fixed_memory":{"outside_pool_mib":0},
                "resident_mib":{"pool":80},"session_mib":{"pool":5},"work_mib":{"pool":10},
                "options":{}}]
        }))
        .unwrap();
        cat.plans[0].options[OFFERS] = json!([
            {"id":"small","extra_mib":20,"requires":["fast"]},
            {"id":"full","extra_mib":40,"requires":["fast"]}
        ]);
        cat
    }

    #[test]
    fn exact_peak_and_one_mib_short() {
        for (limit, expected) in [(99, 100), (119, 100), (120, 120), (139, 120), (140, 140)] {
            let mut cat = catalog();
            select(&mut cat, Memory::from([("pool".into(), limit)])).unwrap();
            assert_eq!(cat.plans[0].fixed_peak()["pool"], expected);
            assert!(cat.plans[0].options.get(OFFERS).is_none());
        }
    }

    #[test]
    fn preserve_lazy_peaks_and_share_upgrades() {
        let mut cat = catalog();
        cat.plans.push(cat.plans[0].clone());
        cat.plans[1].id = "second".into();
        cat.prewarm.push("p".into());
        select(&mut cat, Memory::from([("pool".into(), 240)])).unwrap();
        for plan in cat.plans {
            assert_eq!(plan.options[SELECTED], "small");
            assert_eq!(plan.fixed_peak()["pool"], 120);
        }
    }

    #[test]
    fn unsupported_device_or_unknown_capacity_keeps_base() {
        for missing in [true, false] {
            let mut cat = catalog();
            let mut limits = Memory::new();
            if !missing {
                cat.features.clear();
                limits.insert("pool".to_owned(), 500);
            }
            select(&mut cat, limits).unwrap();
            assert!(cat.plans[0].options.get(SELECTED).is_none());
            assert_eq!(cat.plans[0].fixed_peak()["pool"], 100);
        }
    }

    #[test]
    fn reject_nonincreasing_offers() {
        let mut cat = catalog();
        cat.plans[0].options[OFFERS][1]["extra_mib"] = json!(19);
        assert!(select(&mut cat, Memory::new()).is_err());
    }
}
