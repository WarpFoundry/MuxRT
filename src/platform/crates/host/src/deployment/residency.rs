//! Resolve optional, equivalent worker layouts before accounting or activation.
//! The package owns each layout ID. The host sees only requirements and MiB.
use anyhow::{ensure, Result};
use contracts::{Catalog, Memory};
use serde::Deserialize;
use serde_json::json;
use std::path::Path;
#[cfg(feature = "scheduler")]
mod calibration;
mod timings;
#[cfg(feature = "scheduler")]
pub(crate) use calibration::tune;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    id: String,
    extra_mib: u64,
    requires: Vec<String>,
}

const OFFERS: &str = "muxrt_resident_layouts";
const SELECTED: &str = "muxrt_resident_layout";

pub(super) fn resolve(cat: &mut Catalog, root: &Path) -> Result<()> {
    if !cat.plans.iter().any(|p| p.options.get(OFFERS).is_some()) {
        return Ok(());
    }
    let limits = limits(cat)?;
    select_with_cache(cat, limits, Some(&crate::settings::cache_dir(root)))
}

fn limits(cat: &Catalog) -> Result<Memory> {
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
    Ok(limits)
}

#[cfg(test)]
fn select(cat: &mut Catalog, limits: Memory) -> Result<()> {
    select_with_cache(cat, limits, None)
}

fn select_with_cache(cat: &mut Catalog, mut limits: Memory, cache: Option<&Path>) -> Result<()> {
    // Preserve every deployed model's full base peak, including lazy instances.
    for plan in &cat.plans {
        for (domain, peak) in plan.fixed_peak() {
            if let Some(left) = limits.get_mut(&domain) {
                *left = left.saturating_sub(peak);
            }
        }
    }
    let mut candidates = Vec::new();
    let mut applied = Vec::new();
    for index in 0..cat.plans.len() {
        let Some((pool, mut choices)) = offers(cat, index)? else {
            continue;
        };
        if let Some(cache) = cache {
            if let Some(report) = timings::read(cat, index, cache) {
                choices.retain(|choice| report.upgrade(&choice.id));
                applied.push((index, report));
            }
        }
        let mut eligible = choices.into_iter().peekable();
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
    for (index, report) in applied {
        let options = &mut cat.plans[index].options;
        if let Some(sample) = report.selected(options[SELECTED].as_str()) {
            options["muxrt_resolution"]["layout_timing"] = json!(sample);
        }
    }
    for plan in &mut cat.plans {
        if let Some(options) = plan.options.as_object_mut() {
            options.remove(OFFERS);
        }
    }
    Ok(())
}

fn offers(cat: &Catalog, index: usize) -> Result<Option<(&str, Vec<Layout>)>> {
    let plan = &cat.plans[index];
    let Some(raw) = plan.options.get(OFFERS) else {
        return Ok(None);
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
        return Ok(None);
    };
    let Some(pool) = cat.pool_domain(queue)? else {
        return Ok(None);
    };
    if plan.fixed_memory.is_none() || !plan.resident_mib.contains_key(pool) {
        return Ok(None);
    }
    let features = cat.features.get(queue);
    let eligible = choices
        .into_iter()
        .filter(move |c| {
            c.requires
                .iter()
                .all(|f| features.is_some_and(|v| v.contains(f)))
        })
        .collect();
    Ok(Some((pool, eligible)))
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
    #[cfg(feature = "scheduler")]
    #[test]
    fn measured_upgrades_respect_live_capacity_and_identity() {
        use timings::{Report, Sample};
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path();
        let sample = |layout: Option<&str>, total_us| Sample {
            layout: layout.map(str::to_owned),
            batch_width: 2,
            first_output_us: 10,
            remaining_us: total_us - 10,
            total_us,
        };
        let pick = |mut cat: Catalog, limit| {
            select_with_cache(
                &mut cat,
                Memory::from([("pool".into(), limit)]),
                Some(cache),
            )
            .unwrap();
            cat.plans.remove(0)
        };
        assert_eq!(pick(catalog(), 140).options[SELECTED], "full");
        let saved = Report::save(
            &catalog(),
            cache,
            vec![
                sample(None, 100),
                sample(Some("small"), 75),
                sample(Some("full"), 90),
            ],
        )
        .unwrap();
        let best = pick(catalog(), 140);
        assert_eq!(best.options[SELECTED], "small");
        assert_eq!(
            best.options["muxrt_resolution"]["layout_timing"]["total_us"],
            75
        );
        assert_eq!(pick(catalog(), 119).fixed_peak()["pool"], 100);
        let mut changed = catalog();
        changed.plans[0].options["revision"] = json!(2);
        assert_eq!(pick(changed, 140).options[SELECTED], "full");
        let mut changed = catalog();
        changed.features.get_mut("q").unwrap().push("new".into());
        assert_eq!(pick(changed, 140).options[SELECTED], "full");

        // A new partial calibration keeps higher unmeasured tiers available.
        Report::save(
            &catalog(),
            cache,
            vec![sample(None, 80), sample(Some("small"), 80)],
        )
        .unwrap();
        assert_eq!(pick(catalog(), 120).fixed_peak()["pool"], 100);
        assert_eq!(pick(catalog(), 140).options[SELECTED], "full");
        std::fs::write(cache.join("layout-timings").join(saved.key), b"{").unwrap();
        assert_eq!(pick(catalog(), 120).options[SELECTED], "small");
    }
}
