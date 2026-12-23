//! Resolve optional, equivalent worker layouts before accounting or activation.
//! The package owns each layout ID. The host sees only requirements and MiB.
use anyhow::{ensure, Context, Result};
use contracts::{Catalog, Memory};
use serde::Deserialize;
use serde_json::json;
use std::path::Path;
#[cfg(feature = "scheduler")]
mod calibration;
mod opening;
mod timings;
#[cfg(feature = "scheduler")]
pub(crate) use calibration::tune;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    #[serde(default)]
    intermediate: bool,
    #[serde(default)]
    calibration_only: bool,
    id: String,
    extra_mib: u64,
    requires: Vec<String>,
}

const OFFERS: &str = "muxrt_resident_layouts";
const SELECTED: &str = "muxrt_resident_layout";

fn opening_only(plan: &contracts::Plan) -> bool {
    !plan.open_batch_expand.is_empty()
        && plan.options.get(OFFERS).is_none()
        && plan.options.get(SELECTED).is_none()
        && plan.options.is_object()
}

pub(super) fn resolve(cat: &mut Catalog, root: &Path) -> Result<()> {
    let limits = if cat.plans.iter().any(|p| p.options.get(OFFERS).is_some()) {
        limits(cat)?
    } else if cat.plans.iter().any(opening_only) {
        // Reading a base-only timing cannot change the memory grant.
        Memory::new()
    } else {
        return Ok(());
    };
    select_with_cache(cat, limits, Some(&crate::settings::cache_dir(root)))
}

fn limits(cat: &Catalog) -> Result<Memory> {
    let mut domains = Memory::new();
    for plan in &cat.plans {
        if plan.options.get(OFFERS).is_some() || opening_only(plan) {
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

fn smaller_plan(plan: &contracts::Plan) -> Option<contracts::Plan> {
    let value = plan.options.get("muxrt_resolution")?.get("smaller_plan")?;
    serde_json::from_value(value.clone()).ok()
}

fn strip_profile(plan: &mut contracts::Plan) {
    strip_profile_options(&mut plan.options);
}

// Remove offers before calibration or cached rankings can change a placed
// profile. Neither the GPU capacity nor the mandatory plan costs change.
pub(super) fn keep_base(options: &mut serde_json::Value) -> Result<()> {
    ensure!(options.get(SELECTED).is_none(), "layout already selected");
    if let Some(raw) = options.get(OFFERS) {
        let layouts: Vec<Layout> = serde_json::from_value(raw.clone())?;
        validate_layouts(&layouts, 0)?;
    }
    strip_profile_options(options);
    if let Some(opts) = options.as_object_mut() {
        opts.remove(OFFERS);
    }
    Ok(())
}

fn strip_profile_options(options: &mut serde_json::Value) {
    if let Some(opts) = options.as_object_mut() {
        opts.remove("muxrt_smaller_profile");
        if let Some(resolution) = opts
            .get_mut("muxrt_resolution")
            .and_then(|r| r.as_object_mut())
        {
            resolution.remove("smaller_plan");
        }
    }
}

fn replace_plan(cat: &mut Catalog, index: usize, other: contracts::Plan) {
    for id in &mut cat.prewarm {
        if *id == cat.plans[index].id {
            *id = other.id.clone();
        }
    }
    cat.plans[index] = other;
}

fn select_with_cache(cat: &mut Catalog, mut limits: Memory, cache: Option<&Path>) -> Result<()> {
    let mut peaks: Vec<_> = cat.plans.iter().map(contracts::Plan::fixed_peak).collect();
    let mut pools = std::collections::BTreeMap::<String, Vec<Candidate>>::new();
    let mut offers_by_pool = std::collections::BTreeMap::<&str, Vec<_>>::new();
    for index in 0..cat.plans.len() {
        if let Some((pool, choices)) = offers(cat, index)? {
            let report = cache.and_then(|dir| timings::read(cat, index, dir));
            offers_by_pool
                .entry(pool)
                .or_default()
                .push((index, choices, report));
        }
    }
    for (pool, offers) in offers_by_pool {
        // Never fund an unmeasured upgrade by slowing a calibrated plan.
        let joint = offers.len() > 1 && offers.iter().all(|(_, _, report)| report.is_some());
        let mut candidates = Vec::with_capacity(offers.len());
        for (index, choices, report) in offers {
            let plan = &cat.plans[index];
            let resident = plan.resident_mib[pool];
            let candidate = if let Some(report) = report {
                let mut tiers = report.frontier(cat, index, pool, choices, joint)?;
                let selected = tiers.pop_front().expect("validated base timing");
                // Other domains, workspace and sessions are identical by link_profiles.
                *peaks[index].get_mut(pool).unwrap() -= resident - selected.resident;
                Candidate {
                    index,
                    selected,
                    choices: tiers,
                    intermediate: Vec::new(),
                }
            } else {
                let (intermediate, regular): (Vec<_>, Vec<_>) = choices
                    .into_iter()
                    .filter(|c| !c.calibration_only)
                    .partition(|c| c.intermediate);
                let tier = |l: Layout| Tier {
                    resident: resident + l.extra_mib,
                    id: Some(l.id),
                    ..Tier::default()
                };
                Candidate {
                    index,
                    selected: Tier {
                        resident,
                        ..Tier::default()
                    },
                    choices: regular.into_iter().map(tier).collect(),
                    intermediate: intermediate.into_iter().map(tier).collect(),
                }
            };
            candidates.push(candidate);
        }
        pools.insert(pool.to_owned(), candidates);
    }
    // Reserve all base peaks before spending any shared surplus.
    for (domain, peak) in peaks.into_iter().flatten() {
        if let Some(left) = limits.get_mut(&domain) {
            if let Some(remaining) = left.checked_sub(peak) {
                *left = remaining;
            } else {
                limits.remove(&domain);
            }
        }
    }
    let mut continuation_costs = Vec::new();
    for (pool, mut candidates) in pools {
        if let Some(left) = limits.get_mut(&pool) {
            allocate(&mut candidates, left);
        }
        for candidate in candidates {
            let selected = candidate.selected;
            // A cached optional layout can cost less than the original base.
            // Even that layout needs a confirmed grant for the whole pool.
            if (selected.id.is_some() || selected.smaller) && !limits.contains_key(&pool) {
                continue;
            }
            if selected.smaller {
                let other = smaller_plan(&cat.plans[candidate.index]).expect("validated profile");
                replace_plan(cat, candidate.index, other);
            }
            let plan = &mut cat.plans[candidate.index];
            plan.resident_mib.insert(pool.clone(), selected.resident);
            if let Some(id) = selected.id {
                plan.options[SELECTED] = json!(id);
            }
            if let Some(sample) = selected.sample {
                for (task, max) in opening::limits(&sample.batches).unwrap_or_default() {
                    if let Some(max) = max {
                        if let Some(rule) = plan.open_batch_expand.get_mut(&task) {
                            rule.max_items = rule.max_items.min(max);
                        }
                    } else {
                        plan.open_batch_expand.remove(&task);
                    }
                }
                // Publish only the selected layout's expanded trials. An
                // isolated first-output target is not a request deadline.
                plan.opening_slack_us.clear();
                for batch in &sample.batches {
                    let (Some(target), Some(trial)) =
                        (batch.first_output_target_us, &batch.opening_trial)
                    else {
                        continue;
                    };
                    if trial.fits(plan, batch.batch_width) {
                        let slack = target.get().saturating_sub(batch.first_output_us);
                        plan.opening_slack_us
                            .entry(trial.task.clone())
                            .and_modify(|old| *old = (*old).min(slack))
                            .or_insert(slack);
                    }
                }
                if let Some(cost) = sample
                    .batches
                    .iter()
                    .filter_map(|b| b.continuation_p95_us)
                    .max()
                {
                    continuation_costs.push((candidate.index, cost));
                }
                plan.options["muxrt_resolution"]["layout_timing"] = json!(sample);
            }
        }
    }
    report_opening_risks(cat, &continuation_costs);
    for plan in &mut cat.plans {
        strip_profile(plan);
        if let Some(options) = plan.options.as_object_mut() {
            options.remove(OFFERS);
        }
    }
    Ok(())
}

// A request arriving just after another worker starts can wait a
// full turn. Compare only selected plans on the same compute queue.
// Sharing an allocation domain alone does not serialize execution.
fn report_opening_risks(cat: &mut Catalog, costs: &[(usize, u64)]) {
    for index in 0..cat.plans.len() {
        let plan = &cat.plans[index];
        if plan.opening_slack_us.is_empty() || !plan.options["muxrt_resolution"].is_object() {
            continue;
        }
        let Some(&(peer, us)) = costs
            .iter()
            .filter(|&&(i, _)| i != index && cat.plans[i].compute == plan.compute)
            .max_by_key(|&&(_, us)| us)
        else {
            continue;
        };
        let risks: serde_json::Map<String, serde_json::Value> = plan
            .opening_slack_us
            .iter()
            .filter(|(_, slack)| **slack < us)
            .map(|(task, slack)| {
                (
                    task.clone(),
                    json!({
                        "peer_plan":cat.plans[peer].id, "continuation_p95_us":us,
                        "excess_us":us-slack
                    }),
                )
            })
            .collect();
        if !risks.is_empty() {
            cat.plans[index].options["muxrt_resolution"]["opening_contention"] =
                serde_json::Value::Object(risks);
        }
    }
}

// The same layout ID may occur in both profiles. Keep the chosen profile,
// absolute resident charge and its matching measurement together.
#[derive(Default)]
struct Tier {
    smaller: bool,
    id: Option<String>,
    resident: u64,
    rank: Option<(u64, u64, u64)>,
    sample: Option<timings::Sample>,
}

struct Candidate {
    index: usize,
    choices: std::collections::VecDeque<Tier>,
    intermediate: Vec<Tier>,
    selected: Tier,
}

type Savings = (i128, i128, i128);

fn saving(selected: &Tier, next: &Tier) -> Option<Savings> {
    let (old_overrun, old_total, old_first) = selected.rank?;
    let (new_overrun, new_total, new_first) = next.rank?;
    Some((
        i128::from(old_overrun) - i128::from(new_overrun),
        i128::from(old_total) - i128::from(new_total),
        i128::from(old_first) - i128::from(new_first),
    ))
}

// One group per plan. Extend only states from the previous plan so no
// combination can buy two mutually exclusive layouts for one instance.
// Keep only nondominated reachable costs, independent of pool capacity.
fn best_layouts<T: Copy>(groups: &[Vec<(T, u64, Savings)>], budget: u64) -> Vec<T> {
    use std::collections::BTreeMap;
    let mut states = BTreeMap::from([(0, ((0i128, 0i128, 0i128), Vec::new()))]);
    for group in groups {
        let mut next = states.clone();
        for (&used, (value, chosen)) in &states {
            for &(id, cost, saving) in group {
                if cost > budget - used {
                    continue;
                }
                let total = (value.0 + saving.0, value.1 + saving.1, value.2 + saving.2);
                let entry = next.entry(used + cost).or_default();
                if total > entry.0 {
                    let mut path = chosen.clone();
                    path.push(id);
                    *entry = (total, path);
                }
            }
        }
        let mut best = (0, 0, 0);
        next.retain(|&used, (value, _)| {
            let keep = used == 0 || *value > best;
            best = best.max(*value);
            keep
        });
        states = next;
    }
    let (_, (_, chosen)) = states.pop_last().unwrap();
    chosen
}

fn best_steps(steps: &[(usize, u64, Savings)], budget: u64) -> Vec<usize> {
    let groups: Vec<_> = steps.iter().map(|&step| vec![step]).collect();
    best_layouts(&groups, budget)
}

// Compare every eligible affordable layout against its own base. A
// calibration report may cover only a subset of the advertised tiers.
fn measured_layouts(candidates: &[Candidate], budget: u64) -> Option<Vec<(usize, usize)>> {
    let mut groups = Vec::new();
    for (index, candidate) in candidates.iter().enumerate() {
        let mut group = Vec::new();
        for (tier, layout) in candidate.choices.iter().enumerate() {
            let extra = layout.resident - candidate.selected.resident;
            if extra > budget {
                break;
            }
            let saved = saving(&candidate.selected, layout)?;
            group.push(((index, tier), extra, saved));
        }
        if !group.is_empty() {
            groups.push(group);
        }
    }
    // Each surviving tier strictly improves on the cheaper eligible tiers.
    // With no contention we can take the last affordable tier of each plan.
    let demand: u128 = groups.iter().map(|g| u128::from(g.last().unwrap().1)).sum();
    if demand <= u128::from(budget) {
        return Some(groups.iter().map(|g| g.last().unwrap().0).collect());
    }
    Some(best_layouts(&groups, budget))
}

fn allocate(candidates: &mut [Candidate], left: &mut u64) {
    if let Some(chosen) = measured_layouts(candidates, *left) {
        for (index, tier) in chosen {
            let candidate = &mut candidates[index];
            let choice = candidate.choices.remove(tier).unwrap();
            *left -= choice.resident - candidate.selected.resident;
            candidate.selected = choice;
        }
    } else {
        allocate_rounds(candidates, left);
    }
    // Only uncalibrated plans can use intermediate tiers here. Preserve all
    // primary allocations and charge only the incremental cost of each step.
    if *left > 0 && candidates.iter().any(|c| !c.intermediate.is_empty()) {
        for candidate in candidates.iter_mut() {
            let used = candidate.selected.resident;
            candidate.choices = std::mem::take(&mut candidate.intermediate)
                .into_iter()
                .filter(|c| c.resident > used)
                .collect();
        }
        allocate_rounds(candidates, left);
    }
}

fn allocate_rounds(candidates: &mut [Candidate], left: &mut u64) {
    loop {
        let mut round = Vec::new();
        for (index, candidate) in candidates.iter().enumerate() {
            if let Some(next) = candidate.choices.front() {
                let cost = next.resident - candidate.selected.resident;
                if cost <= *left {
                    round.push((index, cost, saving(&candidate.selected, next)));
                }
            }
        }
        if round.is_empty() {
            break;
        }
        let measured: Option<Vec<_>> = round
            .iter()
            .map(|&(i, cost, saved)| Some((i, cost, saved?)))
            .collect();
        let demand: u128 = round.iter().map(|r| u128::from(r.1)).sum();
        let chosen = match measured {
            Some(steps) if demand > u128::from(*left) => best_steps(&steps, *left),
            _ => round.into_iter().map(|(i, _, _)| i).collect(),
        };
        for index in chosen {
            let candidate = &mut candidates[index];
            let choice = candidate.choices.front().unwrap();
            let cost = choice.resident - candidate.selected.resident;
            if cost <= *left {
                candidate.selected = candidate.choices.pop_front().unwrap();
                *left -= cost;
            }
        }
    }
}

// Measure regular tiers and the affordable boundary. A calibration-only
// boundary can also spend half the remaining headroom, so some measured
// choice may survive contention. Reconstruct from the last offer, never
// from a memory charge supplied by the timing file.
fn calibration_set(choices: &mut Vec<Layout>, budget: u64) {
    let end = choices.partition_point(|c| c.extra_mib <= budget);
    choices.truncate(end);
    if let Some(last) = choices.last() {
        let highest = last.extra_mib;
        let mut midpoint = None;
        if last.calibration_only && last.intermediate {
            let floor = choices
                .iter()
                .rev()
                .find(|c| !c.intermediate)
                .map_or(0, |c| c.extra_mib);
            let target = floor + (highest - floor) / 2;
            midpoint = choices
                .iter()
                .rev()
                .find(|c| c.calibration_only && c.extra_mib > floor && c.extra_mib <= target)
                .map(|c| c.extra_mib);
        }
        choices
            .retain(|c| !c.intermediate || c.extra_mib == highest || Some(c.extra_mib) == midpoint);
    }
}

fn offers(cat: &Catalog, index: usize) -> Result<Option<(&str, Vec<Layout>)>> {
    let plan = &cat.plans[index];
    let raw = plan.options.get(OFFERS);
    if raw.is_none() && !opening_only(plan) {
        return Ok(None);
    }
    ensure!(
        plan.options.get(SELECTED).is_none(),
        "layout already selected"
    );
    let [queue] = plan.compute.as_slice() else {
        return Ok(None);
    };
    let Some(pool) = cat.pool_domain(queue)? else {
        return Ok(None);
    };
    if plan.fixed_memory.is_none() || !plan.resident_mib.contains_key(pool) {
        return Ok(None);
    }
    Ok(Some((pool, eligible_layouts(cat, plan)?)))
}

fn eligible_layouts(cat: &Catalog, plan: &contracts::Plan) -> Result<Vec<Layout>> {
    let raw = plan.options.get(OFFERS);
    let queue = &plan.compute[0];
    let choices: Vec<Layout> = raw
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    let pool = cat.pool_domain(queue)?.context("missing layout pool")?;
    validate_layouts(&choices, plan.fixed_peak()[pool])?;
    let features = cat.features.get(queue);
    Ok(choices
        .into_iter()
        .filter(move |c| {
            c.requires
                .iter()
                .all(|f| features.is_some_and(|v| v.contains(f)))
        })
        .collect())
}

fn validate_layouts(choices: &[Layout], peak: u64) -> Result<()> {
    let mut ids = std::collections::BTreeSet::new();
    let mut previous = 0;
    for choice in choices {
        ensure!(
            !choice.id.is_empty() && ids.insert(&choice.id) && choice.extra_mib > previous,
            "resident layouts require unique IDs and increasing positive costs"
        );
        ensure!(
            peak.checked_add(choice.extra_mib).is_some(),
            "resident layout peak overflow"
        );
        previous = choice.extra_mib;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn catalog() -> Catalog {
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

    fn flexible() -> Catalog {
        let mut cat = catalog();
        cat.plans[0].options[OFFERS] = json!([
            {"id":"tiny","extra_mib":5,"requires":["fast"],"intermediate":true},
            {"id":"mini","extra_mib":10,"requires":["fast"],"intermediate":true},
            {"id":"small","extra_mib":20,"requires":["fast"]},
            {"id":"medium","extra_mib":31,"requires":["fast"],"intermediate":true},
            {"id":"full","extra_mib":40,"requires":["fast"]}
        ]);
        cat
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn calibration_only_layouts_require_measurements_and_survive_lower_grants() {
        use timings::{Report, Sample};
        let mut cat = flexible();
        for layout in cat.plans[0].options[OFFERS].as_array_mut().unwrap() {
            layout["calibration_only"] = json!(true);
        }
        let cache = tempfile::tempdir().unwrap();
        let pick = |spare: u64| {
            let mut c = cat.clone();
            select_with_cache(
                &mut c,
                Memory::from([("pool".into(), 100 + spare)]),
                Some(cache.path()),
            )
            .unwrap();
            assert!(c.plans[0].options.get(OFFERS).is_none());
            c.plans[0].options[SELECTED].clone()
        };
        assert_eq!(pick(40), json!(null));
        let sample = |name: Option<&str>, us| Sample {
            layout: name.map(String::from),
            batches: vec![],
            batch_width: 1,
            first_output_us: 1,
            remaining_us: us - 1,
            total_us: us,
        };
        let save = |rows| Report::save(&cat, cache.path(), rows);
        assert!(save(vec![sample(None, 100), sample(Some("mini"), 70)]).is_err());
        save(vec![
            sample(None, 100),
            sample(Some("tiny"), 85),
            sample(Some("mini"), 70),
        ])
        .unwrap();
        assert_eq!(pick(4), json!(null));
        assert_eq!(pick(5), json!("tiny"));
        assert_eq!(pick(40), json!("mini"));
        let mut mixed = cat.clone();
        mixed.plans[0].options[OFFERS][2]["calibration_only"] = json!(false);
        select(&mut mixed, Memory::from([("pool".into(), 140)])).unwrap();
        assert_eq!(mixed.plans[0].options[SELECTED], "small");
        let mut choices = offers(&cat, 0).unwrap().unwrap().1;
        choices.last_mut().unwrap().intermediate = true;
        choices[3].extra_mib = 30;
        calibration_set(&mut choices, 40);
        assert_eq!(
            choices.iter().map(|v| v.extra_mib).collect::<Vec<_>>(),
            [20, 30, 40]
        );
    }

    #[test]
    fn intermediate_tiers_spend_only_leftovers_after_joint_allocation() {
        let pick = |spare| {
            let mut cat = flexible();
            let mut second = cat.plans[0].clone();
            second.id = "other".into();
            cat.plans.push(second);
            select(&mut cat, Memory::from([("pool".into(), 200 + spare)])).unwrap();
            let peaks = cat
                .plans
                .iter()
                .map(|p| p.fixed_peak()["pool"] - 100)
                .collect::<Vec<_>>();
            assert!(peaks.iter().sum::<u64>() <= spare);
            peaks
        };
        assert_eq!(pick(4), [0, 0]);
        assert_eq!(pick(10), [5, 5]);
        assert_eq!(pick(20), [20, 0]);
        assert_eq!(pick(30), [20, 10]);
        assert_eq!(pick(40), [20, 20]);
        assert_eq!(pick(50), [20, 20]);
        assert_eq!(pick(51), [31, 20]);
        assert_eq!(pick(71), [40, 31]);
        assert_eq!(pick(80), [40, 40]);
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn shared_pool_can_trade_local_latency_for_larger_measured_savings() {
        use timings::{Report, Sample};
        let cache = tempfile::tempdir().unwrap();
        let mut first = catalog();
        let mut compact = first.plans[0].clone();
        compact.id = "compact".into();
        compact.resident_mib.insert("pool".into(), 60);
        compact.options = json!({});
        first.plans[0].options["muxrt_resolution"] = json!({"smaller_plan": compact});
        let sample = |id: Option<&str>, total_us| Sample {
            layout: id.map(String::from),
            batches: vec![],
            batch_width: 1,
            first_output_us: 10,
            remaining_us: total_us - 10,
            total_us,
        };
        Report::save_profiles(
            &first,
            cache.path(),
            vec![sample(None, 100)],
            Some(sample(None, 105)),
            vec![],
            None,
            false,
        )
        .unwrap();
        let mut second = catalog();
        second.plans[0].id = "second".into();
        first.plans.push(second.plans[0].clone());
        first.prewarm = vec!["p".into(), "second".into()];
        let pick = |limit, reverse| {
            let mut cat = first.clone();
            if reverse {
                cat.plans.reverse();
            }
            select_with_cache(
                &mut cat,
                Memory::from([("pool".into(), limit)]),
                Some(cache.path()),
            )
            .unwrap();
            cat
        };
        // Without a second measurement there is no evidence to justify a slowdown.
        assert_eq!(pick(200, false).prewarm[0], "p");
        for time in [60, 95, 98] {
            Report::save(
                &second,
                cache.path(),
                vec![sample(None, 100), sample(Some("small"), time)],
            )
            .unwrap();
            // Enumerate all four possible placements independently of the solver.
            let pairs = [
                (205, 180, "compact", None),
                (200, 200, "p", None),
                (105 + time, 200, "compact", Some("small")),
                (100 + time, 220, "p", Some("small")),
            ];
            for reverse in [false, true] {
                assert_eq!(pick(179, reverse).prewarm[0], "p");
                for cap in [180, 199, 200, 219, 220] {
                    let cat = pick(cap, reverse);
                    let plan = &cat.plans[usize::from(!reverse)];
                    let layout = plan.options[SELECTED].as_str();
                    let peak = cat
                        .plans
                        .iter()
                        .map(|p| p.fixed_peak()["pool"])
                        .sum::<u64>();
                    let timing = |p: &contracts::Plan| {
                        p.options["muxrt_resolution"]["layout_timing"]["total_us"]
                            .as_u64()
                            .unwrap()
                    };
                    let total = cat.plans.iter().map(timing).sum::<u64>();
                    let best = pairs
                        .iter()
                        .filter(|p| p.1 <= cap)
                        .map(|p| (p.0, p.1))
                        .min()
                        .unwrap();
                    assert_eq!((total, peak), best);
                    assert!(pairs.contains(&(total, peak, cat.prewarm[0].as_str(), layout)));
                }
            }
        }
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn cheaper_profile_returns_capacity_and_preserves_upgrade_costs() {
        use timings::{Report, Sample};
        let cache = tempfile::tempdir().unwrap();
        let mut cat = catalog();
        let mut compact = cat.plans[0].clone();
        compact.id = "compact".into();
        compact.profile = Some("low".into());
        compact.resident_mib.insert("pool".into(), 60);
        compact.options = json!({});
        cat.prewarm.push("p".into());
        cat.plans[0].options["muxrt_resolution"] = json!({"smaller_plan": compact});
        let sample = |id: Option<&str>, total_us| Sample {
            layout: id.map(String::from),
            batches: vec![],
            batch_width: 1,
            first_output_us: 10,
            remaining_us: total_us - 10,
            total_us,
        };
        let save = |time| {
            Report::save_profiles(
                &cat,
                cache.path(),
                vec![
                    sample(None, 100),
                    sample(Some("small"), 90),
                    sample(Some("full"), 65),
                ],
                Some(sample(None, time)),
                vec![],
                None,
                false,
            )
            .unwrap()
        };
        let pick = |mut c: Catalog, limit| {
            select_with_cache(
                &mut c,
                Memory::from([("pool".into(), limit)]),
                Some(cache.path()),
            )
            .unwrap();
            assert!(smaller_plan(&c.plans[0]).is_none());
            assert_eq!(c.prewarm[0], c.plans[0].id);
            c
        };
        save(80);
        for cap in [80, 100, 120, 139] {
            let resolved = pick(cat.clone(), cap);
            assert_eq!(resolved.plans[0].id, "compact");
            assert_eq!(resolved.plans[0].fixed_peak()["pool"], 80);
        }
        let full = pick(cat.clone(), 140);
        assert_eq!(full.plans[0].id, "p");
        assert_eq!(full.plans[0].fixed_peak()["pool"], 140);
        assert_eq!(full.plans[0].options[SELECTED], "full");
        let mut joint = cat.clone();
        let mut second = catalog().plans.remove(0);
        second.id = "other".into();
        joint.plans.push(second);
        let both = pick(joint, 200);
        assert_eq!(both.plans[0].id, "compact");
        assert_eq!(both.plans[1].options[SELECTED], "small");
        let mut duplicate = cat.clone();
        duplicate.plans.push(compact);
        assert!(timings::read(&duplicate, 0, cache.path()).is_none());
        save(100);
        assert_eq!(pick(cat.clone(), 100).plans[0].id, "p");
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn compare_profile_local_layouts_at_shared_pool_boundaries() {
        use timings::{Report, Sample};
        let cache = tempfile::tempdir().unwrap();
        let mut cat = catalog();
        let mut compact = cat.plans[0].clone();
        compact.id = "compact".into();
        compact.profile = Some("low".into());
        compact.resident_mib.insert("pool".into(), 60);
        compact.options[OFFERS] = json!([
            {"requires":[],"id":"small","extra_mib":10},
            {"requires":[],"id":"full","extra_mib":40},
            {"requires":[],"id":"other","extra_mib":55}
        ]);
        cat.prewarm.push("p".into());
        cat.plans[0].options["muxrt_resolution"] = json!({"smaller_plan": compact});
        let sample = |id: Option<&str>, total_us| Sample {
            layout: id.map(String::from),
            batches: vec![],
            batch_width: 1,
            first_output_us: 10,
            remaining_us: total_us - 10,
            total_us,
        };
        let primary = || {
            vec![
                sample(None, 100),
                sample(Some("small"), 79),
                sample(Some("full"), 60),
            ]
        };
        let upgrades = || {
            vec![
                sample(Some("small"), 95),
                sample(Some("full"), 80),
                sample(Some("other"), 65),
            ]
        };
        let save = |base, layouts| {
            Report::save_profiles(&cat, cache.path(), primary(), base, layouts, None, false)
        };
        assert!(save(None, upgrades()).is_err());
        save(Some(sample(None, 110)), upgrades()).unwrap();
        let mut upgrades = upgrades();
        upgrades.swap(0, 1);
        assert!(save(Some(sample(None, 110)), upgrades).is_err());
        for (limit, id, layout, peak, time) in [
            (90, "compact", "small", 90, 95),
            (119, "compact", "small", 90, 95),
            (120, "p", "small", 120, 79),
            (135, "compact", "other", 135, 65),
            (140, "p", "full", 140, 60),
        ] {
            let mut c = cat.clone();
            select_with_cache(
                &mut c,
                Memory::from([("pool".into(), limit)]),
                Some(cache.path()),
            )
            .unwrap();
            let plan = &c.plans[0];
            assert_eq!(plan.id, id);
            assert_eq!(c.prewarm, [id]);
            assert_eq!(plan.fixed_peak()["pool"], peak);
            assert_eq!(plan.options[SELECTED], layout);
            assert_eq!(
                plan.options["muxrt_resolution"]["layout_timing"]["total_us"],
                time
            );
            assert!(plan.options.get(OFFERS).is_none());
        }
        let mut second = catalog().plans.remove(0);
        second.id = "other".into();
        cat.plans.push(second);
        for limit in [Memory::new(), Memory::from([("pool".into(), 189)])] {
            let mut c = cat.clone();
            select_with_cache(&mut c, limit, Some(cache.path())).unwrap();
            assert!(c.plans.iter().all(|p| p.options.get(SELECTED).is_none()));
        }
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn calibration_samples_only_regular_tiers_and_the_affordable_boundary() {
        use timings::{Report, Sample};
        let cache = tempfile::tempdir().unwrap();
        let cat = flexible();
        for (budget, ids) in [
            (9, vec!["tiny"]),
            (10, vec!["mini"]),
            (30, vec!["small"]),
            (31, vec!["small", "medium"]),
            (40, vec!["small", "full"]),
        ] {
            let (_, mut choices) = offers(&cat, 0).unwrap().unwrap();
            calibration_set(&mut choices, budget);
            assert_eq!(
                choices.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
                ids
            );
        }
        let sample = |id: Option<&str>, total_us| Sample {
            layout: id.map(String::from),
            batches: vec![],
            batch_width: 1,
            first_output_us: 10,
            remaining_us: total_us - 10,
            total_us,
        };
        let save = |samples| Report::save(&cat, cache.path(), samples);
        assert!(save(vec![sample(None, 100), sample(Some("medium"), 70)]).is_err());
        assert!(save(vec![
            sample(None, 100),
            sample(Some("tiny"), 90),
            sample(Some("mini"), 80)
        ])
        .is_err());
        save(vec![
            sample(None, 100),
            sample(Some("small"), 90),
            sample(Some("medium"), 70),
        ])
        .unwrap();
        for (budget, expected) in [
            (19, json!(null)),
            (30, json!("small")),
            (31, json!("medium")),
            (40, json!("medium")),
        ] {
            let mut resolved = cat.clone();
            select_with_cache(
                &mut resolved,
                Memory::from([("pool".into(), 100 + budget)]),
                Some(cache.path()),
            )
            .unwrap();
            assert_eq!(resolved.plans[0].options[SELECTED], expected);
        }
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

    #[cfg(feature = "scheduler")]
    #[test]
    fn only_the_chosen_layout_can_restrict_openings() {
        use timings::{Report, Sample};
        let mut cat = catalog();
        let plan = &mut cat.plans[0];
        plan.max_sessions = std::num::NonZeroUsize::new(4);
        plan.open_batch.insert("test".into());
        plan.step_batch.insert("test".into(), 4);
        plan.open_batch_limit.insert("test".into(), 2);
        plan.open_batch_expand.insert(
            "test".into(),
            contracts::OpeningRange {
                pointer: "/ids".into(),
                min_items: 1,
                max_items: 8,
            },
        );
        let sample = |id: Option<&str>, expanded, limited| {
            let timing = |overrun| json!({"first_output_us":20,"remaining_us":10,"first_output_overrun_us":overrun});
            let batch=serde_json::from_value(json!({
                "count":2,"batch_width":4,"first_output_target_us":10,
                "first_output_us":20,"remaining_us":10,"first_output_overrun_us":std::cmp::min(expanded,limited),
                "opening_trial":{"task":"test","max_items":6,"expanded":timing(expanded),"limited":timing(limited)}
            })).unwrap();
            Sample::aggregate(id.map(str::to_owned), vec![batch]).unwrap()
        };
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path();
        let report = Report::save(
            &cat,
            cache,
            vec![sample(None, 5, 7), sample(Some("small"), 8, 2)],
        )
        .unwrap();
        let resolve = |budget| {
            let mut resolved = cat.clone();
            select_with_cache(
                &mut resolved,
                Memory::from([("pool".into(), budget)]),
                Some(cache),
            )
            .unwrap();
            resolved.plans.remove(0)
        };
        let full = resolve(130);
        assert_eq!(full.options[SELECTED], "small");
        assert!(full.open_batch_expand.is_empty());
        assert_eq!(full.step_batch_limit("test"), 4);
        assert!(full.opening_slack_us.is_empty());
        let expanded = resolve(110);
        assert_eq!(expanded.open_batch_expand["test"].max_items, 8);
        assert_eq!(expanded.opening_slack_us["test"], 0);
        let path = cache.join("layout-timings").join(&report.key);
        for (pointer, value) in [
            ("/opening_trial/task", json!("other")),
            ("/opening_trial/max_items", json!(10)),
            ("/opening_trial/limited/first_output_overrun_us", json!(9)),
            ("/first_output_target_us", json!(11)),
        ] {
            let mut modified = json!(report);
            *modified["samples"][1]["batches"][0]
                .pointer_mut(pointer)
                .unwrap() = value;
            std::fs::write(&path, modified.to_string()).unwrap();
            assert!(timings::read(&cat, 0, cache).is_none());
            assert_eq!(resolve(130).open_batch_expand["test"].max_items, 8);
        }

        let mut modified = json!(report);
        modified["samples"][1]["batches"][0]["opening_trial"]["max_opening_slowdown_pct"] =
            json!(0);
        std::fs::write(&path, modified.to_string()).unwrap();
        assert!(timings::read(&cat, 0, cache).is_none());

        // A calibration under memory pressure measures only the base.
        // Recovered capacity must not bypass the measured opening rule.
        Report::save(&cat, cache, vec![sample(None, 8, 2)]).unwrap();
        let tight = resolve(110);
        assert!(tight.open_batch_expand.is_empty());
        assert!(tight.options.get(SELECTED).is_none());
        let recovered = resolve(160);
        assert!(recovered.options.get(SELECTED).is_none());
        assert!(recovered.open_batch_expand.is_empty());
        assert_eq!(recovered.fixed_peak(), tight.fixed_peak());
        assert_eq!(
            recovered.options["muxrt_resolution"],
            tight.options["muxrt_resolution"]
        );

        // A worker without any alternative layouts can still compare openings.
        cat.plans[0].options.as_object_mut().unwrap().remove(OFFERS);
        let peak = cat.plans[0].fixed_peak();
        let mut incomplete = sample(None, 8, 2);
        incomplete.batches[0].opening_trial = None;
        assert!(Report::save(&cat, cache, vec![incomplete]).is_err());
        Report::save(&cat, cache, vec![sample(None, 8, 2)]).unwrap();
        select_with_cache(&mut cat, Memory::new(), Some(cache)).unwrap();
        assert!(cat.plans[0].open_batch_expand.is_empty());
        assert_eq!(cat.plans[0].fixed_peak(), peak);
        assert_eq!(cat.plans[0].step_batch_limit("test"), 4);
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

    #[cfg(feature = "scheduler")]
    #[test]
    fn weighted_batches_change_layout_and_reject_inconsistent_cache() {
        use timings::{BatchTiming, Report, Sample};
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path();
        let cat = catalog();
        let sample = |layout: Option<&str>, count, first, tail| {
            Sample::aggregate(
                layout.map(str::to_owned),
                vec![
                    BatchTiming {
                        balance_phases: false,
                        require_phase_gains: false,
                        phase_medians: None,
                        first_output_target_us: None,
                        first_output_overrun_us: 0,
                        opening_trial: None,
                        continuation_target_us: None,
                        continuation_p95_us: None,
                        completion_target_us: None,
                        count,
                        batch_width: 1,
                        first_output_us: first,
                        remaining_us: 0,
                    },
                    BatchTiming {
                        balance_phases: false,
                        require_phase_gains: false,
                        phase_medians: None,
                        first_output_target_us: None,
                        first_output_overrun_us: 0,
                        opening_trial: None,
                        continuation_target_us: None,
                        continuation_p95_us: None,
                        completion_target_us: None,
                        count: 1,
                        batch_width: 2,
                        first_output_us: 5,
                        remaining_us: tail,
                    },
                ],
            )
        };
        assert!(sample(None, u64::MAX, 2, 1).is_none());
        assert!(sample(None, u64::MAX, 1, 1).is_none());
        for (count, expected) in [(1, json!("small")), (4, json!(null))] {
            let base = sample(None, count, 10, 50).unwrap();
            let upgrade = sample(Some("small"), count, 20, 20).unwrap();
            let report = Report::save(&cat, cache, vec![base, upgrade]).unwrap();
            let mut resolved = cat.clone();
            select_with_cache(
                &mut resolved,
                Memory::from([("pool".into(), 120)]),
                Some(cache),
            )
            .unwrap();
            let options = &resolved.plans[0].options;
            assert_eq!(options[SELECTED], expected);
            assert_eq!(
                options["muxrt_resolution"]["layout_timing"]["total_us"],
                if count == 1 { 45 } else { 95 }
            );
            let path = cache.join("layout-timings").join(&report.key);
            for field in [
                "batch_width",
                "count",
                "remaining_us",
                "completion_target_us",
            ] {
                let mut modified = json!(report);
                modified["samples"][1]["batches"][0][field] = json!(2);
                std::fs::write(&path, modified.to_string()).unwrap();
                assert!(timings::read(&cat, 0, cache).is_none());
            }
        }
    }

    #[test]
    fn only_selected_peers_on_the_same_queue_can_exhaust_opening_slack() {
        let mut cat = catalog();
        let p = &mut cat.plans[0];
        p.options["muxrt_resolution"] = json!({});
        p.opening_slack_us.insert("urgent".into(), 200);
        p.opening_slack_us.insert("normal".into(), 500);
        for id in ["short", "long", "independent"] {
            let mut peer = catalog().plans.remove(0);
            peer.id = id.into();
            cat.plans.push(peer);
        }
        cat.plans[3].compute = vec!["other".into()];
        report_opening_risks(&mut cat, &[(0, 900), (1, 300), (2, 500), (3, 800)]);
        assert_eq!(
            cat.plans[0].options["muxrt_resolution"]["opening_contention"],
            json!({"urgent":{"peer_plan":"long","continuation_p95_us":500,"excess_us":300}})
        );
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn continuation_budget_precedes_completion_and_rejects_invalid_samples() {
        use timings::{Report, Sample};
        let cache = tempfile::tempdir().unwrap();
        let mut cat = catalog();
        let make = |id, time, p95: Option<u64>| {
            let batch = serde_json::from_value(json!({
                "count":3,"batch_width":1,"first_output_us":10,"remaining_us":time,
                "continuation_target_us":15,"continuation_p95_us":p95
            }))
            .unwrap();
            Sample::aggregate(id, vec![batch])
        };
        for invalid in [None, Some(0), Some(81)] {
            assert!(make(None, 80, invalid).is_none());
        }
        let baseline = make(None, 100, Some(25)).unwrap();
        assert_eq!(baseline.cost(), (30, 330));
        let report = Report::save(
            &cat,
            cache.path(),
            vec![
                baseline,
                make(Some("small".into()), 90, Some(14)).unwrap(),
                make(Some("full".into()), 60, Some(16)).unwrap(),
            ],
        )
        .unwrap();
        select_with_cache(
            &mut cat,
            Memory::from([("pool".into(), 140)]),
            Some(cache.path()),
        )
        .unwrap();
        assert_eq!(cat.plans[0].options[SELECTED], "small");
        let path = cache.path().join("layout-timings").join(&report.key);
        let mut modified = json!(report);
        modified["samples"][1]["batches"][0]["continuation_target_us"] = json!(20);
        std::fs::write(path, modified.to_string()).unwrap();
        assert!(timings::read(&catalog(), 0, cache.path()).is_none());
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn memory_tolerance_keeps_a_cheaper_compact_tie() {
        use timings::{Report, Sample};
        let mut cat = catalog();
        let mut compact = cat.plans[0].clone();
        compact.id = "compact".into();
        compact.resident_mib.insert("pool".into(), 60);
        compact.options = json!({});
        cat.plans[0].options["muxrt_resolution"] = json!({"smaller_plan": compact});
        let sample = |total: u64| {
            let batch = serde_json::from_value(json!({
                "count": 1, "batch_width": 1,
                "first_output_us": 20, "remaining_us": total - 20
            }))
            .unwrap();
            Sample::aggregate(None, vec![batch]).unwrap()
        };
        let dir = tempfile::tempdir().unwrap();
        let pick = |time, pct, memory| {
            let mut c = cat.clone();
            Report::save_profiles(
                &c,
                dir.path(),
                vec![sample(100)],
                Some(sample(time)),
                vec![],
                pct,
                memory,
            )
            .unwrap();
            select_with_cache(
                &mut c,
                Memory::from([("pool".into(), 140)]),
                Some(dir.path()),
            )
            .unwrap();
            c.plans[0].id.clone()
        };
        assert_eq!(pick(102, Some(2), true), "compact");
        assert_eq!(pick(103, Some(2), true), "p");
        assert_eq!(pick(102, Some(2), false), "p");
        assert!(Report::save_profiles(
            &cat,
            dir.path(),
            vec![sample(100)],
            Some(sample(102)),
            vec![],
            None,
            true
        )
        .is_err());
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn completion_tolerance_is_anchored_to_the_fastest_eligible_layout() {
        use timings::{Report, Sample};
        let dir = tempfile::tempdir().unwrap();
        let select = |pct, times: [(u64, u64); 3], deadline: u64, budget, memory| {
            let mut cat = catalog();
            let samples = [None, Some("small"), Some("full")]
                .into_iter()
                .zip(times)
                .map(|(id, (first, total))| {
                    let batch = serde_json::from_value(json!({
                        "count": 2,
                        "batch_width": 1,
                        "first_output_us": first,
                        "remaining_us": total-first,
                        "completion_target_us": std::num::NonZeroU64::new(deadline)
                    }))
                    .unwrap();
                    Sample::aggregate(id.map(str::to_owned), vec![batch]).unwrap()
                })
                .collect();
            Report::save_profiles(&cat, dir.path(), samples, None, vec![], pct, memory).unwrap();
            select_with_cache(
                &mut cat,
                Memory::from([("pool".into(), budget)]),
                Some(dir.path()),
            )
            .unwrap();
            cat.plans[0].options[SELECTED].clone()
        };
        let pick = |pct, times, deadline, budget| select(pct, times, deadline, budget, false);
        let times = [(5, 1020), (40, 1000), (20, 1010)];
        assert_eq!(select(Some(1), times, 0, 140, true), "small");
        assert_eq!(select(Some(2), times, 0, 140, true), json!(null));
        assert_eq!(select(Some(2), times, 1000, 140, true), "small");
        assert_eq!(pick(None, times, 0, 140), "small");
        assert_eq!(pick(Some(0), times, 0, 140), "small");
        // Full is exactly on the inclusive boundary. The base is only
        // 10 us farther away but cannot chain onto the qualified full tier.
        assert_eq!(pick(Some(1), times, 0, 140), "full");
        assert_eq!(pick(Some(1), times, 0, 120), "small");
        assert_eq!(pick(Some(1), times, 1000, 140), "small");
        assert_eq!(pick(Some(2), times, 0, 140), json!(null));
        assert_eq!(
            pick(Some(1), [(45, 1000), (30, 1011), (10, 1012)], 0, 140),
            json!(null)
        );
        assert_eq!(
            pick(Some(1), [(45, 1000), (30, 1010), (10, 1011)], 0, 140),
            "small"
        );
        assert_eq!(
            pick(Some(0), [(45, 1000), (30, 1000), (10, 1000)], 0, 140),
            "full"
        );
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn balanced_selection_uses_phase_medians_and_preserves_deadlines() {
        use timings::{BatchTiming, Report, Sample};
        let pick = |balanced: bool, target, tail| {
            let mut cat = catalog();
            let dir = tempfile::tempdir().unwrap();
            let sample = |name: Option<&str>, first, remaining, median_first| {
                Sample::aggregate(
                    name.map(str::to_owned),
                    vec![BatchTiming {
                        balance_phases: balanced,
                        require_phase_gains: false,
                        phase_medians: balanced.then_some(opening::PhaseMedians {
                            first_output_us: median_first,
                            remaining_us: remaining,
                        }),
                        first_output_us: first,
                        remaining_us: remaining,
                        count: 2,
                        batch_width: 1,
                        first_output_target_us: None,
                        first_output_overrun_us: 0,
                        continuation_target_us: None,
                        continuation_p95_us: None,
                        completion_target_us: std::num::NonZeroU64::new(target),
                        opening_trial: None,
                    }],
                )
                .unwrap()
            };
            let report = Report::save(
                &cat,
                dir.path(),
                vec![
                    sample(None, 10, tail, 10),
                    sample(Some("small"), 8, 700, 12),
                    sample(Some("full"), 9, 800, 6),
                ],
            )
            .unwrap();
            let mut invalid = json!(report);
            invalid["samples"][1]["batches"][0]["balance_phases"] = json!(!balanced);
            let path = dir.path().join("layout-timings").join(&report.key);
            let raw = std::fs::read(&path).unwrap();
            std::fs::write(&path, invalid.to_string()).unwrap();
            assert!(timings::read(&cat, 0, dir.path()).is_none());
            std::fs::write(&path, raw).unwrap();
            select_with_cache(
                &mut cat,
                Memory::from([("pool".into(), 140)]),
                Some(dir.path()),
            )
            .unwrap();
            cat.plans[0].options[SELECTED].clone()
        };
        assert_eq!(pick(false, 0, 1000), "small");
        assert_eq!(pick(true, 0, 1000), "full");
        assert_eq!(pick(true, 750, 1000), "small");
        assert_eq!(pick(true, 0, 0), json!(null));
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn phase_checks_exclude_regressions_before_ranking_eligible_tiers() {
        use timings::{BatchTiming, Report, Sample};
        let dir = tempfile::tempdir().unwrap();
        let sample = |layout: Option<&str>, strict, first, tail| {
            let batch = |require_phase_gains: bool, first_output_us, remaining_us| BatchTiming {
                phase_medians: require_phase_gains.then_some(opening::PhaseMedians {
                    first_output_us,
                    remaining_us,
                }),
                balance_phases: false,
                require_phase_gains,
                first_output_us,
                remaining_us,
                count: 1,
                batch_width: 1,
                first_output_target_us: None,
                first_output_overrun_us: 0,
                continuation_target_us: None,
                continuation_p95_us: None,
                completion_target_us: None,
                opening_trial: None,
            };
            // Gains on the other batch cannot hide a failed phase check.
            Sample::aggregate(
                layout.map(str::to_owned),
                vec![
                    batch(strict, first, tail),
                    batch(false, if layout.is_none() { 100 } else { 10 }, 0),
                ],
            )
            .unwrap()
        };
        let pick = |strict, first, tail, budget| {
            let mut cat = catalog();
            Report::save(
                &cat,
                dir.path(),
                vec![
                    sample(None, strict, 50, 50),
                    sample(Some("small"), strict, first, tail),
                    sample(Some("full"), strict, 45, 45),
                ],
            )
            .unwrap();
            select_with_cache(
                &mut cat,
                Memory::from([("pool".into(), budget)]),
                Some(dir.path()),
            )
            .unwrap();
            cat.plans[0].options[SELECTED].clone()
        };
        for (first, tail) in [(51, 10), (10, 51), (50, 10), (10, 50)] {
            assert_eq!(pick(false, first, tail, 140), "small");
            assert_eq!(pick(true, first, tail, 120), json!(null));
            assert_eq!(pick(true, first, tail, 140), "full");
        }
        assert_eq!(pick(true, 30, 30, 140), "small");
        for (first_output_us, remaining_us) in [(50, 20), (20, 51)] {
            // The intact median-completion pass improves both intervals.
            // The independent medians must agree before spending memory.
            let cat = catalog();
            let mut upgrade = sample(Some("small"), true, 30, 30);
            upgrade.batches[0].phase_medians = Some(opening::PhaseMedians {
                first_output_us,
                remaining_us,
            });
            let report =
                Report::save(&cat, dir.path(), vec![sample(None, true, 50, 50), upgrade]).unwrap();
            let mut resolved = cat.clone();
            select_with_cache(
                &mut resolved,
                Memory::from([("pool".into(), 120)]),
                Some(dir.path()),
            )
            .unwrap();
            assert!(resolved.plans[0].options[SELECTED].is_null());
            let mut old = json!(report);
            for s in old["samples"].as_array_mut().unwrap() {
                s["batches"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("phase_medians");
            }
            std::fs::write(
                dir.path().join("layout-timings").join(report.key),
                old.to_string(),
            )
            .unwrap();
            assert!(timings::read(&cat, 0, dir.path()).is_none());
        }
        assert!(Report::save(
            &catalog(),
            dir.path(),
            vec![
                sample(None, true, 50, 50),
                sample(Some("small"), false, 10, 10)
            ]
        )
        .is_err());
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn targets_precede_total_time_without_changing_admission() {
        use timings::{BatchTiming, Report, Sample};
        let dir = tempfile::tempdir().unwrap();
        let cat = catalog();
        let sample = |layout: Option<&str>, duration, background| {
            Sample::aggregate(
                layout.map(str::to_owned),
                vec![
                    BatchTiming {
                        balance_phases: false,
                        require_phase_gains: false,
                        phase_medians: None,
                        first_output_target_us: None,
                        first_output_overrun_us: 0,
                        opening_trial: None,
                        count: 3,
                        batch_width: 2,
                        first_output_us: 4,
                        remaining_us: duration,
                        continuation_target_us: None,
                        continuation_p95_us: None,
                        completion_target_us: std::num::NonZeroU64::new(10),
                    },
                    BatchTiming {
                        balance_phases: false,
                        require_phase_gains: false,
                        phase_medians: None,
                        first_output_target_us: None,
                        first_output_overrun_us: 0,
                        opening_trial: None,
                        count: 1,
                        batch_width: 1,
                        first_output_us: background,
                        remaining_us: 0,
                        continuation_target_us: None,
                        continuation_p95_us: None,
                        completion_target_us: None,
                    },
                ],
            )
            .unwrap()
        };
        let base = sample(None, 8, 1);
        let small = sample(Some("small"), 6, 30);
        let full = sample(Some("full"), 5, 30);
        assert_eq!(base.cost(), (6, 37));
        assert_eq!(small.cost(), (0, 60));
        assert_eq!(full.cost(), (0, 57));
        Report::save(&cat, dir.path(), vec![base, small, full]).unwrap();
        for (budget, expected) in [
            (119, json!(null)),
            (120, json!("small")),
            (140, json!("full")),
        ] {
            let mut resolved = cat.clone();
            select_with_cache(
                &mut resolved,
                Memory::from([("pool".into(), budget)]),
                Some(dir.path()),
            )
            .unwrap();
            assert_eq!(resolved.plans[0].options[SELECTED], expected);
        }
    }

    #[test]
    fn first_output_savings_break_completion_ties_in_shared_memory() {
        let steps = [
            (0, 8, (0, 0, 90)),
            (1, 4, (0, 0, 50)),
            (2, 4, (0, 0, 60)),
            (3, 8, (0, 1, -1)),
        ];
        assert_eq!(best_steps(&steps[..3], 8), vec![1, 2]);
        assert_eq!(best_steps(&steps, 8), vec![3]);
    }

    #[test]
    fn compare_overruns_before_savings_across_plans() {
        let groups = vec![
            vec![(0, 10, (0, i128::from(u64::MAX), 0))],
            vec![(1, 6, (1, -100, 0))],
            vec![(2, 4, (1, -200, 0))],
            vec![(3, 10, (2, -400, 0))],
        ];
        assert_eq!(best_layouts(&groups, 10), vec![1, 2]);
        assert_eq!(best_layouts(&groups, 6), vec![1]);
        assert_eq!(best_layouts(&groups, 20), vec![1, 2, 3]);
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn shared_pool_compares_measured_marginal_savings() {
        use timings::{Report, Sample};
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path();
        let first = catalog();
        let mut second = catalog();
        second.plans[0].id = "other".into();
        second.plans[0].model = "other".into();
        second.plans[0].options[OFFERS][0]["extra_mib"] = json!(10);
        let calibrate = |cat: &Catalog, small, full| {
            let sample = |layout: Option<&str>, total_us| Sample {
                layout: layout.map(str::to_owned),
                batches: Vec::new(),
                batch_width: 2,
                first_output_us: 10,
                remaining_us: total_us - 10,
                total_us,
            };
            Report::save(
                cat,
                cache,
                vec![
                    sample(None, 100),
                    sample(Some("small"), small),
                    sample(Some("full"), full),
                ],
            )
            .unwrap();
        };
        let pick = |spare: u64| {
            let mut cat = first.clone();
            cat.plans.push(second.plans[0].clone());
            select_with_cache(
                &mut cat,
                Memory::from([("pool".into(), 200 + spare)]),
                Some(cache),
            )
            .unwrap();
            assert!(
                cat.plans
                    .iter()
                    .map(|p| p.fixed_peak()["pool"])
                    .sum::<u64>()
                    <= 200 + spare
            );
            cat.plans
                .iter()
                .map(|p| p.options[SELECTED].clone())
                .collect::<Vec<_>>()
        };
        calibrate(&first, 80, 77);
        // Missing measurements preserve declaration order.
        assert_eq!(pick(20), vec![json!("small"), json!(null)]);
        calibrate(&second, 90, 50);
        // Both first tiers fit, but the second plan alone saves 50 us vs 30 us.
        assert_eq!(pick(40), vec![json!(null), json!("full")]);
        assert_eq!(pick(20), vec![json!("small"), json!(null)]);
        // The more efficient step saves less total time when only one fits.
        calibrate(&second, 85, 79);
        assert_eq!(pick(20), vec![json!("small"), json!(null)]);
        calibrate(&second, 75, 69);
        assert_eq!(pick(20), vec![json!(null), json!("small")]);
        assert_eq!(pick(30), vec![json!("small"), json!("small")]);
        assert_eq!(pick(60), vec![json!("small"), json!("full")]);
        // Recompute from the current layout even when the cheaper tier lost.
        calibrate(&second, 110, 55);
        assert_eq!(pick(40), vec![json!(null), json!("full")]);
        assert_eq!(pick(80), vec![json!("full"), json!("full")]);

        // The first plan measured only a losing small tier. Its unmeasured
        // full tier must not displace the second plan's proven 45 us gain.
        let mut partial = timings::read(&first, 0, cache).unwrap().samples;
        partial.pop();
        partial[1].remaining_us = 100;
        partial[1].total_us = 110;
        Report::save(&first, cache, partial).unwrap();
        assert_eq!(pick(40), vec![json!(null), json!("full")]);
        assert_eq!(pick(80), vec![json!(null), json!("full")]);
    }

    fn time_only(steps: &[(usize, u64, u64)], budget: u64) -> Vec<usize> {
        let steps: Vec<_> = steps
            .iter()
            .map(|&(i, c, t)| (i, c, (0, i128::from(t), 0)))
            .collect();
        best_steps(&steps, budget)
    }

    #[test]
    fn compare_indivisible_layout_combinations() {
        assert_eq!(
            time_only(&[(0, 1296, 26112), (1, 636, 18714)], 1500),
            vec![0]
        );
        assert_eq!(
            time_only(&[(0, 10, 15), (1, 6, 10), (2, 4, 9)], 10),
            vec![1, 2]
        );
        assert_eq!(time_only(&[(0, 10, 15), (1, 6, 15)], 10), vec![1]);
        assert_eq!(time_only(&[(0, 10, 15), (1, 10, 15)], 10), vec![0]);
        assert_eq!(
            time_only(&[(0, 1, u64::MAX), (1, 1, 1)], u64::MAX),
            vec![0, 1]
        );
    }

    #[test]
    fn compare_exclusive_tiers_to_all_combinations() {
        let groups = vec![
            vec![(0, 2, 4), (0, 6, 15)],
            vec![(1, 3, 6), (1, 5, 11), (1, 8, 17)],
            vec![(2, 1, 3), (2, 4, 9)],
        ];
        let tagged: Vec<Vec<_>> = groups
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|&step| (step, step.1, (0, i128::from(step.2), 0)))
                    .collect()
            })
            .collect();
        let mut combinations = vec![(0, 0)];
        for group in &groups {
            let previous = combinations.clone();
            for &(_, cost, saving) in group {
                combinations.extend(previous.iter().map(|(c, s)| (c + cost, s + saving)));
            }
        }
        for budget in 0..=18 {
            let chosen = best_layouts(&tagged, budget);
            assert!(chosen.windows(2).all(|pair| pair[0].0 < pair[1].0));
            let cost: u64 = chosen.iter().map(|step| step.1).sum();
            let saving: u64 = chosen.iter().map(|step| step.2).sum();
            let best = combinations
                .iter()
                .filter(|(c, _)| *c <= budget)
                .max_by_key(|&&(c, s)| (s, std::cmp::Reverse(c)));
            assert_eq!(best, Some(&(cost, saving)));
        }
    }

    #[test]
    fn compare_round_to_exhaustive_subsets() {
        let steps = [(0, 3, 8), (1, 7, 15), (2, 2, 5), (3, 6, 14), (4, 5, 12)];
        let score = |ids: Vec<usize>| {
            let cost: u64 = ids.iter().map(|&i| steps[i].1).sum();
            let value: u64 = ids.iter().map(|&i| steps[i].2).sum();
            (value, std::cmp::Reverse(cost))
        };
        for budget in 0..=24 {
            let best = (0..1 << steps.len())
                .map(|mask| score((0..steps.len()).filter(|i| mask & (1 << i) != 0).collect()))
                .filter(|(_, std::cmp::Reverse(cost))| *cost <= budget)
                .max()
                .unwrap();
            assert_eq!(score(time_only(&steps, budget)), best);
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
            batches: Vec::new(),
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

        // A tie keeps the base even when an unmeasured tier would fit.
        Report::save(
            &catalog(),
            cache,
            vec![sample(None, 80), sample(Some("small"), 80)],
        )
        .unwrap();
        assert_eq!(pick(catalog(), 120).fixed_peak()["pool"], 100);
        assert_eq!(pick(catalog(), 140).fixed_peak()["pool"], 100);
        // Rerunning calibration can qualify successively larger layouts.
        for (full, expected) in [(false, "small"), (true, "full")] {
            let mut samples = vec![sample(None, 80), sample(Some("small"), 70)];
            if full {
                samples.push(sample(Some("full"), 60));
            }
            Report::save(&catalog(), cache, samples).unwrap();
            assert_eq!(pick(catalog(), 140).options[SELECTED], expected);
            assert_eq!(pick(catalog(), 120).options[SELECTED], "small");
            assert_eq!(pick(catalog(), 119).fixed_peak()["pool"], 100);
        }
        std::fs::write(cache.join("layout-timings").join(saved.key), b"{").unwrap();
        assert_eq!(pick(catalog(), 120).options[SELECTED], "small");
    }
}
