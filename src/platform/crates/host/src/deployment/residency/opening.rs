//! Calibrate only the upper bound of an existing opening rule.
//! Requests and their contents never enter the timing cache.
use super::timings::BatchTiming;
use contracts::Plan;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
pub(super) struct PhaseMedians {
    pub first_output_us: u64,
    pub remaining_us: u64,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
pub(super) struct Measurement {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_medians: Option<PhaseMedians>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation_p95_us: Option<u64>,
    pub first_output_us: u64,
    pub remaining_us: u64,
    pub first_output_overrun_us: u64,
}

#[derive(Debug, Deserialize, Serialize)]
pub(super) struct Trial {
    pub task: String,
    pub max_items: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_opening_slowdown_pct: Option<u32>,
    pub expanded: Measurement,
    pub limited: Measurement,
}

impl Trial {
    pub fn workload(&self) -> (&str, usize, Option<u32>) {
        (&self.task, self.max_items, self.max_opening_slowdown_pct)
    }

    pub fn fits(&self, plan: &Plan, width: usize) -> bool {
        width > plan.initial_batch_limit(&self.task)
            && width <= plan.step_batch_limit(&self.task)
            && plan
                .open_batch_expand
                .get(&self.task)
                .is_some_and(|range| (range.min_items..=range.max_items).contains(&self.max_items))
    }
}

// Each cohort switches as a unit at the largest input length in that
// batch. Scan the prefix costs, retaining the widest limit on a tie.
// None disables expansion. An absent limit preserves the declared range.
pub(super) type Limits = BTreeMap<String, Option<usize>>;

pub(super) fn limits(batches: &[BatchTiming]) -> Option<Limits> {
    type Cost = (u64, u64);
    fn add(a: Cost, b: Cost) -> Option<Cost> {
        Some((a.0.checked_add(b.0)?, a.1.checked_add(b.1)?))
    }
    // A batch that cannot tolerate a narrower opening forces every
    // shorter batch of that task to remain expanded as well.
    let mut required = BTreeMap::<&str, usize>::new();
    let mut targeted = std::collections::BTreeSet::new();
    let mut tasks = BTreeMap::<&str, BTreeMap<usize, (Cost, Cost)>>::new();
    for b in batches {
        let Some(t) = &b.opening_trial else { continue };
        if b.first_output_target_us.is_some() {
            targeted.insert(t.task.as_str());
        }
        let (wide, narrow) = tasks
            .entry(&t.task)
            .or_default()
            .entry(t.max_items)
            .or_default();
        let expanded = b.weighted(t.expanded)?;
        let limited = b.weighted(t.limited)?;
        if let Some(pct) = t.max_opening_slowdown_pct {
            if u128::from(limited.1) * 100 > u128::from(expanded.1) * (100 + u128::from(pct)) {
                let floor = required.entry(&t.task).or_default();
                *floor = (*floor).max(t.max_items);
            }
        }
        *wide = add(*wide, expanded)?;
        *narrow = add(*narrow, limited)?;
    }
    let mut result = BTreeMap::new();
    for (task, sizes) in tasks {
        if !targeted.contains(task) {
            return None;
        }
        let mut narrow = sizes.values().try_fold((0, 0), |s, v| add(s, v.1))?;
        let mut wide = (0, 0);
        let floor = required.get(task);
        let mut best = floor.is_none().then_some(narrow);
        let mut limit = None;
        for (&size, &(expanded, limited)) in &sizes {
            narrow = (narrow.0 - limited.0, narrow.1 - limited.1);
            wide = add(wide, expanded)?;
            let cost = add(wide, narrow)?;
            if floor.is_none_or(|&min| size >= min) && best.is_none_or(|v| cost <= v) {
                best = Some(cost);
                limit = Some(size);
            }
        }
        if Some(*sizes.last_key_value()?.0) != limit {
            result.insert(task.to_owned(), limit);
        }
    }
    Some(result)
}

pub(super) fn selected<'a>(trial: &'a Trial, limits: &Limits) -> &'a Measurement {
    if limits
        .get(&trial.task)
        .is_some_and(|max| max.is_none_or(|size| trial.max_items > size))
    {
        &trial.limited
    } else {
        &trial.expanded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch(size: usize, count: u64, wide: u64, limited: u64) -> BatchTiming {
        let m = |overrun| Measurement {
            continuation_p95_us: None,
            phase_medians: None,
            first_output_us: 20,
            remaining_us: 10,
            first_output_overrun_us: overrun,
        };
        BatchTiming {
            balance_phases: false,
            require_phase_gains: false,
            phase_medians: None,
            count,
            batch_width: 4,
            first_output_us: 20,
            remaining_us: 10,
            first_output_target_us: std::num::NonZeroU64::new(10),
            first_output_overrun_us: wide,
            continuation_target_us: None,
            continuation_p95_us: None,
            completion_target_us: None,
            opening_trial: Some(Trial {
                task: "task".into(),
                max_items: size,
                max_opening_slowdown_pct: None,
                expanded: m(wide),
                limited: m(limited),
            }),
        }
    }

    #[test]
    fn choose_one_monotone_range_across_repeated_sizes_and_weights() {
        let mut batches = [
            batch(9, 1, 1, 3),
            batch(4, 1, 5, 1),
            batch(4, 1, 1, 2),
            batch(0, 1, 0, 9),
        ];
        // The longest size favors expansion but cannot skip size four.
        assert_eq!(limits(&batches).unwrap()["task"], Some(0));
        batches[0].count = 2;
        assert!(limits(&batches).unwrap().is_empty());
        batches[0].count = 1;
        batches[3] = batch(0, 1, 5, 1);
        assert_eq!(limits(&batches).unwrap()["task"], None);
    }

    #[test]
    fn completion_guard_cannot_be_outweighed_or_skipped() {
        let mut batches = [batch(2, 1000, 10, 0), batch(5, 1, 1, 0), batch(8, 1, 5, 0)];
        let trial = batches[1].opening_trial.as_mut().unwrap();
        trial.limited.remaining_us = 13;
        trial.max_opening_slowdown_pct = Some(9);
        // The middle batch would take 33 instead of 30 us. All shorter
        // batches must also stay expanded despite their higher weight.
        assert_eq!(limits(&batches).unwrap()["task"], Some(5));
        batches[1]
            .opening_trial
            .as_mut()
            .unwrap()
            .max_opening_slowdown_pct = Some(10);
        assert_eq!(limits(&batches).unwrap()["task"], None);
        let trial = batches[2].opening_trial.as_mut().unwrap();
        trial.max_opening_slowdown_pct = Some(0);
        trial.limited.remaining_us += 1;
        assert!(limits(&batches).unwrap().is_empty());
    }

    #[test]
    fn completion_guard_is_per_task_and_uses_wide_arithmetic() {
        let mut a = batch(5, u64::MAX / 32, 1, 0);
        let t = a.opening_trial.as_mut().unwrap();
        t.max_opening_slowdown_pct = Some(0);
        t.limited.remaining_us += 1;
        let mut b = batch(5, 1, 1, 0);
        b.opening_trial.as_mut().unwrap().task = "other".into();
        assert_eq!(
            limits(&[a, b]).unwrap(),
            BTreeMap::from([("other".into(), None)])
        );
    }

    #[test]
    fn completion_target_and_first_output_target_share_one_cost() {
        let mut b = batch(7, 2, 3, 0);
        b.completion_target_us = std::num::NonZeroU64::new(28);
        assert_eq!(b.weighted(b.measurement()), Some((10, 60)));
        b.opening_trial.as_mut().unwrap().limited.remaining_us = 15;
        assert!(limits(&[b]).unwrap().is_empty());
    }

    #[test]
    fn reject_overflow_and_impossible_waits_on_either_arm() {
        assert!(limits(&[batch(8, u64::MAX, 1, 2)]).is_none());
        assert!(limits(&[batch(8, 1, 0, 41)]).is_none());
        let mut b = batch(8, 1, 0, 0);
        b.first_output_target_us = None;
        assert!(limits(&[b]).is_none());
    }
}
