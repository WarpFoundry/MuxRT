//! Calibrate only the upper bound of an existing opening rule.
//! Requests and their contents never enter the timing cache.
use super::timings::BatchTiming;
use contracts::Plan;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
pub(super) struct Measurement {
    pub first_output_us: u64,
    pub remaining_us: u64,
    pub first_output_overrun_us: u64,
}

#[derive(Debug, Deserialize, Serialize)]
pub(super) struct Trial {
    pub task: String,
    pub max_items: usize,
    pub expanded: Measurement,
    pub limited: Measurement,
}

impl Trial {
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
        *wide = add(*wide, b.weighted(t.expanded)?)?;
        *narrow = add(*narrow, b.weighted(t.limited)?)?;
    }
    let mut result = BTreeMap::new();
    for (task, sizes) in tasks {
        if !targeted.contains(task) {
            return None;
        }
        let mut narrow = sizes.values().try_fold((0, 0), |s, v| add(s, v.1))?;
        let mut wide = (0, 0);
        let mut best = narrow;
        let mut limit = None;
        for (&size, &(expanded, limited)) in &sizes {
            narrow = (narrow.0 - limited.0, narrow.1 - limited.1);
            wide = add(wide, expanded)?;
            let cost = add(wide, narrow)?;
            if cost <= best {
                best = cost;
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
            first_output_us: 20,
            remaining_us: 10,
            first_output_overrun_us: overrun,
        };
        BatchTiming {
            count,
            batch_width: 4,
            first_output_us: 20,
            remaining_us: 10,
            first_output_target_us: std::num::NonZeroU64::new(10),
            first_output_overrun_us: wide,
            completion_target_us: None,
            opening_trial: Some(Trial {
                task: "task".into(),
                max_items: size,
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
