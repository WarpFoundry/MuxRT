//! One worker's description of the next step. Units are local to a batch key:
//! the host never interprets tokens, audio frames or tensor shapes.
use contracts::{Plan, StepBatchGroup};
use serde_json::Value;

pub struct Offer {
    pub(super) group: StepBatchGroup,
    pub(super) work: Option<Work>,
}

impl Offer {
    pub fn group(&self) -> &StepBatchGroup {
        &self.group
    }
    /// Validated work for this row. Only the batch builder owns the merge limit.
    pub fn units(&self) -> Option<u64> {
        self.work.map(|work| work.units)
    }

    /// Padded batches pay for the largest row at every position.
    pub fn is_padded(&self) -> bool {
        self.work.is_some_and(|work| work.padded)
    }

    pub fn from_progress(plan: &Plan, key: Option<String>, telemetry: &Value) -> Option<Self> {
        let group = plan.step_batch_group(key, telemetry)?;
        // A malformed hint must not accidentally opt into unrestricted merging.
        let work = match telemetry.get("next_batch_work") {
            None => None,
            Some(value) => Some(Work::parse(value)?),
        };
        Some(Self { group, work })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Work {
    units: u64,
    limit: u64,
    padded: bool,
}

impl Work {
    fn parse(value: &Value) -> Option<Self> {
        let units = value.get("units")?.as_u64()?;
        // Use a distinct field so older readers reject a padded offer
        // instead of silently applying the less restrictive sum rule.
        let (limit, padded) = match (value.get("limit"), value.get("padded_limit")) {
            (Some(sum), None) => (sum.as_u64()?, false),
            (None, Some(rectangle)) => (rectangle.as_u64()?, true),
            _ => return None,
        };
        (units > 0 && units <= limit).then_some(Self {
            units,
            limit,
            padded,
        })
    }

    /// Every participating row's ceiling applies to the whole turn. A skipped
    /// peer leaves the running total unchanged so a smaller peer can still fit.
    pub(super) fn try_include(&mut self, peer: Self, width: usize) -> bool {
        let limit = self.limit.min(peer.limit);
        let units = if self.padded {
            let longest = self.units.max(peer.units);
            if longest > limit / width as u64 {
                return false;
            }
            longest
        } else {
            if self.units > limit || peer.units > limit - self.units {
                return false;
            }
            self.units + peer.units
        };
        self.units = units;
        self.limit = limit;
        true
    }
}

/// Keep the longest fitting ticket prefix. The leader already owns its
/// single-row grant. Unknown lengths and oversized rows must run alone.
pub fn opening_width<'a>(
    rule: &contracts::OpeningWork,
    inputs: impl Iterator<Item = &'a Value>,
) -> usize {
    let mut fits = opening_filter(rule);
    inputs.take_while(|input| fits(input)).count()
}

/// Evaluate a bounded ticket window in order. The first row is mandatory.
/// Unknown sizes stop the scan. A rejected peer consumes no width or work.
pub fn opening_filter(rule: &contracts::OpeningWork) -> impl FnMut(&Value) -> bool + '_ {
    let mut total = Work {
        units: 0,
        limit: rule.limit.get(),
        padded: rule.padded,
    };
    let mut selected = 0;
    let mut stopped = false;
    move |input| {
        if stopped {
            return false;
        }
        let Some(units) = rule.units(input) else {
            stopped = true;
            return false;
        };
        if total.try_include(Work { units, ..total }, selected + 1) {
            selected += 1;
            true
        } else {
            stopped = selected == 0;
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn invalid_work_cannot_enable_a_batch() {
        for value in [
            Value::Null,
            json!({"units":1,"limit":6,"padded_limit":6}),
            json!({"units":1,"padded_limit":null}),
            json!({"units":3,"padded_limit":2}),
            json!({}),
            json!({"units":1}),
            json!({"units":0,"limit":1}),
            json!({"units":1.5,"limit":2}),
            json!({"units":3,"limit":2}),
        ] {
            assert!(Work::parse(&value).is_none());
        }
    }

    #[test]
    fn a_tighter_limit_persists_and_overflow_cannot_increase_capacity() {
        let row = |units, limit| Work {
            units,
            limit,
            padded: false,
        };
        let mut work = row(1, u64::MAX);
        assert!(!work.try_include(row(u64::MAX, u64::MAX), 2));
        assert!(work.try_include(row(2, 4), 2));
        assert!(!work.try_include(row(2, 10), 3));
        assert!(work.try_include(row(1, 10), 3));
    }
}
