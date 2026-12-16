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
}

impl Work {
    fn parse(value: &Value) -> Option<Self> {
        let units = value.get("units")?.as_u64()?;
        let limit = value.get("limit")?.as_u64()?;
        (units > 0 && units <= limit).then_some(Self { units, limit })
    }

    /// Every participating row's ceiling applies to the whole turn. A skipped
    /// peer leaves the running total unchanged so a smaller peer can still fit.
    pub(super) fn try_include(&mut self, peer: Self) -> bool {
        let limit = self.limit.min(peer.limit);
        if self.units > limit || peer.units > limit - self.units {
            return false;
        }
        self.units += peer.units;
        self.limit = limit;
        true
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
        let mut work = Work {
            units: 1,
            limit: u64::MAX,
        };
        assert!(!work.try_include(Work {
            units: u64::MAX,
            limit: u64::MAX
        }));
        assert!(work.try_include(Work { units: 2, limit: 4 }));
        assert!(!work.try_include(Work {
            units: 2,
            limit: 10
        }));
        assert!(work.try_include(Work {
            units: 1,
            limit: 10
        }));
    }
}
