//! Warm dispatch costs. A sample measures one trip to a particular worker.
use contracts::StepBatchGroup;
use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

// Compatibility permits co-execution. It does not imply equal cost.
// Bucket validated per-row work by powers of two to bound fragmentation.
#[derive(Clone, Debug, PartialEq, Hash, Eq, PartialOrd, Ord)]
pub(crate) struct Shape {
    phase: Option<String>,
    scale: Option<u32>,
    padded: bool,
}

#[derive(Clone, Debug, PartialEq, Hash, Eq)]
pub(crate) enum Workload {
    Uniform(Shape),
    Mixed(BTreeMap<Shape, usize>),
}

#[derive(Clone, Debug, PartialEq, Hash, Eq)]
pub(crate) enum BatchKind {
    Opening,
    Resume(StepBatchGroup),
}

#[derive(Clone, Debug, PartialEq, Hash, Eq)]
pub(crate) enum Point {
    Open,
    OpenRows(u32),
    Service { rows: usize, budget: u64 },
    Batch(BatchKind, Workload),
    Input { end: bool, phase: Option<String> },
    Phase(Option<String>),
}

#[derive(Clone, Debug, PartialEq, Hash, Eq)]
pub(crate) struct Stage {
    pub task: String,
    pub point: Point,
}

impl Point {
    pub fn opening(units: u64, padded: bool) -> Self {
        Self::Batch(
            BatchKind::Opening,
            Workload::Uniform(Shape {
                phase: None,
                scale: units.checked_ilog2(),
                padded,
            }),
        )
    }

    pub fn compatible(
        group: StepBatchGroup,
        phase: Option<String>,
        units: Option<u64>,
        padded: bool,
    ) -> Self {
        Self::Batch(
            BatchKind::Resume(group),
            Workload::Uniform(Shape {
                phase,
                padded,
                scale: units.and_then(u64::checked_ilog2),
            }),
        )
    }
}

impl Stage {
    // The instance batcher already checked the task and compatibility group.
    // Keep the common uniform case allocation-free and width-extrapolatable.
    pub fn include(&mut self, peer: Stage, width: usize) {
        let (Point::Batch(kind, workload), Point::Batch(_, Workload::Uniform(row))) =
            (&mut self.point, peer.point)
        else {
            return;
        };
        match workload {
            // Padded openings execute every row at the longest length.
            // Resumed batches may have distinct phases even within a group.
            Workload::Uniform(first) if first.padded && *kind == BatchKind::Opening => {
                first.scale = first.scale.max(row.scale);
            }
            Workload::Uniform(first) if *first == row => {}
            Workload::Uniform(first) => {
                *workload = Workload::Mixed(BTreeMap::from([(first.clone(), width - 1), (row, 1)]));
            }
            Workload::Mixed(rows) => *rows.entry(row).or_default() += 1,
        }
    }
}

// Keep a short, bounded history per exact work shape. Worker round trips
// include host jitter. A single stall must not reorder a warm queue, but
// three successive changes should establish a new steady state.
#[derive(Default)]
struct Recent {
    times: [f64; 5],
    len: usize,
    next: usize,
}

impl Recent {
    fn record(&mut self, ms: f64) -> f64 {
        self.times[self.next] = ms;
        self.next = (self.next + 1) % self.times.len();
        self.len = (self.len + 1).min(self.times.len());
        // Preserve the existing startup estimate until a majority is possible.
        if self.len == 2 {
            return self.times[0] + (ms - self.times[0]) * 0.2;
        }
        let mut values = self.times;
        values[..self.len].sort_unstable_by(f64::total_cmp);
        let mid = self.len / 2;
        values[mid].midpoint(values[(self.len - 1) / 2])
    }
}

struct Sample {
    last: Instant,
    recent: Recent,
    stage: Stage,
    width: usize,
    ms: f64,
}

// A timing key is advisory and confined to one host build and deployment.
// Avoid retaining worker-defined strings (including opaque batch keys) on disk.
fn timing_key(stage: &Stage, width: usize) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    (stage, width).hash(&mut hasher);
    hasher.finish()
}

const MAX_SHAPES: usize = 256;
const FRESH: Duration = Duration::from_secs(600);

#[derive(Default)]
pub(crate) struct Timings {
    live: VecDeque<Sample>,
    seeds: BTreeMap<u64, (f64, Instant)>,
}

impl Timings {
    pub(crate) fn updated(&self) -> Option<Instant> {
        self.live.back().map(|s| s.last)
    }

    pub(crate) fn snapshot(&self) -> Vec<(u64, f64, u64)> {
        let now = Instant::now();
        let mut rows: Vec<_> = self
            .live
            .iter()
            .filter_map(|s| {
                let age = now.duration_since(s.last);
                (s.recent.len >= 3 && age < FRESH)
                    .then(|| (timing_key(&s.stage, s.width), s.ms, age.as_millis() as u64))
            })
            .collect();
        // A short host may refresh only decode. Retain unrelated hints without
        // renewing their lifetime or treating restored values as observations.
        if !self.seeds.is_empty() && rows.len() < MAX_SHAPES {
            let mut carried = Vec::new();
            for (&key, &(ms, expires)) in &self.seeds {
                let left = expires.saturating_duration_since(now);
                if !left.is_zero() {
                    let age = FRESH.saturating_sub(left).as_nanos().div_ceil(1_000_000) as u64;
                    carried.push((key, ms, age));
                }
            }
            carried.sort_unstable_by_key(|row| row.2);
            rows.extend(carried.into_iter().take(MAX_SHAPES - rows.len()));
        }
        rows
    }

    pub(crate) fn seed(&mut self, rows: &[(u64, f64, u64)], elapsed: Duration) -> bool {
        if !self.live.is_empty()
            || !self.seeds.is_empty()
            || rows.is_empty()
            || rows.len() > MAX_SHAPES
        {
            return false;
        }
        let now = Instant::now();
        let mut seeds = BTreeMap::new();
        for &(key, ms, age) in rows {
            if !ms.is_finite() || ms <= 0. || ms > FRESH.as_millis() as f64 {
                return false;
            }
            let Some(left) = FRESH.checked_sub(elapsed.saturating_add(Duration::from_millis(age)))
            else {
                continue;
            };
            if !left.is_zero() && seeds.insert(key, (ms, now + left)).is_some() {
                return false;
            }
        }
        self.seeds = seeds;
        !self.seeds.is_empty()
    }
    pub fn observe(&mut self, stage: Stage, width: usize, ms: f64) {
        if width == 0 || !ms.is_finite() || ms <= 0. {
            return;
        }
        if !self.seeds.is_empty() {
            self.seeds.remove(&timing_key(&stage, width));
        }
        let previous = self
            .live
            .iter()
            .rposition(|s| s.width == width && s.stage == stage)
            .and_then(|index| self.live.remove(index));
        let last = Instant::now();
        let mut recent = previous
            .filter(|s| last.duration_since(s.last) < FRESH)
            .map(|s| s.recent)
            .unwrap_or_default();
        let ms = recent.record(ms);
        // Shape-dependent compatibility keys can change throughout a long-lived service.
        if self.live.len() == MAX_SHAPES {
            self.live.pop_front();
        }
        self.live.push_back(Sample {
            last,
            stage,
            width,
            ms,
            recent,
        });
    }

    // A step estimate may extrapolate. A decision to split needs direct
    // observations at all three widths and cannot use startup hints alone.
    fn range(&self, stage: &Stage, width: usize, now: Instant) -> Option<(f64, f64)> {
        let sample = self
            .live
            .iter()
            .rev()
            .find(|s| s.width == width && &s.stage == stage)?;
        let n = sample.recent.len;
        if n < 3 || now.saturating_duration_since(sample.last) >= FRESH {
            return None;
        }
        let mut times = sample.recent.times;
        times[..n].sort_unstable_by(f64::total_cmp);
        let trim = usize::from(n == times.len());
        Some((times[trim], times[n - 1 - trim]))
    }

    /// Compare an accepted prefix plus one peer with a common forward pass.
    /// Different input sizes within a single phase are not a phase transition.
    pub fn prefer_separate(
        &self,
        prefix: &Stage,
        peer: &Stage,
        combined: &Stage,
        width: usize,
        now: Instant,
    ) -> bool {
        let Point::Batch(BatchKind::Resume(_), Workload::Mixed(rows)) = &combined.point else {
            return false;
        };
        let mut phases = rows.keys().filter_map(|shape| shape.phase.as_deref());
        let Some(first) = phases.next() else {
            return false;
        };
        if !phases.any(|phase| phase != first) {
            return false;
        }
        let Some((best_combined, _)) = self.range(combined, width, now) else {
            return false;
        };
        let Some((_, prefix_cost)) = self.range(prefix, width - 1, now) else {
            return false;
        };
        let Some((_, peer_cost)) = self.range(peer, 1, now) else {
            return false;
        };
        best_combined > prefix_cost + peer_cost
    }

    // Do not swap a route based on one noisy completion or an expired profile.
    pub fn service_median(&self, stage: &Stage, now: Instant) -> Option<f64> {
        if let Some(s) = self.live.iter().rev().find(|s| &s.stage == stage) {
            return (s.recent.len >= 3 && now.saturating_duration_since(s.last) < FRESH)
                .then_some(s.ms);
        }
        if self.seeds.is_empty() {
            return None;
        }
        let &(ms, expires) = self.seeds.get(&timing_key(stage, 1))?;
        (now < expires).then_some(ms)
    }

    pub fn estimate(&self, stage: &Stage, width: usize) -> Option<f64> {
        self.estimate_inner(stage, width, true)
    }

    fn estimate_inner(&self, stage: &Stage, width: usize, allow_seed: bool) -> Option<f64> {
        // Until this width has run, extrapolate only from the nearest smaller observed width.
        let mut nearest: Option<&Sample> = None;
        for sample in self.live.iter().rev() {
            if sample.width <= width
                && nearest.is_none_or(|best| best.width < sample.width)
                && &sample.stage == stage
            {
                nearest = Some(sample);
                if sample.width == width {
                    break;
                }
            }
        }
        // Restored costs never extrapolate to new widths or enter live smoothing.
        if allow_seed && !self.seeds.is_empty() && nearest.is_none_or(|s| s.width != width) {
            if let Some(&(ms, expires)) = self.seeds.get(&timing_key(stage, width)) {
                if Instant::now() < expires {
                    return Some(ms);
                }
            }
        }
        if let Some(s) = nearest {
            return Some(s.ms * width as f64 / s.width as f64);
        }
        // With no matching mixed sample, sum independent estimates only
        // when every constituent has been observed.
        let Point::Batch(group, Workload::Mixed(rows)) = &stage.point else {
            return None;
        };
        rows.iter()
            .map(|(row, &count)| {
                self.estimate_inner(
                    &Stage {
                        task: stage.task.clone(),
                        point: Point::Batch(group.clone(), Workload::Uniform(row.clone())),
                    },
                    count,
                    false,
                )
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn complete_service_costs_expire_and_require_live_quorum_after_restart() {
        let stage = Stage {
            task: "run".into(),
            point: Point::Service { rows: 7, budget: 3 },
        };
        let mut t = Timings::default();
        for ms in [10., 40., 9.] {
            t.observe(stage.clone(), 1, ms);
        }
        let now = Instant::now();
        assert_eq!(t.service_median(&stage, now), Some(10.));
        assert_eq!(t.service_median(&stage, now + FRESH), None);
        let mut restored = Timings::default();
        assert!(restored.seed(&t.snapshot(), Duration::ZERO));
        assert_eq!(restored.service_median(&stage, Instant::now()), Some(10.));
        restored.observe(stage.clone(), 1, 2.);
        assert_eq!(restored.service_median(&stage, Instant::now()), None);
    }

    #[test]
    fn partial_refresh_keeps_unobserved_shapes_without_resetting_age() {
        let mut t = Timings::default();
        assert!(t.seed(
            &[(1, 8., 440_000), (2, 9., 10_000)],
            Duration::from_secs(100)
        ));
        let stage = resume("live", 1);
        for _ in 0..3 {
            t.observe(stage.clone(), 1, 7.);
        }
        let rows = t.snapshot();
        assert_eq!(rows.len(), 3);
        assert!(rows.iter().any(|&(k, _, age)| k == 1 && age >= 540_000));
        let mut after = Timings::default();
        assert!(after.seed(&rows, Duration::from_secs(61)));
        assert!(!after.seeds.contains_key(&1));
        assert!(after.seeds.contains_key(&2));
        assert_eq!(after.estimate(&stage, 1), Some(7.));
    }

    #[test]
    fn live_shapes_take_priority_at_the_persistence_limit() {
        let mut t = Timings::default();
        let rows: Vec<_> = (0..MAX_SHAPES as u64).map(|k| (k, 1., k * 100)).collect();
        assert!(t.seed(&rows, Duration::ZERO));
        for _ in 0..3 {
            t.observe(resume("new", 1), 1, 6.);
        }
        let snapshot = t.snapshot();
        assert_eq!(snapshot.len(), MAX_SHAPES);
        assert!(snapshot.iter().any(|row| row.1 == 6.));
        assert!(!snapshot.iter().any(|row| row.0 == MAX_SHAPES as u64 - 1));
    }

    #[test]
    fn priors_match_only_exact_shapes_and_yield_to_the_first_live_turn() {
        let mut old = Timings::default();
        let stage = resume("decode", 7);
        for ms in [10., 11.] {
            old.observe(stage.clone(), 2, ms);
        }
        assert!(old.snapshot().is_empty());
        old.observe(stage.clone(), 2, 9.);
        let rows = old.snapshot();
        let mut next = Timings::default();
        assert!(next.seed(&rows, Duration::ZERO));
        assert_eq!(next.estimate(&stage, 2), Some(10.));
        assert_eq!(next.estimate(&stage, 3), None);
        assert_eq!(next.estimate(&resume("decode", 8), 2), None);
        assert_eq!(next.estimate(&resume("prefill", 7), 2), None);
        assert_eq!(next.snapshot().len(), 1);
        assert!(next.updated().is_none());
        next.observe(stage.clone(), 2, 1.);
        assert_eq!(next.estimate(&stage, 2), Some(1.));
        assert!(!next.seed(&rows, Duration::ZERO));
        assert!(next.snapshot().is_empty());
    }

    #[test]
    fn invalid_or_expired_priors_do_not_partially_install() {
        let mut t = Timings::default();
        for bad in [0., -1., f64::NAN, f64::INFINITY, 1e12] {
            assert!(!t.seed(&[(1, 1., 0), (2, bad, 0)], Duration::ZERO));
        }
        assert!(!t.seed(&[(1, 1., 0), (1, 2., 0)], Duration::ZERO));
        assert!(!t.seed(&[(1, 1., 0)], FRESH));
        assert!(!t.seed(&[(1, 1., u64::MAX)], Duration::MAX));
        assert!(t.seed(&[(1, 1., 0), (2, 2., 2000)], FRESH - Duration::from_secs(1)));
        assert_eq!(t.seeds.len(), 1);
    }
    use super::*;
    #[test]
    fn isolated_stalls_do_not_hide_a_sustained_cost_change() {
        let mut profile = Timings::default();
        let stage = resume("decode", 1);
        for ms in [3., 3., 3., 3., 3., 500., 3., 3., 3., 3.] {
            profile.observe(stage.clone(), 1, ms);
            assert_eq!(profile.estimate(&stage, 1), Some(3.));
        }
        for expected in [3., 3., 8.] {
            profile.observe(stage.clone(), 1, 8.);
            assert_eq!(profile.estimate(&stage, 1), Some(expected));
        }
    }

    #[test]
    fn invalid_observations_cannot_seed_or_replace_costs() {
        let mut profile = Timings::default();
        let stage = resume("decode", 1);
        for ms in [0., -1., f64::NAN, f64::INFINITY] {
            profile.observe(stage.clone(), 2, ms);
        }
        profile.observe(stage.clone(), 0, 5.);
        assert_eq!(profile.estimate(&stage, 2), None);
        for ms in [1., 3., 5., 7., f64::NAN] {
            profile.observe(stage.clone(), 1, ms);
        }
        assert_eq!(profile.estimate(&stage, 1), Some(4.));
    }

    #[test]
    fn splitting_uses_matching_live_phase_widths_without_extrapolation() {
        let check = |other: &str, prefix_width: usize, combined: [f64; 5]| {
            let mut t = Timings::default();
            let a = resume("first", 128);
            let b = resume(other, 1);
            let mut joined = a.clone();
            joined.include(b.clone(), 3);
            for ms in combined {
                t.observe(a.clone(), prefix_width, 4.);
                t.observe(b.clone(), 1, 1.);
                t.observe(joined.clone(), 3, ms);
            }
            let now = Instant::now();
            assert!(!t.prefer_separate(&a, &b, &joined, 3, now + FRESH));
            let mut seeded = Timings::default();
            assert!(seeded.seed(&t.snapshot(), Duration::ZERO));
            assert!(!seeded.prefer_separate(&a, &b, &joined, 3, now));
            t.prefer_separate(&a, &b, &joined, 3, now)
        };
        assert!(check("second", 2, [1., 7., 8., 7., 8.]));
        assert!(!check("second", 1, [7.; 5]));
        assert!(!check("first", 2, [7.; 5]));
        assert!(!check("second", 2, [4., 4., 7., 7., 8.]));
        assert!(!check("second", 2, [4., 4., 4., 4., 80.]));
    }

    fn resume(phase: &str, units: u64) -> Stage {
        Stage {
            task: "iterate".into(),
            point: Point::compatible(
                StepBatchGroup::Key("shared".into()),
                Some(phase.into()),
                Some(units),
                false,
            ),
        }
    }

    #[test]
    fn padded_and_packed_timings_are_independent() {
        let mut timings = Timings::default();
        timings.observe(resume("first", 8), 2, 3.);
        let padded = Stage {
            task: "iterate".into(),
            point: Point::compatible(
                StepBatchGroup::Key("shared".into()),
                Some("first".into()),
                Some(8),
                true,
            ),
        };
        assert_eq!(timings.estimate(&padded, 2), None);
    }

    #[test]
    fn measured_work_is_scoped_to_phase_size_and_mix() {
        let mut timings = Timings::default();
        let small = resume("first", 1);
        let large = resume("first", 256);
        let other = resume("next", 1);
        timings.observe(small.clone(), 1, 2.);
        assert_eq!(timings.estimate(&other, 1), None);
        assert_eq!(timings.estimate(&large, 1), None);
        timings.observe(large.clone(), 1, 20.);
        assert_eq!(timings.estimate(&resume("first", 320), 1), Some(20.));
        assert_eq!(timings.estimate(&resume("first", 512), 1), None);

        let mut mixed = other.clone();
        mixed.include(other.clone(), 2);
        mixed.include(large.clone(), 3);
        assert_eq!(timings.estimate(&mixed, 3), None);
        let mut restored = Timings::default();
        assert!(restored.seed(
            &[
                (timing_key(&other, 2), 6., 0),
                (timing_key(&large, 1), 20., 0)
            ],
            Duration::ZERO
        ));
        assert_eq!(restored.estimate(&mixed, 3), None);
        timings.observe(other.clone(), 1, 3.);
        assert_eq!(timings.estimate(&mixed, 3), Some(26.));
        timings.observe(mixed.clone(), 3, 22.);
        let mut reversed = large.clone();
        reversed.include(other.clone(), 2);
        reversed.include(other.clone(), 3);
        assert_eq!(timings.estimate(&reversed, 3), Some(22.));
        mixed.include(large, 4);
        assert_eq!(timings.estimate(&mixed, 4), Some(46.));
        assert_eq!(timings.estimate(&other, 3), Some(9.));
    }

    #[test]
    fn timings_keep_width_stage_and_update_frequency_distinct() {
        let stage = Stage {
            task: "signal".into(),
            point: Point::compatible(StepBatchGroup::Key("integrate".into()), None, None, false),
        };
        let mut profile = Timings::default();
        profile.observe(stage.clone(), 2, 30.);
        assert_eq!(profile.estimate(&stage, 1), None);
        profile.observe(stage.clone(), 1, 10.);
        profile.observe(stage.clone(), 2, 20.);
        assert_eq!(profile.estimate(&stage, 2), Some(28.));
        assert_eq!(profile.estimate(&stage, 3), Some(42.));
        assert_eq!(
            profile.estimate(
                &Stage {
                    point: Point::Open,
                    ..stage
                },
                2
            ),
            None
        );
    }
    #[test]
    fn newest_smaller_width_cannot_hide_an_older_exact_or_closer_measurement() {
        let stage = Stage {
            task: "signal".into(),
            point: Point::Open,
        };
        let mut profile = Timings::default();
        for (width, cost) in [(4, 20.), (2, 16.), (1, 3.)] {
            profile.observe(stage.clone(), width, cost);
        }
        assert_eq!(profile.estimate(&stage, 4), Some(20.));
        assert_eq!(profile.estimate(&stage, 3), Some(24.));
        assert_eq!(profile.estimate(&stage, 6), Some(30.));
    }
}
