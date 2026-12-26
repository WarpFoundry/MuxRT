//! Warm dispatch costs. A sample measures one trip to a particular worker.
use contracts::StepBatchGroup;
use std::collections::{BTreeMap, VecDeque};

// Compatibility permits co-execution. It does not imply equal cost.
// Bucket validated per-row work by powers of two to bound fragmentation.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Shape {
    phase: Option<String>,
    scale: Option<u32>,
    padded: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Workload {
    Uniform(Shape),
    Mixed(BTreeMap<Shape, usize>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BatchKind {
    Opening,
    Resume(StepBatchGroup),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Point {
    Open,
    OpenRows(u32),
    Batch(BatchKind, Workload),
    Input { end: bool, phase: Option<String> },
    Phase(Option<String>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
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
    recent: Recent,
    stage: Stage,
    width: usize,
    ms: f64,
}

#[derive(Default)]
pub(crate) struct Timings(VecDeque<Sample>);

impl Timings {
    pub fn observe(&mut self, stage: Stage, width: usize, ms: f64) {
        if width == 0 || !ms.is_finite() || ms <= 0. {
            return;
        }
        let previous = self
            .0
            .iter()
            .rposition(|s| s.width == width && s.stage == stage)
            .and_then(|index| self.0.remove(index));
        let mut recent = previous.map(|s| s.recent).unwrap_or_default();
        let ms = recent.record(ms);
        // Shape-dependent compatibility keys can change throughout a long-lived service.
        if self.0.len() == 256 {
            self.0.pop_front();
        }
        self.0.push_back(Sample {
            stage,
            width,
            ms,
            recent,
        });
    }

    pub fn estimate(&self, stage: &Stage, width: usize) -> Option<f64> {
        // Until this width has run, extrapolate only from the nearest smaller observed width.
        let mut nearest: Option<&Sample> = None;
        for sample in self.0.iter().rev() {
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
                self.estimate(
                    &Stage {
                        task: stage.task.clone(),
                        point: Point::Batch(group.clone(), Workload::Uniform(row.clone())),
                    },
                    count,
                )
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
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
