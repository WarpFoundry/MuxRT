//! Warm dispatch costs. A sample measures one trip to a particular worker.
use contracts::StepBatchGroup;
use std::collections::VecDeque;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Point {
    Open,
    Compatible(StepBatchGroup),
    Input { end: bool, phase: Option<String> },
    Phase(Option<String>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Stage {
    pub task: String,
    pub point: Point,
}

struct Sample {
    stage: Stage,
    width: usize,
    ms: f64,
}

#[derive(Default)]
pub(crate) struct Timings(VecDeque<Sample>);

impl Timings {
    pub fn observe(&mut self, stage: Stage, width: usize, ms: f64) {
        let previous = self
            .0
            .iter()
            .position(|s| s.stage == stage && s.width == width)
            .and_then(|index| self.0.remove(index));
        let ms = previous.map_or(ms, |s| s.ms * 0.8 + ms * 0.2);
        // Shape-dependent compatibility keys can change throughout a long-lived service.
        if self.0.len() == 256 {
            self.0.pop_front();
        }
        self.0.push_back(Sample { stage, width, ms });
    }

    pub fn estimate(&self, stage: &Stage, width: usize) -> Option<f64> {
        // Until this width has run, extrapolate only from the nearest smaller observed width.
        self.0
            .iter()
            .filter(|s| &s.stage == stage && s.width <= width)
            .max_by_key(|s| s.width)
            .map(|s| s.ms * width as f64 / s.width as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timings_keep_width_stage_and_update_frequency_distinct() {
        let stage = Stage {
            task: "signal".into(),
            point: Point::Compatible(StepBatchGroup::Key("integrate".into())),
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
}
