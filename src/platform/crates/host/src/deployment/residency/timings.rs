//! Timings rank eligible upgrades and filter redundant ones. They cannot supply
//! a worker, a budget, an additional layout or a capability.
use super::opening::{self, Measurement, PhaseMedians, Trial};
use anyhow::Result;
use contracts::Catalog;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Serialize, Deserialize, Debug)]
pub(super) struct BatchTiming {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub require_phase_gains: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_medians: Option<PhaseMedians>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_target_us: Option<std::num::NonZeroU64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_output_target_us: Option<std::num::NonZeroU64>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub first_output_overrun_us: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opening_trial: Option<Trial>,
    pub count: u64,
    pub batch_width: usize,
    pub first_output_us: u64,
    pub remaining_us: u64,
}

#[derive(Serialize, Deserialize, Debug)]
pub(super) struct Sample {
    pub layout: Option<String>,
    pub batch_width: usize,
    pub first_output_us: u64,
    pub remaining_us: u64,
    pub total_us: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub batches: Vec<BatchTiming>,
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

impl BatchTiming {
    fn improves_phases(&self, base: &Self) -> bool {
        if !base.require_phase_gains {
            return true;
        }
        let (Some(candidate), Some(reference)) = (self.phase_medians, base.phase_medians) else {
            return false;
        };
        self.first_output_us < base.first_output_us
            && self.remaining_us < base.remaining_us
            && candidate.first_output_us < reference.first_output_us
            && candidate.remaining_us < reference.remaining_us
    }

    pub fn measurement(&self) -> Measurement {
        Measurement {
            phase_medians: self.phase_medians,
            first_output_us: self.first_output_us,
            remaining_us: self.remaining_us,
            first_output_overrun_us: self.first_output_overrun_us,
        }
    }

    pub fn weighted(&self, m: Measurement) -> Option<(u64, u64)> {
        // A strict record from an older worker lacks independent medians.
        if self.require_phase_gains != m.phase_medians.is_some() {
            return None;
        }
        let total = m.first_output_us.checked_add(m.remaining_us)?;
        let max_overrun = self.first_output_target_us.map_or(0, |t| {
            m.first_output_us
                .saturating_sub(t.get())
                .saturating_mul(self.batch_width as u64)
        });
        if total == 0 || m.first_output_overrun_us > max_overrun {
            return None;
        }
        let completion = self
            .completion_target_us
            .map_or(0, |t| total.saturating_sub(t.get()));
        let overrun = completion.checked_add(m.first_output_overrun_us)?;
        Some((
            overrun.checked_mul(self.count)?,
            total.checked_mul(self.count)?,
        ))
    }
}

impl Sample {
    fn overrun(batches: &[BatchTiming]) -> Option<u64> {
        batches
            .iter()
            .try_fold(0u64, |s, b| s.checked_add(b.weighted(b.measurement())?.0))
    }

    pub fn cost(&self) -> (u64, u64) {
        (
            Self::overrun(&self.batches).expect("validated workload cost"),
            self.total_us,
        )
    }

    fn valid_openings(&self, plan: &contracts::Plan) -> bool {
        let Some(limits) = opening::limits(&self.batches) else {
            return false;
        };
        self.batches.iter().all(|b| {
            b.opening_trial.as_ref().is_none_or(|t| {
                t.fits(plan, b.batch_width) && *opening::selected(t, &limits) == b.measurement()
            })
        })
    }

    // The count represents expected batches in a common time window,
    // not repetitions to execute during calibration.
    fn totals(batches: &[BatchTiming]) -> Option<(usize, u64, u64)> {
        Self::overrun(batches)?;
        let mut first = 0u64;
        let mut remaining = 0u64;
        let mut width = 0;
        for b in batches {
            if b.batch_width == 0 || b.count == 0 || (b.first_output_us == 0 && b.remaining_us == 0)
            {
                return None;
            }
            width = width.max(b.batch_width);
            first = first.checked_add(b.first_output_us.checked_mul(b.count)?)?;
            remaining = remaining.checked_add(b.remaining_us.checked_mul(b.count)?)?;
        }
        if width == 0 {
            return None;
        }
        Some((width, first, remaining))
    }

    fn matches_workload(&self, base: &Sample) -> bool {
        self.batches.len() == base.batches.len()
            && self.batches.iter().zip(&base.batches).all(|(a, b)| {
                a.batch_width == b.batch_width
                    && a.count == b.count
                    && a.require_phase_gains == b.require_phase_gains
                    && a.completion_target_us == b.completion_target_us
                    && a.first_output_target_us == b.first_output_target_us
                    && a.opening_trial.as_ref().map(Trial::workload)
                        == b.opening_trial.as_ref().map(Trial::workload)
            })
            && (self.batches.is_empty()
                || Self::totals(&self.batches)
                    == Some((self.batch_width, self.first_output_us, self.remaining_us)))
    }

    #[cfg(feature = "scheduler")]
    pub fn aggregate(layout: Option<String>, batches: Vec<BatchTiming>) -> Option<Self> {
        let (width, first, remaining) = Self::totals(&batches)?;
        Some(Self {
            layout,
            batch_width: width,
            first_output_us: first,
            remaining_us: remaining,
            total_us: first.checked_add(remaining)?,
            batches,
        })
    }
}

#[derive(Serialize, Deserialize, Debug)]
pub(super) struct Report {
    pub key: String,
    pub samples: Vec<Sample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smaller_profile: Option<Sample>,
}

fn identity(cat: &Catalog, index: usize) -> Result<String> {
    let plan = &cat.plans[index];
    let queue = &plan.compute[0];
    let key = serde_json::to_vec(&(
        1,
        super::super::driver_identity()?,
        option_env!("MUXRT_RELEASE_VERSION"),
        plan,
        cat.plugins.get(&plan.plugin),
        cat.compute_devices.get(queue),
        cat.features.get(queue),
        cat.batch_slice_ms,
        cat.step_slice_ms,
        crate::settings::text("POLICY"),
    ))?;
    Ok(format!("{:x}", Sha256::digest(key)))
}

fn directory(cache: &Path) -> PathBuf {
    cache.join("layout-timings")
}

pub(super) fn read(cat: &Catalog, index: usize, cache: &Path) -> Option<Report> {
    let key = identity(cat, index).ok()?;
    let report: Report =
        serde_json::from_reader(fs::File::open(directory(cache).join(&key)).ok()?).ok()?;
    if report.key != key || !report.valid(cat, index) {
        return None;
    }
    Some(report)
}

impl Report {
    fn valid(&self, cat: &Catalog, index: usize) -> bool {
        let Ok(Some((_, mut offers))) = super::offers(cat, index) else {
            return false;
        };
        let Some((base, rest)) = self.samples.split_first() else {
            return false;
        };
        self.measured_set(&mut offers);
        base.layout.is_none()
            && self.smaller_profile.as_ref().is_none_or(|s| {
                s.layout.is_none()
                    && super::smaller_plan(&cat.plans[index])
                        .is_some_and(|other| !cat.plans.iter().any(|p| p.id == other.id))
            })
            && (!rest.is_empty()
                || self.smaller_profile.is_some()
                || base.batches.iter().any(|b| b.opening_trial.is_some()))
            && rest.len() == offers.len()
            && rest
                .iter()
                .zip(offers)
                .all(|(s, o)| s.layout.as_ref() == Some(&o.id))
            && self.samples.iter().chain(&self.smaller_profile).all(|s| {
                s.batch_width > 0
                    && s.batch_width <= cat.plans[index].max_sessions.map_or(1, |n| n.get())
                    && s.batch_width == base.batch_width
                    && s.matches_workload(base)
                    && s.valid_openings(&cat.plans[index])
                    && s.total_us > 0
                    && s.first_output_us.checked_add(s.remaining_us) == Some(s.total_us)
            })
    }

    #[cfg(all(feature = "scheduler", test))]
    pub fn save(cat: &Catalog, cache: &Path, samples: Vec<Sample>) -> Result<Self> {
        Self::save_profiles(cat, cache, samples, None)
    }

    #[cfg(feature = "scheduler")]
    pub fn save_profiles(
        cat: &Catalog,
        cache: &Path,
        samples: Vec<Sample>,
        smaller_profile: Option<Sample>,
    ) -> Result<Self> {
        let report = Self {
            smaller_profile,
            key: identity(cat, 0)?,
            samples,
        };
        anyhow::ensure!(report.valid(cat, 0), "incomplete layout measurements");
        let dir = directory(cache);
        fs::create_dir_all(&dir)?;
        let mut temp = tempfile::NamedTempFile::new_in(&dir)?;
        serde_json::to_writer(&mut temp, &report)?;
        temp.persist(dir.join(&report.key))?;
        Ok(report)
    }

    pub fn selected(&self, id: Option<&str>) -> Option<&Sample> {
        self.samples.iter().find(|s| s.layout.as_deref() == id)
    }

    fn measured_set(&self, choices: &mut Vec<super::Layout>) {
        let last = self.samples.last().and_then(|s| s.layout.as_ref());
        let budget = choices
            .iter()
            .find(|c| Some(&c.id) == last)
            .map_or(0, |c| c.extra_mib);
        super::calibration_set(choices, budget);
    }

    // Keep the original base as the phase reference for every layout.
    // Only a qualifying cheaper profile can replace it for allocation.
    pub fn prefer_smaller(&mut self, choices: &mut Vec<super::Layout>) -> bool {
        let Some(other) = self.smaller_profile.take() else {
            return false;
        };
        let base = &self.samples[0];
        if other.cost() >= base.cost()
            || !base
                .batches
                .iter()
                .zip(&other.batches)
                .all(|(b, s)| s.improves_phases(b))
        {
            return false;
        }
        choices.retain(|c| self.selected(Some(&c.id)).unwrap().cost() < other.cost());
        self.samples[0] = other;
        true
    }

    pub fn retain_upgrades(&self, choices: &mut Vec<super::Layout>) {
        self.measured_set(choices);
        // Validation establishes a common workload and a set of offers in
        // increasing memory order. Compare each phase with the calibrated base.
        let base = &self.samples[0];
        let mut best = base.cost();
        let mut measured = self.samples[1..].iter();
        choices.retain(|choice| {
            let Some(sample) = measured.next() else {
                return false;
            };
            debug_assert_eq!(sample.layout.as_ref(), Some(&choice.id));
            let cost = sample.cost();
            if cost >= best
                || !base
                    .batches
                    .iter()
                    .zip(&sample.batches)
                    .all(|(b, s)| s.improves_phases(b))
            {
                return false;
            }
            // A cheaper layout that failed a phase check cannot dominate
            // a qualifying layout even if its total time was lower.
            best = cost;
            true
        });
    }
}
