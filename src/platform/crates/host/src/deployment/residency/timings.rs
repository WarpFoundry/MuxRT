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
    pub balance_phases: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub require_phase_gains: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_medians: Option<PhaseMedians>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation_target_us: Option<std::num::NonZeroU64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation_p95_us: Option<u64>,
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
            continuation_p95_us: self.continuation_p95_us,
            phase_medians: self.phase_medians,
            first_output_us: self.first_output_us,
            remaining_us: self.remaining_us,
            first_output_overrun_us: self.first_output_overrun_us,
        }
    }

    pub fn weighted(&self, m: Measurement) -> Option<(u64, u64)> {
        // A strict record from an older worker lacks independent medians.
        if (self.require_phase_gains || self.balance_phases) != m.phase_medians.is_some() {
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
        if m.continuation_p95_us
            .is_some_and(|us| us == 0 || us > m.remaining_us)
        {
            return None;
        }
        let continuation = match self.continuation_target_us {
            Some(target) => m.continuation_p95_us?.saturating_sub(target.get()),
            None => 0,
        };
        let overrun = completion
            .checked_add(m.first_output_overrun_us)?
            .checked_add(continuation)?;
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

    // Keep deadline costs and raw measurements intact. Express the mean
    // relative phase duration in units of this batch's base completion
    // time so counts and competing plans retain their original scale.
    fn rank(&self, base: &Self) -> Option<(u64, u64)> {
        if !base.batches.iter().any(|b| b.balance_phases) {
            return Some(self.cost());
        }
        let mut score = 0u64;
        for (b, r) in self.batches.iter().zip(&base.batches) {
            let mut value = b.first_output_us.checked_add(b.remaining_us)?;
            if r.balance_phases {
                let (m, reference) = (b.phase_medians?, r.phase_medians?);
                if reference.first_output_us > 0 && reference.remaining_us > 0 {
                    let scale = u128::from(r.first_output_us.checked_add(r.remaining_us)?);
                    let first = scale * u128::from(m.first_output_us)
                        / u128::from(reference.first_output_us);
                    let tail =
                        scale * u128::from(m.remaining_us) / u128::from(reference.remaining_us);
                    value = u64::try_from(first.checked_add(tail)?.div_ceil(2)).ok()?;
                }
            }
            score = score.checked_add(value.checked_mul(b.count)?)?;
        }
        Some((self.cost().0, score))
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
                    && a.balance_phases == b.balance_phases
                    && a.require_phase_gains == b.require_phase_gains
                    && a.continuation_target_us == b.continuation_target_us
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_slack_pct: Option<u32>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub prefer_memory: bool,
    pub key: String,
    pub samples: Vec<Sample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smaller_profile: Option<Sample>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub smaller_layouts: Vec<Sample>,
}

fn identity(cat: &Catalog, index: usize) -> Result<String> {
    let plan = &cat.plans[index];
    let queue = &plan.compute[0];
    let key = serde_json::to_vec(&(
        2, // Earlier records cannot identify the service execution mode.
        crate::settings::cooperative_yield(),
        crate::settings::cpu_placement()?,
        super::super::driver_identity()?,
        option_env!("MUXRT_RELEASE_VERSION"),
        plan,
        cat.plugins.get(&plan.plugin),
        cat.compute_devices.get(queue),
        cat.features.get(queue),
        cat.batch_slice_ms,
        cat.adaptive_mixed_batches,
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
        let valid_other = match &self.smaller_profile {
            None => self.smaller_layouts.is_empty(),
            Some(sample) => {
                let Some(other) = super::smaller_plan(&cat.plans[index]) else {
                    return false;
                };
                let Ok(mut upgrades) = super::eligible_layouts(cat, &other) else {
                    return false;
                };
                sample.layout.is_none()
                    && !cat.plans.iter().any(|p| p.id == other.id)
                    && measured_set(&self.smaller_layouts, &mut upgrades)
            }
        };
        base.layout.is_none()
            && (!self.prefer_memory || self.completion_slack_pct.is_some())
            && (self.completion_slack_pct.is_none()
                || (!base.batches.is_empty() && !base.batches.iter().any(|b| b.balance_phases)))
            && valid_other
            && measured_set(rest, &mut offers)
            && (!rest.is_empty()
                || self.smaller_profile.is_some()
                || base.batches.iter().any(|b| b.opening_trial.is_some()))
            && self
                .samples
                .iter()
                .chain(&self.smaller_profile)
                .chain(&self.smaller_layouts)
                .all(|s| {
                    s.batch_width > 0
                        && s.batch_width <= cat.plans[index].max_sessions.map_or(1, |n| n.get())
                        && s.batch_width == base.batch_width
                        && s.matches_workload(base)
                        && s.valid_openings(&cat.plans[index])
                        && s.total_us > 0
                        && s.first_output_us.checked_add(s.remaining_us) == Some(s.total_us)
                        && s.rank(base).is_some()
                })
    }

    #[cfg(all(feature = "scheduler", test))]
    pub fn save(cat: &Catalog, cache: &Path, samples: Vec<Sample>) -> Result<Self> {
        Self::save_profiles(cat, cache, samples, None, vec![], None, false)
    }

    #[cfg(feature = "scheduler")]
    pub fn save_profiles(
        cat: &Catalog,
        cache: &Path,
        samples: Vec<Sample>,
        smaller_profile: Option<Sample>,
        smaller_layouts: Vec<Sample>,
        completion_slack_pct: Option<u32>,
        prefer_memory: bool,
    ) -> Result<Self> {
        let report = Self {
            completion_slack_pct,
            prefer_memory,
            smaller_profile,
            smaller_layouts,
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

    // Rank both ladders together by absolute resident charge. The original
    // base remains the phase reference even when a cheaper profile wins.
    pub(super) fn frontier(
        self,
        cat: &Catalog,
        index: usize,
        pool: &str,
        mut layouts: Vec<super::Layout>,
        joint: bool,
    ) -> Result<std::collections::VecDeque<super::Tier>> {
        let plan = &cat.plans[index];
        let mut primary = self.samples.into_iter();
        let base = primary.next().expect("validated base");
        let mut tiers = Vec::new();
        let mut add = |smaller: bool, resident: u64, sample: Sample| {
            if base
                .batches
                .iter()
                .zip(&sample.batches)
                .all(|(b, s)| s.improves_phases(b))
            {
                let (overrun, score) = sample.rank(&base).expect("validated layout rank");
                tiers.push(super::Tier {
                    rank: Some((overrun, score, 0)),
                    smaller,
                    resident,
                    id: sample.layout.clone(),
                    sample: Some(sample),
                });
            }
        };
        anyhow::ensure!(
            measured_set(primary.as_slice(), &mut layouts),
            "invalid primary layouts"
        );
        let resident = plan.resident_mib[pool];
        for (layout, sample) in layouts.into_iter().zip(primary) {
            add(false, resident + layout.extra_mib, sample);
        }
        if let Some(sample) = self.smaller_profile {
            let other = super::smaller_plan(plan).expect("validated smaller profile");
            let mut upgrades = super::eligible_layouts(cat, &other)?;
            anyhow::ensure!(
                measured_set(&self.smaller_layouts, &mut upgrades),
                "invalid alternate layouts"
            );
            let charge = other.resident_mib[pool];
            add(true, charge, sample);
            for (layout, sample) in upgrades.into_iter().zip(self.smaller_layouts) {
                add(true, charge + layout.extra_mib, sample);
            }
        }
        tiers.push(super::Tier {
            resident,
            rank: Some((base.cost().0, base.total_us, 0)),
            sample: Some(base),
            ..Default::default()
        });
        let cost = |tier: &super::Tier| tier.rank.unwrap();
        // Anchor to one fastest eligible measurement at minimum overrun.
        // Pairwise tolerance would let a chain of near ties drift arbitrarily
        // far from the fastest layout. Retain scores outside the band so
        // memory pressure can still fall back to the fastest affordable tier.
        if let Some(pct) = self.completion_slack_pct {
            let (overrun, fastest, _) = tiers.iter().map(cost).min().unwrap();
            let ceiling = u128::from(fastest) * (100 + u128::from(pct)) / 100;
            for tier in &mut tiers {
                let rank = tier.rank.as_mut().unwrap();
                // Equal ranks are pruned in ascending resident order. For
                // memory preference keep this component neutral, including
                // in shared pools where it otherwise rewards first output.
                if !self.prefer_memory {
                    rank.2 = tier.sample.as_ref().unwrap().first_output_us;
                }
                if rank.0 == overrun && u128::from(rank.1) <= ceiling {
                    rank.1 = fastest;
                }
            }
        }
        // A slower compact profile can free enough memory for a larger
        // measured saving elsewhere. Only discard it when ranking locally.
        if !joint {
            let base = tiers.pop().unwrap();
            tiers.retain(|t| {
                cost(t) < cost(&base)
                    || (self.prefer_memory && t.resident < base.resident && cost(t) == cost(&base))
            });
            tiers.push(base);
        }
        tiers.sort_by_key(|t| (t.resident, cost(t), t.smaller));
        let mut best = None;
        tiers.retain(|tier| {
            let next = cost(tier);
            if best.is_some_and(|prev| prev <= next) {
                return false;
            }
            best = Some(next);
            true
        });
        Ok(tiers.into())
    }
}

// Reconstruct only offers issued by this profile for the original
// measurement boundary. Never trust a layout ID or charge from disk.
fn measured_set(samples: &[Sample], layouts: &mut Vec<super::Layout>) -> bool {
    let last = samples.last().and_then(|s| s.layout.as_ref());
    let budget = layouts
        .iter()
        .find(|l| Some(&l.id) == last)
        .map_or(0, |l| l.extra_mib);
    super::calibration_set(layouts, budget);
    samples.len() == layouts.len()
        && samples
            .iter()
            .zip(layouts)
            .all(|(s, l)| s.layout.as_ref() == Some(&l.id))
}
