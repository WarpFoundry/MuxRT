//! A timing file can only remove a redundant upgrade. It cannot supply
//! a worker, a budget, an additional layout or a capability.
use anyhow::Result;
use contracts::Catalog;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Serialize, Deserialize, Debug)]
pub(super) struct Sample {
    pub layout: Option<String>,
    pub batch_width: usize,
    pub first_output_us: u64,
    pub remaining_us: u64,
    pub total_us: u64,
}

#[derive(Serialize, Deserialize, Debug)]
pub(super) struct Report {
    pub key: String,
    pub samples: Vec<Sample>,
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
        let Ok(Some((_, offers))) = super::offers(cat, index) else {
            return false;
        };
        let Some((base, rest)) = self.samples.split_first() else {
            return false;
        };
        base.layout.is_none()
            && !rest.is_empty()
            && rest.len() <= offers.len()
            && rest
                .iter()
                .zip(offers)
                .all(|(s, o)| s.layout.as_ref() == Some(&o.id))
            && self.samples.iter().all(|s| {
                s.batch_width > 0
                    && s.batch_width <= cat.plans[index].max_sessions.map_or(1, |n| n.get())
                    && s.batch_width == base.batch_width
                    && s.total_us > 0
                    && s.first_output_us.checked_add(s.remaining_us) == Some(s.total_us)
            })
    }

    #[cfg(feature = "scheduler")]
    pub fn save(cat: &Catalog, cache: &Path, samples: Vec<Sample>) -> Result<Self> {
        let report = Self {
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

    pub fn upgrade(&self, id: &str) -> bool {
        // Unmeasured higher tiers remain available after memory pressure clears.
        let Some(sample) = self.selected(Some(id)) else {
            return true;
        };
        self.samples
            .iter()
            .take_while(|s| s.layout.as_deref() != Some(id))
            .all(|cheaper| cheaper.total_us > sample.total_us)
    }
}
