//! Resolve the catalog and initialize admission before publishing a service endpoint.
use anyhow::{Context, Result};
use contracts::Catalog;
use dispatch::{policy::Policy, queue::Dispatcher};
use muxrt::ReleaseProbe;
use serde_json::json;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

pub(super) struct PreparedService {
    pub(super) catalog: Arc<Catalog>,
    pub(super) root: PathBuf,
    pub(super) dispatcher: Dispatcher,
    pub(super) probes: Vec<ReleaseProbe>,
}

pub(super) fn prepare(catalog_path: &Path, policy: Box<dyn Policy>) -> Result<PreparedService> {
    let path = catalog_path.canonicalize()?;
    let root = path.parent().context("catalog parent")?.to_owned();
    let cat = Arc::new(muxrt::load_catalog(&path)?);
    let mut accounting: Catalog = serde_json::from_value(serde_json::to_value(&*cat)?)?;
    let mut receipts = Vec::new();
    for (i, (p, raw)) in accounting.plans.iter_mut().zip(&cat.plans).enumerate() {
        if raw.memory_profile.is_some() {
            *p = match muxrt::profile::cached(&cat, raw, &root) {
                Ok(Some(report)) => {
                    receipts.push((i, report.receipt()));
                    muxrt::profile::apply(raw, &report)
                }
                Ok(None) => muxrt::profile::bootstrap(raw)?,
                Err(error) => {
                    receipts.push((
                        i,
                        json!({"source":"unavailable","error":format!("{error:#}")}),
                    ));
                    muxrt::profile::bootstrap(raw)?
                }
            };
        }
    }
    let mut core = Dispatcher::new(accounting, policy)?;
    for (i, report) in receipts {
        core.record_memory_profile(i, report);
    }
    let probes = cat
        .plans
        .iter()
        .map(|p| ReleaseProbe::new(p, &root))
        .collect::<Result<Vec<_>>>()?;
    if cat.live_probe {
        core.begin_memory_probes()?;
        core.begin_compute_probes();
    }
    Ok(PreparedService {
        catalog: cat,
        root,
        dispatcher: core,
        probes,
    })
}
