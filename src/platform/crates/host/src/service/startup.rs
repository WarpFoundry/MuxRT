//! Resolve the catalog and initialize admission before publishing a service endpoint.
use crate::ReleaseProbes;
use anyhow::{Context, Result};
use contracts::{Catalog, Request, Scheduler};
use dispatch::{policy::Policy, queue::Dispatcher};
use serde_json::json;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

/// The service's deployment catalog is immutable. Only index stable selectors;
/// device health, input constraints and artifact availability are checked live.
#[derive(Default)]
pub(super) struct ReleaseRoutes {
    models: BTreeMap<String, Vec<usize>>,
    tasks: BTreeMap<String, Vec<usize>>,
}

impl ReleaseRoutes {
    fn new(catalog: &Catalog) -> Self {
        let mut routes = Self::default();
        for (i, plan) in catalog.plans.iter().enumerate() {
            routes.models.entry(plan.model.clone()).or_default().push(i);
            for task in &plan.tasks {
                let indices = routes.tasks.entry(task.clone()).or_default();
                if indices.last() != Some(&i) {
                    indices.push(i);
                }
            }
        }
        routes
    }

    pub(super) fn candidates(&self, job: &Request) -> &[usize] {
        let indices = match &job.model {
            Some(model) => self.models.get(model),
            None => self.tasks.get(&job.task),
        };
        indices.map(Vec::as_slice).unwrap_or_default()
    }
}

pub(super) struct PreparedService {
    pub(super) catalog: Arc<Catalog>,
    pub(super) root: PathBuf,
    pub(super) dispatcher: Dispatcher,
    pub(super) release_routes: ReleaseRoutes,
    pub(super) probes: ReleaseProbes,
}

fn resolve_scheduler(
    required: Option<Scheduler>,
    configured: Option<Scheduler>,
) -> Result<Scheduler> {
    if let (Some(a), Some(b)) = (required, configured) {
        anyhow::ensure!(
            a == b,
            "configured scheduler conflicts with deployment scheduler"
        );
    }
    Ok(required.or(configured).unwrap_or(Scheduler::Interactive))
}

pub(super) fn prepare(
    catalog_path: &Path,
    configured: Option<Scheduler>,
) -> Result<PreparedService> {
    let path = catalog_path.canonicalize()?;
    let root = path.parent().context("catalog parent")?.to_owned();
    let cat = Arc::new(crate::load_catalog(&path)?);
    use dispatch::policy::{Interactive, MeasuredInteractive, ResidentInteractive, RoundRobin};
    let policy: Box<dyn Policy> = match resolve_scheduler(cat.scheduler, configured)? {
        Scheduler::Interactive => Box::new(Interactive),
        Scheduler::InteractiveMeasured => Box::new(MeasuredInteractive),
        Scheduler::InteractiveResident => Box::new(ResidentInteractive),
        Scheduler::RoundRobin => Box::new(RoundRobin),
    };
    let mut accounting = (*cat).clone();
    let mut receipts = Vec::new();
    for (i, (p, raw)) in accounting.plans.iter_mut().zip(&cat.plans).enumerate() {
        if raw.memory_profile.is_some() {
            raw.validate_stage_placement(&cat)?;
            *p = match crate::profile::cached(&cat, raw, &root) {
                Ok(Some(report)) => {
                    receipts.push((i, report.receipt()));
                    crate::profile::apply(raw, &report)
                }
                Ok(None) => crate::profile::bootstrap_for_catalog(&cat, raw)?,
                Err(error) => {
                    receipts.push((
                        i,
                        json!({"source":"unavailable","error":format!("{error:#}")}),
                    ));
                    crate::profile::bootstrap_for_catalog(&cat, raw)?
                }
            };
        }
    }
    let mut core = Dispatcher::new(accounting, policy)?;
    for (i, report) in receipts {
        core.record_memory_profile(i, report);
    }
    let probes = ReleaseProbes::new(&cat, &root)?;
    if cat.live_probe {
        core.begin_memory_probes()?;
        core.begin_compute_probes();
    }
    Ok(PreparedService {
        release_routes: ReleaseRoutes::new(&cat),
        catalog: cat,
        root,
        dispatcher: core,
        probes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_binding() {
        use Scheduler::*;
        assert_eq!(resolve_scheduler(None, None).unwrap(), Interactive);
        for name in [
            "interactive",
            "interactive-resident",
            "interactive-measured",
            "round-robin",
        ] {
            let choice = serde_json::from_value(json!(name)).unwrap();
            assert_eq!(resolve_scheduler(Some(choice), None).unwrap(), choice);
            assert_eq!(resolve_scheduler(None, Some(choice)).unwrap(), choice);
            assert_eq!(
                resolve_scheduler(Some(choice), Some(choice)).unwrap(),
                choice
            );
        }
        assert!(resolve_scheduler(Some(RoundRobin), Some(Interactive)).is_err());
        assert!(serde_json::from_value::<Scheduler>(json!("unknown")).is_err());
    }

    #[test]
    fn reject_incompatible_stages_before_probing_the_profile_launcher() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let marker = dir.path().join("probed");
        let path = dir.path().join("catalog.json");
        let queue = "cuda:GPU-test";
        let contract = json!({"name":"forward","version":1});
        let mut cfg = json!({"version":1,"devices":{queue:64},
            "plugins":{"probe":{"program":"touch","profile_identity_args":[marker]}},
            "plans":[{"id":"p","model":"example","plugin":"probe","tasks":["test"],"compute":[queue],
                "resident_mib":{},"session_mib":{},"work_mib":{},"max_sessions":1,
                "fixed_memory":{"outside_pool_mib":0},
                "memory_profile":{"cases":[{"task":"test","inputs":[1]}],"runtime_revision":"test"},
                "stage_composition":{"stages":{"encode":{"kernel":{"requires":contract,"provider":"op"}}},
                    "providers":{"op":{"offers":contract,"devices":["cuda"],"memory_backings":["worker-fixed"]}}}}]});
        for expected in ["encode.kernel", "missing plugin probe"] {
            std::fs::write(&path, serde_json::to_vec(&cfg)?)?;
            let err = prepare(&path, None).err().expect("accepted bad deployment");
            assert!(format!("{err:#}").contains(expected), "{err:#}");
            assert!(!marker.exists());
            cfg["plans"][0]
                .as_object_mut()
                .unwrap()
                .remove("stage_composition");
            cfg["plugins"] = json!({});
        }
        Ok(())
    }

    #[test]
    fn release_lookup_retains_every_matching_plan_in_catalog_order() -> Result<()> {
        let plan = |id, model, tasks| {
            json!({"id":id,"model":model,"tasks":tasks,"compute":["cpu:0"],"plugin":"worker",
                   "resident_mib":{},"session_mib":{},"work_mib":{}})
        };
        let catalog: Catalog = serde_json::from_value(json!({
            "version":1,"devices":{"cpu:0":4},"plugins":{"worker":{"program":"worker"}},
            "plans":[plan("a-v1", "a", vec!["encode", "encode"]),
                     plan("b-v1", "b", vec!["decode"]),
                     plan("a-v2", "a", vec!["decode", "encode"]),
                     plan("b-v2", "b", vec!["encode"])]
        }))?;
        let routes = ReleaseRoutes::new(&catalog);
        let named = serde_json::from_value(json!({"id":"r","task":"encode","model":"a"}))?;
        let unqualified = serde_json::from_value(json!({"id":"r","task":"decode"}))?;
        assert_eq!(routes.candidates(&named), &[0, 2]);
        assert_eq!(routes.candidates(&unqualified), &[1, 2]);
        for (model, task, pinned) in [
            (Some("a"), "encode", None),
            (Some("b"), "decode", None),
            (None, "encode", None),
            (None, "encode", Some("a-v2")),
            (Some("b"), "encode", Some("a-v1")),
            (Some("unknown"), "encode", None),
            (None, "unknown", None),
        ] {
            let job = serde_json::from_value(json!({
                "id":"r","model":model,"task":task,"plan":pinned
            }))?;
            let candidates: Vec<_> = routes
                .candidates(&job)
                .iter()
                .copied()
                .filter(|&i| catalog.plans[i].accepts(&job))
                .collect();
            let expected: Vec<_> = catalog
                .plans
                .iter()
                .enumerate()
                .filter(|(_, p)| p.accepts(&job))
                .map(|(i, _)| i)
                .collect();
            assert_eq!(candidates, expected);
        }
        Ok(())
    }
}
