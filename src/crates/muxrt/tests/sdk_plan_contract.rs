//! The service and direct executor validate the same deployment budget before invoking the model.
use dispatch::{policy::Interactive, queue::Dispatcher};
use muxrt::{Catalog, Executor};
use serde_json::json;

#[test]
fn both_entry_points_reject_a_phase_above_its_plan_workspace() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let manifest = json!({"version":1,"devices":{"cpu:0":64},
        "plugins":{"p":{"program":"sh","args":["-c","touch invoked"]}},
        "plans":[{"id":"bad","model":"any","plugin":"p","tasks":["test"],
                  "compute":["cpu:0"],"resident_mib":{"cpu:0":1},"work_mib":{"cpu:0":1},
                  "session_mib":{},"phase_work_mib":{"long":{"cpu:0":10}}}]});
    let catalog: Catalog = serde_json::from_value(manifest.clone())?;
    let direct = Executor::load(&catalog, "bad", dir.path())
        .err()
        .expect("SDK accepted invalid plan");
    let shared = Dispatcher::new(serde_json::from_value(manifest)?, Box::new(Interactive))
        .err()
        .expect("service accepted invalid plan");
    assert!(
        !dir.path().join("invoked").exists(),
        "invalid plan reached the worker"
    );
    assert!(direct.to_string().contains("phase workspace"), "{direct:#}");
    assert_eq!(direct.to_string(), shared.to_string());
    Ok(())
}

#[test]
fn legacy_plan_can_only_charge_domains_present_in_the_catalog() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let base = json!({"version":1,"devices":{"queue":64,"shared":32},
        "plugins":{"p":{"program":"sh","args":["-c","touch invoked"]}},
        "plans":[{"id":"p","model":"example","tasks":["test"],"plugin":"p","compute":["queue"],
                  "resident_mib":{"shared":1},"work_mib":{},"session_mib":{}}]});
    let job = json!({"id":"request","model":"example","task":"test","input":{}});
    let mut valid = Dispatcher::new(serde_json::from_value(base.clone())?, Box::new(Interactive))?;
    valid.add(serde_json::from_value(job.clone())?)?;
    assert!(valid.next_action().is_some());
    for field in ["resident_mib", "session_mib", "work_mib", "load_work_mib"] {
        let mut manifest = base.clone();
        manifest["plans"][0][field] = json!({"unregistered":1});
        let cat: Catalog = serde_json::from_value(manifest)?;
        assert!(!cat.plans[0].compatible(&cat), "{field}");
        let err = Executor::load(&cat, "p", dir.path())
            .err()
            .expect("accepted incompatible plan");
        assert!(err.to_string().contains("incompatible"), "{err}");
        let mut shared = Dispatcher::new(cat, Box::new(Interactive))?;
        assert!(
            shared.add(serde_json::from_value(job.clone())?).is_err(),
            "{field}"
        );
    }
    assert!(!dir.path().join("invoked").exists());
    Ok(())
}
