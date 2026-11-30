//! The service and direct executor validate the same deployment budget before invoking the model.
use dispatch::{policy::Interactive, queue::Dispatcher};
use edge::{Catalog, Executor};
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
