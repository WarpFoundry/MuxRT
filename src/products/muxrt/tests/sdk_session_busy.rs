//! The caller driving a single execution instance can resolve a temporary admission refusal.
use muxrt::{Catalog, Executor, Request, SessionBusy};
use serde_json::json;

#[test]
fn refused_start_can_be_retried_after_its_owner_releases() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    let dir = tempfile::tempdir()?;

    let catalog: Catalog = serde_json::from_value(json!({
        "version":1,"devices":{"cpu":64},"plugins":{"model":{"program":native::worker(),"args":["busy"]}},
        "plans":[{"id":"test","model":"test","tasks":["run"],"compute":["cpu"],"plugin":"model",
            "resident_mib":{"cpu":16},"session_mib":{},"work_mib":{}}]
    }))?;
    let mut exec = Executor::load(&catalog, "test", dir.path())?;
    let make = |id: &str, data: &str| -> anyhow::Result<Request> {
        Ok(serde_json::from_value(
            json!({"id":id, "task":"run", "input": data}),
        )?)
    };
    assert!(exec.start(make("first", "hold")?)?.input_boundary.is_some());
    let req = make("second", "result")?;
    let refusal = exec
        .start(req.clone())
        .unwrap_err()
        .downcast::<SessionBusy>()?;
    assert_eq!(refusal.owner, "first");
    assert_eq!(refusal.reason, "workspace in use");
    exec.cancel(&refusal.owner)?;
    assert_eq!(exec.start(req)?.output, Some(json!("result")));
    Ok(())
}

#[path = "../../../../tests/support/worker.rs"]
mod native;
