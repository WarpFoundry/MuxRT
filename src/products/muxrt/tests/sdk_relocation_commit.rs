//! A restored session has exactly one owner, including when its old worker fails cleanup.
use muxrt::{Catalog, Executor, Request};
use serde_json::json;
use std::{fs, path::Path};

#[test]
fn committed_target_survives_failed_source_cleanup() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    let root = tempfile::tempdir()?;

    let plan = |id| {
        json!({"id":id,"model":"counter","tasks":["count"],"compute":["cpu"],"plugin":"model",
        "resident_mib":{"cpu":1},"session_mib":{},"work_mib":{},"options":{"revision":"one"}})
    };
    let catalog: Catalog = serde_json::from_value(json!({"version":1,"devices":{"cpu":8},
        "plugins":{"model":{"program":native::worker(),"args":["relocate"]}}, "plans":[plan("src"),plan("dst")]}))?;
    let mut source = Executor::load(&catalog, "src", root.path())?;
    let mut target = Executor::load(&catalog, "dst", root.path())?;
    let request = |id: &str| -> serde_json::Result<Request> {
        serde_json::from_value(json!({"id":id,"task":"count","input":1}))
    };
    source.start(request("transfer")?)?;
    source.start(request("source-peer")?)?;
    target.start(request("target-peer")?)?;
    target.start(request("transfer")?)?;
    let collision = source.relocate("transfer", &mut target).unwrap_err();
    assert!(collision
        .to_string()
        .contains("destination already owns session"));
    assert_eq!(target.step("transfer")?.output, Some(json!(3)));
    let receipt = source.relocate_with_staging_limit("transfer", &mut target, Some(1024))?;
    assert_eq!(receipt["destination"]["payload_bytes"], 1);
    assert!(receipt["retired_source"]["reason"]
        .as_str()
        .unwrap()
        .contains("source cleanup failed"));
    assert_eq!(
        receipt["retired_source"]["lost_sessions"],
        json!(["source-peer"])
    );
    let pid = fs::read_to_string(root.path().join("source-pid"))?;
    assert!(!Path::new("/proc").join(pid).exists());
    assert!(source
        .start(request("new")?)
        .unwrap_err()
        .to_string()
        .contains("transport is closed"));
    for id in ["transfer", "target-peer"] {
        assert_eq!(target.step(id)?.output, Some(json!(3)));
    }
    Ok(())
}

#[path = "../../../../tests/support/worker.rs"]
mod native;
