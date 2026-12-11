//! A restored session has exactly one owner, including when its old worker fails cleanup.
use muxrt::{Catalog, Executor, Request};
use serde_json::json;
use std::{fs, path::Path};

#[test]
fn committed_target_survives_failed_source_cleanup() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    let root = tempfile::tempdir()?;
    let entry = root.path().join("model.py");
    fs::write(
        &entry,
        r#"import os
from pathlib import Path
class State:
    def __init__(self, n, fail):
        self.n, self.fail = n, fail
    def close(self):
        if self.fail:
            raise ValueError("source cleanup failed")
class Model:
    checkpoint_format = "counter-v1"
    def __init__(self, ctx):
        self.fail = ctx["plan"]["id"] == "src"
        if self.fail:
            (ctx["root"] / "source-pid").write_text(str(os.getpid()))
    def open(self, task, data):
        return State(data, self.fail)
    def step(self, s):
        s.n += 1
        return {"phase":"work"} if s.n < 3 else {"phase":"done","output":s.n}
    def checkpoint_size(self, s): return 1
    def write_checkpoint(self, s, stream): stream.write(bytes([s.n]))
    def read_checkpoint(self, task, stream): return State(stream.read(1)[0], self.fail)
load_model = Model
"#,
    )?;
    let driver = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../platform/python/runtime/package_worker.py");
    let plan = |id| {
        json!({"id":id,"model":"counter","tasks":["count"],"compute":["cpu"],"plugin":"model",
        "resident_mib":{"cpu":1},"session_mib":{},"work_mib":{},"options":{"entry":entry,"revision":"one"}})
    };
    let catalog: Catalog = serde_json::from_value(json!({"version":1,"devices":{"cpu":8},
        "plugins":{"model":{"program":"python3","args":[driver]}}, "plans":[plan("src"),plan("dst")]}))?;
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
