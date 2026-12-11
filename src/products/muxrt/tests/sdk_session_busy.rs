//! The caller driving a single execution instance can resolve a temporary admission refusal.
use muxrt::{Catalog, Executor, Request, SessionBusy};
use serde_json::json;
use std::{fs, path::Path};

#[test]
fn refused_start_can_be_retried_after_its_owner_releases() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    let dir = tempfile::tempdir()?;
    let entry = dir.path().join("model.py");
    fs::write(
        &entry,
        r#"from runtime.extension import SessionBusy

class Model:
    def __init__(self, plan):
        self.held = False
    def open(self, task, data):
        if self.held:
            raise SessionBusy("workspace in use")
        if data == "hold":
            self.held = True
            return self
        return data
    def step(self, state):
        if state is self:
            return {"phase":"await", "input_boundary":{"update":0}}
        return {"phase":"done", "output":state}
    def close(self):
        self.held = False

load = Model
"#,
    )?;
    let worker =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../platform/python/runtime/task_worker.py");
    let catalog: Catalog = serde_json::from_value(json!({
        "version":1,"devices":{"cpu":64},"plugins":{"model":{"program":"python3","args":[worker,entry]}},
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
