//! A model result can fail independently of other sessions in a direct executor.
use muxrt::{Catalog, Executor, Request, RequestFailure};
use serde_json::json;
use std::{fs, path::Path};

#[test]
fn output_failure_releases_only_its_own_session() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let entry = directory.path().join("probe.py");
    fs::write(
        &entry,
        r#"class Model:
    def open(self, task, value):
        return [0, value]
    def step(self, state):
        state[0] += 1
        if state[0] == 1:
            return {"phase":"begin"}
        return {"phase":"end", "output": float("nan") if state[1] == 0 else state[1]}
def load(plan):
    return Model()
"#,
    )?;
    let driver = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins/runtime/task_worker.py");
    let catalog: Catalog = serde_json::from_value(json!({
        "version":1,"devices":{"cpu":64},"plugins":{"probe":{"program":"python3","args":[driver, entry]}},
        "plans":[{"id":"probe","model":"probe","tasks":["apply"],"compute":["cpu"],"plugin":"probe",
            "resident_mib":{"cpu":16},"session_mib":{},"work_mib":{}}]
    }))?;
    let mut executor = Executor::load(&catalog, "probe", directory.path())?;
    let request = |id: &str, input| -> serde_json::Result<Request> {
        serde_json::from_value(json!({"id":id,"task":"apply","input":input}))
    };
    executor.start(request("held", 9)?)?;
    executor.start(request("retry", 0)?)?;
    let error = executor
        .step("retry")
        .unwrap_err()
        .downcast::<RequestFailure>()?;
    assert!(matches!(error, RequestFailure::ModelOutput(_)));
    assert_eq!(executor.step("held")?.output, Some(json!(9)));
    executor.start(request("retry", 7)?)?;
    assert_eq!(executor.step("retry")?.output, Some(json!(7)));
    Ok(())
}
