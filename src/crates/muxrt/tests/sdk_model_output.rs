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
    let driver = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtime/task_worker.py");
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

#[test]
fn stateless_worker_receives_one_command_and_keeps_serving_after_an_error() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let entry = directory.path().join("stateless.py");
    fs::write(
        &entry,
        r#"import json, sys
for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    if op == "hello":
        reply = {"ok": {"abi": 1, "stateless_infer": sys.argv[1] == "hello"}}
    elif op == "load" and sys.argv[1] == "load":
        reply = {"ok": {}, "stateless_infer": True}
    elif op in ("load", "unload"):
        reply = {"ok": {}}
    elif op == "infer":
        value = req["request"]["input"]
        reply = ({"error": "invalid output", "error_kind": "model_output_error"}
                 if value == 0 else {"ok": {"phase": "forward", "output": value}})
    else:
        raise AssertionError(op)
    print(json.dumps(reply), flush=True)
    if op == "unload":
        break
"#,
    )?;
    for phase in ["hello", "load"] {
        let catalog: Catalog = serde_json::from_value(json!({
            "version":1, "devices":{"cpu":64},
            "plugins":{"probe":{"program":"python3","args":[entry, phase]}},
            "plans":[{"id":"probe","model":"probe","tasks":["apply"],"compute":["cpu"],"plugin":"probe",
                "resident_mib":{"cpu":16},"session_mib":{},"work_mib":{}}]
        }))?;
        let mut executor = Executor::load(&catalog, "probe", directory.path())?;
        let request =
            |value| serde_json::from_value(json!({"task":"apply","id":"reuse","input":value}));
        let error = executor
            .start(request(0)?)
            .unwrap_err()
            .downcast::<RequestFailure>()?;
        assert!(matches!(error, RequestFailure::ModelOutput(_)));
        assert_eq!(executor.start(request(9)?)?.output, Some(json!(9)));
    }
    Ok(())
}
