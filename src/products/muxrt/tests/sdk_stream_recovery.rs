//! Recover only an acknowledged, still-current input boundary after actual child exit.
use muxrt::{Catalog, Executor, InputChunk, Request};
use serde_json::json;
use std::{fs, path::Path};

#[test]
fn recovery_rejects_stale_outputs_and_keeps_other_sessions() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    check_recovery(false)?;
    check_recovery(true)
}

fn check_recovery(combine_source: bool) -> anyhow::Result<()> {
    let folder = tempfile::tempdir()?;
    let entry = folder.path().join("counter.py");
    fs::write(
        &entry,
        r#"import os
class State:
    def __init__(self,n): self.n=n
    def append(self,chunk):
        self.n += chunk["data"]
        if chunk["data"] == -1: os._exit(73)
class Model:
    checkpoint_format="counter"
    def open(self,task,data): return State(data)
    def step(self,s):
        if s.n > 2: return {"phase":"end","output":s.n}
        return {"phase":"wait","input_boundary":{"update":s.n}}
    def checkpoint_size(self,s): return 1
    def write_checkpoint(self,s,stream): stream.write(bytes([s.n]))
    def read_checkpoint(self,task,stream): return State(stream.read(1)[0])
def load_model(context):
    model = Model()
    model.input_tick = context["plan"]["options"]["combine"]
    return model
"#,
    )?;
    let driver = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../platform/python/runtime/package_worker.py");
    let plan = |id| {
        json!({"id":id,"model":"counter","tasks":["count"],"compute":["cpu"],"plugin":"worker",
        "resident_mib":{},"work_mib":{},"session_mib":{},"options":{"entry":entry,"revision":"one",
        "combine": if id == "src" {combine_source} else {!combine_source}}})
    };
    let catalog: Catalog = serde_json::from_value(json!({"version":1,"devices":{"cpu":1},
        "plugins":{"worker":{"program":"python3","args":[driver]}},"plans":[plan("src"),plan("dst")]}))?;
    let load = |id| Executor::load(&catalog, id, folder.path());
    let job = |id| -> Request {
        serde_json::from_value(json!({"id":id,"task":"count","input":1})).unwrap()
    };
    let chunk = |sequence, data| InputChunk {
        sequence,
        data: json!(data),
        end: false,
    };
    let mut source = load("src")?;
    let mut target = load("dst")?;
    let interrupted = source.complete_with_input(job("stream"), |update| {
        assert_eq!(update, json!(1));
        anyhow::bail!("input interrupted")
    });
    assert_eq!(interrupted.unwrap_err().to_string(), "input interrupted");
    assert!(source
        .complete_with_input(job("stream"), |_| Ok(chunk(3, 1)))
        .is_err());
    let mut seen = Vec::new();
    let result = source.complete_with_input(job("stream"), |update| {
        let sequence = seen.len() as u64;
        seen.push(update);
        Ok(chunk(sequence, 1))
    })?;
    assert_eq!(seen, [json!(1), json!(2)]);
    assert_eq!(result, json!(3));
    for id in ["held", "stale"] {
        source.start(job(id))?;
        assert!(source
            .complete_with_input(job(id), |_| unreachable!())
            .is_err());
        assert!(source.save_input_boundary(id, 0, &json!(1), 1024)? > 1);
    }
    assert!(source
        .save_input_boundary("held", 0, &json!(true), 1024)
        .is_err());
    assert!(source.save_input_boundary("held", 0, &json!(1), 1).is_err());
    assert!(source
        .recover_input_boundary("held", &mut target, 0, &json!(1))
        .is_err());
    source.append_input("stale", chunk(0, 1))?;
    assert!(source.append_input("held", chunk(1, 9)).is_err()); // retryable sequence mismatch
    target.start(job("peer"))?;
    target.start(job("held"))?;
    assert!(source.append_input("held", chunk(0, -1)).is_err());
    assert!(source
        .recover_input_boundary("held", &mut target, 0, &json!(1))
        .is_err());
    target.cancel("held")?;
    assert!(source
        .recover_input_boundary("held", &mut target, 1, &json!(1))
        .is_err());
    assert!(source
        .recover_input_boundary("held", &mut target, 0, &json!(true))
        .is_err());
    assert!(source
        .recover_input_boundary("stale", &mut target, 0, &json!(1))
        .is_err());
    source.recover_input_boundary("held", &mut target, 0, &json!(1))?;
    let mut another = load("dst")?;
    assert!(source
        .recover_input_boundary("held", &mut another, 0, &json!(1))
        .is_err());
    for id in ["held", "peer"] {
        assert_eq!(target.append_input(id, chunk(0, 2))?.output, Some(json!(3)));
    }
    Ok(())
}
