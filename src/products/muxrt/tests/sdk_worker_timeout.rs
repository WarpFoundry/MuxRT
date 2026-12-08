//! An embedded caller can retain its Executor after a failed command.
#[path = "../../../../tests/support/linear.rs"]
mod fixture;
use muxrt::{Catalog, Executor, Request};
use serde_json::{json, Value};
use std::{fs, path::Path};

fn replay(before_read_ms: u32, before_reply_ms: u32, received: bool) -> anyhow::Result<()> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()?;
    let linear = repo.join("tests/fixtures/linear");
    let temp = tempfile::tempdir()?;
    let mut cat: Value = serde_json::from_str(&fixture::catalog(&linear)?)?;
    cat["plugins"]["projector"]["args"] = json!([
        repo.join("tests/fixtures/stalled_reader.py"),
        linear.join("worker.py")
    ]);
    let marker = temp.path().join("read");
    let pid_path = temp.path().join("pid");
    cat["plans"][0]["options"] = json!({"weights":linear.join("weights.json"),
        "worker_timeout_ms":700, "stalled_pid":pid_path, "read_marker":marker,
        "before_read_ms":before_read_ms, "before_reply_ms":before_reply_ms});
    let catalog: Catalog = serde_json::from_value(cat)?;
    let mut input: Value = serde_json::from_slice(&fs::read(linear.join("requests.jsonl"))?)?;
    input["input"]["payload"] = Value::String("x".repeat(1 << 20));
    let job: Request = serde_json::from_value(input)?;
    let mut executor = Executor::load(&catalog, "linear-v1-cpu", &linear)?;
    let error = executor.start(job).unwrap_err().to_string();
    assert!(
        error.contains("timed out during open after 700 ms"),
        "{error}"
    );
    assert_eq!(marker.exists(), received);
    let pid = fs::read_to_string(pid_path)?;
    assert!(!Path::new("/proc").join(pid).exists());
    let error = executor.step("example").unwrap_err().to_string();
    assert!(error.contains("worker transport is closed"), "{error}");
    Ok(())
}

#[test]
fn full_pipe_cannot_hold_executor_past_command_timeout() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    replay(2000, 0, false)
}

#[test]
fn receiving_a_reply_uses_the_budget_left_after_writing() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    replay(300, 550, true)
}

#[test]
fn partial_reply_chunks_share_one_deadline_and_preserve_utf8() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    let folder = tempfile::tempdir()?;
    fs::write(
        folder.path().join("worker.py"),
        r#"import json, os, sys, time
for line in sys.stdin:
    req = json.loads(line)
    if req["op"] == "load":
        if req["plan"]["options"]["stall"]:
            os.write(1, b'{"ok":"')
            while True:
                os.write(1, b'x')
                time.sleep(.02)
        data = json.dumps({"ok": {"text": "é" * 10000}}, ensure_ascii=False).encode() + b'\n'
        for i in range(0,len(data),1001):
            os.write(1,data[i:i+1001])
    else:
        print(json.dumps({"ok":{"abi":1} if req["op"]=="hello" else None}),flush=True)
    if req["op"]=="unload":
        break
"#,
    )?;
    for stall in [false, true] {
        let cat = serde_json::from_value(json!({"version":1,"devices":{"test":1},
            "plugins":{"p":{"program":"python3","args":["worker.py"]}},
            "plans":[{"id":"test","model":"test","plugin":"p","tasks":["infer"],"compute":["test"],
            "resident_mib":{},"session_mib":{},"work_mib":{},
            "options":{"stall":stall,"worker_timeout_ms":300}}]}))?;
        let loaded = Executor::load(&cat, "test", folder.path());
        if stall {
            let error = loaded.err().expect("accepted an unterminated reply");
            assert!(
                format!("{error:#}").contains("timed out during load"),
                "{error:#}"
            );
        } else {
            assert_eq!(loaded?.load_report()["text"], "é".repeat(10000));
        }
    }
    Ok(())
}
