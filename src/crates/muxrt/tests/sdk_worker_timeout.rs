//! An embedded caller can retain its Executor after a failed command.
use muxrt::{Catalog, Executor, Request};
use serde_json::{json, Value};
use std::{fs, path::Path};

fn replay(before_read_ms: u32, before_reply_ms: u32, received: bool) -> anyhow::Result<()> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()?;
    let linear = repo.join("examples/linear");
    let temp = tempfile::tempdir()?;
    let mut cat: Value = serde_json::from_slice(&fs::read(linear.join("catalog.json"))?)?;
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
    replay(2000, 0, false)
}

#[test]
fn receiving_a_reply_uses_the_budget_left_after_writing() -> anyhow::Result<()> {
    replay(300, 550, true)
}
