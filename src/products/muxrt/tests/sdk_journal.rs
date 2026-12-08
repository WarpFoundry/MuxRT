//! Replace the journal sink while exercising the public direct SDK.
#[path = "../../../../tests/support/linear.rs"]
mod fixture;
use muxrt::{
    journal::{Journal, Level},
    Catalog, Executor, Request,
};
use serde_json::Value;
use std::{
    fs,
    path::Path,
    sync::{Arc, Mutex},
};

#[test]
fn embedded_host_receives_metadata_through_its_own_sink() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tests/fixtures/linear");
    let catalog: Catalog = serde_json::from_str(&fixture::catalog(&root)?)?;
    let request: Request = serde_json::from_slice(&fs::read(root.join("requests.jsonl"))?)?;
    let records = Arc::new(Mutex::new(Vec::new()));
    let receiver = records.clone();
    let journal = Journal::with_sink(
        move |line| {
            receiver
                .lock()
                .unwrap()
                .push(serde_json::from_slice::<Value>(line)?);
            Ok(())
        },
        32,
        Level::Info,
        1,
        65536,
    );
    let mut exec = Executor::load_with_journal(&catalog, "linear-v1-cpu", &root, journal.clone())?;
    assert!(exec.start(request)?.output.is_some());
    drop(exec);
    journal.flush();
    let rows = records.lock().unwrap();
    assert_eq!(journal.status()["written"], rows.len());
    let retired = rows.iter().find(|r| r["event"] == "worker_reaped").unwrap();
    assert_eq!(retired["fields"]["exit_code"], 0);
    assert!(retired["fields"]["signal"].is_null());
    let open = rows.iter().find(|r| r["fields"]["op"] == "open").unwrap();
    assert_eq!(open["fields"]["request_id"], "example");
    let complete = rows
        .iter()
        .find(|r| r["fields"]["terminal"] == true)
        .unwrap();
    assert_eq!(complete["fields"]["instance"]["model"], "linear-v1");
    assert_eq!(complete["fields"]["request_id"], "example");
    assert!(!serde_json::to_string(&*rows)?.contains("vectors"));
    Ok(())
}
