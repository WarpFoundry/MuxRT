//! A numeric payload is only part of a model-defined directory checkpoint.
use anyhow::{ensure, Result};
use muxrt::{Catalog, Client, Executor, InputChunk, Request};
use serde_json::json;
use std::{
    fs,
    path::Path,
    process::{Child, Command},
    thread,
    time::{Duration, Instant},
};

struct Service(Child);
impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn both_entry_points_charge_the_exported_files_before_calling_the_target() -> Result<()> {
    muxrt::install_builtin_devices()?;
    const MIB: u64 = 1 << 20;
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let config = root.join("length");
    let imports = config.with_extension("imports");
    let worker =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tests/fixtures/directory_snapshot.py");
    let domain = format!("test:snapshot-{}", std::process::id());
    let plan = |id, step| {
        json!({"id":id, "model":"counter","tasks":["count"],"plugin":"fixture",
        "compute":[domain],"resident_mib":{(domain.as_str()):1},"work_mib":{},"session_mib":{},
        "step_ms":step,"options":{"sidecar_length":config}})
    };
    let catalog: Catalog = serde_json::from_value(
        json!({"version":1,"devices":{(domain.as_str()):8,"cpu:0":8},
        "plugins":{"fixture":{"program":"python3","args":[worker]}},
        "plans":[plan("source",1),plan("target",500)],"prewarm":["source","target"]}),
    )?;
    let job: Request =
        serde_json::from_value(json!({"id":"live","model":"counter","task":"count","input":42}))?;
    let chunk: InputChunk = serde_json::from_value(json!({"sequence":0,"end":false,"data":1}))?;
    {
        let mut src = Executor::load(&catalog, "source", root)?;
        let mut dst = Executor::load(&catalog, "target", root)?;
        src.start(job.clone())?;
        fs::write(&config, MIB.to_string())?;
        assert!(src
            .relocate_with_staging_limit("live", &mut dst, Some(MIB))
            .unwrap_err()
            .to_string()
            .contains("serialized checkpoint exceeds host quota"));
        assert!(!imports.exists());
        assert_eq!(
            src.append_input("live", chunk.clone())?
                .input_boundary
                .unwrap()
                .update,
            json!(43)
        );
        fs::write(&config, (MIB - 1).to_string())?;
        let receipt = src.relocate_with_staging_limit("live", &mut dst, Some(MIB))?;
        assert_eq!(receipt["serialized_bytes"], MIB);
        assert_eq!(receipt["snapshot"]["bytes"], 1);
        assert_eq!(dst.step("live")?.input_boundary.unwrap().update, json!(43));
        dst.cancel("live")?;
    }
    let manifest = root.join("catalog.json");
    fs::write(&manifest, serde_json::to_vec(&catalog)?)?;
    let client = Client(root.join("service.sock"));
    let _server = Service(
        Command::new(env!("CARGO_BIN_EXE_muxrt"))
            .arg("serve")
            .arg(&manifest)
            .arg(&client.0)
            .spawn()?,
    );
    let start = Instant::now();
    loop {
        if client
            .instances()
            .is_ok_and(|s| s["instances"]["target"]["state"] == "ready")
        {
            break;
        }
        ensure!(
            start.elapsed() < Duration::from_secs(10),
            "prewarm timed out"
        );
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(client.submit(&job)?["partial"], 42);
    fs::write(&config, MIB.to_string())?;
    assert!(client
        .relocate("live", "target", 1)
        .unwrap_err()
        .to_string()
        .contains("serialized checkpoint exceeds host quota"));
    assert_eq!(fs::read_to_string(&imports)?, "live\n");
    assert_eq!(client.append_input("live", &chunk)?["partial"], 43);
    fs::write(&config, (MIB - 1).to_string())?;
    let receipt = client.relocate("live", "target", 1)?;
    assert_eq!(receipt["serialized_bytes"], MIB);
    assert_eq!(receipt["snapshot"]["bytes"], 1);
    let next = InputChunk {
        sequence: 1,
        ..chunk
    };
    assert_eq!(client.append_input("live", &next)?["partial"], 44);
    let owners = client.resources()?;
    ensure!(
        owners["owners"]
            .as_array()
            .unwrap()
            .iter()
            .any(|row| row["kind"] == "session"
                && row["request"] == "live"
                && row["plan"] == "target"),
        "missing destination"
    );
    Ok(())
}
