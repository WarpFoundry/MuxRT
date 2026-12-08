//! A direct SDK user can inspect model-defined preparation before submitting input.
use muxrt::{Catalog, Executor, Request};
use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};

#[test]
fn external_callable_prepares_once_before_the_first_request() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    let folder = tempfile::tempdir()?;
    let root = folder.path();
    let entry = root.join("muxrt_model.py");
    fs::write(
        &entry,
        r#"MUXRT_MODEL = {"abi":1,"tasks":["scale"],"files":[],
"targets":{"linux-host":{"resident_mib":{"cpu:0":8},"work_mib":{},"session_mib":{},"warmup":0,"plugin_warmups":{"demo":{"mode":"ok"}},"plugin_warmup_cases":{"demo":[{"mode":"ok","rows":1},{"mode":"ok","rows":16}]}}}}
def load_model(context):
    calls = []
    def run(task, x):
        return x * len(calls)
    def prepare(config):
        calls.append(config)
        return {"configured":config, "calls":len(calls)}
    if context["plan"]["options"].get("provide_hook",True):
        run.warmup = prepare
    def probe(config):
        mode = config["mode"]
        if mode == "exit":
            import os
            os._exit(2)
        result = {"ready":mode == "ok", "model_warmup_calls":len(calls)}
        if "rows" in config: result["rows"] = config["rows"]
        return result
    run.load_report = {"plugin_warmup_cases":{"unverified":[]}, "plugin_warmups":{"unverified":{"ready":True}},
                       "fixed_memory":{"reserved_mib":{"cpu:0":123}}, "package_version":7}
    if context["plan"]["options"].get("register_probe",True):
        run.plugin_warmups = {"demo":probe}
    return run
"#,
    )?;
    let tool = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/catalog.py");
    let run = Command::new("python3")
        .arg(tool)
        .arg(root)
        .args([
            "--device",
            "cpu:0",
            "--disable-device-plugin",
            "cuda",
            "--disable-device-plugin",
            "intel-npu",
        ])
        .output()?;
    anyhow::ensure!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let mut catalog: Catalog = serde_json::from_slice(&run.stdout)?;
    let id = catalog.plans[0].id.clone();
    let mut exec = Executor::load(&catalog, &id, root)?;
    assert_eq!(exec.warmup_report(), &json!({"configured":0,"calls":1}));
    assert_eq!(
        exec.load_report()["plugin_warmups"]["demo"],
        json!({"ready":true, "model_warmup_calls":1})
    );
    assert_eq!(
        exec.load_report()["plugin_warmup_cases"]["demo"],
        json!([
            {"ready":true,"model_warmup_calls":1,"rows":1},
            {"ready":true,"model_warmup_calls":1,"rows":16}
        ])
    );
    for n in [3, 5] {
        let request: Request =
            serde_json::from_value(json!({"id":"test","task":"scale","input":n}))?;
        assert_eq!(exec.start(request)?.output, Some(json!(n)));
    }
    drop(exec);
    catalog.plans[0].options["provide_hook"] = json!(false);
    let missing = Executor::load(&catalog, &id, root)
        .err()
        .expect("missing declared hook");
    assert!(format!("{missing:#}").contains("does not implement warmup(config)"));
    catalog.plans[0].warmup = None;
    assert_eq!(
        Executor::load(&catalog, &id, root)?.warmup_report(),
        &Value::Null
    );
    for (mode, message) in [
        ("reject", "did not confirm readiness"),
        ("exit", "startup probe failed"),
    ] {
        catalog.plans[0].plugin_warmups.get_mut("demo").unwrap()["mode"] = json!(mode);
        let error = Executor::load(&catalog, &id, root)
            .err()
            .expect("plugin must reject startup");
        let error = format!("{error:#}");
        assert!(error.contains("demo") && error.contains(message), "{error}");
    }
    catalog.plans[0].plugin_warmups.get_mut("demo").unwrap()["mode"] = json!("ok");
    catalog.plans[0]
        .plugin_warmup_cases
        .get_mut("demo")
        .unwrap()[1]["mode"] = json!("reject");
    let error = Executor::load(&catalog, &id, root)
        .err()
        .expect("failed supplemental case");
    assert!(format!("{error:#}").contains("plugin demo startup case 2"));
    catalog.plans[0].plugin_warmup_cases.clear();
    {
        let plain = Executor::load(&catalog, &id, root)?;
        assert!(plain.load_report().get("plugin_warmup_cases").is_none());
        assert_eq!(plain.load_report()["package_version"], 7);
    }
    catalog.plans[0].plugin_warmups.clear();
    let error = Executor::load(&catalog, &id, root)
        .err()
        .expect("undeclared active plugin");
    assert!(format!("{error:#}").contains("plugin warmup registrations"));
    catalog.plans[0].options["register_probe"] = json!(false);
    let unprobed = Executor::load(&catalog, &id, root)?;
    assert_eq!(unprobed.load_report(), &json!({"package_version": 7}));
    Ok(())
}
