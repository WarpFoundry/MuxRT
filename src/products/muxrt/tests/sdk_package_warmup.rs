//! A direct SDK user can inspect model-defined preparation before submitting input.
use muxrt::{Catalog, Executor, Request};
use serde_json::{json, Value};

#[test]
fn external_callable_prepares_once_before_the_first_request() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    let folder = tempfile::tempdir()?;
    let root = folder.path();
    let domain = format!("test:warmup-{}", std::process::id());

    let mut catalog: Catalog = serde_json::from_value(
        json!({"version":1,"devices":{(domain.as_str()):64},"plugins":{"probe":{"program":native::worker(),"args":["warm"]}},"plans":[{"id":"scale","plugin":"probe","tasks":["scale"],"model":"example","compute":[domain],"resident_mib":{(domain.as_str()):8},"work_mib":{},"session_mib":{},"warmup":0,"plugin_warmups":{"demo":{"mode":"ok"}},"plugin_warmup_cases":{"demo":[{"mode":"ok","rows":1},{"mode":"ok","rows":16}]},"options":{}}]}),
    )?;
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

#[path = "../../../../tests/support/worker.rs"]
mod native;
