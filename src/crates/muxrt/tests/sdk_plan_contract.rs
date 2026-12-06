//! The service and direct executor validate the same deployment budget before invoking the model.
use dispatch::{policy::Interactive, queue::Dispatcher};
use muxrt::{Catalog, Executor};
use serde_json::json;

#[test]
fn both_entry_points_reject_a_phase_above_its_plan_workspace() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let manifest = json!({"version":1,"devices":{"cpu:0":64},
        "plugins":{"p":{"program":"sh","args":["-c","touch invoked"]}},
        "plans":[{"id":"bad","model":"any","plugin":"p","tasks":["test"],
                  "compute":["cpu:0"],"resident_mib":{"cpu:0":1},"work_mib":{"cpu:0":1},
                  "session_mib":{},"phase_work_mib":{"long":{"cpu:0":10}}}]});
    let catalog: Catalog = serde_json::from_value(manifest.clone())?;
    let direct = Executor::load(&catalog, "bad", dir.path())
        .err()
        .expect("SDK accepted invalid plan");
    let shared = Dispatcher::new(serde_json::from_value(manifest)?, Box::new(Interactive))
        .err()
        .expect("service accepted invalid plan");
    assert!(
        !dir.path().join("invoked").exists(),
        "invalid plan reached the worker"
    );
    assert!(direct.to_string().contains("phase workspace"), "{direct:#}");
    assert_eq!(direct.to_string(), shared.to_string());
    Ok(())
}

#[test]
fn pinned_plans_check_the_selected_stage_against_the_launch_protocol() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let contract = json!({"name":"project","version":1});
    for (queue, provider, domain, expected) in [
        ("custom:0", "cuda", "cuda:physical", "cuda-async-pool"),
        ("cuda:virtual", "site", "host", "worker-fixed"),
        ("tile:0", "site", "host", "worker-fixed"),
    ] {
        let mut manifest = json!({"version":1,"devices":{domain:64},
            "compute_devices":{queue:{"ready":true,"provider":provider,"memory_domains":[domain]}},
            "plugins":{"p":{"program":"sh","args":["-c","touch invoked"]}},
            "plans":[{"id":"p","model":"any","plugin":"p","tasks":["test"],"compute":[queue],
                "max_sessions":1,"fixed_memory":{"outside_pool_mib":0},
                "resident_mib":{domain:1},"session_mib":{},"work_mib":{},
                "stage_composition":{"stages":{"encode":{"kernel":{"requires":contract,"provider":"selected"}}},
                    "providers":{"selected":{"offers":contract,"devices":[queue],"memory_backings":["unmanaged"]},
                                 "unused":{"offers":contract,"devices":[queue],"memory_backings":[]}}}}]});
        let cat: Catalog = serde_json::from_value(manifest.clone())?;
        let direct = Executor::load(&cat, "p", dir.path())
            .err()
            .expect("incompatible SDK plan");
        let shared = Dispatcher::new(cat, Box::new(Interactive))
            .err()
            .expect("incompatible service plan");
        assert_eq!(direct.to_string(), shared.to_string());
        let reason = direct.to_string();
        assert!(
            reason.contains("encode.kernel") && reason.contains(expected),
            "{reason}"
        );
        assert!(!dir.path().join("invoked").exists());
        manifest["plans"][0]
            .as_object_mut()
            .unwrap()
            .remove("fixed_memory");
        let elastic: Catalog = serde_json::from_value(manifest)?;
        elastic.plans[0].validate_resources(&elastic)?;
    }
    Ok(())
}

#[test]
fn legacy_plan_can_only_charge_domains_present_in_the_catalog() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let base = json!({"version":1,"devices":{"queue":64,"shared":32},
        "plugins":{"p":{"program":"sh","args":["-c","touch invoked"]}},
        "plans":[{"id":"p","model":"example","tasks":["test"],"plugin":"p","compute":["queue"],
                  "resident_mib":{"shared":1},"work_mib":{},"session_mib":{}}]});
    let job = json!({"id":"request","model":"example","task":"test","input":{}});
    let mut valid = Dispatcher::new(serde_json::from_value(base.clone())?, Box::new(Interactive))?;
    valid.add(serde_json::from_value(job.clone())?)?;
    assert!(valid.next_action().is_some());
    for field in ["resident_mib", "session_mib", "work_mib", "load_work_mib"] {
        let mut manifest = base.clone();
        manifest["plans"][0][field] = json!({"unregistered":1});
        let cat: Catalog = serde_json::from_value(manifest)?;
        assert!(!cat.plans[0].compatible(&cat), "{field}");
        let err = Executor::load(&cat, "p", dir.path())
            .err()
            .expect("accepted incompatible plan");
        assert!(err.to_string().contains("incompatible"), "{err}");
        let mut shared = Dispatcher::new(cat, Box::new(Interactive))?;
        assert!(
            shared.add(serde_json::from_value(job.clone())?).is_err(),
            "{field}"
        );
    }
    assert!(!dir.path().join("invoked").exists());
    Ok(())
}

#[test]
fn staged_package_must_confirm_selected_providers_before_any_warmup() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    // This ABI worker implements the protocol directly, without the Python package loader.
    std::fs::write(
        dir.path().join("worker.py"),
        r#"import json, sys
for line in sys.stdin:
    cmd = json.loads(line)
    op = cmd["op"]
    with open("operations", "a") as log:
        print(op, file=log)
    result = None
    if op == "hello":
        result = {"abi": 1}
    if op == "load":
        plan = cmd["plan"]
        assert "stage_composition" not in plan
        assert plan["stage_bindings"] == {"project": {"forward": "kernel"}}
        result = {"stage_bindings": plan["stage_bindings"]} if plan["options"]["confirm"] else {}
    print(json.dumps({"ok": result}), flush=True)
    if op == "unload":
        break
"#,
    )?;
    let contract = json!({"name":"matvec","version":1});
    let mut cfg = json!({"version":1,"devices":{"processor":64},
        "plugins":{"p":{"program":"python3","args":["worker.py"]}},
        "plans":[{"id":"p","model":"any","plugin":"p","tasks":["test"],"compute":["processor"],
            "resident_mib":{},"session_mib":{},"work_mib":{},"warmup":{},
            "stage_composition":{"stages":{"project":{"forward":{"requires":contract,"provider":"kernel"}}},
            "providers":{"kernel":{"offers":contract,"devices":["processor"]}}}}]});
    for confirm in [false, true] {
        cfg["plans"][0]["options"]["confirm"] = json!(confirm);
        let catalog: Catalog = serde_json::from_value(cfg.clone())?;
        let loaded = Executor::load(&catalog, "p", dir.path());
        if confirm {
            drop(loaded?);
        } else {
            let err = loaded.err().expect("missing binding receipt was accepted");
            assert!(format!("{err:#}").contains("did not confirm"), "{err:#}");
        }
        let calls = std::fs::read_to_string(dir.path().join("operations"))?;
        assert_eq!(calls.lines().filter(|op| *op == "load").count(), 1);
        assert_eq!(calls.lines().any(|op| op == "warmup"), confirm);
        std::fs::remove_file(dir.path().join("operations"))?;
    }
    Ok(())
}

#[test]
fn fixed_backing_follows_the_physical_pool_of_the_provider() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::write(
        dir.path().join("worker.py"),
        r#"import json, os, sys
for line in sys.stdin:
    frame = json.loads(line)
    op = frame["op"]
    if op == "hello":
        with open("placement", "w") as f:
            json.dump([os.environ["CUDA_VISIBLE_DEVICES"], os.environ["PYTORCH_ALLOC_CONF"]], f)
    if op == "prepare_fixed_pool":
        with open("pool", "w") as f:
            json.dump([frame["domain"], frame["peak_mib"]], f)
    result = {"hello": {"abi": 1}, "fixed_ready": {"backed_bytes": 1048576}}.get(op)
    if op == "load": result = frame["plan"]["compute"]
    print(json.dumps({"ok": result}), flush=True)
    if op == "unload": break
"#,
    )?;
    for (queue, provider, domain, expect_pool) in [
        ("cuda:GPU-test-shared", "site", "site-memory", false),
        ("gpu-queue", "cuda", "cuda:test-domain", true),
    ] {
        let manifest = json!({"version":1,"devices":{domain:64},
            "compute_devices":{queue:{"ready":true,"provider":provider,"memory_domains":[domain]}},
            "plugins":{"p":{"program":"python3","args":["worker.py"],"env":{"CUDA_VISIBLE_DEVICES":"site","PYTORCH_ALLOC_CONF":"site"}}},
            "plans":[{"id":"p","model":"example","tasks":["test"],"plugin":"p","compute":[queue],
                "max_sessions":1,"fixed_memory":{"outside_pool_mib":0},
                "resident_mib":{domain:1},"work_mib":{},"session_mib":{}}]});
        let catalog: Catalog = serde_json::from_value(manifest)?;
        let worker = Executor::load(&catalog, "p", dir.path())?;
        assert_eq!(
            worker.load_report()["fixed_memory"]["reserved_mib"],
            json!({domain:1})
        );
        assert_eq!(worker.load_report()["model_report"], json!([queue]));
        let placement: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("placement"))?)?;
        assert_eq!(
            placement,
            if expect_pool {
                json!(["test-domain", "backend:cudaMallocAsync"])
            } else {
                json!(["site", "site"])
            }
        );
        let pool = dir.path().join("pool");
        assert_eq!(pool.exists(), expect_pool);
        if expect_pool {
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&std::fs::read(pool)?)?,
                json!([domain, 1])
            );
        }
    }
    Ok(())
}
