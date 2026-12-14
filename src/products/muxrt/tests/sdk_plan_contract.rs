//! The service and direct executor validate the same deployment budget before invoking the model.
use dispatch::{policy::Interactive, queue::Dispatcher};
use muxrt::{Catalog, Executor};
use serde_json::json;

#[test]
fn both_entry_points_reject_a_phase_above_its_plan_workspace() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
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
    muxrt::install_builtin_devices()?;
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
    muxrt::install_builtin_devices()?;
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
    muxrt::install_builtin_devices()?;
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
        result.update(snapshot_protocol="test", snapshot_group="one", host_checkpoint="directory-v1",
                      verified_input_snapshot=True, model_detail="loaded")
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
            let executor = loaded?;
            let report = executor.load_report();
            assert_eq!(report["model_detail"], "loaded");
            for key in [
                "snapshot_protocol",
                "snapshot_group",
                "host_checkpoint",
                "verified_input_snapshot",
            ] {
                assert!(
                    report.get(key).is_none(),
                    "unnegotiated receipt field {key}"
                );
            }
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
    muxrt::install_builtin_devices()?;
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

#[test]
fn step_program_receipts_must_fit_the_fixed_grant() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    let dir = tempfile::tempdir()?;
    std::fs::write(
        dir.path().join("worker.py"),
        r#"import json, sys
for line in sys.stdin:
    op = json.loads(line)["op"]
    result = {"hello": {"abi": 1}, "fixed_ready": {"backed_bytes": 1048576}}.get(op)
    if op == "load":
        with open("receipt") as f:
            result = {"program": json.load(f)}
    print(json.dumps({"ok": result}), flush=True)
    if op == "unload": break
"#,
    )?;
    let receipt = |grant: u64, high: u64| {
        json!({"abi":1,"format":"muxrt.reference","builder":"b","builder_version":"1",
            "fingerprint":"sha256:f","source_digest":"sha256:s","state_spec_digest":"sha256:x",
            "buckets":[1,8],"files":["graph.json"],
            "memory":{"grant_bytes":grant,"high_water_bytes":high}})
    };
    // Launch grants are shared per domain across concurrent tests; a domain of its own keeps
    // another test's live grant from forcing a GPU process query on hosts without a driver.
    let plan = |fixed: bool| {
        let mut plan = json!({"id":"p","model":"example","tasks":["test"],"plugin":"p",
            "compute":["gpu-queue"],"max_sessions":1,
            "resident_mib":{"cuda:step-program-domain":1},"work_mib":{},"session_mib":{}});
        if fixed {
            plan["fixed_memory"] = json!({"outside_pool_mib":0});
        }
        json!({"version":1,"devices":{"cuda:step-program-domain":64},
            "compute_devices":{"gpu-queue":{"ready":true,"provider":"cuda",
                "memory_domains":["cuda:step-program-domain"]}},
            "plugins":{"p":{"program":"python3","args":["worker.py"]}},
            "plans":[plan]})
    };
    for (fixed, grant, high, error) in [
        (true, 1 << 20, 4096, None),
        (true, 1 << 20, (1 << 20) + 1, Some("was granted")),
        (true, 2 << 20, 4096, Some("more than the 1 MiB peak")),
        (true, 0, 0, Some("no memory grant")),
        (false, 1 << 20, 4096, Some("without a fixed memory grant")),
    ] {
        std::fs::write(dir.path().join("receipt"), receipt(grant, high).to_string())?;
        let catalog: Catalog = serde_json::from_value(plan(fixed))?;
        match (Executor::load(&catalog, "p", dir.path()), error) {
            (Ok(worker), None) => assert_eq!(
                worker.load_report()["program"]["memory"]["high_water_bytes"],
                4096
            ),
            (Err(err), Some(expected)) => {
                assert!(format!("{err:#}").contains(expected), "{err:#}")
            }
            (Ok(_), Some(expected)) => panic!("accepted a receipt that should fail: {expected}"),
            (Err(err), None) => panic!("{err:#}"),
        }
    }
    // A worker without a device pool must also fit its physical grant.
    let mut local = plan(true);
    local["compute_devices"]["gpu-queue"]["provider"] = json!("local");
    local["compute_devices"]["gpu-queue"]["memory_domains"] = json!(["local:0"]);
    local["devices"] = json!({"local:0":64});
    local["plans"][0]["resident_mib"] = json!({"local:0":1});
    let load = |catalog: &serde_json::Value, grant, high| -> anyhow::Result<_> {
        std::fs::write(dir.path().join("receipt"), receipt(grant, high).to_string())?;
        Executor::load(&serde_json::from_value(catalog.clone())?, "p", dir.path())
    };
    for (grant, high) in [((1 << 20) + 1, 4096), (2 << 20, 1536 << 10)] {
        let err = load(&local, grant, high)
            .err()
            .expect("accepted oversized program");
        assert!(
            format!("{err:#}").contains("more than the 1 MiB peak"),
            "{err:#}"
        );
    }
    drop(load(&local, 1 << 20, 1 << 20)?);
    local["plans"][0]["resident_mib"]["local:0"] = json!(2);
    local["plans"][0]["fixed_memory"]["outside_pool_mib"] = json!(1);
    assert!(load(&local, (1 << 20) + 1, 4096).is_err());
    drop(load(&local, 1 << 20, 4096)?);
    Ok(())
}

#[test]
fn raw_instance_loaders_check_stage_backing_and_probe_cases_before_launch() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    use muxrt::{journal::Journal, worker::Instance};

    let dir = tempfile::tempdir()?;
    let contract = json!({"name":"projection","version":1});
    let mut manifest = json!({"version":1,"devices":{"cpu:0":64},
        "plugins":{"p":{"program":"sh","args":["-c","touch worker-started"]}},
        "plans":[{"id":"p","model":"example","plugin":"p","tasks":["test"],"compute":["cpu:0"],
            "resident_mib":{"cpu:0":1},"session_mib":{},"work_mib":{},
            "stage_composition":{"stages":{"encode":{"kernel":{"requires":contract,"provider":"only-fixed"}}},
                "providers":{"only-fixed":{"offers":contract,"devices":["cpu"],"memory_backings":["worker-fixed"]}}}}]});
    for expected in ["unmanaged", "undeclared"] {
        let cat: Catalog = serde_json::from_value(manifest.clone())?;
        let plan = &cat.plans[0];
        let plugin = &cat.plugins["p"];
        for result in [
            Instance::load(plugin, plan, dir.path()),
            Instance::load_prepared(plugin, plan, dir.path(), Journal::default()),
            Instance::load_admitted(
                &cat,
                plugin,
                plan,
                &plan.resident_mib,
                dir.path(),
                Journal::default(),
            ),
        ] {
            let reason = result
                .err()
                .expect("incompatible plan was launched")
                .to_string();
            assert!(reason.contains(expected), "{reason}");
        }
        assert!(!dir.path().join("worker-started").exists());
        manifest["plans"][0]
            .as_object_mut()
            .unwrap()
            .remove("stage_composition");
        manifest["plans"][0]["plugin_warmup_cases"] = json!({"undeclared":[{}]});
    }
    Ok(())
}

#[test]
fn profiling_rejects_an_incompatible_stage_before_cache_or_device_probes() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    use muxrt::{journal::Journal, profile};

    let dir = tempfile::tempdir()?;
    let domain = "cuda:GPU-stage-preflight";
    let contract = json!({"name":"encode","version":1});
    let manifest = json!({"version":1,"devices":{domain:256},
        "compute_devices":{"encoder":{"ready":true,"provider":"cuda","memory_domains":[domain]}},
        "plugins":{"p":{"program":"sh","args":["-c","touch worker-started"]}},
        "plans":[{"id":"encoder","model":"any","plugin":"p","tasks":["encode"],"compute":["encoder"],
            "fixed_memory":{"outside_pool_mib":0},"resident_mib":{domain:1},"session_mib":{},"work_mib":{},
            "memory_profile":{"runtime_revision":"test","cases":[{"task":"encode","inputs":[1],"steps":1}]},
            "stage_composition":{"stages":{"encode":{"op":{"requires":contract,"provider":"site"}}},
                "providers":{"site":{"offers":contract,"devices":["encoder"],"memory_backings":["unmanaged"]}}}}]});
    let cat: Catalog = serde_json::from_value(manifest)?;
    let plan = &cat.plans[0];
    for err in [
        profile::cached(&cat, plan, dir.path()).err(),
        profile::calibrate(&cat, plan, dir.path(), Journal::default(), None).err(),
    ] {
        let msg = err
            .expect("profile accepted incompatible backing")
            .to_string();
        assert!(
            msg.contains("encode.op") && msg.contains("cuda-async-pool"),
            "{msg}"
        );
    }
    assert!(!dir.path().join("worker-started").exists());
    Ok(())
}
