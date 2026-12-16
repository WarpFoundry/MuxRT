#[path = "../../../../../../tests/support/linear.rs"]
mod linear;
use super::*;
use std::fs;

#[test]
fn control_traffic_cannot_postpone_the_first_dispatch_until_the_event_queue_empties() -> Result<()>
{
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../tests/fixtures/linear");
    let fixture = tempfile::tempdir()?;
    let catalog_path = fixture.path().join("catalog.json");
    fs::write(&catalog_path, linear::catalog(&example)?)?;
    for name in ["worker.py", "weights.json"] {
        fs::copy(example.join(name), fixture.path().join(name))?;
    }
    let request = serde_json::from_slice(&fs::read(example.join("requests.jsonl"))?)?;
    let (tx, rx) = mpsc::channel();
    let (result, response) = mpsc::channel();
    tx.send(Event::Submit(request, result, false))?;
    let (query, replies) = mpsc::channel();
    for _ in 0..256 {
        tx.send(Event::Observability(query.clone()))?;
    }
    drop(query);
    let (resources, snapshot) = mpsc::channel();
    tx.send(Event::Resources(resources))?;
    tx.send(Event::Drain)?;
    drive(
        startup::prepare(&catalog_path, Box::new(dispatch::policy::Interactive))?,
        rx,
        tx,
    )?;
    assert_eq!(replies.into_iter().count(), 256);
    let reply = response.recv()?;
    assert_eq!(
        reply["ok"]["vectors"],
        json!([[1.0, 0.0], [0.0, 1.0]]),
        "{reply}"
    );
    let sample = snapshot.recv()?;
    assert!(
        sample["owners"]
            .as_array()
            .unwrap()
            .iter()
            .any(|o| o["request"] == "example"),
        "no model dispatch before the final query"
    );
    Ok(())
}

#[test]
fn invalid_stage_provider_leaves_the_socket_path_available_for_retry() -> Result<()> {
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../tests/fixtures/linear");
    let fixture = tempfile::tempdir()?;
    let catalog_path = fixture.path().join("catalog.json");
    let socket = fixture.path().join("muxrt.sock");
    let mut catalog: Value = serde_json::from_str(&linear::catalog(&example)?)?;
    catalog["plans"][0]["stage_composition"] = json!({
        "stages":{"decode":{"verify":{"requires":{"name":"verify","version":1},"provider":"missing"}}},
        "providers":{}
    });
    fs::write(&catalog_path, serde_json::to_vec(&catalog)?)?;
    let error = run(
        &catalog_path,
        Some(&socket),
        Box::new(dispatch::policy::Interactive),
    )
    .unwrap_err();
    assert!(
        format!("{error:#}").contains("unknown provider missing"),
        "{error:#}"
    );
    assert!(!socket.exists());
    Ok(())
}

#[test]
fn model_queries_report_worker_shapes_and_follow_device_health() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("catalog.json");
    let queue = "accelerator:a";
    let domain = "memory:a";
    let workspace =
        json!({"encode":{"array":"/rows","tiers":[{"max_items":4,"work_mib":{domain:2}}]}});
    let elastic = json!({"id":"elastic","model":"encoder","tasks":["encode"],"compute":[queue],
        "plugin":"worker","resident_mib":{domain:8},"session_mib":{},"work_mib":{domain:4},
        "input_workspace":workspace});
    let mut fixed = elastic.clone();
    fixed["id"] = json!("fixed");
    fixed["max_sessions"] = json!(1);
    fixed["fixed_memory"] = json!({"outside_pool_mib":0});
    let cfg = json!({"version":1,"devices":{domain:64},"live_probe":false,
        "compute_devices":{queue:{"provider":"accelerator","ready":true,"memory_domains":[domain]}},
        "compute_probes":{"accelerator":{"queues":[queue],"command":{"program":"unused"}}},
        "plugins":{"worker":{"program":"unused"}},"plans":[fixed,elastic]});
    fs::write(&path, serde_json::to_vec(&cfg)?)?;
    let (tx, rx) = mpsc::channel();
    let (reply, answers) = mpsc::channel();
    for ready in [true, false, true] {
        tx.send(Event::QueueHealth(
            "accelerator".into(),
            Ok(serde_json::from_value(json!({queue:{"ready":ready}}))?),
        ))?;
        tx.send(Event::Models(reply.clone()))?;
    }
    tx.send(Event::Drain)?;
    drive(
        startup::prepare(&path, Box::new(dispatch::policy::Interactive))?,
        rx,
        tx,
    )?;
    for ready in [true, false, true] {
        let view = answers.recv()?;
        if ready {
            for id in ["fixed", "elastic"] {
                assert_eq!(view["plans"][id]["input_workspace"], workspace, "{id}");
            }
        } else {
            assert_eq!(view["plans"], json!({}));
        }
    }
    Ok(())
}

#[test]
fn late_load_step_and_retirement_cannot_settle_a_replacement() -> Result<()> {
    use std::sync::{Arc, Mutex};
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../tests/fixtures/linear");
    let fixture = tempfile::tempdir()?;
    let path = fixture.path().join("catalog.json");
    fs::write(&path, linear::catalog(&example)?)?;
    for name in ["worker.py", "weights.json"] {
        fs::copy(example.join(name), fixture.path().join(name))?;
    }
    let request = serde_json::from_slice(&fs::read(example.join("requests.jsonl"))?)?;
    let (tx, rx) = mpsc::channel();
    let (result, response) = mpsc::channel();
    tx.send(Event::Submit(request, result, false))?;
    // Queue exactly one scheduling turn so the new actor is already reserved.
    for _ in 1..EVENTS_PER_TURN {
        tx.send(Event::Observability(mpsc::channel().0))?;
    }
    let old = Owner::new(0, &Arc::new(Mutex::new(None)));
    tx.send(Event::Loaded(
        old.clone(),
        Startup {
            terminal_opens: false,
            elapsed_ms: 1.,
            load: json!({"obsolete":true}),
            providers: None,
            demand_warmup: None,
        },
    ))?;
    tx.send(Event::Done(
        old.clone(),
        Action::Cancel {
            plan: 0,
            id: "example".into(),
        },
        Outcome::Lost("old cancellation".into()),
        1.,
        None,
    ))?;
    tx.send(Event::DeviceRetired(old.clone(), "old fault".into(), 1.))?;
    tx.send(Event::DeviceRetired(old, "duplicate fault".into(), 1.))?;
    let (query, snapshots) = mpsc::channel();
    tx.send(Event::Instances(query))?;
    let (query, resources) = mpsc::channel();
    tx.send(Event::Resources(query))?;
    tx.send(Event::Drain)?;
    drive(
        startup::prepare(&path, Box::new(dispatch::policy::Interactive))?,
        rx,
        tx,
    )?;
    let snapshot = snapshots.recv()?;
    assert!(!snapshot.to_string().contains("obsolete"));
    let ledger = resources.recv()?;
    let owners = ledger["owners"].as_array().unwrap();
    assert_eq!(owners.iter().filter(|o| o["kind"] == "resident").count(), 1);
    assert_eq!(
        owners.iter().filter(|o| o["request"] == "example").count(),
        1
    );
    let reply = response.recv()?;
    assert_eq!(
        reply["ok"]["vectors"],
        json!([[1., 0.], [0., 1.]]),
        "{reply}"
    );
    assert!(response.try_recv().is_err());
    Ok(())
}

#[test]
fn drain_waits_for_resident_worker_teardown() -> Result<()> {
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../tests/fixtures/linear");
    let fixture = tempfile::tempdir()?;
    let catalog = fixture.path().join("catalog.json");
    fs::write(&catalog, linear::catalog(&example)?)?;
    fs::copy(
        example.join("weights.json"),
        fixture.path().join("weights.json"),
    )?;
    let mut worker = fs::read_to_string(example.join("worker.py"))?;
    worker
        .push_str("\nimport time\ntime.sleep(0.05)\nPath(__file__).with_name('retired').touch()\n");
    fs::write(fixture.path().join("worker.py"), worker)?;
    let request = serde_json::from_slice(&fs::read(example.join("requests.jsonl"))?)?;
    let (tx, rx) = mpsc::channel();
    let (reply, response) = mpsc::channel();
    tx.send(Event::Submit(request, reply, false))?;
    tx.send(Event::Drain)?;
    drive(
        startup::prepare(&catalog, Box::new(dispatch::policy::Interactive))?,
        rx,
        tx,
    )?;
    assert!(fixture.path().join("retired").exists());
    assert!(response.recv()?.get("ok").is_some());
    Ok(())
}
