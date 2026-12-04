#[path = "../../tests/support/linear.rs"]
mod linear;
use std::fs;
use super::*;

#[test]
fn control_traffic_cannot_postpone_the_first_dispatch_until_the_event_queue_empties() -> Result<()>
{
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/linear");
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
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/linear");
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
