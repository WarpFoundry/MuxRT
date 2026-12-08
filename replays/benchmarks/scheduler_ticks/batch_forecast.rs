//! Measure batch selection when timed requests are queued on the same device.
use contracts::{Catalog, Request};
use dispatch::{
    policy::Interactive,
    queue::{Action, Dispatcher},
};
use serde_json::json;
use std::{hint::black_box, time::Instant};

fn measure(others: usize, compatible: bool) -> f64 {
    let plans = ["encoder", "stream"].map(|model| {
        json!({
            "id":model, "model":model, "plugin":"worker", "compute":["gpu"], "tasks":["forward"],
            "max_sessions":8, "batch":{"forward":4}, "step_ms":1, "load_ms":1,
            "resident_mib":{"gpu":1}, "work_mib":{"gpu":1}, "session_mib":{}
        })
    });
    let catalog: Catalog = serde_json::from_value(json!({
        "version":1,"plugins":{"worker":{"program":"unused"}},"devices":{"gpu":128},
        "plans":plans,"step_slice_ms":42
    }))
    .unwrap();
    let mut dispatcher = Dispatcher::new(catalog, Box::new(Interactive)).unwrap();
    let job = |id: &str, model: &str| -> Request {
        serde_json::from_value(json!({"id":id,"model":model,"task":"forward"})).unwrap()
    };
    dispatcher.add(job("first", "encoder")).unwrap();
    let action = dispatcher.next_action().unwrap();
    for i in 0..others {
        let mut peer = job(&format!("peer-{i}"), "stream");
        peer.deadline_ms = Some(300_000);
        dispatcher.add(peer).unwrap();
    }
    if compatible {
        dispatcher.add(job("sibling", "encoder")).unwrap();
    }
    // A real batch binds its other rows. Time its selection once on this fresh dispatcher.
    let start = Instant::now();
    let chosen = black_box(dispatcher.coalesce(action));
    let ns = start.elapsed().as_nanos() as f64;
    match chosen {
        Action::Step { .. } => assert!(!compatible),
        Action::Batch { jobs, .. } => assert!(compatible && jobs.len() == 2),
        _ => panic!("expected dispatch"),
    }
    ns
}

fn main() {
    for others in [0, 8, 64] {
        for compatible in [false, true] {
            for _ in 0..25 {
                measure(others, compatible);
            }
            let ns: Vec<_> = (0..201).map(|_| measure(others, compatible)).collect();
            println!(
                "{}",
                json!({"timed_peers":others,"compatible_peer":compatible,"selection_ns":ns})
            );
        }
    }
}
