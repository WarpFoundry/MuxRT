//! CPU-only dispatcher probe with sixteen small resident fixed-grant models.
use contracts::{Catalog, Memory, Progress, Request};
use dispatch::{policy::Interactive, queue::Dispatcher};
use serde_json::json;
use std::{hint::black_box, time::Instant};

fn measure(mut operation: impl FnMut()) -> f64 {
    for _ in 0..1_000 {
        operation();
    }
    let start = Instant::now();
    for _ in 0..100_000 {
        operation();
    }
    start.elapsed().as_nanos() as f64 / 100_000.
}

fn request(id: &str, model: &str) -> Request {
    serde_json::from_value(json!({"id":id,"model":model,"task":"compute"})).unwrap()
}

fn main() {
    let models: Vec<_> = (0..16).map(|i| format!("model-{i}")).collect();
    let plans: Vec<_> = models
        .iter()
        .map(|m| {
            json!({
                "id":m, "model":m, "tasks":["compute"], "compute":["gpu"], "plugin":"test",
                "fixed_memory":{"outside_pool_mib":0}, "max_sessions":2,
                "batch":{"compute":2}, "batch_work_mib":[{},{}],
                "resident_mib":{"gpu":8}, "session_mib":{}, "work_mib":{}
            })
        })
        .collect();
    let cat: Catalog = serde_json::from_value(json!({
        "version":1, "devices":{"gpu":256}, "plugins":{"test":{"program":"unused"}}, "plans":plans
    }))
    .unwrap();
    let mut core = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let done: Progress = serde_json::from_value(json!({"phase":"compute","output":true})).unwrap();
    for name in &models {
        core.add(request(name, name)).unwrap();
        let action = core.next_action().unwrap();
        core.complete(&action, done.clone(), 1.);
    }
    // Physical samples engage production grant accounting on this shared domain.
    core.observe_headroom(Instant::now(), Memory::from([("gpu".into(), 128)]));
    core.add(request("waiting", &models[15])).unwrap();
    let ready_denials = measure(|| assert!(black_box(core.fixed_capacity_denials()).is_empty()));
    let idle_hints =
        measure(|| assert!(black_box(core.yield_targets("waiting", |_| true)).is_empty()));
    let active = core.next_action().unwrap();
    let bound_denials = measure(|| assert!(black_box(core.fixed_capacity_denials()).is_empty()));
    let bound_poll = measure(|| assert!(black_box(core.next_action()).is_none()));
    core.complete(&active, done.clone(), 1.);
    let idle_poll = measure(|| assert!(black_box(core.next_action()).is_none()));
    let warm = request("next", &models[15]);
    let warm_request = measure(|| {
        core.add(warm.clone()).unwrap();
        let action = core.next_action().unwrap();
        assert!(black_box(core.complete(&action, done.clone(), 1.)).is_some());
    });
    let peer = request("peer", &models[15]);
    let batch_single = measure(|| {
        core.add(warm.clone()).unwrap();
        let first = core.next_action().unwrap();
        let action = core.coalesce(first);
        assert!(black_box(core.complete(&action, done.clone(), 1.)).is_some());
    });
    let batch_pair = measure(|| {
        core.add(warm.clone()).unwrap();
        core.add(peer.clone()).unwrap();
        let first = core.next_action().unwrap();
        let action = core.coalesce(first);
        let results = core.finish_batch(&action, vec![Ok(done.clone()), Ok(done.clone())], 1.);
        assert_eq!(black_box(results).len(), 2);
    });
    println!(
        "{}",
        json!({"ready_denials_ns":ready_denials, "idle_hint_ns":idle_hints,
                           "bound_denials_ns":bound_denials, "bound_poll_ns":bound_poll, "idle_poll_ns":idle_poll, "warm_request_ns":warm_request,
                           "batch_single_ns":batch_single,"batch_pair_ns":batch_pair})
    );
}
