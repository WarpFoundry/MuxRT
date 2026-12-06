//! Cost of rechecking queued requests while the owner is still executing.
//! Vary resident grants independently of the number of compatible replicas.
use contracts::{Catalog, Progress, Request};
use dispatch::{policy::Interactive, queue::Dispatcher};
use serde_json::json;
use std::{hint::black_box, time::Instant};

fn job(id: &str, model: &str) -> Request {
    serde_json::from_value(json!({"id":id,"model":model,"task":"run"})).unwrap()
}

fn measure(residents: usize, replicas: usize, timed: bool) -> f64 {
    let plans: Vec<_> = (0..residents)
        .map(|i| {
            let id = format!("plan-{i}");
            let model = if i < replicas { "replica" } else { &id };
            json!({"id":id, "model":model, "tasks":["run"], "plugin":"worker", "compute":["gpu"],
               "resident_mib":{"gpu":1}, "work_mib":{}, "session_mib":{},
               "max_sessions":4,"fixed_memory":{"outside_pool_mib":0},"step_ms":1})
        })
        .collect();
    let catalog: Catalog = serde_json::from_value(json!({"version":1,"devices":{"gpu":1024},
        "plugins":{"worker":{"program":"unused"}},"plans":plans}))
    .unwrap();
    let mut core = Dispatcher::new(catalog, Box::new(Interactive)).unwrap();
    let completed: Progress =
        serde_json::from_value(json!({"phase":"forward", "output":true})).unwrap();
    for i in 0..residents {
        let id = format!("plan-{i}");
        let mut warm = job("warm", if i < replicas { "replica" } else { &id });
        warm.plan = Some(id);
        core.add(warm).unwrap();
        let action = core.next_action().unwrap();
        assert!(core.complete(&action, completed.clone(), 1.).is_some());
    }
    let owner = format!("plan-{}", residents - 1);
    core.add(job("running", &owner)).unwrap();
    let active = core.next_action().unwrap();
    let mut peer = job("urgent", &owner);
    peer.plan = Some(owner.clone());
    peer.deadline_ms = timed.then_some(300_000);
    core.add(peer).unwrap();
    core.add(job("ordinary", "replica")).unwrap();
    let mut poll = || assert!(black_box(core.next_action()).is_none());
    for _ in 0..100 {
        poll();
    }
    let now = Instant::now();
    for _ in 0..10_000 {
        poll();
    }
    let ns = now.elapsed().as_nanos() as f64 / 10_000.;
    assert!(core.complete(&active, completed.clone(), 1.).is_some());
    for _ in 0..2 {
        let action = core.next_action().unwrap();
        assert!(core.complete(&action, completed.clone(), 1.).is_some());
    }
    ns
}

fn main() {
    for residents in [4, 64, 256] {
        for replicas in [1, 3] {
            for timed in [false, true] {
                println!(
                    "{}",
                    json!({"residents":residents,"replicas":replicas,"timed":timed,
                                      "poll_ns":measure(residents,replicas,timed)})
                );
            }
        }
    }
}
