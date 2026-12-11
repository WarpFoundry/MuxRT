//! Measure the host cost of a turn budget with a timed competitor on the same queue.
use contracts::{Catalog, Request};
use dispatch::{policy::Interactive, queue::Dispatcher};
use serde_json::json;
use std::{hint::black_box, num::NonZeroU64, time::Instant};

fn measure(count: usize, mode: &str, backlog: usize, queued_prefix: &str) -> f64 {
    let plans: Vec<_> = (0..count)
        .map(|i| {
            let name = format!("alternative-{i}");
            json!({"id":name,"model":name,"tasks":["run"],"plugin":"example","compute":["gpu"],
                   "resident_mib":{},"session_mib":{},"work_mib":{},"step_ms":1,"load_ms":1,"max_sessions":2})
        })
        .collect();
    let catalog: Catalog = serde_json::from_value(json!({
        "version":1,"devices":{"gpu":256},"plugins":{"example":{"program":"unused"}},
        "step_slice_ms":42,"plans":plans
    }))
    .unwrap();
    let mut core = Dispatcher::new(catalog, Box::new(Interactive)).unwrap();
    let mut request: Request = serde_json::from_value(json!({
        "id":"peer","model":format!("alternative-{}",count-1),"task":"run","priority":4
    }))
    .unwrap();
    if mode == "bound" {
        core.add(request.clone()).unwrap();
        let action = core.next_action().unwrap();
        core.complete(
            &action,
            serde_json::from_value(json!({"phase":"listen","input_boundary":{}})).unwrap(),
            1.,
        );
    }
    core.add(
        serde_json::from_value(json!({"id":"active","model":"alternative-0","task":"run"}))
            .unwrap(),
    )
    .unwrap();
    let action = core.next_action().unwrap();
    if mode == "bound" {
        core.append_input_with_target(
            "peer",
            serde_json::from_value(json!({"sequence":0,"data":42})).unwrap(),
            NonZeroU64::new(300_000),
        )
        .unwrap();
    } else {
        if mode == "pinned" {
            request.plan = Some(format!("alternative-{}", count - 1));
        }
        request.deadline_ms = Some(300_000);
        core.add(request).unwrap();
    }
    for n in 0..backlog {
        let job = serde_json::from_value(json!({
            "id":format!("{queued_prefix}-{n}"), "model":"alternative-0", "task":"run"
        }))
        .unwrap();
        core.add(job).unwrap();
    }
    let expected = if mode == "bound" { 0. } else { 42. };
    let budget = || {
        assert_eq!(
            black_box(core.step_budget(&action)).unwrap().remaining_ms(),
            expected
        )
    };
    for _ in 0..100 {
        budget();
    }
    let start = Instant::now();
    for _ in 0..5000 {
        budget();
    }
    start.elapsed().as_nanos() as f64 / 5000.
}

/// A foreground arrival competes with one in-flight turn while unrelated jobs wait.
fn arrival_cost(backlog: usize, capped: bool) -> (f64, f64) {
    let plan = |id| {
        let mut plan = json!({"id":id, "model":id, "tasks":["run"], "plugin":"worker",
                           "compute":["gpu"], "resident_mib":{}, "work_mib":{}, "session_mib":{}});
        if capped {
            plan["max_sessions"] = json!(2);
        }
        plan
    };
    let catalog = serde_json::from_value(json!({"version":1,"devices":{"gpu":64},
        "plugins":{"worker":{"program":"unused"}},"plans":[plan("background"),plan("foreground")]}))
    .unwrap();
    let mut core = Dispatcher::new(catalog, Box::new(Interactive)).unwrap();
    let job = |id: &str, model: &str, priority| {
        serde_json::from_value(json!({"id":id,"model":model,"task":"run","priority":priority}))
            .unwrap()
    };
    core.add(job("running", "background", 0)).unwrap();
    let active = core.next_action().unwrap();
    for i in 0..backlog {
        core.add(job(&format!("queued-{i}"), "background", 0))
            .unwrap();
    }
    core.add(job("arrival", "foreground", 1)).unwrap();
    let check = || assert!(black_box(core.should_yield_to(active.plan(), "arrival")));
    for _ in 0..100 {
        check();
    }
    let start = Instant::now();
    for _ in 0..5_000 {
        check();
    }
    let arrival_ns = start.elapsed().as_nanos() as f64 / 5_000.;
    // A width-one OPEN is already reserved when the service considers coalescing it.
    let mut coalesce = || {
        let selected = core.coalesce(active.clone());
        assert_eq!(black_box(selected).plan(), active.plan());
    };
    for _ in 0..100 {
        coalesce();
    }
    let start = Instant::now();
    for _ in 0..5_000 {
        coalesce();
    }
    (arrival_ns, start.elapsed().as_nanos() as f64 / 5_000.)
}

/// The public service polls the next wake and expires due requests on each turn.
fn poll_expiry(backlog: usize, timed: bool) -> f64 {
    let catalog = serde_json::from_value(json!({"version":1,"devices":{"gpu":64},
        "plugins":{"worker":{"program":"unused"}},
        "plans":[{"id":"model","model":"model","tasks":["run"],"plugin":"worker",
                  "compute":["gpu"],"resident_mib":{},"work_mib":{},"session_mib":{}}]}))
    .unwrap();
    let mut core = Dispatcher::new(catalog, Box::new(Interactive)).unwrap();
    for i in 0..backlog {
        let mut request: Request = serde_json::from_value(json!({
            "id":format!("req-{i}"), "model":"model", "task":"run"
        }))
        .unwrap();
        if timed && i == backlog / 2 {
            request.deadline_ms = Some(300_000);
        }
        core.add(request).unwrap();
    }
    let mut poll = || {
        assert_eq!(black_box(core.next_deadline_in()).is_some(), timed);
        assert!(black_box(core.expire_replies()).is_empty());
    };
    for _ in 0..100 {
        poll();
    }
    let start = Instant::now();
    for _ in 0..10_000 {
        poll();
    }
    start.elapsed().as_nanos() as f64 / 10_000.
}

fn main() {
    for backlog in [1, 64, 512] {
        for timed in [false, true] {
            println!(
                "{}",
                json!({"queued":backlog, "one_deadline":timed,
                                  "expiry_poll_ns":poll_expiry(backlog, timed)})
            );
        }
    }
    for backlog in [0, 64, 512] {
        for capped in [false, true] {
            let (arrival_ns, coalesce_ns) = arrival_cost(backlog, capped);
            println!(
                "{}",
                json!({"backlog":backlog,"max_sessions":capped.then_some(2),
                       "arrival_ns":arrival_ns,"coalesce_ns":coalesce_ns})
            );
        }
    }
    for (position, prefix) in [("first", "waiting"), ("last", "ahead")] {
        for backlog in [0, 64, 512] {
            println!(
                "{}",
                json!({"stream_backlog":backlog, "stream_position":position,
                                  "budget_ns":measure(4,"bound",backlog,prefix)})
            );
        }
    }
    for n in [4, 128, 512] {
        for mode in ["pinned", "bound", "unconstrained"] {
            println!(
                "{}",
                json!({"plans":n, "peer":mode, "budget_ns":measure(n,mode,0,"waiting")})
            );
        }
    }
}
