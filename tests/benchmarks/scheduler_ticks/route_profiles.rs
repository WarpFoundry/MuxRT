//! Rank compatible profiles for a waiting request while its compute queue is occupied.
use contracts::{Catalog, Plan, Progress, Request};
use dispatch::{
    policy::{Interactive, Policy},
    queue::Dispatcher,
};
use serde_json::json;
use std::{
    hint::black_box,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Instant,
};

struct CountCosts(Arc<AtomicUsize>);

impl Policy for CountCosts {
    fn rank(&self, request: &Request, age: u64) -> i64 {
        Interactive.rank(request, age)
    }

    fn plan_cost(&self, plan: &Plan, warm: bool, measured: Option<f64>) -> u64 {
        self.0.fetch_add(1, Ordering::Relaxed);
        Interactive.plan_cost(plan, warm, measured)
    }
}

fn run(width: usize) {
    let plans: Vec<_> = (0..width)
        .map(|i| {
            json!({
                "id":format!("p{i}"), "model":"shared", "plugin":"fixture", "tasks":["forward"],
                "compute":["gpu"], "resident_mib":{"gpu":1}, "work_mib":{}, "session_mib":{},
                "step_ms":(i * 11 + 3) % 8 + 1, "load_ms":0
            })
        })
        .collect();
    let catalog: Catalog = serde_json::from_value(json!({
        "version":1,"devices":{"gpu":128},"plugins":{"fixture":{"program":"unused"}},"plans":plans
    }))
    .unwrap();
    let held: Request =
        serde_json::from_value(json!({"id":"holder","plan":"p0","task":"forward"})).unwrap();
    let waiting: Request =
        serde_json::from_value(json!({"id":"peer","model":"shared","task":"forward"})).unwrap();
    let make = |policy| {
        let mut core = Dispatcher::new(catalog.clone(), policy).unwrap();
        core.add(held.clone()).unwrap();
        let first = core.next_action().unwrap();
        core.add(waiting.clone()).unwrap();
        (core, first)
    };
    // Count evaluations outside the timing loop so instrumentation does not favour caching.
    let calls = Arc::new(AtomicUsize::new(0));
    let (mut counted, _) = make(Box::new(CountCosts(calls.clone())) as Box<dyn Policy>);
    calls.store(0, Ordering::Relaxed);
    assert!(counted.next_action().is_none());
    let evaluations = calls.load(Ordering::Relaxed);
    let (mut core, holder) = make(Box::new(Interactive));
    for _ in 0..200 {
        assert!(core.next_action().is_none());
    }
    let start = Instant::now();
    let samples = 10_000;
    for _ in 0..samples {
        assert!(black_box(core.next_action()).is_none());
    }
    let ns = start.elapsed().as_nanos() as f64 / f64::from(samples);
    let done: Progress = serde_json::from_value(json!({"phase":"forward","output":true})).unwrap();
    core.complete(&holder, done.clone(), 4.);
    let next = core.next_action().unwrap();
    let selected = next.plan();
    let expected = (0..width).min_by_key(|i| (i * 11 + 3) % 8 + 1).unwrap();
    assert_eq!(selected, expected);
    core.complete(&next, done, 1.);
    println!(
        "{}",
        json!({"profiles":width,"cost_evaluations":evaluations,"poll_ns":ns,"selected":selected})
    );
}

fn main() {
    for width in [1, 2, 4, 8, 16, 32, 64] {
        run(width);
    }
}
