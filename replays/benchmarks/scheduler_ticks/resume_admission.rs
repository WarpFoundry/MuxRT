//! Measure the admission decision for a warm group of compatible continuations.
use contracts::{Catalog, Progress, Request};
use dispatch::{
    policy::Interactive,
    queue::{Action, Dispatcher},
};
use serde_json::json;
use std::time::Instant;

fn measure(width: usize, mixed: bool, timed: bool) {
    let catalog: Catalog = serde_json::from_value(json!({
        "version":1,"plugins":{"worker":{"program":"unused"}},"devices":{"gpu":256},
        "batch_slice_ms":timed.then_some(1000),
        "plans":[{"id":"p","model":"unit","plugin":"worker","compute":["gpu"],
            "tasks":["advance"],"max_sessions":width,"step_batch":{"advance":width},
            "work_mib":{"gpu":4},"resident_mib":{"gpu":1},"session_mib":{"gpu":1},"step_ms":1}]
    }))
    .unwrap();
    let mut core = Dispatcher::new(catalog, Box::new(Interactive)).unwrap();
    let ready: Vec<Progress> = (0..width)
        .map(|i| {
            serde_json::from_value(json!({
        "phase":"advance","batch_key":"shared","next_phase":"advance",
        "telemetry":{"next_batch_work":{"units":if mixed {1 << (i%6)} else {1},"limit":4096}}
    })).unwrap()
        })
        .collect();
    for i in 0..width {
        let request: Request =
            serde_json::from_value(json!({"id":i.to_string(),"model":"unit","task":"advance"}))
                .unwrap();
        core.add(request).unwrap();
    }
    for progress in &ready {
        let action = core.next_action().unwrap();
        assert!(matches!(&action, Action::Step { start: Some(_), .. }));
        core.complete(&action, progress.clone(), 1.);
    }
    let mut ns = vec![];
    for i in 0..550 {
        let action = core.next_action().unwrap();
        let start = Instant::now();
        let batch = core.coalesce(action);
        let elapsed = start.elapsed().as_nanos();
        let Action::Batch {
            jobs, resume: true, ..
        } = &batch
        else {
            panic!("expected resume batch")
        };
        assert_eq!(jobs.len(), width);
        let results = jobs
            .iter()
            .map(|r| Ok(ready[r.id.parse::<usize>().unwrap()].clone()))
            .collect();
        core.finish_batch(&batch, results, 1.);
        if i >= 50 {
            ns.push(elapsed);
        }
    }
    println!(
        "{}",
        json!({"width":width,"mixed":mixed,"timed":timed,"ns":ns})
    );
}
fn main() {
    for width in [2, 4, 16, 64] {
        for mixed in [false, true] {
            for timed in [false, true] {
                measure(width, mixed, timed);
            }
        }
    }
}
