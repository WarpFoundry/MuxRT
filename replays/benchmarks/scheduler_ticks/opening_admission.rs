//! Time only coalescing. A new queue per sample keeps ticket order and grants independent.
use contracts::{Catalog, Request};
use dispatch::{
    policy::Interactive,
    queue::{Action, Dispatcher},
};
use serde_json::json;
use std::{hint::black_box, time::Instant};

fn measure(width: usize, queued: usize, slots: usize) -> u128 {
    let catalog: Catalog = serde_json::from_value(json!({
        "version":1,"plugins":{"worker":{"program":"unused"}},"devices":{"gpu":slots+5},
        "plans":[{"id":"p","model":"unit","plugin":"worker","compute":["gpu"],
            "tasks":["advance"],"max_sessions":width,"step_batch":{"advance":width},
            "open_batch":["advance"],"work_mib":{"gpu":4},"resident_mib":{"gpu":1},
            "session_mib":{"gpu":1},"step_ms":1}]
    }))
    .unwrap();
    let mut core = Dispatcher::new(catalog, Box::new(Interactive)).unwrap();
    // IDs determine map iteration order. Tickets determine admission order.
    let id = |i: usize| format!("job-{:04}", i * 389 % queued);
    for i in 0..queued {
        let job: Request =
            serde_json::from_value(json!({"id":id(i),"model":"unit","task":"advance"})).unwrap();
        core.add(job).unwrap();
    }
    let action = core.next_action().unwrap();
    let start = Instant::now();
    let chosen = black_box(core.coalesce(action));
    let ns = start.elapsed().as_nanos();
    let Action::Batch {
        jobs,
        resume: false,
        ..
    } = chosen
    else {
        panic!("opening batch expected")
    };
    assert_eq!(jobs.len(), slots);
    for (i, job) in jobs.iter().enumerate() {
        assert_eq!(job.id, id(i));
    }
    ns
}
fn main() {
    for (width, queued) in [(4, 4), (16, 16), (64, 64), (4, 64), (4, 1024), (16, 1024)] {
        for slots in [width, width / 2] {
            for _ in 0..10 {
                measure(width, queued, slots);
            }
            let ns: Vec<_> = (0..101).map(|_| measure(width, queued, slots)).collect();
            println!(
                "{}",
                json!({"width":width,"queued":queued,"slots":slots,"ns":ns})
            );
        }
    }
}
