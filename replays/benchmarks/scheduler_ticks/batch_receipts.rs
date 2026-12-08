//! Time one worker receipt independently of queue construction and batch selection.
use contracts::{Catalog, Progress, Request};
use dispatch::{
    policy::RoundRobin,
    queue::{Action, Dispatcher},
};
use serde_json::json;
use std::time::Instant;

fn sample(width: usize, backlog: usize) -> u128 {
    let catalog: Catalog = serde_json::from_value(json!({
        "version":1, "devices":{"gpu":128}, "plugins":{"test":{"program":"unused"}},
        "plans":[{"id":"unit","model":"unit","plugin":"test","compute":["gpu"],"tasks":["unit"],
            "batch":{"unit":width},"max_sessions":width,"resident_mib":{"gpu":1},"session_mib":{},"work_mib":{}}]
    })).unwrap();
    let mut core = Dispatcher::new(catalog, Box::new(RoundRobin)).unwrap();
    for i in 0..width + backlog {
        let request: Request =
            serde_json::from_value(json!({"id":i.to_string(),"model":"unit","task":"unit"}))
                .unwrap();
        core.add(request).unwrap();
    }
    let first = core.next_action().unwrap();
    let batch = core.coalesce(first);
    assert!(matches!(&batch, Action::Batch { jobs, .. } if jobs.len() == width));
    let finished: Progress =
        serde_json::from_value(json!({"phase":"compute","output":true})).unwrap();
    let rows = (0..width).map(|_| Ok(finished.clone())).collect();
    let start = Instant::now();
    let replies = core.finish_worker_batch(&batch, rows, 1., None);
    let ns = start.elapsed().as_nanos();
    assert_eq!(replies.len(), width);
    ns
}

fn main() {
    for width in [4, 16, 64] {
        for backlog in [0, 256, 2048] {
            sample(width, backlog);
            let ns: Vec<_> = (0..21).map(|_| sample(width, backlog)).collect();
            println!(
                "{}",
                json!({"width":width, "backlog":backlog, "receipt_ns":ns})
            );
        }
    }
}
