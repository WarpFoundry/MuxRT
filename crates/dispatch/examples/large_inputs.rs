//! Measure resumed dispatch with four large numeric inputs, independent of model compute.
use contracts::{Catalog, Progress, Request};
use dispatch::{
    policy::RoundRobin,
    queue::{Action, Dispatcher},
};
use serde_json::{json, Value};
use std::{collections::BTreeMap, hint::black_box, time::Instant};

const ELEMENTS: usize = 262_144;
const WIDTH: usize = 4;
const TURNS: usize = 80;

fn progress() -> Progress {
    serde_json::from_value(json!({"phase": "rotate", "batch_key": "image"})).unwrap()
}

fn main() {
    let catalog: Catalog = serde_json::from_value(json!({
        "version": 1, "devices": {"gpu": 512}, "plugins": {"p": {"program": "unused"}},
        "plans": [{
            "id": "one", "model": "one", "tasks": ["iterate"], "plugin": "p", "compute": ["gpu"],
            "step_batch": {"iterate": WIDTH}, "resident_mib": {"gpu": 1},
            "session_mib": {"gpu": 1}, "work_mib": {"gpu": 1}
        }]
    }))
    .unwrap();
    let mut dispatcher = Dispatcher::new(catalog, Box::new(RoundRobin)).unwrap();
    let mut originals = BTreeMap::new();
    for i in 0..WIDTH {
        let mut job: Request = serde_json::from_value(json!({
            "id": format!("row-{i}"), "task": "iterate"
        }))
        .unwrap();
        job.input = Value::Array((0..ELEMENTS).map(|j| json!((j + i) % 251)).collect());
        originals.insert(job.id.clone(), job.input.as_array().unwrap().as_ptr());
        dispatcher.add(job).unwrap();
    }
    for _ in 0..WIDTH {
        let open = dispatcher.next_action().unwrap();
        dispatcher.complete(&open, progress(), 1.);
    }
    let mut different_buffers = 0;
    let mut times = Vec::new();
    for _ in 0..TURNS {
        let start = Instant::now();
        let step = dispatcher.next_action().unwrap();
        let batch = dispatcher.coalesce(step);
        let Action::Batch {
            jobs, resume: true, ..
        } = &batch
        else {
            panic!("expected a resumed batch")
        };
        assert_eq!(jobs.len(), WIDTH);
        for job in jobs {
            let input = black_box(job.input.as_array().unwrap());
            assert_eq!(input.len(), ELEMENTS);
            different_buffers += usize::from(input.as_ptr() != originals[&job.id]);
        }
        dispatcher.finish_batch(&batch, (0..WIDTH).map(|_| Ok(progress())).collect(), 1.);
        drop(batch);
        times.push(start.elapsed().as_secs_f64() * 1000.);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{}",
        json!({
            "input_elements_per_request": ELEMENTS, "batch_width": WIDTH, "turns": TURNS,
            "different_input_buffers": different_buffers, "p50_dispatch_ms": times[TURNS / 2 - 1],
            "p95_dispatch_ms": times[TURNS * 95 / 100 - 1], "sum_dispatch_ms": times.iter().sum::<f64>()
        })
    );
}
