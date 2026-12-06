//! Poll an occupied queue with fresh and session-owned work waiting for the same device.
use contracts::{Catalog, InputChunk, Progress, Request};
use dispatch::{policy::Interactive, queue::Dispatcher};
use serde_json::json;
use std::{hint::black_box, time::Instant};

fn job(id: String) -> Request {
    serde_json::from_value(json!({"id":id,"model":"model","task":"run"})).unwrap()
}

fn sample(sessions: usize, opens: usize) -> f64 {
    let catalog: Catalog = serde_json::from_value(json!({
        "version":1,"devices":{"device":64},"plugins":{"p":{"program":"unused"}},
        "plans":[{"id":"model","model":"model","plugin":"p","tasks":["run"],"compute":["device"],
            "max_sessions":sessions+opens+1,"resident_mib":{"device":1},"work_mib":{},"session_mib":{}}]
    })).unwrap();
    let mut core = Dispatcher::new(catalog, Box::new(Interactive)).unwrap();
    let boundary: Progress =
        serde_json::from_value(json!({"phase":"wait","input_boundary":{}})).unwrap();
    let chunk: InputChunk = serde_json::from_value(json!({"sequence":0,"data":1})).unwrap();
    for i in 0..sessions {
        core.add(job(format!("stream-{i}"))).unwrap();
        let action = core.next_action().unwrap();
        core.complete(&action, boundary.clone(), 1.);
    }
    core.add(job("holder".into())).unwrap();
    let holder = core.next_action().unwrap();
    for i in 0..sessions {
        core.append_input(&format!("stream-{i}"), chunk.clone())
            .unwrap();
    }
    for i in 0..opens {
        core.add(job(format!("open-{i}"))).unwrap();
    }
    let mut poll = || assert!(black_box(core.next_action()).is_none());
    let rounds = 100_000 / (sessions + opens).max(1);
    for _ in 0..100 {
        poll();
    }
    let start = Instant::now();
    for _ in 0..rounds {
        poll();
    }
    let ns = start.elapsed().as_nanos() as f64 / rounds as f64;
    let done: Progress = serde_json::from_value(json!({"phase":"done","output":1})).unwrap();
    assert!(core.complete(&holder, done.clone(), 1.).is_some());
    for _ in 0..sessions + opens {
        let action = core.next_action().unwrap();
        assert!(core.complete(&action, done.clone(), 1.).is_some());
    }
    assert!(core.next_action().is_none());
    ns
}

fn main() {
    for (sessions, opens) in [(1, 0), (8, 0), (64, 0), (256, 0), (0, 64), (32, 32)] {
        println!(
            "{}",
            json!({"sessions":sessions,"opens":opens,"poll_ns":sample(sessions,opens)})
        );
    }
}
