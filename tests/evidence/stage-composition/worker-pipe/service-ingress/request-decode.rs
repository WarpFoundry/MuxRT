use anyhow::Result;
use serde_json::{json, Value};
use std::{hint::black_box, time::Instant};
fn inference(mut envelope: Value) -> Result<contracts::Request> {
    let input = envelope.get_mut("input").map(Value::take);
    let mut job: contracts::Request = serde_json::from_value(envelope)?;
    if let Some(input) = input {
        job.input = input;
    }
    Ok(job)
}

fn main() {
    let arm = std::env::args().nth(1).unwrap();
    let mut result = Vec::new();
    for n in [0usize, 16, 784, 8192, 65536] {
        let values: Vec<f64> = (0..n).map(|i| ((i * 47) % 16381) as f64 / 16381.).collect();
        let base = json!({"id":"r","task":"tensor","input":{"shape":[n],"values":values}});
        let batch = (65536 / (n.max(16))).clamp(1, 64);
        let mut batches = Vec::new();
        for i in 0..96 {
            let envelopes = vec![base.clone(); batch];
            let now = Instant::now();
            let jobs: Vec<contracts::Request> = envelopes
                .into_iter()
                .map(|env| {
                    if arm == "moved" {
                        inference(black_box(env)).unwrap()
                    } else {
                        serde_json::from_value(black_box(env)).unwrap()
                    }
                })
                .collect();
            let ns = now.elapsed().as_nanos() as f64 / batch as f64;
            assert!(jobs
                .iter()
                .all(|j| j.input["values"] == base["input"]["values"]));
            if i >= 16 {
                batches.push(ns);
            }
            black_box(jobs);
        }
        result.push(json!({"elements":n,"batch":batch,"ns_per_request":batches}));
    }
    println!("{}", json!({"arm":arm,"cases":result}));
}
