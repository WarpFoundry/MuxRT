//! Replay one stream through the public Rust client. The Python harness owns the service.
use anyhow::{ensure, Result};
use muxrt::{Client, InputChunk};
use serde_json::{json, Value};
use std::{env, io, num::NonZeroU64, time::Instant};

fn main() -> Result<()> {
    let job: Value = serde_json::from_reader(io::stdin())?;
    let client = Client(env::args().nth(1).unwrap().into());
    let id = job["id"].as_str().unwrap();
    let expected = &job["expected"];
    let repeats = job["repeats"].as_u64().unwrap();
    let request = serde_json::from_value(json!({
        "id": id, "model": "receiver", "task": "receive", "input": {}
    }))?;
    ensure!(client.submit(&request)?["await_input"] == true);
    let mut chunk = InputChunk {
        sequence: 0,
        end: false,
        data: job["data"].clone(),
    };
    let mut times = Vec::new();
    for sequence in 0..8 + repeats {
        chunk.sequence = sequence;
        chunk.end = sequence + 1 == 8 + repeats;
        let start = Instant::now();
        let reply = if sequence % 2 == 0 {
            client.append_input(id, &chunk)?
        } else {
            client.append_input_with_target(id, &chunk, NonZeroU64::new(100).unwrap())?
        };
        let us = start.elapsed().as_secs_f64() * 1e6;
        ensure!(&reply[if chunk.end { "ok" } else { "partial" }]["checksum"] == expected);
        ensure!(chunk.end || reply["next_sequence"] == sequence + 1);
        if sequence >= 8 {
            times.push(us);
        }
    }
    println!("{}", serde_json::to_string(&times)?);
    Ok(())
}
