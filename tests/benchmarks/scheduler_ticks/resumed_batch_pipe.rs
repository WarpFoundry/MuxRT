//! Measure a confirmed continuation batch over a resident worker's normal pipe.
use anyhow::{ensure, Result};
use contracts::Request;
use dispatch::queue::Action;
use muxrt::worker::{Instance, Outcome};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::time::Instant;

fn member(i: usize) -> String {
    format!("stream-{i}-α")
}

fn worker(width: usize) -> Result<()> {
    let ids: Vec<_> = (0..width).map(member).collect();
    let reply = json!({"ok": ids.iter().map(|id| json!({"id": id, "ok": {"phase": "advance"}})).collect::<Vec<_>>()}).to_string();
    let mut first_frame = None;
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line?;
        if first_frame.as_ref() == Some(&line) {
            writeln!(out, "{reply}")?;
        } else {
            let frame: Value = serde_json::from_str(&line)?;
            match frame["op"].as_str() {
                Some("hello") => writeln!(out, "{}", json!({"ok": {"abi": 1}}))?,
                Some("load") => writeln!(out, "{}", json!({"ok": {}}))?,
                Some("tick_batch") => {
                    ensure!(frame == json!({"op": "tick_batch", "ids": ids}));
                    first_frame = Some(line);
                    writeln!(out, "{reply}")?;
                }
                Some("unload") => {
                    writeln!(out, "{}", json!({"ok": {}}))?;
                    out.flush()?;
                    break;
                }
                other => anyhow::bail!("unexpected worker operation {other:?}"),
            }
        }
        out.flush()?;
    }
    Ok(())
}

fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--worker") {
        return worker(std::env::args().nth(2).unwrap().parse()?);
    }
    let directory = tempfile::tempdir()?;
    for width in [2, 4, 16, 64] {
        let plan = serde_json::from_value(
            json!({"id": "batch", "model": "example", "tasks": ["advance"],
            "compute": ["cpu:0"], "plugin": "echo", "resident_mib": {}, "work_mib": {}, "session_mib": {}}),
        )?;
        let plugin = serde_json::from_value(json!({"program": std::env::current_exe()?,
            "args": ["--worker", width.to_string()]}))?;
        let mut instance = Instance::load(&plugin, &plan, directory.path())?;
        let mut jobs = Vec::new();
        for i in 0..width {
            let request: Request =
                serde_json::from_value(json!({"id": member(i), "task": "advance"}))?;
            jobs.push(Arc::new(request));
        }
        let action = Action::Batch {
            plan: 0,
            jobs,
            resident_grant: Default::default(),
            resume: true,
            cold: false,
        };
        let mut times = Vec::new();
        for sample in 0..1100 {
            let start = Instant::now();
            let outcome = instance.process(&action)?;
            let ns = start.elapsed().as_nanos();
            let Outcome::Batch(rows) = outcome else {
                anyhow::bail!("missing batch receipt")
            };
            ensure!(rows.len() == width && rows.iter().all(Result::is_ok));
            if sample >= 100 {
                times.push(ns);
            }
        }
        println!("{}", json!({"width": width, "round_trip_ns": times}));
    }
    Ok(())
}
