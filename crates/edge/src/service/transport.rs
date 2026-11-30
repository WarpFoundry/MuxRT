//! Adapts Unix socket requests and line-oriented batch input to service events.
use super::{relocation, Event, Reply};
use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, BufReader, Write},
    os::unix::net::UnixListener,
    path::Path,
    sync::mpsc::{self, Sender},
    thread,
};

fn request(text: String, tx: &Sender<Event>, reply: Reply) -> Result<()> {
    let mut v: Value = serde_json::from_str(&text)?;
    drop(text);
    let event = if v["models"] == true {
        Event::Models(reply)
    } else if let Some(id) = v["stop_model"].as_str() {
        Event::StopModel(id.into(), reply)
    } else if let Some(id) = v["start_model"].as_str() {
        Event::StartModel(id.into(), reply)
    } else if v["instances"] == true {
        Event::Instances(reply)
    } else if v["observability"] == true {
        Event::Observability(reply)
    } else if v["resources"] == true {
        Event::Resources(reply)
    } else if let Some(id) = v["relocate"].as_str() {
        Event::Relocate(relocation::Move {
            id: id.into(),
            target: v["target"].as_str().context("missing target plan")?.into(),
            staging_mib: v["staging_mib"].as_u64().context("missing staging_mib")?,
            reply: Some(reply),
        })
    } else if let Some(id) = v.get("cancel").and_then(Value::as_str) {
        Event::Cancel(id.into(), reply)
    } else if let Some(id) = v["append_input"].as_str() {
        Event::Append(id.into(), serde_json::from_value(v["chunk"].take())?, reply)
    } else {
        if let Some(job) = v.get_mut("submit") {
            Event::Submit(serde_json::from_value(job.take())?, reply, true)
        } else {
            Event::Submit(serde_json::from_value(v)?, reply, false)
        }
    };
    tx.send(event).map_err(|_| anyhow!("dispatcher stopped"))
}

pub(super) fn start(
    socket: Option<&Path>,
    events: Sender<Event>,
) -> Result<Option<thread::JoinHandle<()>>> {
    if let Some(path) = socket {
        let listener = UnixListener::bind(path)?;
        thread::spawn(move || {
            for conn in listener.incoming().flatten() {
                let events = events.clone();
                thread::spawn(move || -> Result<()> {
                    let mut conn = conn;
                    let mut line = String::new();
                    BufReader::new(&conn).read_line(&mut line)?;
                    let (reply, answer) = mpsc::channel();
                    let out = match request(line, &events, reply) {
                        Ok(()) => answer.recv()?,
                        Err(e) => json!({"error":e.to_string()}),
                    };
                    if out["accepted"] == true {
                        // The submitter can cancel its own admitted request before inference ends.
                        writeln!(conn, "{out}")?;
                        writeln!(conn, "{}", answer.recv()?)?;
                    } else {
                        writeln!(conn, "{out}")?;
                    }
                    Ok(())
                });
            }
        });
        Ok(None)
    } else {
        let (reply, answers) = mpsc::channel::<Value>();
        let printer = thread::spawn(move || {
            for v in answers {
                println!("{v}");
            }
        });
        thread::spawn(move || {
            for line in io::stdin().lock().lines().map_while(Result::ok) {
                if let Err(e) = request(line, &events, reply.clone()) {
                    let _ = reply.send(json!({"error":e.to_string()}));
                }
            }
            let _ = events.send(Event::Drain);
        });
        Ok(Some(printer))
    }
}
