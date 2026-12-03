//! Adapts Unix socket requests and line-oriented batch input to service events.
use super::{relocation, Event, Reply};
use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, BufReader, BufWriter, Write},
    os::unix::net::{UnixListener, UnixStream},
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
        Event::Append(
            id.into(),
            serde_json::from_value(v["chunk"].take())?,
            v.get("response_target_ms")
                .map(|value| serde_json::from_value(value.clone()))
                .transpose()
                .context("response_target_ms must be a positive integer")?,
            reply,
        )
    } else {
        if let Some(job) = v.get_mut("submit") {
            Event::Submit(serde_json::from_value(job.take())?, reply, true)
        } else {
            Event::Submit(serde_json::from_value(v)?, reply, false)
        }
    };
    tx.send(event).map_err(|_| anyhow!("dispatcher stopped"))
}

fn connection(mut conn: UnixStream, events: Sender<Event>) -> Result<()> {
    let mut line = String::new();
    BufReader::new(&conn).read_line(&mut line)?;
    let (reply, answer) = mpsc::channel();
    let out = match request(line, &events, reply) {
        Ok(()) => answer.recv()?,
        Err(e) => json!({"error":e.to_string()}),
    };
    let mut writer = BufWriter::new(&mut conn);
    let mut send = |value: &Value| -> Result<()> {
        serde_json::to_writer(&mut writer, value)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        Ok(())
    };
    send(&out)?;
    if out["accepted"] == true {
        // The submitter can cancel its own admitted request before inference ends.
        send(&answer.recv()?)?;
    }
    Ok(())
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
                thread::spawn(move || connection(conn, events));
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn send_acceptance_before_waiting_for_completion() -> Result<()> {
        let (mut client, server) = UnixStream::pair()?;
        client.set_read_timeout(Some(Duration::from_secs(2)))?;
        let (events, requests) = mpsc::channel();
        let handler = thread::spawn(move || connection(server, events));
        writeln!(
            client,
            "{}",
            json!({"submit":{"id":"id","task":"text","input":{}}})
        )?;
        let Event::Submit(_, reply, true) = requests.recv_timeout(Duration::from_secs(2))? else {
            anyhow::bail!("expected submit with acknowledgement");
        };
        let mut reader = BufReader::new(client);
        let mut line = String::new();
        reply.send(json!({"accepted":true}))?;
        reader.read_line(&mut line)?;
        assert_eq!(
            serde_json::from_str::<Value>(&line)?,
            json!({"accepted":true})
        );
        let payload = json!({"ok":"a".repeat(16000)});
        reply.send(payload.clone())?;
        line.clear();
        reader.read_line(&mut line)?;
        assert_eq!(serde_json::from_str::<Value>(&line)?, payload);
        handler.join().unwrap()
    }
}
