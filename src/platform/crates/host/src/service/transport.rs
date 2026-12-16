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

// The package owns the input schema. Move its parsed JSON tree into the
// request instead of deserializing every token, sample or tensor element again.
fn inference(mut envelope: Value) -> Result<contracts::Request> {
    let input = envelope.get_mut("input").map(Value::take);
    let mut job: contracts::Request = serde_json::from_value(envelope)?;
    if let Some(input) = input {
        job.input = input;
    }
    Ok(job)
}

// Sequence and end belong to the transport. The release owns the payload,
// including an explicit null. Leave the key present for required-field validation.
fn input_chunk(mut envelope: Value) -> Result<contracts::InputChunk> {
    let data = envelope.get_mut("data").map(Value::take);
    let mut chunk: contracts::InputChunk = serde_json::from_value(envelope)?;
    if let Some(data) = data {
        chunk.data = data;
    }
    Ok(chunk)
}

fn request(text: String, tx: &Sender<Event>, reply: Reply, grouped: bool) -> Result<()> {
    let mut v: Value = serde_json::from_str(&text)?;
    drop(text);
    let event = if let Value::Array(rows) = v {
        anyhow::ensure!(
            grouped && (1..=super::EVENTS_PER_TURN).contains(&rows.len()),
            "expected a bounded, nonempty stdin request group"
        );
        Event::Group(
            rows.into_iter().map(inference).collect::<Result<_>>()?,
            reply,
        )
    } else if v["models"] == true {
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
            input_chunk(v["chunk"].take())?,
            v.get("response_target_ms")
                .map(|value| serde_json::from_value(value.clone()))
                .transpose()
                .context("response_target_ms must be a positive integer")?,
            reply,
        )
    } else if let Some(job) = v.get_mut("submit") {
        Event::Submit(inference(job.take())?, reply, true)
    } else {
        Event::Submit(inference(v)?, reply, false)
    };
    tx.send(event).map_err(|_| anyhow!("dispatcher stopped"))
}

fn connection(mut conn: UnixStream, events: &Sender<Event>) -> Result<()> {
    let mut line = String::new();
    BufReader::new(&conn).read_line(&mut line)?;
    let (reply, answer) = mpsc::channel();
    let mut out = match request(line, events, reply, false) {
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
    loop {
        send(&out)?;
        if out["accepted"] != true && out.get("delta").is_none() {
            break;
        }
        out = answer.recv()?;
    }
    Ok(())
}

fn serve_connections(
    connections: impl Iterator<Item = UnixStream>,
    events: Sender<Event>,
    max_reusable_handlers: usize,
) {
    let mut handlers = Vec::<mpsc::SyncSender<UnixStream>>::new();
    'accept: for mut conn in connections {
        // Each rendezvous accepts a socket only when its handler is already
        // waiting. A client with a slow reply cannot queue another client's work.
        for handler in &handlers {
            match handler.try_send(conn) {
                Ok(()) => continue 'accept,
                Err(
                    mpsc::TrySendError::Full(socket) | mpsc::TrySendError::Disconnected(socket),
                ) => {
                    conn = socket;
                }
            }
        }
        let events = events.clone();
        if handlers.len() < max_reusable_handlers {
            let (handoff, waiting) = mpsc::sync_channel(0);
            handlers.push(handoff);
            thread::spawn(move || {
                let _ = connection(conn, &events);
                for socket in waiting {
                    let _ = connection(socket, &events);
                }
            });
        } else {
            thread::spawn(move || connection(conn, &events));
        }
    }
}

pub(super) fn start(
    socket: Option<&Path>,
    events: Sender<Event>,
) -> Result<Option<thread::JoinHandle<()>>> {
    if let Some(path) = socket {
        let listener = UnixListener::bind(path)?;
        let width = thread::available_parallelism().map_or(1, usize::from);
        thread::spawn(move || serve_connections(listener.incoming().flatten(), events, width));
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
                if let Err(e) = request(line, &events, reply.clone(), true) {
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
    fn stdin_groups_are_one_event_with_independent_replies() -> Result<()> {
        let (tx, rx) = mpsc::channel();
        let (reply, _) = mpsc::channel();
        let job = json!({"id":"a","task":"test"});
        let line = json!([job,{"id":"b","task":"test"}]).to_string();
        assert!(request(line.clone(), &tx, reply.clone(), false).is_err());
        assert!(request(json!([job, {}]).to_string(), &tx, reply.clone(), true).is_err());
        assert!(rx.try_recv().is_err());
        request(line, &tx, reply, true)?;
        assert!(matches!(rx.try_recv()?, Event::Group(jobs,_) if jobs.len()==2 && jobs[1].id=="b"));
        Ok(())
    }

    #[test]
    fn inference_preserves_the_package_input_and_checks_request_metadata() -> Result<()> {
        let envelope = json!({"id":"a","task":"model-defined","input":{"tokens":[1,3,5]}});
        let tokens = envelope["input"]["tokens"].as_array().unwrap().as_ptr();
        let job = inference(envelope)?;
        assert_eq!(job.input["tokens"].as_array().unwrap().as_ptr(), tokens);
        assert_eq!(job.input, json!({"tokens":[1,3,5]}));
        assert!(inference(json!({"id":"a","task":"model-defined"}))?
            .input
            .is_null());
        assert!(inference(json!({"id":"a","task":"model-defined","priority":"urgent"})).is_err());
        Ok(())
    }

    #[test]
    fn append_preserves_package_data_and_validates_the_sequence_envelope() -> Result<()> {
        let envelope = json!({"sequence":4,"data":{"frames":[[2,4]]}});
        let frames = envelope["data"]["frames"].as_array().unwrap().as_ptr();
        let chunk = input_chunk(envelope)?;
        assert_eq!(chunk.data["frames"].as_array().unwrap().as_ptr(), frames);
        assert_eq!(chunk.sequence, 4);
        assert!(!chunk.end);
        assert!(input_chunk(json!({"sequence":0,"end":true,"data":null}))?.end);
        for invalid in [
            json!({"sequence":0}),
            json!({"data":[]}),
            json!({"sequence":-1,"data":[]}),
            json!({"sequence":0,"end":"yes","data":[]}),
        ] {
            assert!(input_chunk(invalid).is_err());
        }
        Ok(())
    }

    #[test]
    fn pending_replies_survive_listener_shutdown_and_handlers_exit() -> Result<()> {
        let (events, commands) = mpsc::channel();
        let (accepted, connections) = mpsc::channel();
        let acceptor = thread::spawn(move || serve_connections(connections.into_iter(), events, 2));
        let timeout = Duration::from_secs(2);
        let mut pending = Vec::new();
        for id in ["first", "second", "overflow"] {
            let (mut client, server) = UnixStream::pair()?;
            accepted.send(server)?;
            writeln!(client, "{}", json!({"id":id,"task":"model"}))?;
            let Event::Submit(job, reply, false) = commands.recv_timeout(timeout)? else {
                anyhow::bail!("missing concurrent request");
            };
            assert_eq!(job.id, id);
            pending.push((client, reply));
        }
        drop(accepted);
        acceptor.join().unwrap();
        for (client, reply) in pending {
            reply.send(json!({"ok":true}))?;
            client.set_read_timeout(Some(timeout))?;
            let mut line = String::new();
            BufReader::new(client).read_line(&mut line)?;
            assert_eq!(serde_json::from_str::<Value>(&line)?, json!({"ok":true}));
        }
        assert!(matches!(
            commands.recv_timeout(timeout),
            Err(mpsc::RecvTimeoutError::Disconnected)
        ));
        Ok(())
    }

    #[test]
    fn concurrent_client_can_cancel_while_submitter_waits() -> Result<()> {
        let (events, commands) = mpsc::channel();
        let (accepted, connections) = mpsc::channel();
        let acceptor = thread::spawn(move || serve_connections(connections.into_iter(), events, 1));
        let (mut job, server) = UnixStream::pair()?;
        accepted.send(server)?;
        writeln!(job, "{}", json!({"id":"job","task":"text","input":{}}))?;
        let timeout = Duration::from_secs(2);
        let Event::Submit(_, pending, false) = commands.recv_timeout(timeout)? else {
            anyhow::bail!("missing inference");
        };
        let (mut control, server) = UnixStream::pair()?;
        accepted.send(server)?;
        writeln!(control, "{}", json!({"cancel":"job"}))?;
        let Event::Cancel(id, receipt) = commands.recv_timeout(timeout)? else {
            anyhow::bail!("missing cancellation");
        };
        assert_eq!(id, "job");
        receipt.send(json!({"ok":true}))?;
        pending.send(json!({"error":"cancelled"}))?;
        for (stream, expected) in [
            (control, json!({"ok":true})),
            (job, json!({"error":"cancelled"})),
        ] {
            stream.set_read_timeout(Some(timeout))?;
            let mut line = String::new();
            BufReader::new(stream).read_line(&mut line)?;
            assert_eq!(serde_json::from_str::<Value>(&line)?, expected);
        }
        drop(accepted);
        acceptor.join().unwrap();
        Ok(())
    }

    #[test]
    fn send_acceptance_before_waiting_for_completion() -> Result<()> {
        let (mut client, server) = UnixStream::pair()?;
        client.set_read_timeout(Some(Duration::from_secs(2)))?;
        let (events, requests) = mpsc::channel();
        let handler = thread::spawn(move || connection(server, &events));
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
        for index in 0..2 {
            let update = json!({"id":"id","delta":{"index":index}});
            reply.send(update.clone())?;
            line.clear();
            reader.read_line(&mut line)?;
            assert_eq!(serde_json::from_str::<Value>(&line)?, update);
        }
        let payload = json!({"ok":"a".repeat(16000)});
        reply.send(payload.clone())?;
        line.clear();
        reader.read_line(&mut line)?;
        assert_eq!(serde_json::from_str::<Value>(&line)?, payload);
        handler.join().unwrap()
    }
}
