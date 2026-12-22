//! Compare two prepared decoder bundles in isolation and in a shared service.
use anyhow::{ensure, Context, Result};
use muxrt::{Client, InputChunk, Request};
use serde_json::{json, Value};
use std::{
    env, fs,
    io::Write,
    path::Path,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

struct Service(Child);
impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

const PROMPT: &str = "The capital of France is";

fn job(tokens: &[u32], model: &str, id: &str, pause: bool) -> Result<Request> {
    Ok(serde_json::from_value(
        json!({"model":model,"id":id,"task":"forward",
        "input":{"token_ids":tokens,"max_new_tokens":if pause{1}else{16},"more_generation":pause}}),
    )?)
}

fn reference(tokens: &[u32], host: &Path, folder: &Path) -> Result<Value> {
    let mut child = Command::new(host)
        .arg("run")
        .arg(folder.join("deploy.json"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    writeln!(
        child.stdin.take().unwrap(),
        "{}",
        serde_json::to_string(&job(tokens, "graph", "single", false)?)?
    )?;
    let result = child.wait_with_output()?;
    ensure!(result.status.success(), "isolated execution failed");
    let reply: Value = serde_json::from_slice(&result.stdout)?;
    let ids = &reply["ok"]["token_ids"];
    ensure!(
        ids.as_array().is_some_and(|a| a.len() == 16),
        "invalid isolated reply {reply}"
    );
    Ok(ids.clone())
}

fn main() -> Result<()> {
    let [host, left, right]: [_; 3] = env::args_os()
        .skip(1)
        .map(std::path::PathBuf::from)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected HOST LEFT_BUNDLE RIGHT_BUNDLE"))?;
    let root = tempfile::tempdir()?;
    let client = Client(root.path().join("service.sock"));
    let names = ["left", "right"];
    let mut rows = Vec::new();
    let mut inputs = Vec::new();
    let mut expected = Vec::new();
    for (name, path) in names.iter().zip([left, right]) {
        let mut tokenizer = tokenizers::Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        tokenizer
            .with_padding(None)
            .with_truncation(None)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let encoded = tokenizer
            .encode(PROMPT, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        ensure!(!encoded.is_empty(), "empty prompt");
        expected.push(reference(encoded.get_ids(), &host, &path)?);
        inputs.push(encoded.get_ids().to_vec());
        rows.push(json!({"path":path.join("package").canonicalize()?,"device":"gpu","prewarm":true,"served_as":name}));
    }
    ensure!(
        expected[0] != expected[1],
        "use two decoders with distinguishable greedy outputs"
    );
    let deploy = root.path().join("routes.json");
    fs::write(&deploy, serde_json::to_vec(&json!({"models":rows}))?)?;
    let mut server = Service(
        Command::new(host)
            .arg("serve")
            .arg(deploy)
            .arg(&client.0)
            .spawn()?,
    );
    let started = Instant::now();
    loop {
        ensure!(server.0.try_wait()?.is_none(), "service exited");
        if client.instances().is_ok_and(|v| {
            v["instances"].as_object().is_some_and(|plans| {
                plans.len() == 2 && plans.values().all(|p| p["state"] == "ready")
            })
        }) {
            break;
        }
        ensure!(
            started.elapsed() < Duration::from_secs(120),
            "prewarm failed"
        );
        thread::sleep(Duration::from_millis(50));
    }
    let catalog = client.models()?;
    let plans = catalog["plans"].as_object().context("missing plans")?;
    let mut devices = std::collections::BTreeSet::new();
    for plan in plans.values() {
        ensure!(
            plan["resolution"]["source_model"] == "graph",
            "wrong source"
        );
        devices.insert(plan["compute"][0].as_str().context("no device")?);
    }
    ensure!(
        plans.len() == 2
            && names.iter().all(|name| catalog["revisions"][name]
                .as_array()
                .is_some_and(|a| a.len() == 1))
            && devices.len() == 1
            && devices.iter().all(|id| id.starts_with("cuda:"))
            && catalog["revisions"]["left"] != catalog["revisions"]["right"],
        "expected distinct revisions on one GPU"
    );
    let unknown = client
        .submit(&job(&inputs[0], "graph", "unknown", false)?)
        .err()
        .context("unadvertised model accepted")?
        .to_string();
    ensure!(
        !catalog["models"]
            .as_object()
            .context("missing model directory")?
            .contains_key("graph")
            && unknown.contains("is not deployed"),
        "unexpected routing response: {unknown}"
    );
    let mut rounds = Vec::new();
    for drop_index in 0..2 {
        let ids = names.map(|n| format!("{n}-{drop_index}"));
        for (i, name) in names.iter().enumerate() {
            let response = client.submit(&job(&inputs[i], name, &ids[i], true)?)?;
            ensure!(
                response["id"] == ids[i]
                    && response["await_input"] == true
                    && response["partial"]["token_ids"] == json!([expected[i][0]]),
                "wrong partial {response}"
            );
        }
        let snapshot = client.instances()?;
        for plan in plans.keys() {
            ensure!(
                snapshot["instances"][plan]["bound_sessions"] == 1,
                "missing or misrouted session"
            );
        }
        let cancelled = &ids[drop_index];
        let keep = 1 - drop_index;
        ensure!(
            client.cancel(cancelled)?["cancel_requested"] == true,
            "cancel failed"
        );
        let chunk = InputChunk {
            sequence: 0,
            end: true,
            data: json!({"max_new_tokens":15}),
        };
        let late = client
            .append_input(cancelled, &chunk)
            .err()
            .context("cancelled session still writable")?
            .to_string();
        ensure!(
            late.contains("unknown session") || late.contains("not waiting for input"),
            "unexpected append response: {late}"
        );
        let next = job(
            &inputs[drop_index],
            names[drop_index],
            &format!("replacement-{drop_index}"),
            false,
        )?;
        let (replacement, resumed) = thread::scope(|s| -> Result<_> {
            let pending = s.spawn(|| client.submit(&next));
            let resumed = client.append_input(&ids[keep], &chunk)?;
            Ok((pending.join().unwrap()?, resumed))
        })?;
        ensure!(
            resumed["id"] == ids[keep] && resumed["ok"]["token_ids"] == expected[keep],
            "resumed output mismatch {resumed}"
        );
        ensure!(
            replacement["id"] == format!("replacement-{drop_index}")
                && replacement["ok"]["token_ids"] == expected[drop_index],
            "replacement output mismatch {replacement}"
        );
        rounds.push(json!({
            "cancelled": names[drop_index],
            "late_append": late,
            "resumed": resumed["ok"]["token_ids"],
            "replacement": replacement["ok"]["token_ids"]
        }));
    }
    let final_state = client.instances()?;
    for plan in plans.keys() {
        ensure!(
            final_state["instances"][plan]["bound_sessions"] == 0,
            "leaked session"
        );
    }
    println!(
        "{}",
        json!({
            "prompt": PROMPT, "inputs": inputs, "rounds": rounds, "devices": devices,
            "revisions": catalog["revisions"], "isolated_ids": expected,
            "undeployed_source": unknown
        })
    );
    Ok(())
}
