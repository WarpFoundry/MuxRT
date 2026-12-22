//! Replay frozen token panels against an installed decoder, outside the timed process.
mod native;
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
    time::Instant,
};

#[derive(Deserialize)]
struct Panel {
    tokenizer: String,
    letters: BTreeMap<String, u32>,
    rows: Vec<Row>,
}
#[derive(Deserialize)]
struct Row {
    tokens: Vec<u32>,
    answer: String,
}

fn digest(raw: &[u8]) -> String {
    format!("{:x}", Sha256::digest(raw))
}

// Verify the exact inputs used for the measurement, including large weight files,
// before spawning any process. Hashes identify a trusted local bundle, not its publisher.
fn verify(dir: &Path, file: &str, expected: &Value) -> Result<()> {
    let mut hash = Sha256::new();
    std::io::copy(&mut fs::File::open(dir.join(file))?, &mut hash)?;
    ensure!(
        expected == &format!("{:x}", hash.finalize()),
        "different {file}"
    );
    Ok(())
}

fn packet(reader: &mut impl BufRead) -> Result<(Instant, Value)> {
    let mut line = String::new();
    ensure!(reader.read_line(&mut line)? != 0, "unexpected decoder EOF");
    let arrived = Instant::now();
    Ok((arrived, serde_json::from_str(&line)?))
}

fn query(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
    case: usize,
    tokens: &[u32],
    count: usize,
) -> Result<Value> {
    ensure!(!tokens.is_empty() && count > 0, "empty request");
    let mut input = json!({"token_ids":tokens,"max_new_tokens":1});
    if count > 1 {
        input["more_generation"] = true.into();
    }
    let request = json!({"id":case.to_string(),"model":"graph","task":"forward","input":input});
    let first = format!("{request}\n");
    let resume = format!(
        "{}\n",
        json!({"sequence":0,"end":true,"data":{"max_new_tokens":count-1}})
    );
    let start = Instant::now();
    writer.write_all(first.as_bytes())?;
    writer.flush()?;
    let (split, packet1) = packet(reader)?;
    let (end, reply) = if count > 1 {
        writer.write_all(resume.as_bytes())?;
        writer.flush()?;
        packet(reader)?
    } else {
        (split, packet1.clone())
    };
    let ids: Vec<u32> =
        serde_json::from_value(reply["ok"]["token_ids"].clone()).context("missing final IDs")?;
    ensure!(
        ids.len() == count && (count == 1 || packet1["partial"]["token_ids"] == json!([ids[0]])),
        "wrong output boundary at {case}"
    );
    Ok(json!({"case":case,"length":tokens.len(),"ids":ids,
        "first_ms":(split-start).as_secs_f64()*1000.,
        "remaining_ms":(end-split).as_secs_f64()*1000.}))
}

fn run(
    dir: &Path,
    body: impl FnOnce(
        &mut BufReader<std::process::ChildStdout>,
        &mut std::process::ChildStdin,
    ) -> Result<Value>,
) -> Result<Value> {
    let mut child = Command::new(dir.join("bin/muxrt"))
        .arg("stream")
        .arg(dir.join("deploy.json"))
        .arg("--reuse")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let result = body(
        &mut BufReader::new(child.stdout.take().context("stdout")?),
        &mut child.stdin.take().context("stdin")?,
    );
    if result.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let value = result?;
    ensure!(status.success(), "decoder failed: {status}");
    Ok(value)
}

fn main() -> Result<()> {
    if env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--prepare-quality")) {
        return native::prepare_quality();
    }
    if env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--native")) {
        return native::main();
    }
    let [dir, timing, quality]: [_; 3] = env::args_os()
        .skip(1)
        .map(std::path::PathBuf::from)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected BUNDLE TIMING.json QUALITY.json"))?;
    let t = fs::read(timing)?;
    let q = fs::read(quality)?;
    let cases: Vec<(usize, Vec<u32>)> = serde_json::from_slice(&t)?;
    ensure!(
        cases.len() == 30
            && cases
                .iter()
                .enumerate()
                .all(|(i, (n, ids))| *n == [16, 128, 512][i % 3] && *n == ids.len()),
        "invalid timing panel"
    );
    let panel: Panel = serde_json::from_slice(&q)?;
    ensure!(
        !panel.rows.is_empty() && panel.tokenizer == digest(&fs::read(dir.join("tokenizer.json"))?),
        "empty panel or tokenizer mismatch"
    );
    let sources: Value = serde_json::from_slice(&fs::read(dir.join("sources.json"))?)?;
    let audit: Value = serde_json::from_slice(&fs::read(dir.join("weight-audit.json"))?)?;
    let runtime: Value = serde_json::from_slice(&fs::read(dir.join("runtime.json"))?)?;
    verify(&dir, "bin/muxrt", &sources["host_sha256"])?;
    for file in ["bin/muxrt-cuda-probe", "sources.json", "deploy.json"] {
        verify(&dir, file, &runtime["files"][file])?;
    }
    for file in [
        "deploy.json",
        "package/muxrt_model.json",
        "package/worker",
        "package/weights.bin",
    ] {
        verify(&dir, file, &sources["files"][file])?;
    }
    ensure!(
        audit["weights_sha256"] == sources["files"]["package/weights.bin"],
        "audit weights mismatch"
    );
    let mut runs = Vec::new();
    for _ in 0..2 {
        runs.push(run(&dir, |r, w| {
            let mut samples = Vec::new();
            for (i, (_, ids)) in cases.iter().enumerate() {
                let sample = query(r, w, i, ids, 16)?;
                if i >= 6 {
                    samples.push(sample);
                }
            }
            Ok(Value::Array(samples))
        })?);
    }
    let quality = run(&dir, |r, w| {
        let mut answers = Vec::new();
        let mut correct = 0;
        for (i, row) in panel.rows.iter().enumerate() {
            let answer = query(r, w, i, &row.tokens, 1)?["ids"][0].clone();
            if answer == *panel.letters.get(&row.answer).context("unknown label")? {
                correct += 1;
            }
            answers.push(answer);
        }
        for (i, row) in panel.rows.iter().enumerate().rev() {
            ensure!(
                query(r, w, i, &row.tokens, 1)?["ids"][0] == answers[i],
                "unstable quality answer at {i}"
            );
        }
        Ok(json!({"answers":answers,"correct":correct,"orders":["forward","reverse"]}))
    })?;
    println!(
        "{}",
        json!({"runs":runs,"quality":quality,"prompts_sha256":digest(&t),
        "panel_sha256":digest(&q),"tokenizer_sha256":panel.tokenizer,"sources":sources,"audit":audit})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_delivery_keeps_first_id_and_resumes_once() {
        let mut replies =
            &b"{\"partial\":{\"token_ids\":[2]}}\n{\"ok\":{\"token_ids\":[2,4]}}\n"[..];
        let mut sent = Vec::new();
        let sample = query(&mut replies, &mut sent, 7, &[5, 6], 2).unwrap();
        assert_eq!(sample["ids"], json!([2, 4]));
        let packets: Vec<Value> = serde_json::Deserializer::from_slice(&sent)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0]["input"]["more_generation"], true);
        assert_eq!(
            packets[1],
            json!({"sequence":0,"end":true,"data":{"max_new_tokens":1}})
        );
    }

    #[test]
    fn truncated_and_inconsistent_results_fail() {
        for reply in [
            "",
            r#"{"ok":{"token_ids":[1]}}"#,
            r#"{"ok":{"token_ids":[2,1]}}"#,
        ] {
            let input = format!("{}\n{reply}", json!({"partial":{"token_ids":[1]}}));
            assert!(query(&mut input.as_bytes(), &mut Vec::new(), 0, &[5], 2).is_err());
        }
    }
}
