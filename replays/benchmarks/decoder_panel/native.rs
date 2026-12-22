//! Serial first-ID and remaining-ID delivery from an installed native service.
use super::*;
use std::path::PathBuf;

fn generate(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
    model: &str,
    index: usize,
    prompt: &[u32],
) -> Result<Value> {
    let id = index.to_string();
    let request = json!({"id":id,"task":"generate","model":model,"input":{
        "input_ids":prompt,"stream":true,"max_new_tokens":16}});
    let line = format!("{request}\n");
    let start = Instant::now();
    writer.write_all(line.as_bytes())?;
    writer.flush()?;
    let mut arrivals = vec![];
    let mut ids = vec![];
    for step in 0..16 {
        let (end, reply) = packet(reader)?;
        arrivals.push((end - start).as_nanos() as u64);
        ensure!(
            reply["id"] == id && reply.get("error").is_none(),
            "unexpected response {reply}"
        );
        if step < 15 {
            ensure!(reply["delta"]["index"] == step, "out of order token");
            let token: u32 = serde_json::from_value(reply["delta"]["token_id"].clone())?;
            ids.push(token);
        } else {
            let full: Vec<u32> = serde_json::from_value(reply["ok"]["token_ids"].clone())?;
            ensure!(
                full.len() == 16 && full[..15] == ids,
                "missing or conflicting final IDs"
            );
            ids = full;
        }
    }
    Ok(json!({"case":index,"length":prompt.len(),"ids":ids,"arrival_ns":arrivals}))
}

fn median(mut v: Vec<u64>) -> f64 {
    v.sort_unstable();
    (v[3] as f64 + v[4] as f64) / 2e6
}

pub(super) fn main() -> Result<()> {
    let [host, source, panel]: [PathBuf; 3] = env::args_os()
        .skip(2)
        .map(PathBuf::from)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected --native HOST CHECKPOINT SAMPLES.json"))?;
    let raw = fs::read(panel)?;
    let reference: Value = serde_json::from_slice(&raw)?;
    let frozen = reference["samples"].as_array().context("missing samples")?;
    ensure!(frozen.len() == 30, "expected 30 requests");
    let temp = tempfile::tempdir()?;
    let dir = temp.path().join("model");
    let imported = Command::new(&host)
        .arg("import")
        .arg(&source)
        .arg(&dir)
        .output()?;
    ensure!(
        imported.status.success(),
        "import failed: {}",
        String::from_utf8_lossy(&imported.stderr)
    );
    let package = dir.join("package");
    let manifest: Value = serde_json::from_slice(&fs::read(package.join("muxrt_model.json"))?)?;
    let model = manifest["model"].as_str().context("missing model")?;
    let hashes = reference["local_source_sha256"]
        .as_object()
        .context("missing source hashes")?;
    ensure!(
        hashes.contains_key("config.json") && hashes.contains_key("tokenizer.json"),
        "missing metadata"
    );
    verify(&source, "tokenizer.json", &hashes["tokenizer.json"])?;
    verify(&package, "config.json", &hashes["config.json"])?;
    let mut weights = 0;
    for file in manifest["files"].as_array().context("files")? {
        let name = file.as_str().context("filename")?;
        if name.ends_with(".safetensors") {
            verify(
                &package,
                name,
                hashes.get(name).context("unverified shard")?,
            )?;
            weights += 1;
        }
    }
    ensure!(
        weights > 0
            && weights
                == hashes
                    .keys()
                    .filter(|s| s.ends_with(".safetensors"))
                    .count(),
        "shard mismatch"
    );
    let mut child = Command::new(&host)
        .arg("run")
        .arg(dir.join("deploy.json"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut reader = BufReader::new(child.stdout.take().context("stdout")?);
    let mut writer = child.stdin.take().context("stdin")?;
    let result: Result<Vec<Value>> = frozen
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let tokens: Vec<u32> = serde_json::from_value(s["prompt"].clone())?;
            ensure!(
                tokens.len() == [16, 128, 512][i % 3]
                    && s["warmup"] == (i < 6)
                    && s["ids"].as_array().is_some_and(|a| a.len() == 16),
                "bad sample {i}"
            );
            generate(&mut reader, &mut writer, model, i, &tokens)
        })
        .collect();
    drop(writer);
    if result.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let samples = result?;
    ensure!(status.success(), "worker failed");
    let mut medians = json!({});
    for n in [16, 128, 512] {
        let mut first = vec![];
        let mut decode = vec![];
        for s in samples.iter().skip(6).filter(|s| s["length"] == n) {
            let t = &s["arrival_ns"];
            let start = t[0].as_u64().context("first")?;
            first.push(start);
            decode.push(t[15].as_u64().context("last")? - start);
        }
        ensure!(first.len() == 8, "missing bucket");
        medians[n.to_string()] = json!({"first_ms":median(first),"decode15_ms":median(decode)});
    }
    println!(
        "{}",
        json!({"reference_sha256":digest(&raw),"host_sha256":digest(&fs::read(host)?),
        "worker_sha256":digest(&fs::read(package.join("worker"))?),"protocol":"muxrt-run-serial-jsonl-v1",
        "medians":medians,"samples":samples})
    );
    Ok(())
}

// Keep the original chat delimiters and answer prefix across vocabulary changes.
pub(super) fn prepare_quality() -> Result<()> {
    use tokenizers::Tokenizer;
    let [old, new, source]: [PathBuf; 3] = env::args_os()
        .skip(2)
        .map(PathBuf::from)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| {
            anyhow::anyhow!("expected --prepare-quality OLD_TOKENIZER NEW_TOKENIZER PANEL")
        })?;
    let raw = fs::read(source)?;
    let mut panel: Value = serde_json::from_slice(&raw)?;
    let old = fs::read(old)?;
    let new = fs::read(new)?;
    ensure!(
        panel["tokenizer"] == digest(&old),
        "source tokenizer mismatch"
    );
    let error = |e: tokenizers::Error| anyhow::anyhow!("{e}");
    let from = Tokenizer::from_bytes(&old).map_err(error)?;
    let mut to = Tokenizer::from_bytes(&new).map_err(error)?;
    to.with_truncation(None).map_err(error)?;
    to.with_padding(None);
    let mut letters = BTreeMap::new();
    for (letter, id) in panel["letters"].as_object().context("missing labels")? {
        let original: u32 = serde_json::from_value(id.clone())?;
        ensure!(
            from.decode(&[original], false).map_err(error)? == *letter,
            "wrong label"
        );
        let encoded = to.encode(letter.as_str(), false).map_err(error)?;
        ensure!(
            encoded.len() == 1 && to.decode(encoded.get_ids(), false).map_err(error)? == *letter,
            "invalid label {letter}"
        );
        letters.insert(letter.clone(), encoded.get_ids()[0]);
    }
    let rows = panel["rows"].as_array_mut().context("missing questions")?;
    ensure!(!rows.is_empty(), "empty panel");
    for (i, row) in rows.iter_mut().enumerate() {
        let ids: Vec<u32> = serde_json::from_value(row["tokens"].clone())?;
        ensure!(
            !ids.is_empty() && ids.iter().all(|&id| from.id_to_token(id).is_some()),
            "unknown token at {i}"
        );
        let text = from.decode(&ids, false).map_err(error)?;
        let tokens = to.encode(text.as_str(), false).map_err(error)?;
        ensure!(
            to.decode(tokens.get_ids(), false).map_err(error)? == text,
            "changed text at {i}"
        );
        ensure!(
            letters.contains_key(row["answer"].as_str().context("missing answer")?),
            "invalid answer at {i}"
        );
        row["tokens"] = json!(tokens.get_ids());
    }
    panel["letters"] = json!(letters);
    panel["tokenizer"] = digest(&new).into();
    panel["source_sha256"] = digest(&raw).into();
    println!("{panel}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_replay_checks_all_streamed_tokens() {
        let mut stream = Vec::new();
        for i in 0..15 {
            writeln!(
                stream,
                "{}",
                json!({"id":"3","delta":{"index":i,"token_id":i}})
            )
            .unwrap();
        }
        let ids: Vec<_> = (0..16).collect();
        let last = json!({"id":"3","ok":{"token_ids":ids}});
        let mut full = stream.clone();
        writeln!(full, "{last}").unwrap();
        let mut sent = Vec::new();
        let result = generate(&mut &full[..], &mut sent, "model", 3, &[42]).unwrap();
        assert_eq!(result["ids"], json!(ids));
        assert_eq!(result["arrival_ns"].as_array().unwrap().len(), 16);
        assert_eq!(
            serde_json::from_slice::<Value>(&sent).unwrap()["input"]["stream"],
            true
        );
        for (case, mut bad) in [last.clone(), last.clone(), last].into_iter().enumerate() {
            match case {
                0 => bad["ok"]["token_ids"][12] = 999.into(),
                1 => bad["id"] = "4".into(),
                _ => bad["ok"]["token_ids"] = json!([1]),
            }
            let mut input = stream.clone();
            writeln!(input, "{bad}").unwrap();
            assert!(generate(&mut &input[..], &mut Vec::new(), "model", 3, &[42]).is_err());
        }
    }
}
