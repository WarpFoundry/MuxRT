use anyhow::{ensure, Context, Result};
use reqwest::blocking::Client;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
mod device;
mod report;
mod scope;

fn prompts() -> Result<Vec<Value>> {
    let raw =
        include_bytes!("../../../../evidence/graph-checkpoint/hyperflare-baseline/samples.json");
    ensure!(
        format!("{:x}", Sha256::digest(raw))
            == "26f97780ddadc6a4ad9678dfcce80284bcb29f97d53d50f2fc792b45fe0a4af6",
        "panel changed"
    );
    let v: Value = serde_json::from_slice(raw)?;
    Ok(v["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["prompt"].clone())
        .collect())
}
fn indices(round: usize) -> impl Iterator<Item = usize> {
    let start = 6 + round * 3;
    (0..6).chain(start..start + 3)
}
fn now() -> Result<u128> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos())
}

fn mux(reader: &mut impl BufRead, id: &str, n: usize, start: u64) -> Result<Value> {
    let mut arrivals = vec![];
    let mut ids = vec![];
    for i in 0..16 {
        let mut line = String::new();
        ensure!(reader.read_line(&mut line)? > 0, "short MuxRT stream");
        let t = device::clock_ns()?
            .checked_sub(start)
            .context("clock reversed")?;
        let v: Value = serde_json::from_str(&line)?;
        ensure!(
            v["id"] == id && v["error"].is_null(),
            "unexpected reply {v}"
        );
        arrivals.push(t);
        if i < 15 {
            ensure!(v["delta"]["index"] == i, "invalid delta");
            ids.push(v["delta"]["token_id"].as_u64().context("no id")?);
            continue;
        }
        let all = v["ok"]["token_ids"].as_array().context("no completion")?;
        ensure!(
            all.len() == 16
                && all[..15] == ids
                && all.iter().all(|x| x.as_u64().is_some_and(|k| k < 248320)),
            "invalid completion"
        );
        let trace = v["trace"].as_array().context("missing trace")?;
        let mut cached = 0;
        let mut decode = 0;
        let mut device = [0u64; 2];
        for step in trace {
            let r = &step["resources"];
            let count = r["cached_tokens"].as_u64().context("missing position")? as usize;
            let phase = usize::from(cached >= n);
            if phase == 0 {
                ensure!(
                    step["phase"] == "prefill" && count > cached && count <= n,
                    "invalid prefill"
                );
            } else {
                ensure!(
                    step["phase"] == "decode" && count == cached + 1,
                    "invalid decode"
                );
                decode += 1;
            }
            cached = count;
            let timing = &r["generation_timing"];
            ensure!(
                step["batch_width"] == 1
                    && timing["width"] == 1
                    && timing["steps"].as_array().is_some_and(|s| s.len() == 1),
                "unexpected width"
            );
            let ns = timing["steps"][0]["device_stream_ns"]
                .as_u64()
                .context("missing CUDA event")?;
            ensure!(ns > 0);
            device[phase] += ns;
        }
        ensure!(decode == 15 && cached == n + 15, "wrong decode length");
        return Ok(
            json!({"start_mono_ns":start,"ids":all,"token_logprobs":v["ok"]["token_logprobs"],"arrival_ns":arrivals,"device_prefill_ns":device[0],"device_decode_ns":device[1],"trace":trace}),
        );
    }
    unreachable!()
}

fn greedy_maximum(top: &Value, key: &str, score: f64, expected: usize) -> bool {
    top.as_object().is_some_and(|entries| {
        entries.len() == expected && entries.get(key).and_then(Value::as_f64) == Some(score)
            && entries.iter().all(|(token, value)| {
                token.strip_prefix("token_id:").and_then(|s| s.parse::<u32>().ok())
                    .is_some_and(|v| v < 248320 && token == &format!("token_id:{v}"))
                    && value.as_f64().is_some_and(|v| v.is_finite() && v <= score)
            })
    })
}

fn validate_local_scores(r: &Value) -> Result<()> {
    validate_scores(r)?;
    let tops = r["top_logprobs"].as_array().context("no local candidates")?;
    ensure!(tops.len() == 16);
    for (i, top) in tops.iter().enumerate() {
        let id = r["ids"][i].as_u64().context("missing ID")?;
        let score = r["token_logprobs"][i].as_f64().context("missing score")?;
        ensure!(greedy_maximum(top, &format!("token_id:{id}"), score, 5),
            "invalid local maximum at step {i}");
    }
    Ok(())
}

fn flare(reader: impl BufRead, n: usize, start: u64, profile: &str) -> Result<Value> {
    let mut candidates = vec![];
    let mut arrivals = vec![];
    let mut ids = vec![];
    let mut usage = Value::Null;
    let mut scores = vec![];
    let mut timings = Value::Null;
    let mut done = false;
    for line in reader.lines() {
        let line = line?;
        let t = device::clock_ns()?
            .checked_sub(start)
            .context("clock reversed")?;
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        ensure!(!done, "data after DONE");
        let s = line.strip_prefix("data:").context("invalid SSE")?.trim();
        if s == "[DONE]" {
            done = true;
            continue;
        }
        let event: Value = serde_json::from_str(s)?;
        ensure!(
            event["error"].is_null() && usage.is_null(),
            "bad stream {event}"
        );
        let choices = event["choices"].as_array().context("missing choices")?;
        ensure!(choices.len() <= 1);
        if let Some(c) = choices.first() {
            ensure!(c["index"] == 0);
            if !c["logprobs"].is_null() {
                let lp = &c["logprobs"];
                let keys = lp["tokens"].as_array().context("no tokens")?;
                ensure!(keys.len() == 1 && ids.len() < 16);
                let key = keys[0].as_str().context("missing key")?;
                let id: u32 = key
                    .strip_prefix("token_id:")
                    .context("expected token ID")?
                    .parse()?;
                let score = lp["token_logprobs"][0].as_f64().context("missing score")?;
                ensure!(id < 248320 && score.is_finite() && score <= 0., "invalid ID or log probability");
                if profile != "probe-flare" {
                    let top = &lp["top_logprobs"][0];
                    let expected = if profile == "local-flare" { 5 } else { 1 };
                    ensure!(greedy_maximum(top, key, score, expected),
                        "emitted ID missing from candidates or below maximum at step {}", ids.len());
                    if expected == 5 { candidates.push(top.clone()); }
                }
                ids.push(id);
                scores.push(score);
                arrivals.push(t);
            }
        }
        if !event["usage"].is_null() {
            usage = event["usage"].clone();
            timings = event["timings"].clone();
            ensure!(
                ids.len() == 16 && usage["prompt_tokens"] == n && usage["completion_tokens"] == 16
            );
            ensure!(
                timings["prompt_n"] == n && timings["cache_n"] == 0 && timings["predicted_n"] == 16
            );
            ensure!(profile == "probe-flare" || timings.get("draft_n").is_none_or(|v| v == 0));
            for k in ["prompt_ms", "predicted_ms"] {
                ensure!(timings[k].as_f64().is_some_and(|v| v > 0.));
            }
        }
    }
    ensure!(done && !usage.is_null(), "incomplete SSE");
    let mut result = json!({"start_mono_ns":start,"ids":ids,"token_logprobs":scores,"arrival_ns":arrivals,"usage":usage,"timings":timings});
    if profile == "local-flare" { result["top_logprobs"] = Value::Array(candidates); }
    Ok(result)
}

fn validate_scores(r: &Value) -> Result<()> {
    let scores = r["token_logprobs"]
        .as_array()
        .context("missing greedy scores")?;
    ensure!(
        scores.len() == 16 && scores.iter().all(|s| s.as_f64().is_some_and(|x| x <= 0.0)),
        "invalid greedy scores"
    );
    Ok(())
}

fn capture(
    output: &mut impl Write,
    engine: &str,
    round: usize,
    mut run: impl FnMut(&Value, String) -> Result<Value>,
) -> Result<()> {
    ensure!(round < 8);
    let panel = prompts()?;
    let scope = if engine == "probe-muxrt"
        && std::env::var_os("MUXRT_PROBE_SCOPE").as_deref() == Some(std::ffi::OsStr::new("1"))
    {
        Some(scope::Scope::open()?)
    } else {
        None
    };
    for i in indices(round) {
        let prompt = &panel[i];
        let before = scope.as_ref().map(scope::Scope::read).transpose()?;
        let begin = now()?;
        let result = run(prompt, i.to_string()).with_context(|| format!("{engine} sample {i}"))?;
        validate_scores(&result)?;
        let end = now()?;
        let after = scope.as_ref().map(scope::Scope::read).transpose()?;
        let mut row = json!({"engine":engine,"round":round,"sample":i,"warmup":i<6,"prompt":prompt,"begin_ns":begin,"end_ns":end,"result":result});
        if let Some(before) = before {
            row["scope"] = json!({"before":before,"after":after});
        }
        writeln!(output, "{}", row)?;
    }
    Ok(())
}

// Keep the quality and timing gates identical. jq runs outside all measured
// windows, only for strict reference runs. Embed the policy for installed CLIs.
fn validate_reference(models: &Value, metrics: &str, profile: &str) -> Result<Value> {
    let mut child = Command::new("jq")
        .args(["-ecS", "--arg", "profile", profile, include_str!("../../questions/reference.jq")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("strict Flare checks require jq")?;
    let input = json!({"model":"reference","models":models,"metrics":metrics});
    let sent = serde_json::to_writer(child.stdin.take().unwrap(), &input);
    let output = child.wait_with_output()?;
    ensure!(
        output.status.success(),
        "reference rejected: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    sent?;
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn snapshot(client: &Client, base: &str, profile: &str) -> Result<Value> {
    let get = |path: &str| client.get(format!("{base}/{path}")).send()?.error_for_status();
    validate_reference(&get("v1/models")?.json()?, &get("metrics")?.text()?, profile)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice(){
 [mode,path] if mode=="device-report" || mode=="local-device-report"=>device::paired(path,mode=="local-device-report"),
 [mode,path,trace,bytes] if mode=="device" || mode=="device-legacy"=>device::inspect(path,trace,bytes.parse()?,mode=="device-legacy"),
 [mode,path] if mode=="report" || mode=="local-report"=>report::summarize(&fs::read_to_string(path)?,mode=="local-report"),
 [mode,path] if mode=="check-trace"=>{
 let mut reader=BufReader::new(fs::File::open(path)?);
 for (i,n) in [16,128,512].into_iter().enumerate(){
 let v=mux(&mut reader,&i.to_string(),n,device::clock_ns()?)?;
 println!("diagnostic {n} device_prefill_ns={} device_decode_ns={}",v["device_prefill_ns"],v["device_decode_ns"]);
 }
 ensure!(reader.fill_buf()?.is_empty());
 Ok(())
 }
 [engine,round,host,dep] if engine=="muxrt" || engine=="probe-muxrt"=>{
 let round:usize=round.parse()?;
 let rounds=if engine=="probe-muxrt" {ensure!((1..=8).contains(&round));0..round}
     else {ensure!(round<8);round..round+1};
 let name:Value=serde_json::from_slice(&fs::read(format!("{dep}/package/muxrt_model.json"))?)?;
 let mut child=Command::new(host).args(["run",&format!("{dep}/deploy.json")])
 .env("MUXRT_MEASURE_WORKER_STEPS","1").env("MUXRT_LOCAL_STORAGE","reference")
 .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
 let mut writer=child.stdin.take().unwrap();
 let mut reader=BufReader::new(child.stdout.take().unwrap());
 let result=rounds.into_iter().try_for_each(|r|capture(&mut std::io::stdout(),engine,r,|p,id|{
 let body=json!({"id":id,"task":"generate","model":name["model"],"trace":true,"input":{"input_ids":p,"max_new_tokens":16,"return_logprobs":true,"stream":true,"temperature":0,"top_k":1}}).to_string();
 let start=device::clock_ns()?;
 writeln!(writer,"{body}")?;
 writer.flush()?;
 mux(&mut reader,&id,p.as_array().unwrap().len(),start)
 }));
 drop(writer);
 drop(reader);
 let status=child.wait()?;
 result?;
 ensure!(status.success(),"host failed {status}");
 Ok(())
 }
 [engine,round,port] if matches!(engine.as_str(),"flare"|"probe-flare"|"local-flare")=>{
 let diagnostic=engine=="probe-flare";
 let client=Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).timeout(Duration::from_secs(600)).build()?;
 let url=format!("http://127.0.0.1:{}/v1/completions",port.parse::<u16>()?);
 let base=url.trim_end_matches("/v1/completions");
 let before=if diagnostic {None} else {Some(snapshot(&client,base,engine)?)};
 let mut pending=Vec::new();
 capture(&mut pending,engine,round.parse()?,|p,_|{
 let mut body=json!({"model":"reference","prompt":p,"temperature":1,"top_k":1,"top_p":1,"max_tokens":16,"ignore_eos":true,"stream":true,"logprobs":1,"return_tokens_as_token_ids":true,"stream_options":{"include_usage":true}});
 if engine=="local-flare" { body["logprobs"]=json!(5); }
 if diagnostic {
     body["temperature"]=json!(0.7);
     body["top_k"]=json!(20);
     body["top_p"]=json!(0.95);
     body["seed"]=json!(0);
 }
 let req=client.post(&url).json(&body).build()?;
 let start=device::clock_ns()?;
 let resp=client.execute(req)?.error_for_status()?;
 flare(BufReader::new(resp),p.as_array().unwrap().len(),start,engine)
 })?;
 if let Some(before)=before {
     let after=snapshot(&client,base,engine)?;
     ensure!(before==after,"reference profile or sampling counters changed");
     eprintln!("{after}");
 }
 std::io::stdout().write_all(&pending)?;
 Ok(())
 }
 _=>anyhow::bail!("muxrt ROUND HOST DEPLOY_DIR | probe-muxrt COUNT HOST DEPLOY_DIR | local-flare ROUND PORT | local-report RUN.jsonl | local-device-report PAIRS.tsv | flare ROUND PORT | probe-flare ROUND PORT | device ARM.jsonl WORKER.tsv OUTPUT_BYTES | device-report PAIRS.tsv | report RUN.jsonl | check-trace TRACE.jsonl"),
 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_clamped_or_drafting_service() {
        let profile: Value = serde_json::from_str(include_str!(
            "../../../../evidence/graph-checkpoint/qwen4-fp4-local/flare-local/service.json"
        )).unwrap();
        let metrics = include_str!(
            "../../../../evidence/graph-checkpoint/qwen4-fp4-local/flare-local/metrics.txt"
        );
        let mut models = json!({"data":[profile]});
        let off = metrics.replace("draft_tokens 1", "draft_tokens 0");
        assert!(validate_reference(&models, &off, "flare").is_err());
        let f = &mut models["data"][0]["flare"];
        f["sampling_defaults"]["top_k"] = json!(1);
        f["sampling_ranges"]["temperature"]["max"] = json!(0.9);
        f["sampling_ranges"]["top_p"]["max"] = json!(1);
        assert!(validate_reference(&models, &off, "flare").is_err());
        models["data"][0]["flare"]["sampling_ranges"]["temperature"]["max"] = json!(1);
        let baseline = validate_reference(&models, &off, "flare").unwrap();
        assert!(validate_reference(&models, &off, "local-flare").is_err());
        let mut local = models.clone();
        local["data"][0]["root"] = json!("Qwen4-35B-A3B-FP4-Local");
        local["data"][0]["max_model_len"] = json!(2048);
        assert!(validate_reference(&local, &off, "local-flare").is_ok());
        assert!(validate_reference(&local, &off, "flare").is_err());
        assert!(validate_reference(&local, metrics, "local-flare").is_err());
        local["data"][0]["max_model_len"] = json!(4096);
        assert!(validate_reference(&local, &off, "local-flare").is_err());
        for bad in [metrics, "", &off.replacen(" 11", " nan", 1),
                    &format!("{off}\n{}", off.lines().next().unwrap()),
                    &off.lines().skip(1).collect::<Vec<_>>().join("\n")] {
            assert!(validate_reference(&models, bad, "flare").is_err());
        }
        for count in [" 12", " 0"] {
            let changed = off.replacen(" 11", count, 1);
            assert_ne!(baseline, validate_reference(&models, &changed, "flare").unwrap());
        }
        models["data"][0]["flare"]["sampling_defaults"]["repetition_penalty"] = json!(1.2);
        assert!(validate_reference(&models, &off, "flare").is_err());
    }
    #[test]
    fn stream_accounting() {
        let token = json!({"choices":[{"index":0,"logprobs":{"tokens":["token_id:32"],"token_logprobs":[-0.5],"top_logprobs":[{"token_id:32":-0.5}]}}]});
        let usage = json!({"choices":[],"usage":{"prompt_tokens":16,"completion_tokens":16},"timings":{"prompt_n":16,"cache_n":0,"predicted_n":16,"predicted_ms":1,"prompt_ms":4}});
        let raw = format!(
            "{}data: {usage}\n\ndata: [DONE]\n\n",
            format!("data: {token}\n\n").repeat(16)
        );
        let parse = |s: &str| flare(s.as_bytes(), 16, device::clock_ns()?,"flare");
        assert_eq!(parse(&raw).unwrap()["ids"], json!(vec![32; 16]));
        let tied = raw.replace(r#"{"token_id:32":-0.5}"#,
            r#"{"token_id:31":-0.5,"token_id:32":-0.5,"token_id:2":-1,"token_id:3":-2,"token_id:4":-3}"#);
        let local = |s: &str| flare(s.as_bytes(), 16, device::clock_ns()?, "local-flare");
        let result = local(&tied).unwrap();
        validate_local_scores(&result).unwrap();
        assert_eq!(result["ids"][0], 32);
        assert!(parse(&tied).is_err());
        for bad in [
            tied.replace("31\":-0.5", "31\":-0.25"),
            tied.replace("32\":-0.5", "33\":-0.5"),
            tied.replace("31\":-0.5", "248320\":-0.5"),
            tied.replace("31\":-0.5", "31\":null"),
        ] {
            assert!(local(&bad).is_err());
        }
        let mut parsed = parse(&raw).unwrap();
        validate_scores(&parsed).unwrap();
        parsed["token_logprobs"][1] = json!(0.1);
        assert!(validate_scores(&parsed).is_err());
        parsed["token_logprobs"] = Value::Null;
        assert!(validate_scores(&parsed).is_err());
        for (before, after) in [
            ("cache_n\":0", "cache_n\":1"),
            ("cache_n\":0", "cache_n\":0,\"draft_n\":1"),
            ("token_id:32", "x"),
            ("[DONE]", ""),
            ("completion_tokens\":16", "completion_tokens\":15"),
        ] {
            assert!(parse(&raw.replace(before, after)).is_err());
        }
    }
}
