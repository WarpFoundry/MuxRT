use super::*;

pub(super) fn median(mut v: Vec<u64>) -> f64 {
    v.sort_unstable();
    (v[v.len() / 2] as f64 + v[(v.len() - 1) / 2] as f64) / 2.
}

fn windows(r: &Value) -> Result<[u64; 2]> {
    validate_scores(r)?;
    let t = r["arrival_ns"].as_array().context("missing arrivals")?;
    let ids = r["ids"].as_array().context("missing IDs")?;
    ensure!(
        t.len() == 16
            && ids.len() == 16
            && ids.iter().all(|x| x.as_u64().is_some_and(|v| v < 248320))
    );
    let mut prev = 0;
    for x in t {
        let ns = x.as_u64().context("bad timestamp")?;
        ensure!(ns > prev);
        prev = ns;
    }
    let first = t[0].as_u64().unwrap();
    Ok([first, prev - first])
}

pub(super) fn analyze(rows: &[Value], local: bool) -> Result<Value> {
    let rounds = rows.len() / 18;
    ensure!(
        (5..=8).contains(&rounds) && rows.len() == rounds * 18,
        "expected 5–8 complete rounds"
    );
    let panel = prompts()?;
    let mut values: [[[Vec<u64>; 2]; 2]; 3] = Default::default();
    let mut last = 0;
    let mut differences = vec![];
    for (round, pair) in rows.as_chunks::<18>().0.iter().enumerate() {
        for (order, arm) in pair.as_chunks::<9>().0.iter().enumerate() {
            let side = (round + order) % 2;
            let engine = ["muxrt", if local { "local-flare" } else { "flare" }][side];
            for (row, i) in arm.iter().zip(indices(round)) {
                ensure!(
                    row["engine"] == engine
                        && row["round"] == round
                        && row["sample"] == i
                        && row["warmup"] == (i < 6)
                        && row["prompt"] == panel[i],
                    "panel or order mismatch round {round} sample {i}"
                );
                let begin = row["begin_ns"].as_u64().context("missing start")?;
                let end = row["end_ns"].as_u64().context("missing end")?;
                let r = &row["result"];
                let [first, decode] = windows(r)?;
                if engine == "local-flare" {
                    validate_local_scores(r)?;
                }
                ensure!(
                    last <= begin && begin < end && end - begin >= first + decode,
                    "overlap or bad clock"
                );
                last = end;
                if i >= 6 {
                    let x = &mut values[i % 3][side];
                    x[0].push(first);
                    x[1].push(decode);
                    if order == 1 && r["ids"] != pair[6 + i % 3]["result"]["ids"] {
                        differences.push(i);
                    }
                }
            }
        }
    }
    let mut buckets = vec![];
    let mut ok = true;
    for (n, sides) in [16, 128, 512].into_iter().zip(values) {
        let mut bucket = json!({"prompt_tokens":n});
        let [mux, reference] = sides;
        for (key, (a, b)) in ["ttft", "decode_15"]
            .into_iter()
            .zip(mux.into_iter().zip(reference))
        {
            let (a, b) = (median(a), median(b));
            ok &= a <= b;
            bucket[key] =
                json!({"muxrt_ns":a,"flare_ns":b,"latency_ratio":a/b,"within_reference":a<=b});
            if key == "decode_15" {
                bucket[key]["throughput"] =
                    json!({"muxrt_tok_s":15e9/a,"flare_tok_s":15e9/b,"ratio":b/a});
            }
        }
        buckets.push(bucket);
    }
    let mut report = json!({"rounds":rounds,"client_windows_within_reference":ok,"buckets":buckets,"different_output_samples":differences,"device_prefill":"unverified","acceptance":"incomplete"});
    if local {
        report["reference"] = json!("local-flare");
    }
    Ok(report)
}

pub fn summarize(input: &str, local: bool) -> Result<()> {
    let rows = input
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<_>, _>>()?;
    println!("{}", serde_json::to_string_pretty(&analyze(&rows, local)?)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired() {
        let panel = prompts().unwrap();
        let mut rows = vec![];
        for round in 0..5 {
            for arm in 0..2 {
                let side = (round + arm) % 2;
                for i in indices(round) {
                    let start = 1000 * rows.len() + 1;
                    let dt = if i >= 6 && i % 3 == 2 && side == 0 {
                        2
                    } else {
                        1
                    };
                    rows.push(json!({"engine":(["muxrt","flare"][side]),"round":round,"sample":i,"warmup":i<6,"prompt":panel[i],"begin_ns":start,"end_ns":start+100,"result":{"ids":vec![1;16],"token_logprobs":vec![-0.5;16],"arrival_ns":(1..=16).map(|x|x*dt).collect::<Vec<_>>()}}));
                }
            }
        }
        let out = analyze(&rows, false).unwrap();
        assert!(analyze(&rows, true).is_err());
        let mut local = rows.clone();
        for row in &mut local {
            if row["engine"] == "flare" {
                row["engine"] = json!("local-flare");
                row["result"]["top_logprobs"] = json!(vec![
                    json!({"token_id:1":-0.5,"token_id:2":-0.5,"token_id:3":-1,"token_id:4":-2,"token_id:5":-3});
                    16
                ]);
            }
        }
        assert!(analyze(&local, false).is_err());
        let report = analyze(&local, true).unwrap();
        assert_eq!(report["reference"], "local-flare");
        assert_eq!(report["acceptance"], "incomplete");
        local[9]["result"]["top_logprobs"][0]["token_id:2"] = json!(-0.25);
        assert!(analyze(&local, true).is_err());
        local[9]["result"]["top_logprobs"][0]["token_id:2"] = json!(-0.5);
        local[9]["engine"] = json!("flare");
        assert!(analyze(&local, true).is_err());
        assert_eq!(out["client_windows_within_reference"], false);
        assert_eq!(out["buckets"][2]["decode_15"]["throughput"]["ratio"], 0.5);
        assert_eq!(out["buckets"][0]["ttft"]["within_reference"], true);
        assert!(analyze(&rows[..89], false).is_err());
        rows.swap(18, 27);
        assert!(analyze(&rows, false).is_err());
        rows.swap(18, 27);
        rows[6]["prompt"][0] = json!(123456);
        assert!(analyze(&rows, false).is_err());
    }
}
