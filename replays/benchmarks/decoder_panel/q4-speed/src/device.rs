use super::*;

// Fixed deployment and scored requests only. Require the predicted D2H
// pattern to actually occur before using it for a timing diagnostic.
const LOGITS: u64 = 248320 * 4;
const PARTIALS: u64 = 256 * 16;
const COMPLETION: u64 = 4 * 24 * 8;
const SCORES: u64 = 4 * 8 * (2 + 2 * 20) * 4;
// GB206 has a single request and token slot. CUPTI coalesces the
// 17 completion fields and six readiness timestamps into one record.
const LOCAL_COMPLETION: u64 = (17 + 6) * 8;
const LOCAL_SCORES: u64 = (2 + 2 * 20) * 4;

// Use exactly the clock registered by native_stock/kernel_trace.cpp.
pub fn clock_ns() -> Result<u64> {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: t is valid, writable and has the platform timespec layout.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64)
}

// Keep only timestamps and transfer sizes. CUPTI buffers can arrive out of order.
#[derive(Clone, Copy, Debug)]
struct Event {
    start: u64,
    end: u64,
    dtoh: Option<u64>,
    htod: Option<u64>,
    kernel: bool,
}

fn event(line: &str) -> Result<Event> {
    let mut fields = line.splitn(5, '\t');
    let mut number =
        || -> Result<u64> { Ok(fields.next().context("short CUPTI record")?.parse()?) };
    let (start, end, size, kind) = (number()?, number()?, number()?, number()?);
    let name = fields.next().context("no kernel name")?;
    ensure!(
        start > 0 && start <= end && !name.is_empty(),
        "invalid CUDA timestamp or name"
    );
    Ok(Event {
        start,
        end,
        dtoh: (name == "@copy" && kind == 2).then_some(size),
        htod: (name == "@copy" && kind == 1).then_some(size),
        kernel: !name.starts_with('@'),
    })
}

fn summarize(
    events: &mut [Event],
    arrivals: &[u64],
    output_bytes: u64,
    chunks: usize,
) -> Result<Value> {
    events.sort_unstable_by_key(|e| e.start);
    let first = events.first().context("no device activity")?.start;
    let markers: Vec<_> = events
        .iter()
        .filter(|e| e.dtoh == Some(output_bytes))
        .collect();
    ensure!(
        chunks > 0 && markers.len() == chunks + 15,
        "got {} D2H markers, expected {}",
        markers.len(),
        chunks + 15
    );
    let mut completions = markers[chunks - 1..].to_vec();
    let mut fallbacks = 0;
    if output_bytes == LOGITS {
        ensure!(
            !events.iter().any(|e| e.dtoh == Some(PARTIALS)),
            "unexpected compact selector"
        );
    }
    if output_bytes == PARTIALS {
        ensure!(chunks == 1, "compact selection requires a final readout");
        // A rounding-sensitive score may need one additional full readout.
        // The later copy must count towards the device span for that token.
        for e in events.iter().filter(|e| e.dtoh == Some(LOGITS)) {
            let i = arrivals.partition_point(|&t| t < e.end);
            ensure!(
                i < completions.len()
                    && completions[i].dtoh == Some(PARTIALS)
                    && completions[i].end <= e.start
                    && (i == 0 || completions[i].start > arrivals[i - 1]),
                "missing or duplicate compact selection before fallback"
            );
            completions[i] = e;
            fallbacks += 1;
        }
    }
    if output_bytes == SCORES || output_bytes == LOCAL_SCORES {
        let completion = if output_bytes == LOCAL_SCORES {
            LOCAL_COMPLETION
        } else {
            COMPLETION
        };
        let records: Vec<_> = events
            .iter()
            .filter(|e| e.dtoh == Some(completion))
            .collect();
        ensure!(
            records.len() == 16 && chunks == 1,
            "missing or ambiguous Flare completion records"
        );
        for (i, (record, score)) in records.iter().zip(&completions).enumerate() {
            ensure!(
                record.end <= score.start && (i == 0 || record.start > arrivals[i - 1]),
                "completion and score are not in the same token interval {i}"
            );
        }
    }
    for (i, marker) in completions.iter().enumerate() {
        ensure!(
            marker.end <= arrivals[i] && (i == 0 || marker.start > arrivals[i - 1]),
            "output marker outside token interval {i}"
        );
    }
    let finish = completions[0].end;
    let mut busy = 0;
    let mut cursor = first;
    let mut kernels = 0;
    let mut kernel_ns = 0u64;
    let mut uploads = 0u64;
    let mut upload_bytes = 0u64;
    let mut upload_ns = 0u64;
    let mut downloads = 0u64;
    let mut download_bytes = 0u64;
    let mut download_ns = 0u64;
    let mut trailing = 0;
    for e in events.iter() {
        if e.start >= finish {
            if e.start < arrivals[0] {
                trailing += 1;
            }
            continue;
        }
        ensure!(e.end <= finish, "activity straddles prefill output");
        kernels += usize::from(e.kernel);
        // Durations per activity type are sums. Overlapping work contributes
        // to each category but only once to the busy interval union.
        if e.kernel {
            kernel_ns += e.end - e.start;
        }
        if let Some(bytes) = e.htod {
            uploads += 1;
            upload_bytes += bytes;
            upload_ns += e.end - e.start;
        }
        if let Some(bytes) = e.dtoh {
            downloads += 1;
            download_bytes += bytes;
            download_ns += e.end - e.start;
        }
        busy += e.end.saturating_sub(cursor.max(e.start));
        cursor = cursor.max(e.end);
    }
    ensure!(
        kernels > 0 && busy > 0 && cursor == finish,
        "missing prefill activity"
    );
    let span = finish - first;
    let mut result = json!({"first_activity_ns":first,"first_output_ns":finish,"span_ns":span,"busy_ns":busy,
 "idle_ns":span-busy,"kernels":kernels,"activities_after_output_before_receipt":trailing,
 "kernel_sum_ns":kernel_ns,
 "h2d":{"count":uploads,"bytes":upload_bytes,"sum_ns":upload_ns},
 "d2h":{"count":downloads,"bytes":download_bytes,"sum_ns":download_ns},
 "decode_span_ns":completions[15].end-finish,"output_copy_bytes":output_bytes});
    if output_bytes == PARTIALS {
        result["full_score_fallbacks"] = json!(fallbacks);
    }
    Ok(result)
}

fn measure(
    rows: &[Value],
    trace: &str,
    requested: Option<u64>,
    legacy: bool,
) -> Result<Vec<Value>> {
    ensure!(rows.len() == 9, "expected one complete arm");
    let round = rows[0]["round"].as_u64().context("missing round")? as usize;
    let engine = rows[0]["engine"].as_str().context("no engine")?;
    ensure!(round < 8 && matches!(engine, "muxrt" | "flare" | "local-flare"));
    let panel = prompts()?;
    let mut windows = vec![];
    let mut last = 0;
    for (row, i) in rows.iter().zip(indices(round)) {
        ensure!(
            row["engine"] == engine
                && row["round"] == round
                && row["sample"] == i
                && row["warmup"] == (i < 6)
                && row["prompt"] == panel[i]
        );
        let r = &row["result"];
        validate_scores(r)?;
        if engine == "local-flare" {
            validate_local_scores(r)?;
        }
        let start = r["start_mono_ns"].as_u64().context("no monotonic origin")?;
        ensure!(last < start, "overlapping requests");
        let mut arrivals = vec![];
        for t in r["arrival_ns"].as_array().context("no arrivals")? {
            let end = start
                .checked_add(t.as_u64().context("bad arrival")?)
                .context("overflow")?;
            ensure!(end > last && end > start);
            arrivals.push(end);
            last = end;
        }
        ensure!(arrivals.len() == 16);
        if i >= 6 {
            windows.push((start, arrivals, i, Vec::new()));
        }
    }
    for line in BufReader::new(fs::File::open(trace)?).lines() {
        let e = event(&line?)?;
        for (start, arrivals, _, events) in &mut windows {
            if e.start <= arrivals[15] && e.end >= *start {
                ensure!(
                    e.start >= *start && e.end <= arrivals[15],
                    "activity crosses request boundary"
                );
                events.push(e);
                break;
            }
        }
    }
    let output_bytes = requested.unwrap_or_else(|| {
        if engine == "local-flare" {
            LOCAL_SCORES
        } else if engine == "flare" {
            SCORES
        } else if windows
            .iter()
            .any(|(_, _, _, events)| events.iter().any(|e| e.dtoh == Some(PARTIALS)))
        {
            PARTIALS
        } else {
            LOGITS
        }
    });
    ensure!(
        if engine == "muxrt" {
            output_bytes == LOGITS || (!legacy && output_bytes == PARTIALS)
        } else {
            output_bytes
                == if engine == "local-flare" {
                    LOCAL_SCORES
                } else {
                    SCORES
                }
        },
        "unexpected output transfer size for {engine}"
    );
    let mut output = vec![];
    for (_, arrivals, i, mut events) in windows {
        let chunks = if engine == "muxrt" {
            let steps = rows[6 + i % 3]["result"]["trace"]
                .as_array()
                .context("missing trace")?;
            let count = steps.iter().filter(|s| s["phase"] == "prefill").count();
            ensure!(count > 0, "missing prefill grants");
            if legacy {
                count
            } else {
                1
            }
        } else {
            1
        };
        let v = summarize(&mut events, &arrivals, output_bytes, chunks)
            .with_context(|| format!("{engine} sample {i}"))?;
        output.push(json!({"engine":engine,"round":round,"sample":i,"prompt_tokens":panel[i].as_array().unwrap().len(),"device":v,"diagnostic":true}));
    }
    Ok(output)
}

fn read_arm(path: &str) -> Result<Vec<Value>> {
    Ok(fs::read_to_string(path)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<Value>, _>>()?)
}

pub fn inspect(path: &str, trace: &str, output_bytes: u64, legacy: bool) -> Result<()> {
    println!(
        "{}",
        serde_json::to_string(&measure(
            &read_arm(path)?,
            trace,
            Some(output_bytes),
            legacy
        )?)?
    );
    Ok(())
}

pub fn paired(path: &str, local: bool) -> Result<()> {
    let mut arms = vec![];
    let mut samples = vec![];
    let mut previous_end = 0;
    for spec in fs::read_to_string(path)?.lines() {
        let (arm, trace) = spec
            .split_once('\t')
            .context("expected arm and trace paths separated by a tab")?;
        let rows = read_arm(arm)?;
        ensure!(rows.len() == 9);
        let first = rows[0]["result"]["start_mono_ns"]
            .as_u64()
            .context("missing arm origin")?;
        ensure!(first > previous_end, "overlapping arms on monotonic clock");
        let end = &rows[8]["result"];
        previous_end = end["start_mono_ns"]
            .as_u64()
            .context("missing final start")?
            .checked_add(
                end["arrival_ns"][15]
                    .as_u64()
                    .context("missing last arrival")?,
            )
            .context("arm end overflow")?;
        samples
            .extend(measure(&rows, trace, None, false).with_context(|| format!("reading {arm}"))?);
        arms.extend(rows);
    }
    // Validate warmups, exact prompts, number of rounds and chronological arm order.
    let paired = report::analyze(&arms, local)?;
    let mut readouts = samples
        .iter()
        .filter(|s| s["engine"] == "muxrt")
        .map(|s| &s["device"]["output_copy_bytes"]);
    let first = readouts.next().context("missing MuxRT samples")?;
    ensure!(
        readouts.all(|bytes| bytes == first),
        "mixed MuxRT readout modes"
    );
    let result = aggregate(&samples)?;
    let mut summary = json!({
        "rounds":paired["rounds"],"different_output_samples":paired["different_output_samples"],
        "device_prefill":result,"samples":samples,"diagnostic":true,"acceptance":"incomplete"
    });
    if local {
        summary["reference"] = json!("local-flare");
    }
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn aggregate(samples: &[Value]) -> Result<Value> {
    let rounds = samples.len() / 6;
    ensure!((5..=8).contains(&rounds) && rounds * 6 == samples.len());
    let mut buckets = vec![];
    let mut ok = true;
    for n in [16, 128, 512] {
        let mut spans: [Vec<u64>; 2] = Default::default();
        for sample in samples.iter().filter(|s| s["prompt_tokens"] == n) {
            let side = match sample["engine"].as_str() {
                Some("muxrt") => 0,
                Some("flare" | "local-flare") => 1,
                _ => anyhow::bail!("unknown device engine"),
            };
            let span = sample["device"]["span_ns"]
                .as_u64()
                .context("missing span")?;
            ensure!(span > 0);
            spans[side].push(span);
        }
        ensure!(spans.iter().all(|v| v.len() == rounds));
        let [a, b] = spans.map(report::median);
        ok &= a <= b;
        buckets.push(json!({"prompt_tokens":n,"muxrt_ns":a,"flare_ns":b,
            "latency_ratio":a/b,"within_reference":a<=b,
            "throughput":{"muxrt_tok_s":n as f64*1e9/a,"flare_tok_s":n as f64*1e9/b,"ratio":b/a}}));
    }
    Ok(json!({"buckets":buckets,"all_lengths_within_reference":ok}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_fallback_extends_device_time() {
        let mut events = vec![event("1\t2\t1\t32\tcompute").unwrap()];
        let mut times = vec![];
        for i in 0..16 {
            let t = 10 * i;
            events.push(event(&format!("{}\t{}\t4096\t2\t@copy", t + 3, t + 4)).unwrap());
            times.push(t + 9);
        }
        events.push(event("5\t7\t993280\t2\t@copy").unwrap());
        events.push(event("155\t158\t993280\t2\t@copy").unwrap());
        let report = summarize(&mut events, &times, PARTIALS, 1).unwrap();
        assert_eq!(report["span_ns"], 6);
        assert_eq!(report["decode_span_ns"], 151);
        assert_eq!(report["full_score_fallbacks"], 2);
        events.push(event("7\t8\t993280\t2\t@copy").unwrap());
        assert!(summarize(&mut events, &times, PARTIALS, 1).is_err());
        events.remove(1);
        assert!(summarize(&mut events, &times, PARTIALS, 1).is_err());
    }
    #[test]
    fn scored_copies_are_paired() {
        let mut events = vec![event("1\t2\t1\t32\tcompute").unwrap()];
        let mut times = vec![];
        for i in 0..16 {
            let t = 3 + i * 10;
            events.push(event(&format!("{t}\t{}\t768\t2\t@copy", t + 1)).unwrap());
            events.push(event(&format!("{}\t{}\t5376\t2\t@copy", t + 2, t + 3)).unwrap());
            times.push(t + 4);
        }
        events.reverse();
        assert_eq!(
            summarize(&mut events, &times, SCORES, 1).unwrap()["span_ns"],
            5
        );
        events[1].end = 6;
        assert!(summarize(&mut events, &times, SCORES, 1).is_err());
        events.remove(1);
        assert!(summarize(&mut events, &times, SCORES, 1).is_err());
    }
    #[test]
    fn one_slow_length_fails() {
        let mut rows = vec![];
        for _ in 0..5 {
            for n in [16, 128, 512] {
                for engine in ["flare", "muxrt"] {
                    let span = if n == 128 && engine == "muxrt" {
                        20
                    } else {
                        10
                    };
                    rows.push(json!({"engine":engine,"prompt_tokens":n,"device":{"span_ns":span}}));
                }
            }
        }
        let result = aggregate(&rows).unwrap();
        assert_eq!(result["all_lengths_within_reference"], false);
        assert_eq!(result["buckets"][1]["throughput"]["ratio"], 0.5);
        rows.pop();
        assert!(aggregate(&rows).is_err());
    }
    #[test]
    fn chunked_prefill() {
        let mut events = vec![
            event("101\t104\t9\t2\t@copy").unwrap(),
            event("101\t103\t12\t1\t@copy").unwrap(),
            event("100\t103\t1\t32\tprojection").unwrap(),
            event("105\t106\t1\t32\thead").unwrap(),
        ];
        let mut times = vec![];
        for i in 0..16 {
            let t = 107 + i * 10;
            events.push(event(&format!("{t}\t{}\t9\t2\t@copy", t + 1)).unwrap());
            times.push(t + 2);
        }
        events.push(event("108\t110\t1\t32\tdecode").unwrap());
        let v = summarize(&mut events, &times, 9, 2).unwrap();
        assert_eq!(v["span_ns"], 8);
        assert_eq!(v["busy_ns"], 6);
        assert_eq!(v["kernel_sum_ns"], 4);
        assert_eq!(v["h2d"], json!({"count":1,"bytes":12,"sum_ns":2}));
        assert_eq!(v["d2h"], json!({"count":2,"bytes":18,"sum_ns":4}));
        assert_eq!(v["activities_after_output_before_receipt"], 1);
        assert_eq!(v["decode_span_ns"], 150);
        assert!(summarize(&mut events, &times, 9, 1).is_err());
        assert!(summarize(&mut events, &times, 8, 2).is_err());
        times[0] = 118;
        assert!(summarize(&mut events, &times, 9, 2).is_err());
        times[0] = 109;
        events.push(event("105\t110\t2\t64\tother").unwrap());
        assert!(summarize(&mut events, &times, 9, 2).is_err());
    }
}
