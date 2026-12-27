use super::*;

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
    let completions = &markers[chunks - 1..];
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
        busy += e.end.saturating_sub(cursor.max(e.start));
        cursor = cursor.max(e.end);
    }
    ensure!(
        kernels > 0 && busy > 0 && cursor == finish,
        "missing prefill activity"
    );
    let span = finish - first;
    Ok(
        json!({"first_activity_ns":first,"first_output_ns":finish,"span_ns":span,"busy_ns":busy,
 "idle_ns":span-busy,"kernels":kernels,"activities_after_output_before_receipt":trailing,
 "decode_span_ns":completions[15].end-finish,"output_copy_bytes":output_bytes}),
    )
}

pub fn inspect(path: &str, trace: &str, output_bytes: u64) -> Result<()> {
    ensure!(output_bytes > 0);
    let rows = fs::read_to_string(path)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<Value>, _>>()?;
    ensure!(rows.len() == 9, "expected one complete arm");
    let round = rows[0]["round"].as_u64().context("missing round")? as usize;
    let engine = rows[0]["engine"].as_str().context("no engine")?;
    ensure!(round < 8 && matches!(engine, "muxrt" | "flare"));
    if engine == "muxrt" {
        ensure!(
            output_bytes == 248320 * 4,
            "expected a complete FP32 logits transfer"
        );
    }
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
    let mut output = vec![];
    for (_, arrivals, i, mut events) in windows {
        let chunks = if engine == "muxrt" {
            let steps = rows[6 + i % 3]["result"]["trace"]
                .as_array()
                .context("missing trace")?;
            steps.iter().filter(|s| s["phase"] == "prefill").count()
        } else {
            1
        };
        let v = summarize(&mut events, &arrivals, output_bytes, chunks)
            .with_context(|| format!("{engine} sample {i}"))?;
        output.push(json!({"engine":engine,"round":round,"sample":i,"prompt_tokens":panel[i].as_array().unwrap().len(),"device":v,"diagnostic":true}));
    }
    println!("{}", serde_json::to_string(&output)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chunked_prefill() {
        let mut events = vec![
            event("101\t104\t9\t2\t@copy").unwrap(),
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
