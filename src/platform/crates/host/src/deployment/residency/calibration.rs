//! Explicit CLI calibration. Only the original worker executes requests.
//! Each layout runs in a separate process under normal launch admission.
use super::{
    timings::{Report, Sample},
    OFFERS, SELECTED,
};
use anyhow::{ensure, Context, Result};
use contracts::Catalog;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    env,
    fs::File,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    task: String,
    input: Value,
}

// Measure the batch through its last first output and last completion.
// Non-streaming tasks use completion as the first output.
fn durations(rows: &[Value]) -> Result<(u64, u64)> {
    let mut start = u64::MAX;
    let mut ready = 0;
    let mut end = 0;
    for row in rows {
        let accepted = row["request_accepted_us"]
            .as_u64()
            .context("missing arrival")?;
        let trace = row["trace"].as_array().context("missing execution trace")?;
        let last = trace.last().context("empty execution trace")?;
        let first = trace
            .iter()
            .find(|t| t["tokens"].as_u64().unwrap_or(0) > 0)
            .unwrap_or(last);
        let output = first["finish_us"]
            .as_u64()
            .context("missing first output time")?;
        let finish = last["finish_us"]
            .as_u64()
            .context("missing completion time")?;
        ensure!(
            accepted <= output && output <= finish,
            "invalid execution clock"
        );
        start = start.min(accepted);
        ready = ready.max(output);
        end = end.max(finish);
    }
    ensure!(end > start, "empty measurement");
    Ok((end - start, ready - start))
}

fn measure(
    cat: &Catalog,
    root: &Path,
    jobs: &[Job],
    reference: &mut Option<Vec<Value>>,
) -> Result<Sample> {
    let plan = &cat.plans[0];
    let mut file = tempfile::NamedTempFile::new_in(root)?;
    serde_json::to_writer(&mut file, cat)?;
    let mut child = Command::new(env::current_exe()?)
        .arg("run")
        .arg(file.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let run = (|| -> Result<_> {
        let mut input = child.stdin.take().context("missing service input")?;
        let mut replies =
            BufReader::new(child.stdout.take().context("missing service output")?).lines();
        let mut times = Vec::new();
        for pass in 0..=5 {
            let base = pass * jobs.len();
            let batch: Vec<_> = jobs
                .iter()
                .enumerate()
                .map(|(i, job)| {
                    json!({
                        "id": (base + i).to_string(),
                        "model": plan.model,
                        "task": job.task,
                        "trace": true,
                        "input": job.input
                    })
                })
                .collect();
            // Write one complete batch before waiting for any row.
            let mut line = serde_json::to_vec(&batch)?;
            line.push(b'\n');
            input.write_all(&line)?;
            let mut rows = Vec::<Value>::new();
            while rows.len() < jobs.len() {
                let line = replies.next().context("service closed")??;
                let row: Value = serde_json::from_str(&line)?;
                if row.get("delta").is_none() {
                    rows.push(row);
                }
            }
            rows.sort_by_key(|r| r["id"].as_str().and_then(|s| s.parse::<usize>().ok()));
            let mut outputs = Vec::new();
            for (request, row) in batch.iter().zip(&rows) {
                ensure!(
                    row["id"] == request["id"] && row.get("ok").is_some(),
                    "calibration request failed: {}",
                    row["error"]
                );
                outputs.push(row["ok"].clone());
            }
            if let Some(expected) = reference.as_ref() {
                ensure!(
                    *expected == outputs,
                    "calibration output changed across runs or layouts"
                );
            } else {
                *reference = Some(outputs);
            }
            if pass != 0 {
                times.push(durations(&rows)?);
            }
        }
        times.sort_unstable();
        Ok(times[times.len() / 2])
    })();
    // Closing stdin lets the service retire workers even after an invalid reply.
    let status = child.wait()?;
    let (total_us, first_output_us) = run?;
    ensure!(status.success(), "calibration service failed");
    Ok(Sample {
        layout: plan.options[SELECTED].as_str().map(String::from),
        batch_width: jobs.len(),
        first_output_us,
        remaining_us: total_us - first_output_us,
        total_us,
    })
}

pub(crate) fn tune(path: &Path, workload: &Path) -> Result<Value> {
    let jobs: Vec<Job> = serde_json::from_reader(File::open(workload)?)?;
    let path = path.canonicalize()?;
    let root = path.parent().context("deployment parent")?;
    let cat = super::super::catalog(&path, false)?;
    let [plan] = cat.plans.as_slice() else {
        anyhow::bail!("tune requires one deployed model")
    };
    ensure!(
        !jobs.is_empty() && jobs.len() <= plan.max_sessions.map_or(1, |n| n.get()),
        "provide one nonempty batch within max_sessions"
    );
    ensure!(
        jobs.iter().all(|j| plan.tasks.contains(&j.task)),
        "unsupported calibration task"
    );
    let (pool, choices) = super::offers(&cat, 0)?.context("no optional resident layouts")?;
    let available = super::limits(&cat)?
        .get(pool)
        .copied()
        .context("no device availability")?;
    let spare = available.saturating_sub(plan.fixed_peak()[pool]);
    ensure!(
        choices.first().is_some_and(|c| c.extra_mib <= spare),
        "no eligible upgrade fits"
    );
    let mut reference = None;
    let mut samples = Vec::new();
    for layout in std::iter::once(None).chain(
        choices
            .iter()
            .take_while(|c| c.extra_mib <= spare)
            .map(Some),
    ) {
        let mut variant = cat.clone();
        let p = &mut variant.plans[0];
        p.options
            .as_object_mut()
            .context("missing options")?
            .remove(OFFERS);
        if let Some(layout) = layout {
            p.options[SELECTED] = json!(layout.id);
            *p.resident_mib.get_mut(pool).context("missing pool")? += layout.extra_mib;
        }
        // The service may exit before its worker releases the device grant.
        // Recheck capacity without holding a launch lock across the wait.
        if !samples.is_empty() {
            let required = p.fixed_peak()[pool];
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while super::limits(&cat)?.get(pool).copied().unwrap_or(0) < required {
                ensure!(
                    std::time::Instant::now() < deadline,
                    "device capacity unavailable for next layout"
                );
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        }
        samples.push(measure(&variant, root, &jobs, &mut reference)?);
    }
    Ok(serde_json::to_value(Report::save(
        &cat,
        &crate::settings::cache_dir(root),
        samples,
    )?)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn time_to_last_first_output_and_batch_completion() {
        let first = json!({"request_accepted_us":10,"trace":[
            {"tokens":0,"finish_us":15},{"tokens":1,"finish_us":20},{"tokens":4,"finish_us":80}
        ]});
        let second = json!({"request_accepted_us":12,"trace":[
            {"tokens":1,"finish_us":30},{"tokens":1,"finish_us":65}
        ]});
        assert_eq!(durations(&[second, first]).unwrap(), (70, 20));
        let single = json!({"request_accepted_us":10,"trace":[{"finish_us":40}]});
        assert_eq!(durations(&[single]).unwrap(), (30, 30));
        assert!(durations(&[]).is_err());
        assert!(durations(&[json!({"request_accepted_us":10,"trace":[]})]).is_err());
    }
}
