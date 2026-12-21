//! Explicit CLI calibration. Only the original worker executes requests.
//! Each layout runs in a separate process under normal launch admission.
use super::{
    opening::{self, PhaseMedians, Trial},
    timings::{BatchTiming, Report, Sample},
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
    #[serde(default, deserialize_with = "expected_output")]
    expected_output: Option<Value>,
}

// An explicitly supplied JSON null is itself an expectation.
fn expected_output<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(de).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    #[serde(default)]
    balance_phases: bool,
    #[serde(default)]
    require_phase_gains: bool,
    max_opening_slowdown_pct: Option<u32>,
    first_output_target_us: Option<std::num::NonZeroU64>,
    continuation_target_us: Option<std::num::NonZeroU64>,
    completion_target_us: Option<std::num::NonZeroU64>,
    count: std::num::NonZeroU64,
    jobs: Vec<Job>,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Workload {
    Single(Vec<Job>),
    Mix {
        model: Option<String>,
        batches: Vec<Batch>,
        #[serde(default)]
        checks: Vec<Vec<Job>>,
        #[serde(default)]
        compare_profiles: bool,
        completion_slack_pct: Option<u32>,
        #[serde(default)]
        prefer_memory: bool,
    },
}

struct Schedule {
    batches: Vec<Batch>,
    checks: Vec<Vec<Job>>,
    legacy: bool,
}

impl Workload {
    fn batches(self, limit: usize, tasks: &[String]) -> Result<Schedule> {
        let (batches, checks, legacy) = match self {
            Self::Single(jobs) => (
                vec![Batch {
                    balance_phases: false,
                    require_phase_gains: false,
                    max_opening_slowdown_pct: None,
                    continuation_target_us: None,
                    completion_target_us: None,
                    first_output_target_us: None,
                    count: std::num::NonZeroU64::MIN,
                    jobs,
                }],
                Vec::new(),
                true,
            ),
            Self::Mix {
                batches,
                checks,
                completion_slack_pct,
                prefer_memory,
                ..
            } => {
                ensure!(
                    !prefer_memory || completion_slack_pct.is_some(),
                    "prefer_memory requires completion_slack_pct"
                );
                ensure!(
                    completion_slack_pct.is_none() || !batches.iter().any(|b| b.balance_phases),
                    "completion_slack_pct and balance_phases use different ranking objectives"
                );
                (batches, checks, false)
            }
        };
        ensure!(!batches.is_empty(), "empty calibration workload");
        for jobs in batches.iter().map(|b| &b.jobs).chain(&checks) {
            ensure!(
                !jobs.is_empty() && jobs.len() <= limit,
                "provide one nonempty batch within max_sessions per workload entry"
            );
            ensure!(
                jobs.iter().all(|j| tasks.contains(&j.task)),
                "unsupported calibration task"
            );
        }
        ensure!(
            checks.iter().flatten().all(|j| j.expected_output.is_some()),
            "every calibration check requires expected_output"
        );
        Ok(Schedule {
            batches,
            checks,
            legacy,
        })
    }
}

// Measure the batch through its last first output and last completion.
// Non-streaming tasks use completion as the first output.
fn durations(rows: &[Value], target: Option<std::num::NonZeroU64>) -> Result<(u64, u64, u64)> {
    let mut overrun = 0u64;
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
        if let Some(target) = target {
            overrun = overrun
                .checked_add((output - accepted).saturating_sub(target.get()))
                .context("first output overrun overflow")?;
        }
        start = start.min(accepted);
        ready = ready.max(output);
        end = end.max(finish);
    }
    ensure!(end > start, "empty measurement");
    Ok((end - start, ready - start, overrun))
}

// One dispatch can appear in every row of a batch. Use the last
// receipt for each turn, after every request has its first output.
fn continuation_p95(rows: &[Value]) -> Option<u64> {
    let mut ready = 0;
    let mut turns = std::collections::BTreeMap::new();
    for row in rows {
        let trace = row["trace"].as_array()?;
        let first = trace
            .iter()
            .find(|t| t["tokens"].as_u64().unwrap_or(0) > 0)
            .or_else(|| trace.last())?;
        ready = ready.max(first["finish_us"].as_u64()?);
        for step in trace {
            let Some(turn) = step["turn"].as_u64() else {
                continue;
            };
            let start = step["dispatch_us"].as_u64()?;
            let end = step["finish_us"].as_u64()?;
            let entry = turns.entry(turn).or_insert((start, end));
            if entry.0 != start || end < start {
                return None;
            }
            entry.1 = entry.1.max(end);
        }
    }
    let mut costs: Vec<_> = turns
        .values()
        .filter(|(start, end)| *start >= ready && end > start)
        .map(|(start, end)| end - start)
        .collect();
    if costs.is_empty() {
        return None;
    }
    let index = costs.len() - 1 - costs.len() / 20;
    Some(*costs.select_nth_unstable(index).1)
}

// A median-completion pass can contain an unusually fast first output
// or an unusually short tail. Keep the intact pass for completion and
// deadline accounting and check each phase across the five timed passes.
fn phase_medians(times: &[(u64, u64, u64)]) -> PhaseMedians {
    let median = |phase: fn(&(u64, u64, u64)) -> u64| {
        let mut values: Vec<_> = times.iter().map(phase).collect();
        values.sort_unstable();
        values[values.len() / 2]
    };
    PhaseMedians {
        first_output_us: median(|&(_, first, _)| first),
        remaining_us: median(|&(total, first, _)| total - first),
    }
}

fn request_batch(
    model: &str,
    jobs: &[Job],
    trace: bool,
    base: &mut usize,
    input: &mut impl Write,
    replies: &mut impl Iterator<Item = std::io::Result<String>>,
) -> Result<Vec<Value>> {
    let batch: Vec<_> = jobs
        .iter()
        .enumerate()
        .map(|(i, job)| {
            json!({
                "id": (*base + i).to_string(),
                "model": model,
                "task": job.task,
                "trace": trace,
                "input": job.input
            })
        })
        .collect();
    *base += jobs.len();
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
    for (index, (request, row)) in batch.iter().zip(&rows).enumerate() {
        ensure!(
            row["id"] == request["id"] && row.get("ok").is_some(),
            "calibration request failed: {}",
            row["error"]
        );
        if let Some(expected) = &jobs[index].expected_output {
            ensure!(
                expected == &row["ok"],
                "calibration output differs from expected_output for request {}",
                request["id"]
            );
        }
    }
    Ok(rows)
}

fn measure_batch(
    model: &str,
    work: &Batch,
    reference: &mut Option<Vec<Value>>,
    base: &mut usize,
    input: &mut impl Write,
    replies: &mut impl Iterator<Item = std::io::Result<String>>,
) -> Result<BatchTiming> {
    let jobs = &work.jobs;
    let mut times = Vec::new();
    for pass in 0..=5 {
        let rows = request_batch(model, jobs, true, base, input, replies)?;
        let outputs: Vec<_> = rows.iter().map(|row| row["ok"].clone()).collect();
        if let Some(expected) = reference.as_ref() {
            ensure!(
                *expected == outputs,
                "calibration output changed across runs or layouts"
            );
        } else {
            *reference = Some(outputs);
        }
        if pass != 0 {
            times.push((
                durations(&rows, work.first_output_target_us)?,
                continuation_p95(&rows),
            ));
        }
    }
    times.sort_by_key(|t| t.0);
    let ((total_us, first_output_us, first_output_overrun_us), continuation_p95_us) =
        times[times.len() / 2];
    ensure!(
        work.continuation_target_us.is_none() || continuation_p95_us.is_some(),
        "continuation_target_us requires a measured turn after all first outputs"
    );
    Ok(BatchTiming {
        balance_phases: work.balance_phases,
        require_phase_gains: work.require_phase_gains,
        phase_medians: (work.balance_phases || work.require_phase_gains)
            .then(|| phase_medians(&times.iter().map(|t| t.0).collect::<Vec<_>>())),
        count: work.count.get(),
        first_output_target_us: work.first_output_target_us,
        first_output_overrun_us,
        opening_trial: None,
        continuation_target_us: work.continuation_target_us,
        continuation_p95_us,
        completion_target_us: work.completion_target_us,
        batch_width: jobs.len(),
        first_output_us,
        remaining_us: total_us - first_output_us,
    })
}

fn measure(
    cat: &Catalog,
    root: &Path,
    schedule: &Schedule,
    references: &mut [Option<Vec<Value>>],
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
        let mut timings = Vec::new();
        let mut base = 0;
        for (work, reference) in schedule.batches.iter().zip(references) {
            timings.push(measure_batch(
                &plan.model,
                work,
                reference,
                &mut base,
                &mut input,
                &mut replies,
            )?);
        }
        // Run after the last timed pass so extra shapes cannot warm
        // this candidate or participate in the ranking and opening trials.
        for (i, jobs) in schedule.checks.iter().enumerate() {
            request_batch(
                &plan.model,
                jobs,
                false,
                &mut base,
                &mut input,
                &mut replies,
            )
            .with_context(|| format!("calibration check {} failed", i + 1))?;
        }
        Ok(timings)
    })();
    // Closing stdin lets the service retire workers even after an invalid reply.
    let status = child.wait()?;
    let timings = run?;
    ensure!(status.success(), "calibration service failed");
    Sample::aggregate(plan.options[SELECTED].as_str().map(String::from), timings)
        .context("invalid or overflowing workload timing")
}

// One plan can restrict a task's declared expansion range, but cannot
// change ticket order, add an opening capability or change resume width.
fn opening_batch<'a>(batch: &'a Batch, plan: &contracts::Plan) -> Option<(&'a str, usize)> {
    let task = batch.jobs.first()?.task.as_str();
    let rule = plan.open_batch_expand.get(task)?;
    if batch.jobs.len() <= plan.initial_batch_limit(task)
        || batch.jobs.len() > plan.step_batch_limit(task)
    {
        return None;
    }
    if let Some(work) = plan.open_batch_work.get(task) {
        if dispatch::opening_width(work, batch.jobs.iter().map(|job| &job.input))
            != batch.jobs.len()
        {
            return None;
        }
    }
    let mut size = 0;
    for job in &batch.jobs {
        if job.task != task {
            return None;
        }
        size = size.max(rule.matching_len(&job.input)?);
    }
    Some((task, size))
}

fn compare_openings(
    mut wide: Sample,
    narrow: Sample,
    groups: &[Option<(&str, usize, Option<u32>)>],
) -> Result<Sample> {
    for ((b, other), group) in wide.batches.iter_mut().zip(narrow.batches).zip(groups) {
        if let Some((task, items, pct)) = group {
            b.opening_trial = Some(Trial {
                task: task.to_string(),
                max_items: *items,
                max_opening_slowdown_pct: *pct,
                expanded: b.measurement(),
                limited: other.measurement(),
            });
        }
    }
    let limits = opening::limits(&wide.batches).context("opening timing overflow")?;
    for b in &mut wide.batches {
        if let Some(trial) = &b.opening_trial {
            let m = opening::selected(trial, &limits);
            b.phase_medians = m.phase_medians;
            b.continuation_p95_us = m.continuation_p95_us;
            b.first_output_us = m.first_output_us;
            b.remaining_us = m.remaining_us;
            b.first_output_overrun_us = m.first_output_overrun_us;
        }
    }
    Sample::aggregate(wide.layout, wide.batches).context("opening workload overflow")
}

// A retired service may still hold a grant. Do not hold the launch
// lock across the wait.
fn wait_capacity(cat: &Catalog, pool: &str, required: u64) -> Result<()> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while super::limits(cat)?.get(pool).copied().unwrap_or(0) < required {
        ensure!(
            std::time::Instant::now() < deadline,
            "device capacity unavailable for next layout"
        );
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    Ok(())
}

// Measure one plan at a time without constructing a second deployment.
// Retain the original plan and device identity for cache lookup. Sibling
// profiles constrain the candidate envelope, never the measured duration.
fn isolate(mut cat: Catalog, model: Option<&str>) -> Result<(Catalog, u64)> {
    let index = match model {
        None => {
            ensure!(
                cat.plans.len() == 1,
                "specify model to tune a multi-model deployment"
            );
            0
        }
        Some(name) => {
            ensure!(!name.is_empty(), "empty calibration model");
            let mut matches = cat
                .plans
                .iter()
                .enumerate()
                .filter(|(_, p)| p.model == name);
            let (index, _) = matches.next().context("unknown calibration model")?;
            ensure!(matches.next().is_none(), "ambiguous calibration model");
            index
        }
    };
    let (pool, _) = super::offers(&cat, index)?.context("no resident layout or opening choices")?;
    let mut reserved = 0u64;
    for (i, peer) in cat.plans.iter().enumerate() {
        if i == index {
            continue;
        }
        let peak = |plan: &contracts::Plan| plan.fixed_peak().get(pool).copied().unwrap_or(0);
        // A compatible alternate may free enough memory to make an
        // upgrade worthwhile. Final admission still checks the full set.
        let floor = super::smaller_plan(peer)
            .as_ref()
            .map_or_else(|| peak(peer), peak);
        reserved = reserved
            .checked_add(floor)
            .context("peer capacity overflow")?;
    }
    let selected = cat.plans.swap_remove(index);
    cat.prewarm.retain(|id| id == &selected.id);
    cat.plans = vec![selected];
    Ok((cat, reserved))
}

pub(crate) fn tune(path: &Path, workload: &Path) -> Result<Value> {
    let workload: Workload = serde_json::from_reader(File::open(workload)?)?;
    let path = path.canonicalize()?;
    let root = path.parent().context("deployment parent")?;
    let cat = super::super::catalog(&path, false)?;
    let name = match &workload {
        Workload::Mix { model, .. } => model.as_deref(),
        Workload::Single(_) => None,
    };
    let (cat, reserved) = isolate(cat, name)?;
    let plan = &cat.plans[0];
    let alternative = if matches!(
        workload,
        Workload::Mix {
            compare_profiles: true,
            ..
        }
    ) {
        Some(super::smaller_plan(plan).context("no eligible smaller profile for calibration")?)
    } else {
        None
    };
    let (slack, prefer_memory) = match &workload {
        Workload::Mix {
            completion_slack_pct,
            prefer_memory,
            ..
        } => (*completion_slack_pct, *prefer_memory),
        Workload::Single(_) => (None, false),
    };
    let schedule = workload.batches(plan.max_sessions.map_or(1, |n| n.get()), &plan.tasks)?;
    let batches = &schedule.batches;
    let (pool, mut choices) =
        super::offers(&cat, 0)?.context("no resident layout or opening choices")?;
    let available = super::limits(&cat)?
        .get(pool)
        .copied()
        .context("no device availability")?
        .checked_sub(reserved)
        .context("insufficient capacity for peer plans")?;
    let spare = available
        .checked_sub(plan.fixed_peak()[pool])
        .context("insufficient capacity for base layout")?;
    super::calibration_set(&mut choices, spare);
    let eligible: Vec<_> = batches.iter().map(|b| opening_batch(b, plan)).collect();
    let targeted: std::collections::BTreeSet<_> = batches
        .iter()
        .zip(&eligible)
        .filter_map(|(b, g)| {
            b.first_output_target_us
                .and_then(|_| g.map(|(task, _)| task))
        })
        .collect();
    let mut groups = Vec::with_capacity(batches.len());
    for (batch, group) in batches.iter().zip(eligible) {
        let trial = group.filter(|(task, _)| targeted.contains(task));
        ensure!(trial.is_some() || batch.max_opening_slowdown_pct.is_none(),
                "max_opening_slowdown_pct requires an eligible batch and a first-output target for its task");
        groups.push(trial.map(|(task, size)| (task, size, batch.max_opening_slowdown_pct)));
    }
    let compare = groups.iter().any(Option::is_some);
    ensure!(
        compare || !choices.is_empty() || alternative.is_some(),
        "no eligible upgrade fits and no eligible opening batch has a first-output target"
    );
    let mut references = vec![None; batches.len()];
    let mut samples = Vec::new();
    let mut smaller = None;
    let mut smaller_layouts = Vec::new();
    let mut upgrades = Vec::new();
    if let Some(other) = &alternative {
        upgrades = super::eligible_layouts(&cat, other)?;
        let spare = available
            .checked_sub(other.fixed_peak()[pool])
            .context("insufficient capacity for smaller profile")?;
        super::calibration_set(&mut upgrades, spare);
    }
    let variants = std::iter::once((None, None))
        .chain(choices.iter().map(|l| (Some(l), None)))
        .chain(alternative.as_ref().map(|p| (None, Some(p))))
        .chain(upgrades.iter().map(|l| (Some(l), alternative.as_ref())));
    let mut charges = Vec::new();
    for (layout, profile) in variants {
        let mut variant = cat.clone();
        let is_smaller = profile.is_some();
        if let Some(other) = profile {
            super::replace_plan(&mut variant, 0, other.clone());
        }
        super::strip_profile(&mut variant.plans[0]);
        let p = &mut variant.plans[0];
        p.options
            .as_object_mut()
            .context("missing options")?
            .remove(OFFERS);
        if let Some(layout) = layout {
            p.options[SELECTED] = json!(layout.id);
            *p.resident_mib.get_mut(pool).context("missing pool")? += layout.extra_mib;
        }
        if prefer_memory {
            charges.push(json!({
                "profile": p.profile,
                "layout": layout.map(|l| &l.id),
                "resident_mib": p.resident_mib[pool],
            }));
        }
        let required = p.fixed_peak()[pool]
            .checked_add(reserved)
            .context("calibration peak overflow")?;
        if !samples.is_empty() {
            wait_capacity(&cat, pool, required)?;
        }
        let profile = if is_smaller { "smaller" } else { "primary" };
        let id = layout.map_or("base", |l| l.id.as_str());
        let mut sample = measure(&variant, root, &schedule, &mut references)
            .with_context(|| format!("calibrating {profile} profile, layout {id}"))?;
        if compare {
            for (task, _, _) in groups.iter().flatten() {
                variant.plans[0].open_batch_expand.remove(*task);
            }
            wait_capacity(&cat, pool, required)?;
            let narrow =
                measure(&variant, root, &schedule, &mut references).with_context(|| {
                    format!("calibrating {profile} profile, layout {id} with limited opening")
                })?;
            sample = compare_openings(sample, narrow, &groups)?;
        }
        if schedule.legacy {
            sample.batches.clear();
        }
        if is_smaller && layout.is_some() {
            smaller_layouts.push(sample);
        } else if is_smaller {
            smaller = Some(sample);
        } else {
            samples.push(sample);
        }
    }
    let mut report = serde_json::to_value(Report::save_profiles(
        &cat,
        &crate::settings::cache_dir(root),
        samples,
        smaller,
        smaller_layouts,
        slack,
        prefer_memory,
    )?)?;
    // Diagnostics only. Resolution recomputes charges from the live
    // catalog, never from a calibration file.
    if prefer_memory {
        report["charges"] = json!(charges);
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_model_calibration_keeps_identity_and_reserves_compact_peers() {
        let mut cat = super::super::tests::catalog();
        let mut selected = cat.plans[0].clone();
        selected.id = "second".into();
        selected.model = "target".into();
        cat.plans.push(selected);
        cat.prewarm = vec!["p".into(), "second".into()];
        assert!(isolate(cat.clone(), None).is_err());
        assert!(isolate(cat.clone(), Some("missing")).is_err());
        assert!(isolate(cat.clone(), Some("")).is_err());
        let mut duplicate = cat.clone();
        duplicate.plans[0].model = "target".into();
        assert!(isolate(duplicate, Some("target")).is_err());

        let (single, reserved) = isolate(cat.clone(), Some("target")).unwrap();
        assert_eq!(reserved, 100); // resident + two sessions + workspace
        assert_eq!(single.prewarm, ["second"]);
        assert_eq!(single.plans.len(), 1);
        assert_eq!(single.devices, cat.devices);
        assert_eq!(
            serde_json::to_value(&single.plans[0]).unwrap(),
            serde_json::to_value(&cat.plans[1]).unwrap()
        );
        assert_eq!(isolate(single, None).unwrap().1, 0);

        let mut compact = cat.plans[0].clone();
        compact.id = "compact".into();
        compact.resident_mib.insert("pool".into(), 60);
        cat.plans[0].options["muxrt_resolution"] = json!({"smaller_plan":compact});
        cat.prewarm.clear();
        let (single, reserved) = isolate(cat.clone(), Some("target")).unwrap();
        assert!(single.prewarm.is_empty());
        assert_eq!(reserved, 80);
        let cache = tempfile::tempdir().unwrap();
        let sample = |layout| Sample {
            layout,
            batches: vec![],
            batch_width: 1,
            first_output_us: 1,
            remaining_us: 1,
            total_us: 2,
        };
        Report::save(
            &single,
            cache.path(),
            vec![sample(None), sample(Some("small".into()))],
        )
        .unwrap();
        assert!(super::super::timings::read(&cat, 1, cache.path()).is_some());
        assert!(super::super::timings::read(&cat, 0, cache.path()).is_none());
    }

    #[test]
    fn calibration_peer_cost_is_pool_local_and_checked() {
        let mut cat = super::super::tests::catalog();
        let mut peer = cat.plans[0].clone();
        peer.model = "other".into();
        peer.id = "other".into();
        peer.resident_mib.clear();
        peer.work_mib.clear();
        peer.session_mib.clear();
        peer.resident_mib.insert("separate".into(), u64::MAX);
        cat.plans.push(peer.clone());
        assert_eq!(isolate(cat.clone(), Some("sample")).unwrap().1, 0);
        peer.resident_mib.insert("pool".into(), u64::MAX);
        cat.plans.push(peer);
        cat.plans[1].resident_mib.insert("pool".into(), 1);
        assert!(isolate(cat, Some("sample")).is_err());
    }

    #[test]
    fn calibration_excludes_openings_that_live_dispatch_would_split() {
        let mut plan: contracts::Plan = serde_json::from_value(json!({
            "id":"p","model":"m","plugin":"w","tasks":["frames"],"compute":["cpu:0"],
            "resident_mib":{},"session_mib":{},"work_mib":{},
            "step_batch":{"frames":3},"open_batch":["frames"],"open_batch_limit":{"frames":2},
            "open_batch_expand":{"frames":{"pointer":"","min_items":1,"max_items":4}},
            "open_batch_work":{"frames":{"pointer":"","limit":6,"padded":true}}
        }))
        .unwrap();
        let batch: Batch = serde_json::from_value(json!({"count":1,"jobs":[
            {"task":"frames","input":[1,2,3]},
            {"task":"frames","input":[1]},
            {"task":"frames","input":[1,2]}
        ]}))
        .unwrap();
        assert!(opening_batch(&batch, &plan).is_none());
        plan.open_batch_work.get_mut("frames").unwrap().padded = false;
        assert_eq!(opening_batch(&batch, &plan), Some(("frames", 3)));
    }

    #[test]
    fn continuation_turns_use_last_receipt_once_and_ignore_early_outputs() {
        let mut trace = vec![
            json!({"turn":0,"dispatch_us":0,"finish_us":100,"tokens":1}),
            json!({"turn":1,"dispatch_us":100,"finish_us":200,"tokens":1}),
        ];
        // Twenty turns of cost 1..20. A repeated row of the slowest
        // turn would promote it to p95 if counted independently.
        for i in 1..=20 {
            let start = 200 + 20 * i;
            trace.push(json!({"turn":i+2,"dispatch_us":start,"finish_us":start+i,"tokens":1}));
        }
        let first = json!({"trace":trace});
        let mut second = json!({"trace":[
            {"turn":2,"dispatch_us":200,"finish_us":220,"tokens":1},
            {"turn":22,"dispatch_us":600,"finish_us":620,"tokens":1}
        ]});
        assert_eq!(continuation_p95(&[first.clone(), second.clone()]), Some(19));
        second["trace"][1]["dispatch_us"] = json!(599);
        assert_eq!(continuation_p95(&[first, second]), None);
        let a =
            json!({"trace":[{"tokens":1,"finish_us":5},{"turn":1,"dispatch_us":5,"finish_us":8}]});
        let b =
            json!({"trace":[{"tokens":1,"finish_us":5},{"turn":1,"dispatch_us":5,"finish_us":11}]});
        assert_eq!(continuation_p95(&[a, b]), Some(6));
        assert_eq!(
            continuation_p95(&[json!({"trace":[{"finish_us":10}]})]),
            None
        );
    }

    #[test]
    fn median_completion_can_hide_a_slower_first_output() {
        let measurements = [
            (70, 60, 0),
            (80, 65, 0),
            (90, 45, 0),
            (95, 71, 0),
            (99, 40, 0),
        ];
        let medians = phase_medians(&measurements);
        assert_eq!((medians.first_output_us, medians.remaining_us), (60, 24));
    }

    #[test]
    fn validate_all_batches_before_launch() {
        let job = json!({"task":"embed","input":[1]});
        let batch = json!({"count":4,"jobs":[job]});
        let parse = |value| {
            serde_json::from_value::<Workload>(value)
                .map_err(anyhow::Error::from)
                .and_then(|w| w.batches(1, &["embed".into()]))
        };
        assert!(parse(json!([job])).unwrap().legacy);
        assert!(!parse(json!({"batches":[batch,batch]})).unwrap().legacy);
        assert!(parse(json!({"batches":[]})).is_err());
        assert!(parse(json!({"batches":[batch],"completion_slack_pct":0})).is_ok());
        assert!(parse(json!({"batches":[batch],"prefer_memory":true})).is_err());
        assert!(
            parse(json!({"batches":[batch],"completion_slack_pct":2,"prefer_memory":true})).is_ok()
        );
        for pct in [json!(-1), json!(1.5), json!(true)] {
            assert!(parse(json!({"batches":[batch],"completion_slack_pct":pct})).is_err());
        }
        assert!(parse(json!({"completion_slack_pct":1,"batches":[batch,{
            "count":1,"balance_phases":true,"jobs":[job]
        }]}))
        .is_err());
        for invalid in [
            json!({"count":1,"require_phase_gains":1,"jobs":[job]}),
            json!({"count":1,"max_opening_slowdown_pct":-1,"jobs":[job]}),
            json!({"count":1,"max_opening_slowdown_pct":0.5,"jobs":[job]}),
            json!({"count":1,"continuation_target_us":0,"jobs":[job]}),
            json!({"count":1,"completion_target_us":0,"jobs":[job]}),
            json!({"count":1,"first_output_target_us":0,"jobs":[job]}),
            json!({"count":0,"jobs":[job]}),
            json!({"count":1,"jobs":[]}),
            json!({"count":1,"jobs":[job, job]}),
            json!({"count":1,"jobs":[{"task":"other","input":[]}]}),
            json!({"count":1,"jobs":[job],"unknown":true}),
        ] {
            assert!(parse(json!({"batches":[batch,invalid]})).is_err());
        }
    }

    #[test]
    fn checks_require_explicit_outputs_and_valid_batches() {
        let job = json!({"task":"test","input":0,"expected_output":null});
        let parse = |checks| {
            serde_json::from_value::<Workload>(json!({
                "batches":[{"jobs":[job],"count":7}],"checks":checks
            }))
            .unwrap()
            .batches(1, &["test".into()])
        };
        let schedule = parse(json!([[job], [job]])).unwrap();
        assert_eq!(schedule.batches.len(), 1);
        assert_eq!(schedule.checks.len(), 2);
        for invalid in [
            json!([[]]),
            json!([[job, job]]),
            json!([[job],[{"task":"test","input":0}]]),
            json!([[{"task":"other","input":0,"expected_output":null}]]),
        ] {
            assert!(parse(invalid).is_err());
        }
    }

    #[test]
    fn checks_match_untraced_replies_by_id_and_keep_references_private() {
        let jobs: Vec<Job> = serde_json::from_value(json!([
            {"task":"test","input":1,"expected_output":"private"},
            {"task":"test","input":2,"expected_output":null}
        ]))
        .unwrap();
        for (last, valid) in [(Value::Null, true), (json!(0), false)] {
            let mut replies = [
                json!({"id":"9","delta":"part"}),
                json!({"id":"10","ok":last}),
                json!({"id":"9","ok":"private"}),
            ]
            .into_iter()
            .map(|v| Ok(v.to_string()));
            let mut input = Vec::new();
            let mut base = 9;
            let result = request_batch("m", &jobs, false, &mut base, &mut input, &mut replies);
            assert_eq!(result.is_ok(), valid);
            assert_eq!(base, 11);
            let sent: Vec<Value> = serde_json::from_slice(&input).unwrap();
            assert_eq!(sent.len(), 2);
            for row in sent {
                assert_eq!(row["trace"], false);
                assert!(row.get("expected_output").is_none());
                assert!(!row.to_string().contains("private"));
            }
        }
    }

    #[test]
    fn external_outputs_check_the_first_pass_and_stay_in_the_host() {
        let work: Batch = serde_json::from_value(json!({
            "count":1, "jobs":[
                {"task":"test","input":[1],"expected_output":{"ids":[7]}},
                {"task":"test","input":[2],"expected_output":null},
                {"task":"test","input":[3]}
            ]
        }))
        .unwrap();
        for (first, second, valid) in [
            (json!({"ids":[8]}), Value::Null, false),
            (json!({"ids":[7]}), json!(0), false),
            (json!({"ids":[7]}), Value::Null, true),
        ] {
            let mut replies = (0..18).map(|i| {
                let id = i / 3 * 3 + 2 - i % 3;
                let output = [&first, &second, &Value::Bool(true)][id % 3];
                Ok(json!({"id":id.to_string(),"ok":output,
                    "request_accepted_us":0,"trace":[{"finish_us":10}]})
                .to_string())
            });
            let mut input = Vec::new();
            let mut reference = None;
            let result =
                measure_batch("m", &work, &mut reference, &mut 0, &mut input, &mut replies);
            assert!(!String::from_utf8(input)
                .unwrap()
                .contains("expected_output"));
            if valid {
                let timing = serde_json::to_value(result.unwrap()).unwrap();
                assert!(timing.get("expected_output").is_none());
            } else {
                assert!(result.unwrap_err().to_string().contains("expected_output"));
                assert!(reference.is_none());
            }
        }
    }

    #[test]
    fn each_batch_keeps_its_own_reference_across_layouts() {
        let work: Batch = serde_json::from_value(json!({
            "count":20, "jobs":[{"task":"embed","input":[1]}]
        }))
        .unwrap();
        let mut references = [None, None];
        for layout in 0..2 {
            let mut base = 0;
            for (i, reference) in references.iter_mut().enumerate() {
                let mut replies = (0..6).map(|pass| {
                    Ok(json!({
                        "id":(6*i+pass).to_string(),
                        "ok":if layout==1 && i==1 && pass==5 {999} else {i},
                        "request_accepted_us":0,
                        "trace":[{"finish_us":pass+1}]
                    })
                    .to_string())
                });
                let result = measure_batch(
                    "m",
                    &work,
                    reference,
                    &mut base,
                    &mut std::io::sink(),
                    &mut replies,
                );
                if layout == 1 && i == 1 {
                    assert!(result.unwrap_err().to_string().contains("output changed"));
                } else {
                    assert_eq!(result.unwrap().first_output_us, 4);
                }
            }
            assert_eq!(base, 12);
        }
    }

    #[test]
    fn time_to_last_first_output_and_batch_completion() {
        let first = json!({"request_accepted_us":10,"trace":[
            {"tokens":0,"finish_us":15},{"tokens":1,"finish_us":20},{"tokens":4,"finish_us":80}
        ]});
        let second = json!({"request_accepted_us":12,"trace":[
            {"tokens":1,"finish_us":30},{"tokens":1,"finish_us":65}
        ]});
        assert_eq!(
            durations(&[second, first], std::num::NonZeroU64::new(12)).unwrap(),
            (70, 20, 6)
        );
        let single = json!({"request_accepted_us":10,"trace":[{"finish_us":40}]});
        assert_eq!(durations(&[single], None).unwrap(), (30, 30, 0));
        assert!(durations(&[], None).is_err());
        assert!(durations(&[json!({"request_accepted_us":10,"trace":[]})], None).is_err());
    }
}
