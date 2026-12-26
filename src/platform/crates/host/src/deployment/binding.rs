//! Turn a selected package target into an ABI 1 worker and scheduler plan.
use super::{
    devices,
    index::{Entry, DECLARATION},
    worker_launch,
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

pub fn escape(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            out.push(char::from(b))
        } else {
            use std::fmt::Write;
            write!(out, "%{b:02X}").expect("string write")
        }
    }
    out
}
fn budget(value: &mut Value, id: &str, domains: &Value) -> Result<()> {
    let amounts = value.as_object_mut().context("invalid memory budget")?;
    if let Some(n) = amounts.remove("$device") {
        ensure!(
            amounts.insert(id.into(), n).is_none(),
            "duplicate device budget"
        )
    }
    for (k, n) in amounts {
        ensure!(
            domains.as_array().is_some_and(|v| v.contains(&json!(k))) && n.is_u64(),
            "invalid MiB budget for {k} on {id}"
        )
    }
    Ok(())
}

fn valid_pointer(path: &str) -> bool {
    let Some(rest) = path.strip_prefix('/').or(path.is_empty().then_some("")) else {
        return false;
    };
    path.is_empty()
        || rest.split('/').all(|segment| {
            segment
                .match_indices('~')
                .all(|(i, _)| matches!(segment.as_bytes().get(i + 1), Some(b'0' | b'1')))
        })
}

/// Limits that name tasks or domains, checked against the target's supported tasks.
fn check_limits(plan: &Value, target: &serde_json::Map<String, Value>) -> Result<()> {
    let declared = target.get("input_equals").and_then(Value::as_object);
    if let Some(optional) = target.get("input_optional") {
        ensure!(
            optional
                .as_array()
                .is_some_and(|paths| paths.iter().all(|p| p
                    .as_str()
                    .is_some_and(|p| declared.is_some_and(|d| d.contains_key(p))))),
            "input_optional must list paths declared in input_equals"
        );
    }
    for path in declared.into_iter().flat_map(|d| d.keys()) {
        ensure!(valid_pointer(path), "invalid input JSON pointer '{path}'");
    }
    for key in ["step_ms", "load_ms", "fetch_ms"] {
        if let Some(value) = target.get(key) {
            ensure!(
                value.is_u64(),
                "{}: invalid {key} estimate",
                plan["model"].as_str().unwrap_or("")
            );
        }
    }
    let tasks: Vec<&str> = plan["tasks"]
        .as_array()
        .map(|t| t.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if let Some(bounds) = target.get("input_max_items") {
        let bounds = bounds
            .as_object()
            .filter(|b| b.keys().all(|t| tasks.contains(&t.as_str())))
            .context("input_max_items must be keyed by supported task")?;
        for (task, arrays) in bounds {
            ensure!(
                arrays
                    .as_object()
                    .is_some_and(|a| a.iter().all(|(path, limit)| valid_pointer(path)
                        && serde_json::from_value::<contracts::ArrayLimit>(limit.clone())
                            .is_ok_and(|bound| bound.valid()))),
                "invalid input_max_items bounds for {task}"
            );
        }
    }
    for key in ["decode_batch", "context", "chunk", "max_sessions"] {
        if let Some(limit) = target.get(key) {
            ensure!(
                limit.as_u64().is_some_and(|n| n >= 1),
                "{key} must be a positive integer"
            );
        }
    }
    for key in ["batch", "step_batch"] {
        if let Some(limits) = target.get(key) {
            let limits = limits.as_object().context("invalid batch widths")?;
            ensure!(
                limits.iter().all(|(task, w)| tasks.contains(&task.as_str())
                    && w.as_u64().is_some_and(|n| n >= 1)),
                "invalid {key} width"
            );
        }
    }
    if let Some(domains) = target.get("lazy_session_domains") {
        let domains = domains
            .as_array()
            .context("lazy_session_domains must be a list")?;
        let session = target.get("session_mib").and_then(Value::as_object);
        let resolved: Vec<_> = domains
            .iter()
            .map(|d| match d.as_str() {
                Some("$device") => plan["compute"][0].as_str(),
                other => other,
            })
            .collect();
        let distinct: std::collections::BTreeSet<_> = resolved.iter().collect();
        ensure!(
            distinct.len() == resolved.len()
                && resolved
                    .iter()
                    .all(|d| d.is_some_and(|d| session.is_some_and(|s| {
                        s.contains_key(d)
                            || (plan["compute"][0].as_str() == Some(d) && s.contains_key("$device"))
                    }))),
            "lazy_session_domains must name distinct session budget domains"
        );
    }
    Ok(())
}

/// Copy the declared limits and MiB budgets of one target into its plan.
fn envelope(
    plan: &mut Value,
    target: &serde_json::Map<String, Value>,
    profile: Option<&str>,
    id: &str,
    domains: &Value,
) -> Result<()> {
    if let Some(headroom) = target.get("outside_pool_mib") {
        let mib = headroom
            .as_u64()
            .context("outside_pool_mib must be a nonnegative integer in MiB")?;
        plan["fixed_memory"] = json!({"outside_pool_mib":mib});
    }
    if let Some(p) = profile {
        plan["profile"] = json!(p)
    }
    for key in [
        "quality",
        "context",
        "chunk",
        "decode_batch",
        "plugin_warmups",
        "plugin_warmup_cases",
        "execution_tiers",
        "stage_composition",
        "memory_profile",
        "warmup",
        "input_equals",
        "input_optional",
        "input_max_items",
        "max_sessions",
        "batch",
        "step_batch",
        "open_batch",
        "open_batch_limit",
        "open_batch_expand",
        "open_batch_work",
        "opening_timing_input",
        "service_timing_budget",
        "step_ms",
        "load_ms",
        "fetch_ms",
        "state_spec",
        "execution_plan",
    ] {
        if let Some(v) = target.get(key) {
            plan[key] = v.clone()
        }
    }
    check_limits(plan, target)?;
    for key in [
        "resident_mib",
        "session_mib",
        "work_mib",
        "load_work_mib",
        "cache_growth_mib",
    ] {
        if let Some(v) = target.get(key) {
            plan[key] = v.clone();
            budget(&mut plan[key], id, domains)?
        }
    }
    for key in ["batch_resident_mib", "phase_work_mib"] {
        if let Some(v) = target.get(key) {
            plan[key] = v.clone();
            for row in plan[key]
                .as_object_mut()
                .context("invalid keyed budgets")?
                .values_mut()
            {
                budget(row, id, domains)?
            }
        }
    }
    if let Some(v) = target.get("batch_work_mib") {
        plan["batch_work_mib"] = v.clone();
        for row in plan["batch_work_mib"]
            .as_array_mut()
            .context("invalid batch budgets")?
        {
            budget(row, id, domains)?
        }
    }
    if let Some(v) = target.get("lazy_session_domains") {
        let mut v = v.clone();
        for d in v.as_array_mut().context("invalid session domains")? {
            if *d == "$device" {
                *d = json!(id)
            }
        }
        plan["lazy_session_domains"] = v
    }
    if let Some(v) = target.get("input_workspace") {
        plan["input_workspace"] = v.clone();
        for rule in plan["input_workspace"]
            .as_object_mut()
            .context("invalid input_workspace")?
            .values_mut()
        {
            for tier in rule["tiers"]
                .as_array_mut()
                .context("invalid workspace tiers")?
            {
                budget(&mut tier["work_mib"], id, domains)?
            }
        }
    }
    Ok(())
}

/// Checks a target's `program_source` and pins its graph to the release file and digest.
///
/// The host builds or reuses a device program from it at worker launch and falls back to the
/// generic worker when it cannot; the declaration itself never reaches the worker.
fn program_source(
    source: &Value,
    release: &serde_json::Map<String, Value>,
    plan: &Value,
) -> Result<Value> {
    let format = source["format"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .context("format must be a nonempty string")?;
    let role = source["graph"]
        .as_str()
        .context("graph must name a release file")?;
    let digest = release
        .get(role)
        .and_then(|object| object["sha256"].as_str())
        .with_context(|| format!("graph {role} is not a file of the target release"))?;
    let buckets = source["buckets"]
        .as_array()
        .filter(|b| {
            !b.is_empty()
                && b.iter().all(|n| {
                    n.as_u64()
                        .is_some_and(|n| n > 0 && n <= u64::from(u32::MAX))
                })
        })
        .context("buckets must be a nonempty list of positive uint32")?;
    let mut budget = json!({});
    for key in ["seconds", "memory_mib"] {
        let value = source["budget"][key]
            .as_u64()
            .filter(|n| *n > 0)
            .with_context(|| format!("budget.{key} must be a positive integer"))?;
        budget[key] = json!(value);
    }
    ensure!(
        !plan["state_spec"].is_null(),
        "a program source needs the target state_spec"
    );
    Ok(json!({
        "format": format,
        "graph": format!("@release/{role}"),
        "digest": format!("sha256:{digest}"),
        "buckets": buckets,
        "budget": budget,
    }))
}

#[allow(clippy::too_many_arguments)] // Each argument is an independent input of one binding.
pub fn bind(
    entry: &Entry,
    id: &str,
    queue: &Value,
    profile: Option<&str>,
    config: &Value,
    extension: &Value,
    bindings: &contracts::StageBindings,
) -> Result<Option<(Value, Value)>> {
    let provider = devices::native_target(queue, config, extension);
    let target = config.as_object().context("invalid target")?;
    let candidate =
        profile.map_or_else(|| id.to_owned(), |p| format!("{id}@profile={}", escape(p)));
    let tasks = config
        .get("tasks")
        .cloned()
        .unwrap_or_else(|| json!(entry.spec.tasks));
    ensure!(
        tasks.as_array().is_some_and(|ts| !ts.is_empty()
            && ts.iter().all(|t| t.as_str().is_some_and(|s| entry
                .spec
                .tasks
                .iter()
                .any(|a| a == s)))),
        "{}: target tasks must be a nonempty subset of package tasks",
        entry.spec.model
    );
    let mut release = serde_json::to_value(&entry.objects)?;
    if let Some(roles) = target.get("files") {
        let named = roles.as_array().filter(|roles| {
            roles
                .iter()
                .all(|role| role.as_str().is_some_and(|s| entry.objects.contains_key(s)))
        });
        let named = named.context("target files must be a subset of the package release")?;
        release
            .as_object_mut()
            .unwrap()
            .retain(|name, _| name == DECLARATION || named.contains(&json!(name)));
    }
    let release_map = release.as_object().cloned().unwrap_or_default();
    ensure!(
        provider.is_some() || !target.contains_key("provider_options"),
        "missing native device binding"
    );
    worker_launch::choose(target, provider.is_some(), DECLARATION, &release_map)?;
    let mut plan = json!({
        "model": entry.spec.model, "id": format!("{}@{}@{candidate}",entry.spec.model,entry.revision),
        "compute": [id], "tasks": tasks, "requires": {id:target.get("requires").cloned().unwrap_or(json!([]))}
    });
    envelope(&mut plan, target, profile, id, &queue["memory_domains"])?;
    if plan["quality"].is_null() {
        if let Some(q) = &entry.spec.quality {
            plan["quality"] = q.clone()
        }
    }
    let mut options = if let Some(provider) = &provider {
        let Some(options) = (provider.bind)(config, queue, &release, &mut plan)? else {
            return Ok(None);
        };
        options
    } else {
        json!({})
    };
    if let Some(codec) = super::checkpoint::codec(config, &plan, &entry.revision, bindings)? {
        options["input_snapshot_codec"] = codec;
    }
    if let Some(timeout) = target.get("worker_timeout_ms") {
        ensure!(
            timeout.as_u64().is_some_and(|ms| ms > 0),
            "{}: worker_timeout_ms must be a positive uint64",
            entry.spec.model
        );
        options["worker_timeout_ms"] = timeout.clone();
    }
    options["revision"] = json!(entry.revision);
    if let Some(source) = target.get("program_source") {
        options["program_source"] = program_source(source, &release_map, &plan)
            .with_context(|| format!("{}: invalid program_source", entry.spec.model))?;
    }
    let program = if let Some(worker) = target.get("native_worker") {
        let worker = worker.as_str().context("invalid native_worker")?;
        release[worker]["executable"] = json!(true);
        if let Some(extra) = target.get("worker_options") {
            let extra = extra
                .as_object()
                .context("worker_options must be a JSON object")?;
            let options = options.as_object_mut().context("invalid worker options")?;
            // Platform-owned keys (entry, revision, codec, timeout) win over package options.
            for (key, value) in extra {
                options.entry(key.clone()).or_insert_with(|| value.clone());
            }
        }
        options["entry"] = json!(format!("@release/{DECLARATION}"));
        plan["plugin"] = if provider.is_some() || target.contains_key("provider_options") {
            json!(format!("muxrt-native-v1@{}@{candidate}", entry.revision))
        } else {
            json!(format!("muxrt-native-v1@{id}@{}", escape(worker)))
        };
        json!({"program":format!("@release/{worker}"), "env":queue.get("worker_env").cloned().unwrap_or(json!({}))})
    } else {
        let provider = provider.context("missing native worker provider")?;
        plan["plugin"] = json!(provider.plugin);
        json!({"program": (provider.worker)(),
            "env": queue.get("worker_env").cloned().unwrap_or(json!({}))})
    };
    plan["options"] = options;
    plan["release"] = release;
    let release_map = plan["release"].as_object().cloned().unwrap_or_default();
    plugin_core::declare::configure(
        plan.as_object_mut().expect("plan is an object"),
        target,
        &release_map,
    )?;
    serde_json::from_value::<contracts::Plan>(plan.clone())
        .context("invalid native package target")?;
    Ok(Some((program, plan)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_binding_preserves_opening_work() {
        let mut plan = json!({"tasks":["frames"]});
        let target = json!({
            "step_batch":{"frames":4},"open_batch":["frames"],
            "open_batch_work":{"frames":{"pointer":"/data","limit":64,"padded":true}}
        });
        envelope(
            &mut plan,
            target.as_object().unwrap(),
            None,
            "cpu:0",
            &json!(["cpu:0"]),
        )
        .unwrap();
        assert_eq!(plan["open_batch_work"], target["open_batch_work"]);
    }

    #[test]
    fn budget_matches_the_reference_on_every_case() {
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("../../tests/budget_cases.json")).unwrap();
        let mut mismatches = Vec::new();
        for case in &cases {
            let mut declared = case["declared"].clone();
            let accepted = budget(
                &mut declared,
                case["device"].as_str().unwrap(),
                &case["domains"],
            )
            .is_ok();
            if accepted != case["accept"].as_bool().unwrap() {
                mismatches.push(format!(
                    "{}: expected={} rust={accepted}",
                    case["name"], case["accept"]
                ));
            }
        }
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    }

    /// `contracts::Plan` is what the worker actually receives, so a target is valid for the
    /// native path when its envelope copies cleanly and the result deserializes as a plan.
    #[test]
    fn envelope_matches_the_reference_on_every_case() {
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("../../tests/envelope_cases.json")).unwrap();
        let mut mismatches = Vec::new();
        for case in &cases {
            let target = case["target"].as_object().unwrap();
            let mut plan = json!({
                "model": "m", "id": "m@r@cuda:0", "compute": ["cuda:0"], "tasks": ["run"],
                "requires": {"cuda:0": []}, "plugin": "p", "options": {}
            });
            let accepted = envelope(
                &mut plan,
                target,
                None,
                "cuda:0",
                &json!(["cuda:0", "host"]),
            )
            .and_then(|()| Ok(serde_json::from_value::<contracts::Plan>(plan)?))
            .is_ok();
            if accepted != case["accept"].as_bool().unwrap() {
                mismatches.push(format!(
                    "{}: expected={} rust={accepted}",
                    case["name"], case["accept"]
                ));
            }
        }
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    }

    /// A target's `state_spec` reaches the plan, where the host checks program receipts
    #[test]
    fn envelope_carries_the_target_state_spec_and_execution_plan() {
        let spec = json!({"groups": [{"kind": "sliding", "layers": 1, "window": 4,
            "bytes_per_token": 10, "dtype": "bf16", "format": "swa"}]});
        let target = json!({"resident_mib": {"host": 1}, "session_mib": {},
            "work_mib": {"host": 1}, "state_spec": spec,
            "execution_plan":{"version":1,"states":{"state":{"group":0,"recovery":"exact"}},
                "tasks":{"run":{"entry":"step","phases":{"step":{"terminal":true,"next":[],
                    "nodes":[{"id":"out","op":"run","write":"state"}]}}}}}});
        let mut plan = json!({
            "model": "m", "id": "m@r@cuda:0", "compute": ["cuda:0"], "tasks": ["run"],
            "requires": {"cuda:0": []}, "plugin": "p", "options": {}
        });
        envelope(
            &mut plan,
            target.as_object().unwrap(),
            None,
            "cuda:0",
            &json!(["cuda:0", "host"]),
        )
        .unwrap();
        assert_eq!(plan["state_spec"], spec);
        let plan: contracts::Plan = serde_json::from_value(plan).unwrap();
        assert!(plan.state_spec.is_some());
        assert!(plan.execution_plan.is_some());
        plan.validate_execution_plan().unwrap();
    }
}
