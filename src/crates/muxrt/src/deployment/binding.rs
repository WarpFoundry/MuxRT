//! Turn a selected package target into an ABI 1 worker and scheduler plan.
use super::{
    bridge, devices,
    index::{Entry, DECLARATION},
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
            "invalid MiB budget for {k}"
        )
    }
    Ok(())
}

/// Same JSON Pointer grammar as `runtime.planning.resources.valid_pointer`.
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
                arrays.as_object().is_some_and(|a| a
                    .iter()
                    .all(|(path, limit)| valid_pointer(path) && limit.is_u64())),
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
        "step_ms",
        "load_ms",
        "fetch_ms",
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

pub fn bind(
    entry: &Entry,
    id: &str,
    queue: &Value,
    profile: Option<&str>,
    config: &Value,
    extension: &Value,
    worker_python: Option<&std::path::Path>,
    bindings: &contracts::StageBindings,
) -> Result<Option<(Value, Value)>> {
    let target = config.as_object().context("invalid target")?;
    let provider = devices::native_target(queue, config, extension);
    if (config.get("native_worker").is_none() && provider.is_none())
        || (config.get("provider_options").is_some() && provider.is_none())
    {
        let args = json!({
            "spec": entry.spec, "revision": entry.revision, "release": entry.objects,
            "device": id, "queue": queue, "profile": profile, "target": config, "extension": extension,
            "python": worker_python
        });
        let result = bridge::bind(&args)?;
        return Ok(if result.is_null() {
            None
        } else {
            Some((result["command"].clone(), result["plan"].clone()))
        });
    }
    ensure!(
        !target.contains_key("result_encoder"),
        "result_encoder requires a Python worker"
    );
    ensure!(
        ["python_worker", "entrypoint", "worker_options"]
            .iter()
            .all(|k| !target.contains_key(*k))
            && !plugin_core::legacy::ROLES
                .iter()
                .any(|r| r.field != "result_encoder" && target.contains_key(r.field)),
        "conflicting worker declarations"
    );
    let mut release = serde_json::to_value(&entry.objects)?;
    if let Some(roles) = target.get("files") {
        let roles = roles.as_array().context("invalid target files")?;
        ensure!(
            roles
                .iter()
                .all(|role| role.as_str().is_some_and(|s| entry.objects.contains_key(s))),
            "missing target files"
        );
        release
            .as_object_mut()
            .unwrap()
            .retain(|name, _| name == DECLARATION || roles.contains(&json!(name)));
    }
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
        "invalid package target tasks"
    );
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
            "worker_timeout_ms must be a positive uint64"
        );
        options["worker_timeout_ms"] = timeout.clone();
    }
    options["revision"] = json!(entry.revision);
    let program = if let Some(worker) = target.get("native_worker") {
        let worker = worker.as_str().context("invalid native_worker")?;
        ensure!(
            worker != DECLARATION && release.get(worker).is_some(),
            "native_worker missing from target files"
        );
        release[worker]["executable"] = json!(true);
        options["entry"] = json!(format!("@release/{DECLARATION}"));
        plan["plugin"] = if provider.is_some() {
            json!(format!("muxrt-native-v1@{}@{candidate}", entry.revision))
        } else {
            json!(format!("muxrt-native-v1@{id}@{}", escape(worker)))
        };
        json!(format!("@release/{worker}"))
    } else {
        let provider = provider.context("missing native worker provider")?;
        plan["plugin"] = json!(provider.plugin);
        json!((provider.worker)())
    };
    plan["options"] = options;
    plan["release"] = release;
    serde_json::from_value::<contracts::Plan>(plan.clone())
        .context("invalid native package target")?;
    let command =
        json!({"program":program,"env":queue.get("worker_env").cloned().unwrap_or(json!({}))});
    Ok(Some((command, plan)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Python planner (`runtime.planning.resources.budget`) generated these cases.
    /// Both planners must accept and reject the same declarations.
    #[test]
    fn budget_matches_the_python_planner_on_every_case() {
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
                    "{}: python={} rust={accepted}",
                    case["name"], case["accept"]
                ));
            }
        }
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    }

    /// `contracts::Plan` is what the worker actually receives, so a target is valid for the
    /// native path when its envelope copies cleanly and the result deserializes as a plan.
    #[test]
    fn envelope_matches_the_python_planner_on_every_case() {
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
                    "{}: python={} rust={accepted}",
                    case["name"], case["accept"]
                ));
            }
        }
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    }
}
