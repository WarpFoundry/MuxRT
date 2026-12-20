//! Turn a selected package target into an ABI 1 worker and scheduler plan.
use super::{
    device_binder, devices,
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

#[allow(clippy::too_many_arguments)] // Each argument is an independent input of one binding.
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
    let provider = devices::native_target(queue, config, extension);
    let launch = Launch {
        entry,
        root: None,
        python: worker_launch::interpreter(worker_python, extension),
        python_pinned: worker_python.is_some(),
        extension,
        binder: device_binder::adapter,
    };
    match bind_in(&launch, id, queue, profile, config, provider, bindings) {
        // The device provider declined the target: it is not a candidate on this device.
        Err(error) if error.downcast_ref::<device_binder::Declined>().is_some() => Ok(None),
        bound => bound,
    }
}

pub(super) struct Launch<'a> {
    pub entry: &'a Entry,
    /// The MuxRT checkout holding the Python worker scripts. `None` locates it on first use, so
    /// native targets never depend on it and Python targets fail with the lookup error.
    pub root: Option<&'a std::path::Path>,
    pub python: std::path::PathBuf,
    pub python_pinned: bool,
    /// The deployment extension, which may select a third-party device provider.
    pub extension: &'a Value,
    /// Reaches the Python device provider that owns a target's `provider_options` when no
    /// native provider does.
    pub binder: device_binder::Binder,
}

impl Launch<'_> {
    fn runtime_root(&self) -> Result<std::path::PathBuf> {
        match self.root {
            Some(root) => Ok(root.to_path_buf()),
            None => worker_launch::root().context("locate the Python worker scripts"),
        }
    }
}

/// Plan one package target. Only a target whose `provider_options` belong to a Python device
/// provider starts another process: the provider's `bind_package` hook, through `ctx.binder`.
/// A provider that declines the target fails with [`device_binder::Declined`].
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

pub(super) fn bind_in(
    ctx: &Launch,
    id: &str,
    queue: &Value,
    profile: Option<&str>,
    config: &Value,
    provider: Option<devices::NativeTarget>,
    bindings: &contracts::StageBindings,
) -> Result<Option<(Value, Value)>> {
    let entry = ctx.entry;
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
    let binding = match provider {
        None if target.contains_key("provider_options") => Some(device_binder::bind_device(
            ctx.binder,
            ctx.extension,
            id,
            queue,
            target,
            &release,
        )?),
        _ => None,
    };
    let bound_target;
    let target = match &binding {
        Some(binding) => {
            bound_target = binding.apply(target);
            &bound_target
        }
        None => target,
    };
    let device_worker = binding.as_ref().and_then(|b| b.worker.clone());
    let device_options = binding
        .as_ref()
        .map_or_else(|| json!({}), |b| b.options.clone());
    let kind = worker_launch::choose(
        target,
        provider.is_some() || device_worker.is_some(),
        DECLARATION,
        &release_map,
    )?;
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
    let mut python_command = None;
    let mut options = if let Some(provider) = &provider {
        let Some(options) = (provider.bind)(config, queue, &release, &mut plan)? else {
            return Ok(None);
        };
        options
    } else if matches!(
        kind,
        worker_launch::Worker::PythonAbi | worker_launch::Worker::PythonPackage
    ) {
        let default = entry
            .spec
            .extra
            .get("entrypoint")
            .and_then(Value::as_str)
            .unwrap_or("");
        let (name, command, options) = worker_launch::python_worker(
            &kind,
            target,
            &ctx.python,
            &ctx.runtime_root()?,
            queue.get("worker_env").cloned().unwrap_or(json!({})),
            &entry.revision,
            &candidate,
            id,
            DECLARATION,
            default,
            &release_map,
            device_options,
        )?;
        let name = if ctx.python_pinned {
            format!("{name}@python={}", escape(&ctx.python.to_string_lossy()))
        } else {
            name
        };
        plan["plugin"] = json!(name);
        python_command = Some(command);
        options
    } else {
        device_options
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
    let program = if let Some(command) = python_command {
        command
    } else if let Some(worker) = target.get("native_worker") {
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
        // A device provider's launch settings carry over; the release worker is the program.
        let mut command = match (&device_worker, &binding) {
            (Some(_), Some(binding)) if binding.command.is_object() => binding.command.clone(),
            _ => json!({}),
        };
        let mut env = queue.get("worker_env").cloned().unwrap_or(json!({}));
        if let Some(extra) = command.get("env").and_then(Value::as_object) {
            let env = env.as_object_mut().context("invalid worker_env")?;
            env.extend(extra.clone());
        }
        command["program"] = json!(format!("@release/{worker}"));
        command["env"] = env;
        command
    } else if let (Some(worker), Some(binding)) = (&device_worker, &binding) {
        // The device provider supplies the whole worker.
        let pinned = ctx.python_pinned
            && binding.command["program"].as_str() == Some(&*ctx.python.to_string_lossy());
        plan["plugin"] = json!(if pinned {
            format!("{worker}@python={}", escape(&ctx.python.to_string_lossy()))
        } else {
            worker.clone()
        });
        binding.command.clone()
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
    use std::collections::BTreeMap;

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

    /// The recorded host device provider (`linux-host`) has no `bind_package` hook.
    fn no_bind_package(request: &Value) -> Result<Value> {
        assert_eq!(request["provider"], "linux-host");
        Ok(json!({"missing": true}))
    }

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

    /// A target's `state_spec` reaches the plan, where the host checks program receipts
    /// against it. The Python planner copies it the same way (`tests/plugins/budget_parity.py`).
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

    /// `runtime.planning.targets.build_target` recorded these targets. The native planner must
    /// accept and reject the same ones, produce the same plan and command, and give the same
    /// error text.
    #[test]
    fn package_targets_plan_as_the_python_planner_did() {
        let recorded: Value =
            serde_json::from_str(include_str!("../../tests/package_target_cases.json")).unwrap();
        let objects: BTreeMap<String, super::super::index::Artifact> =
            serde_json::from_value(recorded["release"].clone()).unwrap();
        let spec: super::super::Manifest = serde_json::from_value(json!({
            "abi": 1, "model": recorded["spec"]["model"], "tasks": recorded["spec"]["tasks"],
            "files": [], "targets": {}, "entrypoint": recorded["spec"]["entrypoint"],
        }))
        .unwrap();
        let entry = Entry {
            spec,
            objects,
            revision: "r1".into(),
            cached_only: false,
        };
        let root = std::path::PathBuf::from(recorded["root"].as_str().unwrap());
        let launch = Launch {
            entry: &entry,
            root: Some(&root),
            python: recorded["python"].as_str().unwrap().into(),
            python_pinned: false,
            extension: &Value::Null,
            binder: no_bind_package,
        };
        let mut mismatches = Vec::new();
        for case in recorded["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let result = bind_in(
                &launch,
                case["device"].as_str().unwrap(),
                &recorded["queue"],
                case["profile"].as_str(),
                &case["target"],
                None,
                &Default::default(),
            );
            let expect = &case["expect"];
            match (expect.get("ok"), result) {
                (Some(ok), Ok(Some((command, plan)))) => {
                    let mut plan = plan;
                    let plugin = plan["plugin"].as_str().unwrap().to_owned();
                    plan.as_object_mut().unwrap().remove("plugin");
                    let mut want = ok["plan"].clone();
                    let want_plugin = want["plugin"].as_str().unwrap().to_owned();
                    want.as_object_mut().unwrap().remove("plugin");
                    if plugin != want_plugin {
                        mismatches.push(format!("{name}: plugin {plugin} != {want_plugin}"));
                    }
                    if command != ok["command"] {
                        mismatches.push(format!("{name}: command {command} != {}", ok["command"]));
                    }
                    if plan != want {
                        mismatches.push(format!("{name}: plan {plan}\n   != {want}"));
                    }
                }
                (Some(_), Ok(None)) => mismatches.push(format!("{name}: declined to bind")),
                (Some(_), Err(error)) => mismatches.push(format!("{name}: rejected: {error:#}")),
                (None, Ok(_)) => mismatches.push(format!(
                    "{name}: accepted, python rejected with {}",
                    expect["error"]
                )),
                (None, Err(error)) => {
                    if expect["loose"] == true {
                        continue;
                    }
                    let want = expect["error"].as_str().unwrap();
                    let want = want.split_once(": ").map_or(want, |(_, m)| m);
                    if format!("{error:#}") != want {
                        mismatches.push(format!("{name}: {error:#}\n   != {want}"));
                    }
                }
            }
        }
        assert!(mismatches.is_empty(), "\n{}", mismatches.join("\n"));
    }

    #[test]
    fn a_pinned_interpreter_is_part_of_the_worker_identity() {
        let objects: BTreeMap<String, super::super::index::Artifact> = BTreeMap::new();
        let spec: super::super::Manifest = serde_json::from_value(json!({
            "abi": 1, "model": "m", "tasks": ["a"], "files": [], "targets": {}, "entrypoint": "p:f"
        }))
        .unwrap();
        let mut objects = objects;
        for name in [DECLARATION, "p.py"] {
            objects.insert(
                name.into(),
                serde_json::from_value(json!({"source":"/s","sha256":"h","size":1})).unwrap(),
            );
        }
        let entry = Entry {
            spec,
            objects,
            revision: "r".into(),
            cached_only: false,
        };
        let queue = json!({"provider":"linux-host","memory_domains":["cpu:0"]});
        let target = json!({"resident_mib":{"cpu:0":1},"work_mib":{},"session_mib":{}});
        let plugin = |python: &str, pinned: bool| {
            let launch = Launch {
                entry: &entry,
                root: Some(std::path::Path::new("/r")),
                python: python.into(),
                python_pinned: pinned,
                extension: &Value::Null,
                binder: no_bind_package,
            };
            let (_, plan) = bind_in(
                &launch,
                "cpu:0",
                &queue,
                None,
                &target,
                None,
                &Default::default(),
            )
            .unwrap()
            .unwrap();
            plan["plugin"].as_str().unwrap().to_owned()
        };
        assert_eq!(plugin("/usr/bin/python3", false), "muxrt-model-v1@cpu:0");
        assert_eq!(
            plugin("/opt/py 3/bin/python", true),
            "muxrt-model-v1@cpu:0@python=%2Fopt%2Fpy%203%2Fbin%2Fpython"
        );
    }

    #[test]
    fn an_unset_root_resolves_to_the_checkout_instead_of_a_relative_path() {
        let mut objects: BTreeMap<String, super::super::index::Artifact> = BTreeMap::new();
        for name in [DECLARATION, "p.py"] {
            objects.insert(
                name.into(),
                serde_json::from_value(json!({"source":"/s","sha256":"h","size":1})).unwrap(),
            );
        }
        let spec: super::super::Manifest = serde_json::from_value(json!({
            "abi": 1, "model": "m", "tasks": ["a"], "files": [], "targets": {}, "entrypoint": "p:f"
        }))
        .unwrap();
        let entry = Entry {
            spec,
            objects,
            revision: "r".into(),
            cached_only: false,
        };
        let launch = Launch {
            entry: &entry,
            root: None,
            python: "/py".into(),
            python_pinned: false,
            extension: &Value::Null,
            binder: no_bind_package,
        };
        let queue = json!({"provider":"linux-host","memory_domains":["cpu:0"]});
        let target = json!({"resident_mib":{"cpu:0":1},"work_mib":{},"session_mib":{}});
        let (command, _) = bind_in(
            &launch,
            "cpu:0",
            &queue,
            None,
            &target,
            None,
            &Default::default(),
        )
        .unwrap()
        .unwrap();
        let script = std::path::PathBuf::from(command["args"][0].as_str().unwrap());
        assert!(
            script.is_absolute() && script.is_file(),
            "{}",
            script.display()
        );
    }
}
