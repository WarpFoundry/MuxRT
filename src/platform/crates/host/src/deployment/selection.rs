//! One placement and ranking policy for the service, CLI and native SDK.
use super::{
    binding,
    index::{Artifact, Entry},
    Row,
};
mod joint;
mod variants;
use anyhow::{bail, ensure, Context, Result};
pub(super) use joint::select;
use serde_json::{json, Value};
use std::path::Path;
pub(super) use variants::specialize;

fn capacity(p: &Value) -> u64 {
    p["max_sessions"].as_u64().unwrap_or_else(|| {
        ["batch", "step_batch"]
            .iter()
            .filter_map(|k| p[k].as_object())
            .flat_map(|m| m.values())
            .filter_map(Value::as_u64)
            .chain(p["decode_batch"].as_u64())
            .max()
            .unwrap_or(1)
            .max(1)
    })
}
fn profile_matches(row: &Row, profile: Option<&str>, has_decoder: bool) -> bool {
    match row.profile.as_deref() {
        Some(wanted) => profile == Some(wanted),
        None => profile.is_none() || !has_decoder,
    }
}

fn policy(p: &Value, row: &Row) -> bool {
    p["model"] == row.model
        && profile_matches(
            row,
            p["profile"].as_str(),
            p["options"].get("speculative_decoding").is_some(),
        )
        && row
            .task
            .as_ref()
            .is_none_or(|t| p["tasks"].as_array().is_some_and(|v| v.contains(&json!(t))))
        && p["context"].as_u64().unwrap_or(0) >= row.min_context.unwrap_or(0)
        && capacity(p) >= row.max_sessions.unwrap_or(1)
        && row.quality.as_ref().is_none_or(|q| {
            p["quality"]["suite"] == q.suite
                && p["quality"]["score"].as_f64().is_some_and(|s| s >= q.score)
        })
}
pub(super) fn resolve_stages(
    target: &Value,
    id: &str,
    queue: &Value,
) -> Result<contracts::StageBindings> {
    if target.get("stage_composition").is_none() && target.get("plugin_warmup_cases").is_none() {
        return Ok(Default::default());
    }
    let composition: Option<contracts::StageComposition> = target
        .get("stage_composition")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .context("invalid stage composition")?;
    let unconditional = target
        .get("plugin_warmups")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    if let Some(cases) = target.get("plugin_warmup_cases") {
        contracts::validate_probe_cases(
            &serde_json::from_value(cases.clone())?,
            &unconditional,
            composition.as_ref(),
        )?;
    }
    if let Some(composition) = composition {
        let device: contracts::ComputeDevice = serde_json::from_value(queue.clone())?;
        return composition.placement(
            &[id.to_owned()],
            &unconditional,
            contracts::MemoryBacking::fixed(device.pool_domain(id)?),
        );
    }
    Ok(Default::default())
}

// Every declared u64 latency ranks before the missing estimate.
type Rank = (u128, u128, usize, String);
pub(super) struct Candidate {
    rank: Rank,
    peak: contracts::Memory,
    command: Value,
    plan: Value,
}

fn latency(plan: &Value) -> u128 {
    plan["step_ms"].as_u64().map_or(u128::MAX, u128::from)
}

fn accelerator_class<'a>(id: &str, queue: &'a Value) -> Option<&'a str> {
    if let Some(class) = super::devices::accelerator_class(id) {
        Some(class)
    } else {
        queue["device_class"].as_str()
    }
}

// Compare the bound plan with physical domain budgets, before ranking by
// latency or download cost. Live availability and leases belong to launch.
fn fit(plan: &mut Value, row: &Row, budgets: &Value) -> Result<contracts::Memory> {
    plan["max_sessions"] = json!(row.max_sessions.unwrap_or_else(|| capacity(plan)));
    // Older bridge requests supplied only compute queues.
    if budgets.is_null() {
        return Ok(Default::default());
    }
    let bound: contracts::Plan = serde::Deserialize::deserialize(&*plan)?;
    let costs = bound.fixed_peak();
    for (domain, &peak) in &costs {
        if peak == 0 {
            continue;
        }
        let limit = budgets[domain]
            .as_u64()
            .with_context(|| format!("missing capacity for {domain}"))?;
        ensure!(
            peak <= limit,
            "{} requires {peak} MiB on {domain}, capacity {limit} MiB",
            bound.id
        );
    }
    Ok(costs)
}

pub(super) fn candidates(
    entries: &[Entry],
    row: &Row,
    inventory: &Value,
    cache: &Path,
    extension: &Value,
) -> Result<Vec<Candidate>> {
    let queues = &inventory["compute_devices"];
    let device = row.device.as_deref().unwrap_or("gpu");
    ensure!(
        matches!(device, "gpu" | "npu")
            || matches!(
                accelerator_class(device, &queues[device]),
                Some("gpu" | "npu")
            ),
        "unsupported placement {device}"
    );
    let devices: Vec<_> = queues
        .as_object()
        .context("missing compute inventory")?
        .iter()
        .filter(|(id, q)| {
            q["ready"] == true
                && match device {
                    "gpu" | "npu" => accelerator_class(id, q) == Some(device),
                    _ => id.as_str() == device,
                }
        })
        .collect();
    ensure!(
        !devices.is_empty(),
        "requested device unavailable for {} ({device})",
        row.model
    );
    let mut choices = Vec::new();
    let mut errors = Vec::new();
    let mut incompatible = Vec::new();
    for (order, entry) in entries.iter().enumerate().filter(|(_, e)| {
        e.spec.model == row.model && row.revision.as_ref().is_none_or(|r| r == &e.revision)
    }) {
        for &(id, q) in &devices {
            let Some(config) = q["provider"]
                .as_str()
                .and_then(|provider| entry.spec.targets.get(provider))
            else {
                continue;
            };
            let configs = config
                .as_array()
                .map_or_else(|| std::slice::from_ref(config), Vec::as_slice);
            let mut profiles = std::collections::BTreeSet::new();
            ensure!(!configs.is_empty(), "empty target profiles");
            for target in configs {
                let profile = if config.is_array() {
                    let p = target["profile"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .context("missing target profile")?;
                    ensure!(profiles.insert(p), "duplicate target profile");
                    Some(p)
                } else {
                    None
                };
                if !profile_matches(row, profile, target.get("speculative_decoding").is_some()) {
                    continue;
                }
                if let Some(tags) = target.get("requires") {
                    if !tags
                        .as_array()
                        .context("invalid target features")?
                        .iter()
                        .all(|t| {
                            q["features"]
                                .as_array()
                                .is_some_and(|items| items.contains(t))
                        })
                    {
                        continue;
                    }
                }
                let resolved = specialize(target, q)?;
                let target = resolved.as_ref();
                let bindings = match resolve_stages(target, id, q) {
                    Ok(bindings) => bindings,
                    Err(reason) => {
                        incompatible.push(format!("{} on {id}: {reason}", entry.revision));
                        continue;
                    }
                };
                let (command, mut p) =
                    match binding::bind(entry, id, q, profile, target, extension, &bindings) {
                        Ok(Some(bound)) => bound,
                        Ok(None) => continue,
                        Err(err) => {
                            errors.push(err.to_string());
                            continue;
                        }
                    };
                if !policy(&p, row) {
                    continue;
                }
                let peak = match fit(&mut p, row, &inventory["devices"]) {
                    Ok(peak) => peak,
                    Err(reason) => {
                        incompatible.push(format!("{} on {id}: {reason}", entry.revision));
                        continue;
                    }
                };
                let mut missing = 0u128;
                let mut incomplete = false;
                for obj in p["release"]
                    .as_object_mut()
                    .context("missing bound release")?
                    .values_mut()
                {
                    let artifact: Artifact = serde_json::from_value(obj.clone())?;
                    let file = artifact.cached(cache);
                    if !file.is_file() {
                        missing += u128::from(artifact.size);
                        incomplete = true
                    }
                    if entry.cached_only {
                        obj["source"] = json!(file)
                    }
                }
                if entry.cached_only && incomplete {
                    continue;
                }
                let rank = (
                    latency(&p),
                    missing,
                    order,
                    p["id"].as_str().context("missing plan ID")?.to_owned(),
                );

                let reason = if entry.cached_only {
                    "cached_compatible_release"
                } else {
                    "compatible_release"
                };
                p["options"]["muxrt_resolution"] = json!({"route":"optimized","reason":reason});
                choices.push(Candidate {
                    rank,
                    command,
                    peak,
                    plan: p,
                });
            }
        }
    }
    if choices.is_empty() {
        ensure!(
            errors.is_empty(),
            "release binding failed: {}",
            errors.join("; ")
        );
        if row.fallback_package.is_none() || row.revision.is_some() {
            if !incompatible.is_empty() {
                bail!(
                    "no compatible optimized release for {}: {}",
                    row.model,
                    incompatible.join("; ")
                );
            }
            bail!("no compatible optimized release for {}", row.model)
        }
        let filtered: serde_json::Map<_, _> = devices
            .iter()
            .map(|(id, q)| (id.to_string(), (*q).clone()))
            .collect();
        let package = row
            .fallback_package
            .as_deref()
            .context("missing fallback")?;
        let result = super::fallback::describe(package, row, &filtered, extension)?
            .context("missing fallback manifest")?;
        let mut rejected: Vec<String> = result
            .get("rejected")
            .map(|value| serde_json::from_value(value.clone()))
            .transpose()?
            .unwrap_or_default();
        for candidate in result["plans"]
            .as_array()
            .context("missing fallback plans")?
            .iter()
            .filter(|p| policy(p, row))
        {
            let id = candidate["compute"][0]
                .as_str()
                .context("missing fallback queue")?;
            let mut bound = candidate.clone();
            match resolve_stages(candidate, id, &queues[id])
                .and_then(|_| fit(&mut bound, row, &inventory["devices"]))
            {
                Ok(peak) => {
                    let key = bound["plugin"]
                        .as_str()
                        .context("missing fallback worker")?;
                    let command = result["workers"][key].clone();
                    let id = bound["id"].as_str().context("missing plan ID")?.to_owned();
                    bound["plugin"] = json!(format!("{key}@fallback@{id}"));
                    bound["options"]["muxrt_resolution"] =
                        json!({"route":"fallback","reason":"no_eligible_optimized_release"});
                    choices.push(Candidate {
                        rank: (latency(&bound), 0, 0, id),
                        command,
                        plan: bound,
                        peak,
                    });
                }
                Err(reason) => rejected.push(reason.to_string()),
            }
        }
        if choices.is_empty() {
            if rejected.is_empty() {
                bail!("incompatible fallback package");
            }
            bail!("incompatible fallback package: {}", rejected.join("; "));
        }
    }
    choices.sort_by(|a, b| a.rank.cmp(&b.rank));
    for Candidate { plan, .. } in &mut choices {
        // Match the source identity before assigning the public route. Keep the artifact revision unchanged.
        if let Some(route) = &row.served_as {
            let id = plan["id"].as_str().context("missing plan ID")?;
            plan["id"] = json!(format!("{id}@serve={}", binding::escape(route)));
            plan["model"] = json!(route);
            plan["options"]["muxrt_resolution"]["source_model"] = json!(row.model);
        }
        if let Some(cpus) = &row.worker_cpus {
            plan["worker_cpus"] = json!(cpus);
        }
        let headroom = row
            .outside_pool_mib
            .or_else(|| plan["fixed_memory"]["outside_pool_mib"].as_u64())
            .unwrap_or(192);
        plan["fixed_memory"] = json!({"outside_pool_mib":headroom});
    }
    if row.profile.is_none() && row.release_index.is_none() {
        link_profiles(&mut choices, queues)?;
    }
    Ok(choices)
}

// Cross-profile calibration replays the base plan's expanded batches.
// A packed alternative may admit longer rows if its total grant still
// covers every such batch. Compare copies only. The bound plan keeps
// its actual range and work cap when it wins placement or calibration.
fn compatible_openings(base: &Value, other: &Value) -> bool {
    if base["open_batch_expand"] == other["open_batch_expand"]
        && base["open_batch_work"] == other["open_batch_work"]
    {
        return true;
    }
    let (Ok(a), Ok(b)) = (
        serde_json::from_value::<contracts::Plan>(base.clone()),
        serde_json::from_value::<contracts::Plan>(other.clone()),
    ) else {
        return false;
    };
    if a.open_batch_expand.len() != b.open_batch_expand.len()
        || !a.open_batch_work.is_empty()
        || b.open_batch_work
            .keys()
            .any(|k| !a.open_batch_expand.contains_key(k))
    {
        return false;
    }
    a.open_batch_expand.iter().all(|(task, old)| {
        let Some(new) = b.open_batch_expand.get(task) else {
            return false;
        };
        if old.pointer != new.pointer || old.min_items != new.min_items {
            return false;
        }
        let Some(work) = b.open_batch_work.get(task) else {
            return old.max_items == new.max_items;
        };
        old.min_items > 0
            && new.max_items >= old.max_items
            && work.pointer == old.pointer
            && !work.padded
            && old
                .max_items
                .checked_mul(a.step_batch_limit(task))
                .is_some_and(|units| units as u64 <= work.limit.get())
    })
}

// Only the package can name an equivalent lower-memory profile. Link
// already bound and eligible candidates, never plans from timing files.
fn link_profiles(choices: &mut [Candidate], queues: &Value) -> Result<()> {
    for index in 0..choices.len() {
        let base = &choices[index];
        let Some(name) = base.plan["options"]["muxrt_smaller_profile"].as_str() else {
            continue;
        };
        if base.plan["options"].get("muxrt_resident_layouts").is_none() {
            continue;
        }
        let queue = base.plan["compute"][0].as_str().context("missing queue")?;
        let Some(other) = choices.iter().find(|c| {
            c.plan["profile"] == name
                && c.plan["compute"] == base.plan["compute"]
                && c.plan["options"]["revision"] == base.plan["options"]["revision"]
        }) else {
            continue;
        };
        let pool = queues[queue]["pool_domain"].as_str().unwrap_or(queue);
        let normalized = |mut plan: Value| {
            for key in [
                "id",
                "profile",
                "options",
                "requires",
                "open_batch_expand",
                "open_batch_work",
            ] {
                plan.as_object_mut().unwrap().remove(key);
            }
            if let Some(costs) = plan["resident_mib"].as_object_mut() {
                costs.remove(pool);
            }
            plan
        };
        ensure!(
            base.command == other.command
                && base.plan["profile"].is_string()
                && other.plan["options"].get("muxrt_resident_layout").is_none()
                && other.plan["resident_mib"][pool]
                    .as_u64()
                    .context("missing alternative cost")?
                    < base.plan["resident_mib"][pool]
                        .as_u64()
                        .context("missing base cost")?
                && compatible_openings(&base.plan, &other.plan)
                && normalized(base.plan.clone()) == normalized(other.plan.clone()),
            "incompatible smaller profile {name}"
        );
        // The embedded plan retains its own eligible layout offers. Never
        // merge profile-local IDs or expose the alternative to a worker.
        let alternative = other.plan.clone();
        choices[index].plan["options"]["muxrt_resolution"]["smaller_plan"] = alternative;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn packed_profile_preserves_every_base_expansion() {
        let base = json!({
            "id":"p","model":"m","plugin":"w","tasks":["frames"],"compute":["cpu:0"],
            "resident_mib":{},"session_mib":{},"work_mib":{},
            "step_batch":{"frames":4},"open_batch":["frames"],"open_batch_limit":{"frames":2},
            "open_batch_expand":{"frames":{"pointer":"/rows","min_items":2,"max_items":8}}
        });
        let mut packed = base.clone();
        packed["open_batch_expand"]["frames"]["max_items"] = json!(24);
        assert!(!compatible_openings(&base, &packed));
        packed["open_batch_work"] = json!({"frames":{"pointer":"/rows","limit":32,"padded":false}});
        assert!(compatible_openings(&base, &packed));
        assert!(compatible_openings(&packed, &packed));
        assert!(!compatible_openings(&packed, &base));
        for (field, value) in [
            ("limit", json!(31)),
            ("pointer", json!("/other")),
            ("padded", json!(true)),
        ] {
            let mut invalid = packed.clone();
            invalid["open_batch_work"]["frames"][field] = value;
            assert!(!compatible_openings(&base, &invalid));
        }
        for (field, value) in [
            ("max_items", json!(7)),
            ("min_items", json!(3)),
            ("pointer", json!("/other")),
        ] {
            let mut invalid = packed.clone();
            invalid["open_batch_expand"]["frames"][field] = value;
            assert!(!compatible_openings(&base, &invalid));
        }
        packed["open_batch_work"]["other"] = packed["open_batch_work"]["frames"].clone();
        assert!(!compatible_openings(&base, &packed));
    }

    fn candidate(profile: &str, latency: u64, resident: u64) -> Value {
        json!({"profile":profile,"native_worker":"worker","step_ms":latency,
               "max_sessions":4,"resident_mib":{"$device":resident},
               "session_mib":{"$device":5},"work_mib":{"$device":10}})
    }

    fn resolve(targets: Value, budget: u64, sessions: u64) -> Result<Value> {
        Ok(limited(targets, budget, sessions, json!({}))?["plans"][0].clone())
    }

    fn limited(targets: Value, budget: u64, sessions: u64, limits: Value) -> Result<Value> {
        resolve_rows(
            targets,
            budget,
            json!([{"path":"model","max_sessions":sessions}]),
            limits,
        )
    }

    fn resolve_rows(targets: Value, budget: u64, rows: Value, limits: Value) -> Result<Value> {
        resolve_input(
            targets,
            budget,
            json!({"models":rows,"memory_limits_mib":limits}),
        )
    }

    fn resolve_input(targets: Value, budget: u64, input: Value) -> Result<Value> {
        let entry = Entry {
            spec: serde_json::from_value(json!({
                "abi":1,"model":"sample","tasks":["generate"],"files":["worker"],
                "targets":{"cuda":targets}
            }))?,
            objects: serde_json::from_value(json!({
                "worker":{"source":"worker","sha256":"0".repeat(64),"size":1,"executable":true}
            }))?,
            revision: "r1".into(),
            cached_only: false,
        };
        let root = Path::new("/example");
        let packages = BTreeMap::from([(root.join("model"), entry)]);
        let catalog = super::super::resolve(
            input,
            json!({"devices":{"cuda:0":budget},"compute_devices":{"cuda:0":{
                "provider":"cuda","device_class":"gpu","ready":true,"memory_domains":["cuda:0"],
                "pool_domain":"cuda:0","features":[]}},
                "plugins":{},"plans":[],"prewarm":[]}),
            root,
            &json!({}),
            &packages,
        )?;
        Ok(catalog)
    }

    #[test]
    fn deployment_names_preserve_artifact_identity_and_split_instances() {
        let resolve =
            |rows| resolve_rows(json!([candidate("primary", 1, 80)]), 512, rows, json!({}));
        let a = json!({"path":"model","served_as":"left"});
        let b = json!({"path":"model","served_as":"right"});
        let catalog = resolve(json!([a, b])).unwrap();
        let plans = catalog["plans"].as_array().unwrap();
        assert_eq!(plans.len(), 2);
        assert_ne!(plans[0]["id"], plans[1]["id"]);
        assert_eq!(plans[0]["release"], plans[1]["release"]);
        for (plan, name) in plans.iter().zip(["left", "right"]) {
            assert_eq!(plan["model"], name);
            let receipt = &catalog["release_resolution"][plan["id"].as_str().unwrap()];
            assert_eq!(receipt["source_model"], "sample");
            assert_eq!(receipt["revision"], "r1");
        }
        let plain = json!({"path":"model"});
        let clash = json!({"path":"model","served_as":"sample"});
        for rows in [
            json!([a, a]),
            json!([plain, clash]),
            json!([clash, plain]),
            json!([{"path":"model","served_as":" "}]),
            json!([{"path":"model","model":"left","served_as":"left"}]),
        ] {
            assert!(resolve(rows).is_err());
        }
    }

    #[test]
    fn base_layouts_apply_to_all_models_without_reducing_pool_capacity() {
        let mut primary = candidate("a-fast", 1, 80);
        primary["worker_options"] = json!({
            "muxrt_smaller_profile":"compact",
            "muxrt_resident_layouts":[{"id":"opt","extra_mib":5,"requires":[]}],
            "custom":42
        });
        let compact = candidate("compact", 1, 60);
        let targets = json!([primary, compact]);
        let input = json!({"resident_layouts":"base","models":[
            {"path":"model","served_as":"left"},{"path":"model","served_as":"right"}
        ]});
        let result = resolve_input(targets.clone(), 500, input.clone()).unwrap();
        assert_eq!(result["devices"]["cuda:0"], 500);
        assert_eq!(result["plans"].as_array().unwrap().len(), 2);
        for plan in result["plans"].as_array().unwrap() {
            assert_eq!(plan["profile"], "a-fast");
            assert_eq!(plan["resident_mib"]["cuda:0"], 80);
            let opts = &plan["options"];
            assert_eq!(opts["custom"], 42);
            assert!(opts.get("muxrt_resident_layouts").is_none());
            assert!(opts.get("muxrt_smaller_profile").is_none());
            assert!(opts["muxrt_resolution"].get("smaller_plan").is_none());
        }
        let mut invalid = targets.clone();
        invalid[0]["worker_options"]["muxrt_resident_layouts"][0]["extra_mib"] = json!(0);
        assert!(resolve_input(invalid, 500, input.clone()).is_err());
        let mut typo = input;
        typo["resident_layouts"] = json!("off");
        assert!(resolve_input(targets, 500, typo).is_err());
    }

    #[test]
    fn layout_offers_follow_the_placed_profile() {
        let mut base = candidate("a-primary", 1, 80);
        let mut other = candidate("compact", 1, 60);
        let ladder = |id| json!([{"id":id,"extra_mib":5,"requires":[]}]);
        base["worker_options"] = json!({
            "muxrt_smaller_profile":"compact", "muxrt_resident_layouts":ladder("wide")
        });
        other["worker_options"] = json!({"muxrt_resident_layouts":ladder("narrow")});
        let targets = json!([base, other]);
        let primary = resolve(targets.clone(), 120, 2).unwrap();
        assert_eq!(primary["options"]["muxrt_resident_layouts"], ladder("wide"));
        let comparison = &primary["options"]["muxrt_resolution"]["smaller_plan"];
        assert_eq!(comparison["profile"], "compact");
        assert_eq!(
            comparison["options"]["muxrt_resident_layouts"],
            ladder("narrow")
        );
        let compact = resolve(targets, 90, 2).unwrap();
        assert_eq!(compact["profile"], "compact");
        assert_eq!(
            compact["options"]["muxrt_resident_layouts"],
            ladder("narrow")
        );
        other["worker_options"]["muxrt_resident_layout"] = json!("narrow");
        assert!(resolve(json!([base, other]), 120, 2).is_err());
    }

    #[test]
    fn deployment_limits_apply_before_selection_and_never_expand_capacity() {
        let mut large = candidate("fast", 1, 60);
        large["load_work_mib"] = json!({"$device":50});
        let targets = json!([large, candidate("small", 2, 20)]);
        let pick = |limits| limited(targets.clone(), 120, 2, limits);
        let capped = pick(json!({"cuda:0":109})).unwrap();
        assert_eq!(capped["devices"]["cuda:0"], 109);
        assert_eq!(capped["plans"][0]["profile"], "small");
        let ample = pick(json!({"cuda:0":999})).unwrap();
        assert_eq!(ample["devices"]["cuda:0"], 120);
        assert_eq!(ample["plans"][0]["profile"], "fast");
        for invalid in [
            json!({"other":10}),
            json!({"cuda:0":0}),
            json!({"cuda:0":1}),
            json!({"cuda:0":1.5}),
        ] {
            assert!(pick(invalid).is_err());
        }
    }

    #[test]
    fn reject_impossible_load_even_when_decode_fits() {
        let mut target = candidate("fast", 1, 60);
        target["load_work_mib"] = json!({"$device":50});
        let err = resolve(json!([target.clone()]), 109, 2).unwrap_err();
        assert!(
            err.to_string()
                .contains("requires 110 MiB on cuda:0, capacity 109 MiB"),
            "{err}"
        );
        assert_eq!(resolve(json!([target]), 110, 2).unwrap()["profile"], "fast");
    }

    #[test]
    fn rank_only_profiles_that_fit_the_requested_sessions() {
        let targets = json!([candidate("fast", 1, 80), candidate("compact", 2, 60)]);
        assert_eq!(resolve(targets.clone(), 100, 2).unwrap()["profile"], "fast");
        assert_eq!(
            resolve(targets.clone(), 99, 2).unwrap()["profile"],
            "compact"
        );
        assert_eq!(resolve(targets, 100, 4).unwrap()["profile"], "compact");
    }
}
