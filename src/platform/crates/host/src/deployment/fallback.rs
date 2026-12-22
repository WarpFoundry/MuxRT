use super::{binding, local, selection, Row};
use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use std::path::Path;

pub(super) fn describe(
    package: &Path,
    row: &Row,
    queues: &Map<String, Value>,
    extension: &Value,
) -> Result<Option<Value>> {
    if !package.join("muxrt_model.json").is_file() {
        return Ok(None);
    }
    let entry = local::read(&package.canonicalize()?)?;
    let mut candidates = Vec::new();
    for (device, queue) in queues {
        let Some(target) = queue["provider"]
            .as_str()
            .and_then(|provider| entry.spec.targets.get(provider))
        else {
            continue;
        };
        if queue["ready"] != true {
            continue;
        }
        let named = match target {
            Value::Array(items) => items
                .iter()
                .map(|item| (item["profile"].as_str(), item))
                .collect(),
            single => vec![(None, single)],
        };
        for (profile, config) in named {
            if row.profile.is_some() && profile != row.profile.as_deref() {
                continue;
            }
            let features = queue["features"].as_array();
            let wanted = config["requires"].as_array().into_iter().flatten();
            if !wanted
                .into_iter()
                .all(|tag| features.is_some_and(|f| f.contains(tag)))
            {
                continue;
            }
            candidates.push((device, queue, profile, config));
        }
    }
    let (mut workers, mut plans, mut rejected) = (Map::new(), Vec::new(), Vec::new());
    for (device, queue, profile, config) in candidates {
        let resolved = selection::specialize(config, queue)?;
        let config = resolved.as_ref();
        let bound = selection::resolve_stages(config, device, queue).and_then(|bindings| {
            binding::bind(&entry, device, queue, profile, config, extension, &bindings)
        });
        match bound {
            Ok(Some((command, mut plan))) => {
                if let Some(release) = plan["release"].as_object_mut() {
                    // The adapter reported sources and digests only.
                    for artifact in release.values_mut() {
                        artifact.as_object_mut().map(|a| a.remove("size"));
                    }
                }
                let key = plan["plugin"]
                    .as_str()
                    .context("missing fallback worker")?
                    .to_owned();
                if workers.get(&key).is_some_and(|known| known != &command) {
                    anyhow::bail!("conflicting worker definition {key}");
                }
                workers.insert(key, command);
                plans.push(plan);
            }
            Ok(None) => {}
            Err(error) => rejected.push(format!("{error:#}")),
        }
    }
    Ok(Some(
        json!({"workers": workers, "plans": plans, "rejected": rejected}),
    ))
}
