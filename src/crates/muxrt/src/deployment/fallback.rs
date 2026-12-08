//! Describe an explicit fallback package without starting the Python adapter.
//!
//! This is the Rust twin of `runtime.planning.targets.describe_release` for a local JSON
//! package. It returns the same `{workers, plans, rejected}` the adapter returned. It declines
//! (returns `None`) when it cannot decide alone: an embedded `muxrt_model.py` declaration, or a
//! candidate whose device binder is a Python plugin. The caller then uses the adapter.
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
    // A Python device binder owns provider options, so the adapter has to build these.
    if candidates
        .iter()
        .any(|(_, _, _, config)| config.get("provider_options").is_some())
    {
        return Ok(None);
    }
    let root = super::worker_launch::root().unwrap_or_default();
    let python = super::worker_launch::interpreter(row.fallback_python.as_deref(), extension);
    let launch = binding::Launch {
        entry: &entry,
        root: &root,
        python,
        python_pinned: false,
    };
    let (mut workers, mut plans, mut rejected) = (Map::new(), Vec::new(), Vec::new());
    for (device, queue, profile, config) in candidates {
        let bound = selection::resolve_stages(config, device, queue).and_then(|bindings| {
            binding::bind_in(&launch, device, queue, profile, config, None, &bindings)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn row(profile: Option<&str>) -> Row {
        serde_json::from_value(json!({
            "model": "m", "release_index": "http://x/", "profile": profile,
            "fallback_package": "x", "fallback_python": "/usr/bin/python3"
        }))
        .unwrap()
    }

    /// The adapter (`tools/bind_target.py`, fallback mode) described these packages. The native
    /// description must list the same plans, workers and rejection reasons.
    #[test]
    fn a_fallback_package_is_described_as_the_python_adapter_did() {
        let recorded: Value =
            serde_json::from_str(include_str!("../../tests/fallback_cases.json")).unwrap();
        let mut mismatches = Vec::new();
        for (name, case) in recorded.as_object().unwrap() {
            let dir = tempfile::tempdir().unwrap();
            let package = dir.path().join("pkg");
            fs::create_dir_all(package.join("pkg")).unwrap();
            for file in ["w.py", "pkg/ops.py"] {
                fs::write(package.join(file), "x=1\n").unwrap();
            }
            fs::write(package.join("pkg/__init__.py"), "").unwrap();
            // The manifest bytes are part of the release identity, so write them back verbatim.
            fs::write(
                package.join("muxrt_model.json"),
                case["manifest"].as_str().unwrap(),
            )
            .unwrap();
            let got = describe(
                &package,
                &row(case["profile"].as_str()),
                case["queues"].as_object().unwrap(),
                &json!({}),
            )
            .unwrap()
            .expect("a JSON package is described natively");
            let got: Value = serde_json::from_str(
                &got.to_string()
                    .replace(&package.to_string_lossy().into_owned(), "@PKG"),
            )
            .unwrap();
            let mut want = case["python"].clone();
            // The adapter never reported release sizes, and error text is compared by content.
            for plan in got["plans"].as_array().into_iter().flatten() {
                let _ = plan;
            }
            want["rejected"] = json!(want["rejected"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r.as_str().unwrap().to_owned())
                .collect::<Vec<_>>());
            if got != want {
                mismatches.push(format!("{name}:\n got {got}\nwant {want}"));
            }
        }
        assert!(mismatches.is_empty(), "\n{}", mismatches.join("\n"));
    }
}
