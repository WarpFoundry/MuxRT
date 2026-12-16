//! Describe an explicit fallback package without starting the Python adapter.
//!
//! This is the Rust twin of `runtime.planning.targets.describe_release` for a local JSON
//! package. It returns the same `{workers, plans, rejected}` the adapter returned. It declines
//! (returns `None`) for an embedded `muxrt_model.py` declaration; the caller then uses the
//! adapter. A candidate whose `provider_options` belong to a Python device provider is bound
//! through that provider's `bind_package` hook, as on the primary path.
use super::{binding, device_binder, devices, local, selection, Row};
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
    let python = super::worker_launch::interpreter(row.fallback_python.as_deref(), extension);
    let launch = binding::Launch {
        entry: &entry,
        root: None,
        python,
        python_pinned: false,
        extension,
        binder: device_binder::adapter,
    };
    let (mut workers, mut plans, mut rejected) = (Map::new(), Vec::new(), Vec::new());
    for (device, queue, profile, config) in candidates {
        let resolved = selection::specialize(config, queue)?;
        let config = resolved.as_ref();
        let bound = selection::resolve_stages(config, device, queue).and_then(|bindings| {
            let provider = devices::native_target(queue, config, extension);
            binding::bind_in(&launch, device, queue, profile, config, provider, &bindings)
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

    /// The adapter (`bind_target.py`, fallback mode) described these packages. The native
    /// description must list the same plans, workers and rejection reasons.
    #[test]
    fn a_fallback_package_is_described_as_the_python_adapter_did() {
        let recorded: Value =
            serde_json::from_str(include_str!("../../tests/fallback_cases.json")).unwrap();
        // Worker paths point into this checkout, wherever it lives.
        let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../..")
            .canonicalize()
            .unwrap();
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
                    .replace(&package.to_string_lossy().into_owned(), "@PKG")
                    .replace(&repo.to_string_lossy().into_owned(), "@ROOT"),
            )
            .unwrap();
            let mut want = case["python"].clone();
            // Rejections are compared as plain strings.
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
