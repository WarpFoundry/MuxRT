//! Compile a target's plugin declarations into plan data before any model code is imported.
//!
use anyhow::{bail, ensure, Result};
use serde_json::{Map, Value};
use std::collections::BTreeSet;

type Mechanism =
    fn(&mut Map<String, Value>, &Map<String, Value>, &Map<String, Value>) -> Result<()>;

/// Order matters where one mechanism reads another's output: cases read warmups, the
/// speculative runner needs its probe, and the profile sees them all.
pub const MECHANISMS: [Mechanism; 4] = [
    plugin_warmups,
    plugin_warmup_cases,
    stage_entrypoints,
    stage_composition,
];

pub fn configure(
    plan: &mut Map<String, Value>,
    target: &Map<String, Value>,
    release: &Map<String, Value>,
) -> Result<()> {
    for mechanism in MECHANISMS {
        mechanism(plan, target, release)?;
    }
    Ok(())
}

fn is_identifier(text: &str) -> bool {
    let mut chars = text.chars();
    chars.next().is_some_and(|c| c == '_' || c.is_alphabetic())
        && chars.all(|c| c == '_' || c.is_alphanumeric())
}

/// `path/lib.so:function` naming a release-relative native library and one function it exports.
pub fn parse_native_entrypoint(entry: &Value) -> Result<(&str, &str)> {
    if let Some((library, symbol)) = entry.as_str().and_then(|s| s.rsplit_once(':')) {
        let mut parts = library.split('/');
        if is_identifier(symbol)
            && library.ends_with(".so")
            && !library.starts_with('/')
            && parts.all(|p| !p.is_empty() && p != "..")
        {
            return Ok((library, symbol));
        }
    }
    bail!("tvm_ffi entrypoint must name a release-relative .so file and function as path/lib.so:function")
}

/// Only native shared libraries may implement a declared stage.
pub fn stage_export(entry: &Value) -> Result<&Value> {
    if let Some(m) = entry.as_object() {
        if m.get("source").and_then(Value::as_str) == Some("tvm_ffi")
            && m.keys()
                .all(|k| matches!(k.as_str(), "source" | "entrypoint" | "signature"))
            && entry["entrypoint"].is_string()
        {
            return Ok(&entry["entrypoint"]);
        }
    }
    bail!("stage export requires a tvm_ffi library:function")
}
fn signature_ok(declared: &Value) -> bool {
    declared.as_object().is_some_and(|m| {
        m.len() == 2
            && ["params", "returns"].iter().all(|k| {
                m.get(*k)
                    .and_then(Value::as_array)
                    .is_some_and(|a| a.iter().all(Value::is_string))
            })
    })
}

fn plugin_warmups(
    plan: &mut Map<String, Value>,
    target: &Map<String, Value>,
    _: &Map<String, Value>,
) -> Result<()> {
    if let Some(probes) = target.get("plugin_warmups") {
        ensure!(
            probes
                .as_object()
                .is_some_and(|p| p.keys().all(|k| !k.trim().is_empty())),
            "plugin_warmups requires an object keyed by plugin ID"
        );
        plan.insert("plugin_warmups".into(), probes.clone());
    }
    Ok(())
}

fn plugin_warmup_cases(
    plan: &mut Map<String, Value>,
    target: &Map<String, Value>,
    _: &Map<String, Value>,
) -> Result<()> {
    let Some(cases) = target.get("plugin_warmup_cases") else {
        return Ok(());
    };
    let mut declared: BTreeSet<&str> = plan
        .get("plugin_warmups")
        .and_then(Value::as_object)
        .map(|p| p.keys().map(String::as_str).collect())
        .unwrap_or_default();
    if let Some(providers) = target
        .get("stage_composition")
        .and_then(|c| c.get("providers"))
        .and_then(Value::as_object)
    {
        declared.extend(
            providers
                .iter()
                .filter(|(_, p)| p.get("warmup").is_some_and(|w| !w.is_null()))
                .map(|(name, _)| name.as_str()),
        );
    }
    ensure!(
        cases
            .as_object()
            .is_some_and(|c| c.keys().all(|k| declared.contains(k.as_str()))),
        "plugin_warmup_cases requires a declared probe for each plugin"
    );
    ensure!(
        cases
            .as_object()
            .unwrap()
            .values()
            .all(|v| v.as_array().is_some_and(|a| !a.is_empty())),
        "plugin_warmup_cases requires nonempty lists of probe inputs"
    );
    plan.insert("plugin_warmup_cases".into(), cases.clone());
    Ok(())
}

fn stage_entrypoints(
    plan: &mut Map<String, Value>,
    target: &Map<String, Value>,
    release: &Map<String, Value>,
) -> Result<()> {
    let Some(entries) = target.get("stage_entrypoints") else {
        return Ok(());
    };
    let composition = target.get("stage_composition");
    let providers = composition
        .and_then(|c| c.get("providers"))
        .and_then(Value::as_object);
    const OWNERS: &str = "stage_entrypoints must map declared stage provider IDs to entrypoints";
    let entries_map = entries.as_object();
    ensure!(
        entries_map.is_some_and(|e| e
            .keys()
            .all(|k| providers.is_some_and(|p| p.contains_key(k)))),
        "{OWNERS}"
    );
    let selected: BTreeSet<&str> = composition
        .and_then(|c| c.get("stages"))
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|stages| stages.values())
        .filter_map(Value::as_object)
        .flat_map(|slots| slots.values())
        .filter_map(|slot| slot.get("provider").and_then(Value::as_str))
        .collect();
    for (provider, entry) in entries_map.unwrap() {
        if let Some(declared) = entry.get("signature") {
            ensure!(
                signature_ok(declared),
                "stage provider {provider} signature must be an object with params and returns lists of type names"
            );
        }
        let entrypoint = stage_export(entry)?;
        let (library, _) = parse_native_entrypoint(entrypoint)?;
        ensure!(
            !selected.contains(provider.as_str()) || release.contains_key(library),
            "stage provider {provider} library {library} is missing from target files"
        );
    }
    plan.get_mut("options")
        .and_then(Value::as_object_mut)
        .map(|o| o.insert("stage_entrypoints".into(), entries.clone()));
    Ok(())
}

fn stage_composition(
    plan: &mut Map<String, Value>,
    target: &Map<String, Value>,
    _: &Map<String, Value>,
) -> Result<()> {
    if let Some(composition) = target.get("stage_composition") {
        plan.insert("stage_composition".into(), composition.clone());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn native_library_paths() {
        assert!(parse_native_entrypoint(&json!("n/k.so:f")).is_ok());
        for bad in [
            "/n/k.so:f",
            "n/../k.so:f",
            "n//k.so:f",
            "k.dll:f",
            "k.so:",
            "k.so",
        ] {
            assert!(parse_native_entrypoint(&json!(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_signature_belongs_to_a_native_export_only() {
        let sig = json!({"params": [], "returns": []});
        let native = json!({"source": "tvm_ffi", "entrypoint": "k.so:f", "signature": sig});
        assert_eq!(stage_export(&native).unwrap(), "k.so:f");
        let installed = json!({"source": "installed", "entrypoint": "a:f", "signature": sig});
        assert!(
            format!("{:#}", stage_export(&installed).unwrap_err()).contains("requires a tvm_ffi")
        );
        assert!(stage_export(&json!({"source": "other", "entrypoint": "a:f"})).is_err());
        assert!(stage_export(&json!(7)).is_err());
    }
}
