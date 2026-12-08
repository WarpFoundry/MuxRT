//! Compile a target's plugin declarations into plan data before any model code is imported.
//!
//! This is the Rust twin of `runtime.planning.plugins.configure_plugins`. Both read the same
//! recorded cases (`tests/fixtures/configure_plugins_cases.json`), so a declaration compiles to
//! the same plan data, or fails with the same message, on either side. Each mechanism owns one
//! kind of declaration; a new kind joins by adding a function to [`MECHANISMS`].
use crate::legacy::ROLES;
use anyhow::{bail, ensure, Result};
use serde_json::{Map, Value};
use std::collections::BTreeSet;

type Mechanism =
    fn(&mut Map<String, Value>, &Map<String, Value>, &Map<String, Value>) -> Result<()>;

/// Order matters where one mechanism reads another's output: cases read warmups, the
/// speculative runner needs its probe, and the profile sees them all.
pub const MECHANISMS: [Mechanism; 7] = [
    plugin_warmups,
    plugin_warmup_cases,
    runner_adapters,
    stage_entrypoints,
    result_encoder,
    stage_composition,
    worker_sdk_modules,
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

/// `module:function` naming a Python module and factory.
pub fn parse_entrypoint(entry: &Value) -> Result<(&str, &str)> {
    if let Some((module, factory)) = entry.as_str().and_then(|s| s.split_once(':')) {
        if is_identifier(factory) && module.split('.').all(is_identifier) {
            return Ok((module, factory));
        }
    }
    bail!("entrypoint must name a Python module and factory as module:function")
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    Package,
    Installed,
    TvmFfi,
}

/// The source and entrypoint of one stage export.
pub fn stage_export(entry: &Value) -> Result<(Origin, &Value)> {
    if entry.is_string() {
        return Ok((Origin::Package, entry));
    }
    if let Some(map) = entry.as_object() {
        let keys_ok = map.len() >= 2
            && map.len() <= 3
            && map.contains_key("source")
            && map.contains_key("entrypoint")
            && (map.len() == 2 || map.contains_key("signature"));
        let origin = match map.get("source").and_then(Value::as_str) {
            Some("installed") => Some(Origin::Installed),
            Some("tvm_ffi") => Some(Origin::TvmFfi),
            _ => None,
        };
        if let (true, Some(origin), Some(entrypoint)) = (
            keys_ok,
            origin,
            map.get("entrypoint").filter(|e| e.is_string()),
        ) {
            ensure!(
                map.len() == 2 || origin == Origin::TvmFfi,
                "only a tvm_ffi stage export can declare a signature"
            );
            return Ok((origin, entrypoint));
        }
    }
    bail!("stage export requires a release module:function, an installed entrypoint or a tvm_ffi library:function")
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

pub fn release_entrypoint(entry: &Value, release: &Map<String, Value>, role: &str) -> Result<()> {
    let (module, _) = parse_entrypoint(entry)?;
    let path = module.replace('.', "/");
    ensure!(
        release.contains_key(&format!("{path}.py"))
            || release.contains_key(&format!("{path}/__init__.py")),
        "{role} module {module} is missing from target files"
    );
    Ok(())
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

/// The fields that attach a whole-runner adapter from the model outward.
fn runner_adapter_roles() -> impl Iterator<Item = &'static str> {
    ROLES
        .iter()
        .map(|r| r.field)
        .filter(|f| !matches!(*f, "result_encoder" | "stage_entrypoints"))
}

fn runner_adapters(
    plan: &mut Map<String, Value>,
    target: &Map<String, Value>,
    release: &Map<String, Value>,
) -> Result<()> {
    for role in runner_adapter_roles() {
        let Some(plugin) = target.get(role) else {
            continue;
        };
        let Some(adapter) = plugin.as_object() else {
            bail!("{role} requires a package or installed entrypoint");
        };
        let source = adapter.get("source").unwrap_or(&Value::Null);
        let source = if adapter.contains_key("source") {
            source.as_str()
        } else {
            Some("package")
        };
        ensure!(
            matches!(source, Some("package" | "installed")),
            "{role} requires a package or installed entrypoint"
        );
        let entry = adapter.get("entrypoint").unwrap_or(&Value::Null);
        parse_entrypoint(entry)?;
        ensure!(
            adapter.get("options").is_none_or(Value::is_object),
            "{role} options must be an object"
        );
        if source == Some("package") {
            release_entrypoint(entry, release, role)?;
        }
        let needs_probe = ROLES.iter().any(|r| r.field == role && r.needs_probe);
        ensure!(
            !needs_probe
                || plan
                    .get("plugin_warmups")
                    .and_then(Value::as_object)
                    .is_some_and(|p| p.contains_key(role)),
            "{role} requires a registered startup probe"
        );
        plan.get_mut("options")
            .and_then(Value::as_object_mut)
            .map(|o| o.insert(role.into(), plugin.clone()));
    }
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
        let (origin, entrypoint) = stage_export(entry)?;
        match origin {
            Origin::TvmFfi => {
                let (library, _) = parse_native_entrypoint(entrypoint)?;
                ensure!(
                    !selected.contains(provider.as_str()) || release.contains_key(library),
                    "stage provider {provider} library {library} is missing from target files"
                );
            }
            Origin::Installed => {
                parse_entrypoint(entrypoint)?;
            }
            Origin::Package if !selected.contains(provider.as_str()) => {
                parse_entrypoint(entrypoint)?;
            }
            Origin::Package => {
                release_entrypoint(entrypoint, release, &format!("stage provider {provider}"))?
            }
        }
    }
    plan.get_mut("options")
        .and_then(Value::as_object_mut)
        .map(|o| o.insert("stage_entrypoints".into(), entries.clone()));
    Ok(())
}

fn result_encoder(
    plan: &mut Map<String, Value>,
    target: &Map<String, Value>,
    _: &Map<String, Value>,
) -> Result<()> {
    if let Some(encoder) = target.get("result_encoder") {
        plan.insert("result_encoder".into(), encoder.clone());
    }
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

/// The worker SDK helps build the resident model, so its imports join the memory profile.
fn worker_sdk_modules(
    plan: &mut Map<String, Value>,
    target: &Map<String, Value>,
    _: &Map<String, Value>,
) -> Result<()> {
    let touches_sdk = runner_adapter_roles()
        .chain(["stage_entrypoints", "result_encoder"])
        .any(|key| target.contains_key(key));
    let Some(profile) = plan.get("memory_profile").filter(|_| touches_sdk) else {
        return Ok(());
    };
    let mut modules: Vec<Value> = match profile.get("python_modules") {
        None => Vec::new(),
        Some(Value::Array(list)) if list.iter().all(Value::is_string) => list.clone(),
        Some(_) => bail!("memory_profile.python_modules must be a list of module names"),
    };
    if let Some(encoder) = target.get("result_encoder") {
        let (module, _) = parse_entrypoint(encoder)?;
        modules.push(module.into());
        modules.extend(
            [
                "runtime.worker_frames",
                "runtime.task_worker",
                "runtime.worker_memory",
            ]
            .map(Value::from),
        );
    }
    modules.extend(
        [
            "runtime.activation",
            "runtime.release_modules",
            "runtime.extension",
            "runtime.plugin_contract",
        ]
        .map(Value::from),
    );
    let mut seen = BTreeSet::new();
    modules.retain(|m| seen.insert(m.as_str().unwrap_or_default().to_owned()));
    let mut profile = profile.clone();
    profile["python_modules"] = Value::Array(modules);
    plan.insert("memory_profile".into(), profile);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn entrypoints_follow_the_python_grammar() {
        for good in ["a:f", "a.b.c:_f1", "pkg.ops:transform"] {
            assert!(parse_entrypoint(&json!(good)).is_ok(), "{good}");
        }
        for bad in ["a", "a:", ":f", "a..b:f", "a:1f", "a:f g", ".a:f", "a.:f"] {
            assert!(parse_entrypoint(&json!(bad)).is_err(), "{bad}");
        }
        assert!(parse_entrypoint(&json!(3)).is_err());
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
        assert_eq!(stage_export(&native).unwrap().0, Origin::TvmFfi);
        let installed = json!({"source": "installed", "entrypoint": "a:f", "signature": sig});
        assert!(format!("{:#}", stage_export(&installed).unwrap_err()).contains("only a tvm_ffi"));
        assert!(stage_export(&json!({"source": "other", "entrypoint": "a:f"})).is_err());
        assert!(stage_export(&json!(7)).is_err());
    }
}
