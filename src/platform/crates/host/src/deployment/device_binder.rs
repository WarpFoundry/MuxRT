//! Host side of a Python device provider's `bind_package` hook.
//!
//! A device provider that is not built into the host may still own a target's
//! `provider_options`. The host keeps the planning: it asks the provider, through the
//! `device_binder.py` adapter the product installs, to translate the target into a worker
//! launch and the input constraints its graph imposes, then merges those constraints into the
//! target itself. This is the Rust twin of `runtime.planning.device_binding.bind_device`; the messages are the same.
use super::bridge;
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;

/// Calls the provider hook with `{extension, provider, queue, target, release}` and returns the
/// adapter reply: `{"reply": [...]}`, `{"missing": true}` or `{"incompatible": message}`.
pub(super) type Binder = fn(&Value) -> Result<Value>;

/// The product adapter that loads the selected Python device provider.
pub(super) fn adapter(request: &Value) -> Result<Value> {
    bridge::run("device_binder.py", request)
}

/// The provider declined the target. Callers that pick among candidates skip it; callers that
/// report every candidate keep the message.
#[derive(Debug)]
pub(super) struct Declined(pub String);

impl std::fmt::Display for Declined {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Declined {}

/// What a provider contributed to one target.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Binding {
    pub worker: Option<String>,
    pub command: Value,
    pub options: Value,
    pub input_equals: Map<String, Value>,
    pub input_optional: BTreeSet<String>,
    pub batch_resident_mib: Option<Value>,
}

impl Binding {
    /// The target with the merged input constraints and resident budget in place.
    pub fn apply(&self, target: &Map<String, Value>) -> Map<String, Value> {
        let mut target = target.clone();
        for key in ["input_equals", "input_optional", "batch_resident_mib"] {
            target.remove(key);
        }
        if !self.input_equals.is_empty() {
            target.insert("input_equals".into(), json!(self.input_equals));
            if !self.input_optional.is_empty() {
                target.insert("input_optional".into(), json!(self.input_optional));
            }
        }
        if let Some(budget) = self.batch_resident_mib.clone().filter(|b| !b.is_null()) {
            target.insert("batch_resident_mib".into(), budget);
        }
        target
    }
}

/// Ask the device provider to bind a target that carries `provider_options`.
///
/// A provider that declines the target fails with [`Declined`].
pub(super) fn bind_device(
    binder: Binder,
    extension: &Value,
    device: &str,
    queue: &Value,
    target: &Map<String, Value>,
    release: &Value,
) -> Result<Binding> {
    let mut required = target
        .get("input_equals")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let optional = match target.get("input_optional") {
        None => Some(BTreeSet::new()),
        Some(Value::Array(paths)) => paths
            .iter()
            .map(|p| {
                p.as_str()
                    .filter(|p| required.contains_key(*p))
                    .map(str::to_owned)
            })
            .collect(),
        Some(_) => None,
    };
    let optional = optional.context("input_optional must list paths declared in input_equals")?;
    let provider = queue["provider"].as_str().unwrap_or_default();
    let mut queue = queue.clone();
    queue["id"] = json!(device);
    let request = json!({"extension": extension, "provider": provider, "queue": queue,
        "target": target, "release": release});
    let response = binder(&request)?;
    if let Some(reason) = response.get("incompatible") {
        let reason = reason
            .as_str()
            .unwrap_or("device provider declined the target");
        return Err(Declined(reason.to_owned()).into());
    }
    ensure!(
        response.get("missing") != Some(&json!(true)),
        "device provider does not implement bind_package"
    );
    let reply = response["reply"]
        .as_array()
        .filter(|r| r.len() >= 3)
        .context("device provider returned an invalid package binding")?;
    let worker = match &reply[0] {
        Value::Null => None,
        Value::String(w) => Some(w.clone()),
        _ => bail!("device provider returned an invalid worker"),
    };
    ensure!(
        reply[1].is_object() || reply[1].is_null(),
        "device provider returned an invalid worker command"
    );
    ensure!(
        reply[2].is_object(),
        "device provider returned invalid worker options"
    );
    let mut binding = Binding {
        worker,
        command: reply[1].clone(),
        options: reply[2].clone(),
        input_optional: optional,
        batch_resident_mib: target.get("batch_resident_mib").cloned(),
        ..Binding::default()
    };
    let constraints = &reply[3..];
    if let Some((inputs, extra)) = constraints.split_first() {
        let inputs = inputs
            .as_object()
            .context("invalid optional device input constraints")?;
        let device_optional: Option<BTreeSet<String>> = match extra.first() {
            None => Some(BTreeSet::new()),
            Some(Value::Array(paths)) => paths
                .iter()
                .map(|p| p.as_str().map(str::to_owned))
                .collect(),
            Some(_) => None,
        };
        let device_optional = device_optional
            .filter(|o| extra.len() <= 2 && o.iter().all(|p| inputs.contains_key(p)))
            .context("invalid optional device input constraints")?;
        if extra.len() == 2 {
            binding.batch_resident_mib = Some(extra[1].clone());
        }
        for (path, expected) in inputs {
            if let Some(declared) = required.get(path) {
                ensure!(
                    declared == expected,
                    "target input constraint conflicts with device at {path}"
                );
            }
            if !device_optional.contains(path) {
                binding.input_optional.remove(path);
            } else if !required.contains_key(path) {
                binding.input_optional.insert(path.clone());
            }
            required.insert(path.clone(), expected.clone());
        }
    }
    binding.input_equals = required;
    Ok(binding)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    fn run(binder: Binder, t: Value) -> Result<Binding> {
        let queue = json!({"provider": "acc", "memory_domains": ["acc:0"]});
        bind_device(
            binder,
            &Value::Null,
            "acc:0",
            &queue,
            &target(t),
            &json!({}),
        )
    }

    fn error(binder: Binder, t: Value) -> String {
        format!("{:#}", run(binder, t).unwrap_err())
    }

    #[test]
    fn the_provider_sees_the_device_and_its_reply_is_kept() {
        fn echo(request: &Value) -> Result<Value> {
            assert_eq!(request["queue"]["id"], "acc:0");
            assert_eq!(request["provider"], "acc");
            Ok(
                json!({"reply": ["w", {"program": "p"}, {"graph": request["target"]["provider_options"]}]}),
            )
        }
        let binding = run(echo, json!({"provider_options": 7})).unwrap();
        assert_eq!(binding.worker.as_deref(), Some("w"));
        assert_eq!(binding.command, json!({"program": "p"}));
        assert_eq!(binding.options, json!({"graph": 7}));
        assert!(binding.input_equals.is_empty());
    }

    #[test]
    fn declining_missing_and_failing_providers_are_distinct() {
        fn declines(_: &Value) -> Result<Value> {
            Ok(json!({"incompatible": "no"}))
        }
        fn missing(_: &Value) -> Result<Value> {
            Ok(json!({"missing": true}))
        }
        fn fails(_: &Value) -> Result<Value> {
            bail!("boom")
        }
        let declined = run(declines, json!({})).unwrap_err();
        assert_eq!(
            declined.downcast_ref::<Declined>().map(|d| d.0.as_str()),
            Some("no")
        );
        assert!(error(missing, json!({})).contains("does not implement bind_package"));
        assert!(error(fails, json!({})).contains("boom"));
    }

    #[test]
    fn device_constraints_merge_into_the_target() {
        fn constrains(_: &Value) -> Result<Value> {
            Ok(
                json!({"reply": [null, null, {}, {"/a": 1, "/b": [2], "/c": 3}, ["/b", "/c"], {"acc:0": 9}]}),
            )
        }
        let t = json!({"input_equals": {"/a": 1, "/b": [2]}, "input_optional": ["/a", "/b"],
            "batch_resident_mib": {"acc:0": 1}});
        let binding = run(constrains, t.clone()).unwrap();
        assert_eq!(
            binding.input_equals,
            target(json!({"/a": 1, "/b": [2], "/c": 3}))
        );
        // `/a` became required by the device, `/b` stayed optional and `/c` is new and optional.
        assert_eq!(
            binding.input_optional,
            BTreeSet::from(["/b".into(), "/c".into()])
        );
        let applied = binding.apply(&target(t));
        assert_eq!(applied["input_optional"], json!(["/b", "/c"]));
        assert_eq!(applied["batch_resident_mib"], json!({"acc:0": 9}));
    }

    #[test]
    fn invalid_or_conflicting_constraints_are_rejected() {
        fn conflicts(_: &Value) -> Result<Value> {
            Ok(json!({"reply": [null, null, {}, {"/a": 2}]}))
        }
        fn stray(_: &Value) -> Result<Value> {
            Ok(json!({"reply": [null, null, {}, {"/a": 1}, ["/z"]]}))
        }
        fn long(_: &Value) -> Result<Value> {
            Ok(json!({"reply": [null, null, {}, {}, [], null, null]}))
        }
        let t = json!({"input_equals": {"/a": 1}});
        assert!(error(conflicts, t.clone()).contains("conflicts with device at /a"));
        assert!(error(stray, t.clone()).contains("invalid optional device input constraints"));
        assert!(error(long, t).contains("invalid optional device input constraints"));
        let undeclared = json!({"input_equals": {"/a": 1}, "input_optional": ["/b"]});
        assert!(error(conflicts, undeclared).contains("input_optional must list paths"));
    }
}
