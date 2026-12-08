//! Read-only translation of the pre-registry plugin declarations into typed exports.
//!
//! A target still declares `task_runner`, `speculative_decoding`, `result_encoder` and
//! `stage_entrypoints` as separate fields. Existing model packages keep working because
//! this module only reads them: each field is the export of one contract. Nothing here
//! writes a declaration back, and nothing runs per call.
use crate::composition::{Export, Import, Input};
use crate::contract::{Cardinality, Contract};
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::{collections::BTreeMap, num::NonZeroU32};

/// Where an exported implementation is loaded from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// A module inside the model release.
    Package,
    /// A module already present in the worker interpreter.
    Installed,
    /// A native library in the release, loaded through the tvm-ffi C ABI.
    TvmFfi,
}

/// One legacy field and the contract it exports.
#[derive(Clone, Copy, Debug)]
pub struct Role {
    pub field: &'static str,
    pub contract: &'static str,
    /// The role only works once a startup probe is registered for it.
    pub needs_probe: bool,
}

/// Every legacy field that declares an implementation, in the order they are read.
pub const ROLES: [Role; 4] = [
    Role {
        field: "task_runner",
        contract: "task.runner",
        needs_probe: false,
    },
    Role {
        field: "speculative_decoding",
        contract: "decode.verify",
        needs_probe: true,
    },
    Role {
        field: "result_encoder",
        contract: "result.encoder",
        needs_probe: false,
    },
    Role {
        field: "stage_entrypoints",
        contract: "stage.entrypoint",
        needs_probe: false,
    },
];

/// Fields that only a Python worker can honor. A native or custom worker must not declare them.
pub fn requires_python_worker(field: &str) -> bool {
    ROLES.iter().any(|r| r.field == field)
}

/// One implementation a target exports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Declared {
    pub contract: Contract,
    /// The provider a stage entrypoint belongs to. `None` for whole-worker roles.
    pub provider: Option<String>,
    pub source: Source,
    pub entrypoint: String,
}

impl Declared {
    /// Module part of `module:function`, or of `path/lib.so:function` for a native export.
    pub fn module(&self) -> Option<&str> {
        self.entrypoint.split_once(':').map(|(module, _)| module)
    }
}

fn contract(name: &str) -> Contract {
    Contract {
        name: name.into(),
        version: NonZeroU32::MIN,
        attributes: Default::default(),
    }
}

fn source_of(value: Option<&str>, field: &str) -> Result<Source> {
    Ok(match value {
        None | Some("package") => Source::Package,
        Some("installed") => Source::Installed,
        Some("tvm_ffi") => Source::TvmFfi,
        Some(other) => bail!("{field} has unknown source {other}"),
    })
}

/// Translate a plan's `options` and `result_encoder` into its exports. Absent fields export nothing.
pub fn exports(options: &Value, result_encoder: Option<&str>) -> Result<Vec<Declared>> {
    let mut out = Vec::new();
    for role in ["task_runner", "speculative_decoding"] {
        let Some(adapter) = options.get(role) else {
            continue;
        };
        out.push(Declared {
            contract: contract(contract_of(role)),
            provider: None,
            source: source_of(adapter["source"].as_str(), role)?,
            entrypoint: adapter["entrypoint"]
                .as_str()
                .with_context(|| format!("{role} has no entrypoint"))?
                .into(),
        });
    }
    if let Some(entry) = result_encoder {
        out.push(Declared {
            contract: contract(contract_of("result_encoder")),
            provider: None,
            source: Source::Package,
            entrypoint: entry.into(),
        });
    }
    if let Some(entries) = options.get("stage_entrypoints").and_then(Value::as_object) {
        for (provider, entry) in entries {
            let (source, entrypoint) = match entry {
                Value::String(s) => (Source::Package, s.as_str()),
                other => (
                    source_of(other["source"].as_str(), "stage_entrypoints")?,
                    other["entrypoint"]
                        .as_str()
                        .with_context(|| format!("missing stage entrypoint for {provider}"))?,
                ),
            };
            out.push(Declared {
                contract: contract(contract_of("stage_entrypoints")),
                provider: Some(provider.clone()),
                source,
                entrypoint: entrypoint.into(),
            });
        }
    }
    Ok(out)
}

/// Node that holds the whole-worker roles. The `@` keeps it apart from any stage a package names.
pub const WORKER_NODE: &str = "@worker";

/// Provider ID of a whole-worker role inside a combined [`Input`].
pub fn role_provider(field: &str) -> String {
    format!("{WORKER_NODE}.{field}")
}

/// Every `stage_entrypoints` key must name a provider the release declares. An entry for an
/// unknown provider could never be bound and is almost always a typo.
pub fn check_entrypoint_owners<'a>(
    options: &Value,
    providers: impl IntoIterator<Item = &'a str>,
) -> Result<()> {
    let Some(entries) = options.get("stage_entrypoints") else {
        return Ok(());
    };
    let entries = entries
        .as_object()
        .context("stage_entrypoints must map declared stage provider IDs to entrypoints")?;
    let known: std::collections::BTreeSet<&str> = providers.into_iter().collect();
    if let Some(unknown) = entries.keys().find(|k| !known.contains(k.as_str())) {
        bail!("stage_entrypoints must map declared stage provider IDs to entrypoints: {unknown} is not declared");
    }
    Ok(())
}

/// Express the whole-worker roles a target declares as an [`Input`], so one planner judges them.
///
/// Each declared role is a node slot that requires the role's contract and is bound to the
/// export the same declaration provides. The role needs a startup probe when the table says so,
/// and the export carries the probe the plan registered for it. `stage_entrypoints` is not
/// here: its providers are bound by the stage composition.
pub fn input(
    options: &Value,
    result_encoder: Option<&str>,
    probes: &BTreeMap<String, Value>,
    compute: &[String],
) -> Input {
    let mut input = Input::default();
    for role in ROLES.iter().filter(|r| r.field != "stage_entrypoints") {
        let declared = if role.field == "result_encoder" {
            result_encoder.is_some()
        } else {
            options.get(role.field).is_some()
        };
        if !declared {
            continue;
        }
        input.nodes.entry(WORKER_NODE.into()).or_default().insert(
            role.field.into(),
            Import {
                requires: contract(role.contract),
                provider: Some(role_provider(role.field)),
                cardinality: Cardinality::One,
                needs_warmup: role.needs_probe,
            },
        );
        input.exports.insert(
            role_provider(role.field),
            Export {
                offers: contract(role.contract),
                devices: compute.to_vec(),
                requires_slots: BTreeMap::new(),
                warmup: probes.get(role.field).cloned(),
            },
        );
    }
    input
}

fn contract_of(field: &str) -> &'static str {
    ROLES
        .iter()
        .find(|r| r.field == field)
        .map_or("", |r| r.contract)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn each_legacy_field_exports_its_contract() {
        let options = json!({
            "task_runner": {"source": "installed", "entrypoint": "ext.run:attach"},
            "speculative_decoding": {"entrypoint": "spec:attach"},
            "stage_entrypoints": {"p": "pkg.ops:f", "q": {"source": "tvm_ffi", "entrypoint": "n/k.so:f"}}
        });
        let got = exports(&options, Some("pkg.enc:encode")).unwrap();
        let names: Vec<_> = got
            .iter()
            .map(|d| (d.contract.name.as_str(), d.source))
            .collect();
        assert_eq!(
            names,
            [
                ("task.runner", Source::Installed),
                ("decode.verify", Source::Package),
                ("result.encoder", Source::Package),
                ("stage.entrypoint", Source::Package),
                ("stage.entrypoint", Source::TvmFfi),
            ]
        );
        assert_eq!(got[3].provider.as_deref(), Some("p"));
        assert_eq!(got[0].module(), Some("ext.run"));
    }

    #[test]
    fn a_target_without_plugins_exports_nothing() {
        assert!(exports(&Value::Null, None).unwrap().is_empty());
        assert!(exports(&json!({"worker_timeout_ms": 5}), None)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_malformed_declaration_is_an_error_not_a_silent_skip() {
        let bad_source = json!({"task_runner": {"source": "weird", "entrypoint": "a:b"}});
        assert!(exports(&bad_source, None).is_err());
        let no_entry = json!({"task_runner": {"source": "installed"}});
        assert!(exports(&no_entry, None).is_err());
    }

    #[test]
    fn the_planner_rejects_a_role_that_needs_a_probe_when_none_is_registered() {
        let compute = vec!["cpu:0".to_string()];
        let options = json!({"speculative_decoding": {"entrypoint": "s:a"}, "task_runner": {"entrypoint": "t:a"}});
        let none = BTreeMap::new();
        let error = input(&options, None, &none, &compute)
            .plan(&compute)
            .unwrap_err();
        assert!(format!("{error:#}")
            .contains("speculative_decoding requires a registered startup probe"));
        let probed = BTreeMap::from([("speculative_decoding".to_string(), json!({}))]);
        let plan = input(&options, None, &probed, &compute)
            .plan(&compute)
            .unwrap();
        assert_eq!(plan.providers().count(), 2);
        let runner_only = json!({"task_runner": {"entrypoint": "t:a"}});
        assert!(input(&runner_only, None, &none, &compute)
            .plan(&compute)
            .is_ok());
        assert!(input(&Value::Null, None, &none, &compute)
            .plan(&compute)
            .is_ok());
    }

    #[test]
    fn a_declared_result_encoder_binds_without_a_probe() {
        let compute = vec!["cpu:0".to_string()];
        let plan = input(
            &Value::Null,
            Some("pkg.enc:encode"),
            &BTreeMap::new(),
            &compute,
        )
        .plan(&compute)
        .unwrap();
        assert_eq!(
            plan.bindings[WORKER_NODE]["result_encoder"],
            "@worker.result_encoder"
        );
    }

    #[test]
    fn a_stage_entrypoint_must_belong_to_a_declared_provider() {
        let options = json!({"stage_entrypoints": {"known": "a:f", "typo": "b:g"}});
        assert!(check_entrypoint_owners(&options, ["known", "typo", "more"]).is_ok());
        let error = check_entrypoint_owners(&options, ["known"]).unwrap_err();
        assert!(format!("{error:#}").contains("typo is not declared"));
        assert!(check_entrypoint_owners(&Value::Null, []).is_ok());
        assert!(check_entrypoint_owners(&json!({"stage_entrypoints": []}), []).is_err());
    }

    #[test]
    fn a_package_naming_the_worker_node_is_refused_instead_of_overwriting_a_role() {
        let compute = vec!["cpu:0".to_string()];
        let role = input(
            &json!({"task_runner": {"entrypoint": "t:a"}}),
            None,
            &BTreeMap::new(),
            &compute,
        );
        assert!(role.clone().merge(Input::default()).is_ok());
        let mut squatter = Input::default();
        squatter.nodes.insert(WORKER_NODE.into(), BTreeMap::new());
        let error = role.clone().merge(squatter).unwrap_err();
        assert!(format!("{error:#}").contains("declared twice"));
        assert!(role.clone().merge(role).is_err());
    }

    #[test]
    fn only_registered_fields_need_a_python_worker() {
        assert!(requires_python_worker("result_encoder"));
        assert!(requires_python_worker("stage_entrypoints"));
        assert!(!requires_python_worker("native_worker"));
    }
}
