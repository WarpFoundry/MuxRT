//! Read-only translation of the pre-registry plugin declarations into typed exports.
//!
//! A target still declares `task_runner`, `speculative_decoding`, `result_encoder` and
//! `stage_entrypoints` as separate fields. Existing model packages keep working because
//! this module only reads them: each field is the export of one contract. Nothing here
//! writes a declaration back, and nothing runs per call.
use crate::contract::Contract;
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::num::NonZeroU32;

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
}

/// Every legacy field that declares an implementation, in the order they are read.
pub const ROLES: [Role; 4] = [
    Role {
        field: "task_runner",
        contract: "task.runner",
    },
    Role {
        field: "speculative_decoding",
        contract: "decode.verify",
    },
    Role {
        field: "result_encoder",
        contract: "result.encoder",
    },
    Role {
        field: "stage_entrypoints",
        contract: "stage.entrypoint",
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
    fn only_registered_fields_need_a_python_worker() {
        assert!(requires_python_worker("result_encoder"));
        assert!(requires_python_worker("stage_entrypoints"));
        assert!(!requires_python_worker("native_worker"));
    }
}
