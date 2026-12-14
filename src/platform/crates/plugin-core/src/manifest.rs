//! Plugin manifests: what a plugin unit is, what it offers and what it consumes.
//!
//! Every plugin unit carries a `muxrt-plugin.json` at its root. The manifest names the unit
//! ([`Manifest::id`]), the device ABI it was written against, the Python package it owns, the
//! modules other code may import ([`Manifest::exports`]) and everything outside its own package
//! that it imports ([`Manifest::imports`]). A plugin may import the plugin SDK and the exports of
//! another plugin; nothing else. [`Manifest::validate`] checks one manifest on its own and
//! [`check_set`] checks a whole set against each other.
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

/// The file name of a plugin manifest, found at the root of each plugin unit.
pub const FILE_NAME: &str = "muxrt-plugin.json";
/// The plugin ABI this host implements.
pub const SUPPORTED_ABI: u32 = 1;
/// The package every import of the host's plugin interface starts with.
pub const SDK_PACKAGE: &str = "plugin_sdk";
/// The package every plugin implementation lives under.
pub const PLUGIN_PACKAGE: &str = "plugins";
/// The model type a unit declares when it serves every model type.
pub const ANY_MODEL_TYPE: &str = "*";

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// Stable unit ID, lowercase, dot- or dash-separated: `protocols.openai`.
    pub id: String,
    pub abi: u32,
    /// The Python package the unit owns, under `plugins`.
    pub package: String,
    /// The model types the unit serves, from the product's vocabulary, or `["*"]` for every
    /// type. The platform never interprets them; they let a product compose by model type.
    pub model_types: Vec<String>,
    /// Modules of `package` that other code may import. Anything else is private.
    pub exports: Vec<String>,
    /// Fully qualified modules outside `package` that the unit imports.
    #[serde(default)]
    pub imports: Vec<String>,
    /// Native sources, relative to the manifest, that belong to the unit.
    #[serde(default)]
    pub native: Vec<String>,
    /// Set when the unit is a device provider.
    #[serde(default)]
    pub device: Option<Device>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Device {
    /// The provider ID the device registry knows the unit by.
    pub provider: String,
    /// The exported module implementing the device plugin protocol.
    pub entry: String,
    /// An exported module that reports this family's inventory as a standalone program.
    #[serde(default)]
    pub inventory: Option<String>,
}

fn is_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_lowercase() || c == '_')
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn is_module(s: &str) -> bool {
    s.split('.').all(is_identifier)
}

fn is_id(s: &str) -> bool {
    let mut chars = s.chars();
    chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '.' || c == '-')
        && !s.ends_with(['.', '-'])
}

fn within(module: &str, package: &str) -> bool {
    module == package
        || module
            .strip_prefix(package)
            .is_some_and(|rest| rest.starts_with('.'))
}

impl Manifest {
    pub fn parse(text: &str) -> Result<Manifest> {
        let manifest: Manifest = serde_json::from_str(text).context("parse plugin manifest")?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// The fully qualified module name of an export.
    pub fn module(&self, export: &str) -> String {
        format!("{}.{export}", self.package)
    }

    /// Check everything that does not depend on other manifests.
    pub fn validate(&self) -> Result<()> {
        let id = &self.id;
        ensure!(is_id(id), "plugin ID {id:?} is not lowercase dotted words");
        ensure!(
            self.abi == SUPPORTED_ABI,
            "plugin {id} targets ABI {}, the host implements ABI {SUPPORTED_ABI}",
            self.abi
        );
        ensure!(
            is_module(&self.package) && within(&self.package, PLUGIN_PACKAGE),
            "plugin {id} package {:?} must be a module under {PLUGIN_PACKAGE}",
            self.package
        );
        ensure!(
            self.package != PLUGIN_PACKAGE,
            "plugin {id} cannot own the whole {PLUGIN_PACKAGE} package"
        );
        ensure!(
            !self.model_types.is_empty(),
            "plugin {id} serves no model type"
        );
        let mut types = BTreeSet::new();
        for t in &self.model_types {
            ensure!(
                t == ANY_MODEL_TYPE || is_identifier(t),
                "plugin {id} model type {t:?} is not a lowercase name"
            );
            ensure!(types.insert(t), "plugin {id} serves model type {t} twice");
        }
        ensure!(
            !types.iter().any(|t| t.as_str() == ANY_MODEL_TYPE) || types.len() == 1,
            "plugin {id} serves every model type; {ANY_MODEL_TYPE:?} must stand alone"
        );
        ensure!(
            !self.exports.is_empty() || !self.native.is_empty(),
            "plugin {id} exports nothing"
        );
        let mut exports = BTreeSet::new();
        for export in &self.exports {
            ensure!(
                is_identifier(export),
                "plugin {id} export {export:?} is not a module name"
            );
            ensure!(exports.insert(export), "plugin {id} exports {export} twice");
        }
        let mut imports = BTreeSet::new();
        for import in &self.imports {
            ensure!(imports.insert(import), "plugin {id} imports {import} twice");
            ensure!(
                is_module(import),
                "plugin {id} import {import:?} is not a module name"
            );
            if within(import, SDK_PACKAGE) {
                continue;
            }
            ensure!(
                within(import, PLUGIN_PACKAGE) && import != PLUGIN_PACKAGE,
                "plugin {id} imports {import}; a plugin may import only {SDK_PACKAGE} and other plugins' exports"
            );
            ensure!(
                !within(import, &self.package),
                "plugin {id} declares its own module {import} as an import"
            );
        }
        for path in &self.native {
            let p = std::path::Path::new(path);
            ensure!(
                !path.is_empty()
                    && p.is_relative()
                    && p.components()
                        .all(|c| matches!(c, std::path::Component::Normal(_))),
                "plugin {id} native path {path:?} must stay inside the plugin"
            );
        }
        if let Some(device) = &self.device {
            ensure!(
                is_id(&device.provider),
                "plugin {id} device provider {:?} is not a valid ID",
                device.provider
            );
            for entry in std::iter::once(&device.entry).chain(&device.inventory) {
                ensure!(
                    exports.contains(entry),
                    "plugin {id} device module {entry} is not exported"
                );
            }
        }
        Ok(())
    }
}

/// Check a set of manifests against each other.
///
/// IDs, packages and device providers are unique, and every import of another plugin names a
/// module that plugin exports. A package nested in another belongs to the innermost manifest.
pub fn check_set(manifests: &[Manifest]) -> Result<()> {
    let mut ids = BTreeSet::new();
    let mut packages = BTreeMap::new();
    let mut providers = BTreeSet::new();
    for manifest in manifests {
        manifest.validate()?;
        ensure!(
            ids.insert(&manifest.id),
            "plugin {} is declared twice",
            manifest.id
        );
        if let Some(other) = packages.insert(&manifest.package, &manifest.id) {
            bail!(
                "plugins {other} and {} both own {}",
                manifest.id,
                manifest.package
            );
        }
        if let Some(device) = &manifest.device {
            ensure!(
                providers.insert(&device.provider),
                "device provider {} is declared twice",
                device.provider
            );
        }
    }
    let owner = |module: &str| {
        manifests
            .iter()
            .filter(|m| within(module, &m.package))
            .max_by_key(|m| m.package.len())
    };
    for manifest in manifests {
        for export in &manifest.exports {
            let module = manifest.module(export);
            let inner = owner(&module).map(|m| &m.id);
            ensure!(
                inner == Some(&manifest.id),
                "plugin {} exports {module}, which belongs to plugin {}",
                manifest.id,
                inner.map_or("<none>", |s| s)
            );
        }
        for import in manifest
            .imports
            .iter()
            .filter(|i| within(i, PLUGIN_PACKAGE))
        {
            let target = owner(import).with_context(|| {
                format!(
                    "plugin {} imports {import}, which no plugin owns",
                    manifest.id
                )
            })?;
            ensure!(
                target.id != manifest.id,
                "plugin {} declares its own module {import} as an import",
                manifest.id
            );
            ensure!(
                target.exports.iter().any(|e| target.module(e) == *import),
                "plugin {} imports {import}, which plugin {} does not export",
                manifest.id,
                target.id
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(id: &str, package: &str, exports: &[&str], imports: &[&str]) -> Manifest {
        Manifest {
            id: id.into(),
            abi: 1,
            package: package.into(),
            model_types: vec!["*".into()],
            exports: exports.iter().map(|s| s.to_string()).collect(),
            imports: imports.iter().map(|s| s.to_string()).collect(),
            native: vec![],
            device: None,
        }
    }

    fn error(result: Result<impl std::fmt::Debug>) -> String {
        format!("{:#}", result.unwrap_err())
    }

    #[test]
    fn a_manifest_parses_and_rejects_unknown_fields() {
        let text = r#"{"id": "devices.npu", "abi": 1, "package": "plugins.devices.npu",
            "model_types": ["*"], "exports": ["device_plugin"], "imports": ["plugin_sdk.extension"],
            "native": ["native/Cargo.toml"], "device": {"provider": "npu", "entry": "device_plugin"}}"#;
        let parsed = Manifest::parse(text).unwrap();
        assert_eq!(parsed.device.unwrap().provider, "npu");
        assert!(Manifest::parse(&text.replace("\"abi\"", "\"extra\": 0, \"abi\"")).is_err());
        assert!(Manifest::parse(&text.replace("\"model_types\": [\"*\"],", "")).is_err());
        assert!(
            error(Manifest::parse(&text.replace("\"abi\": 1", "\"abi\": 2"))).contains("ABI 2")
        );
    }

    #[test]
    fn a_single_manifest_is_checked_on_its_own() {
        let ok = manifest(
            "a",
            "plugins.a",
            &["m"],
            &["plugin_sdk.http", "plugins.b.x"],
        );
        ok.validate().unwrap();
        let bad = |m: Manifest, text: &str| assert!(error(m.validate()).contains(text), "{text}");
        bad(manifest("A", "plugins.a", &["m"], &[]), "lowercase");
        bad(manifest("a.", "plugins.a", &["m"], &[]), "lowercase");
        bad(manifest("a", "runtime.a", &["m"], &[]), "under plugins");
        bad(manifest("a", "plugins", &["m"], &[]), "whole plugins");
        bad(manifest("a", "plugins.a", &[], &[]), "exports nothing");
        bad(manifest("a", "plugins.a", &["m", "m"], &[]), "twice");
        bad(
            manifest("a", "plugins.a", &["m"], &["runtime.abi1"]),
            "may import only",
        );
        bad(
            manifest("a", "plugins.a", &["m"], &["plugins"]),
            "may import only",
        );
        bad(
            manifest("a", "plugins.a", &["m"], &["plugins.a.m"]),
            "its own module",
        );
        let typed = |types: &[&str]| {
            let mut m = ok.clone();
            m.model_types = types.iter().map(|s| s.to_string()).collect();
            m
        };
        typed(&["llm", "asr"]).validate().unwrap();
        bad(typed(&[]), "no model type");
        bad(typed(&["LLM"]), "lowercase name");
        bad(typed(&["llm", "llm"]), "twice");
        bad(typed(&["*", "llm"]), "stand alone");
        let mut escaped = ok.clone();
        escaped.native = vec!["../other/Cargo.toml".into()];
        bad(escaped, "inside the plugin");
        let mut device = ok.clone();
        device.device = Some(Device {
            provider: "dev".into(),
            entry: "hidden".into(),
            inventory: None,
        });
        bad(device, "not exported");
    }

    #[test]
    fn imports_of_other_plugins_must_name_their_exports() {
        let host = manifest("host", "plugins.devices.host", &["device_plugin"], &[]);
        let shared = manifest("shared", "plugins.devices", &["paged"], &[]);
        let npu =
            |import: &str| manifest("npu", "plugins.devices.npu", &["device_plugin"], &[import]);
        check_set(&[
            host.clone(),
            shared.clone(),
            npu("plugins.devices.host.device_plugin"),
        ])
        .unwrap();
        check_set(&[host.clone(), shared.clone(), npu("plugins.devices.paged")]).unwrap();
        let set = |import| check_set(&[host.clone(), shared.clone(), npu(import)]);
        assert!(error(set("plugins.devices.host.private")).contains("does not export"));
        assert!(error(set("plugins.devices.private")).contains("plugin shared does not export"));
        assert!(error(set("plugins.common.tasks.one_shot")).contains("no plugin owns"));
    }

    #[test]
    fn ids_packages_and_providers_are_unique_and_exports_stay_in_the_innermost_package() {
        let a = manifest("a", "plugins.a", &["m"], &[]);
        assert!(error(check_set(&[
            a.clone(),
            manifest("a", "plugins.b", &["m"], &[])
        ]))
        .contains("declared twice"));
        assert!(error(check_set(&[
            a.clone(),
            manifest("b", "plugins.a", &["m"], &[])
        ]))
        .contains("both own"));
        let nested = manifest("inner", "plugins.a.inner", &["x"], &[]);
        check_set(&[a.clone(), nested.clone()]).unwrap();
        let shadowed = manifest("a", "plugins.a", &["inner"], &[]);
        assert!(error(check_set(&[shadowed, nested])).contains("belongs to plugin inner"));
        let provider = |id: &str| {
            let mut m = manifest(id, &format!("plugins.{id}"), &["entry"], &[]);
            m.device = Some(Device {
                provider: "same".into(),
                entry: "entry".into(),
                inventory: None,
            });
            m
        };
        assert!(error(check_set(&[provider("x"), provider("y")])).contains("provider same"));
    }
}
