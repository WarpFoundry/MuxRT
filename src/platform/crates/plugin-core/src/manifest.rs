//! Native plugin source inventory and ownership checks.
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

/// The file name of a plugin manifest, found at the root of each plugin unit.
pub const FILE_NAME: &str = "muxrt-plugin.json";
/// The plugin ABI this host implements.
pub const SUPPORTED_ABI: u32 = 1;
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
    /// The package the unit owns, under `plugins`.
    pub package: String,
    /// The model types the unit serves, from the product's vocabulary, or `["*"]` for every
    /// type. The platform never interprets them; they let a product compose by model type.
    pub model_types: Vec<String>,
    pub native: Vec<String>,
    #[serde(default)]
    pub provider: Option<String>,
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
        ensure!(!self.native.is_empty(), "plugin {id} has no native sources");
        if let Some(provider) = &self.provider {
            ensure!(is_id(provider), "invalid provider {provider}");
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
        Ok(())
    }
}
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
        if let Some(provider) = &manifest.provider {
            ensure!(
                providers.insert(provider),
                "device provider {provider} is declared twice"
            );
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn fixture() -> serde_json::Value {
        json!({"abi":1,"id":"test","package":"plugins.test","native":["native/Cargo.toml"],"model_types":["*"],"provider":"test"})
    }
    #[test]
    fn only_native_units() {
        for (key, value) in [
            ("imports", json!([])),
            ("native", json!([])),
            ("native", json!(["../k"])),
            ("native", json!(["/k"])),
            ("provider", json!("!")),
            ("abi", json!(2)),
            ("model_types", json!(["*", "llm"])),
            ("package", json!("root")),
        ] {
            let mut m = fixture();
            m[key] = value;
            assert!(Manifest::parse(&m.to_string()).is_err(), "{key}")
        }
    }
    #[test]
    fn unique_ownership() {
        let first = Manifest::parse(&fixture().to_string()).unwrap();
        for field in ["id", "package", "provider"] {
            let mut next = first.clone();
            if field != "id" {
                next.id = "second".into()
            }
            if field != "package" {
                next.package = "plugins.second".into()
            }
            if field != "provider" {
                next.provider = None
            }
            assert!(check_set(&[first.clone(), next]).is_err())
        }
    }
}
