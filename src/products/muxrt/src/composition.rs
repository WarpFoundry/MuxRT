//! Check only the distribution's own Python namespace. External wheels keep
//! their interpreter-specific lookup and release-local exports stay private.
use anyhow::Result;
#[cfg(feature = "checkpoint-providers")]
use anyhow::{ensure, Context};
use plugin_core::manifest::PLUGIN_PACKAGE;
#[cfg(feature = "checkpoint-providers")]
use plugin_core::manifest::{Manifest, FILE_NAME};
#[cfg(feature = "checkpoint-providers")]
use std::{fs, path::Path};

pub(super) fn check_module(module: &str) -> Result<()> {
    if module.split('.').next() != Some(PLUGIN_PACKAGE) {
        return Ok(());
    }
    #[cfg(not(feature = "checkpoint-providers"))]
    anyhow::bail!("unavailable installed plugin {module}: checkpoint providers disabled");
    #[cfg(feature = "checkpoint-providers")]
    let tools = super::adapter_tools();
    #[cfg(feature = "checkpoint-providers")]
    check_export(tools.parent().context("missing product directory")?, module)
        .map_err(|error| anyhow::anyhow!("unavailable installed plugin {module}: {error:#}"))
}

#[cfg(feature = "checkpoint-providers")]
fn check_export(product: &Path, module: &str) -> Result<()> {
    let (package, export) = module.rsplit_once('.').context("missing plugin export")?;
    ensure!(
        module
            .split('.')
            .all(|part| !part.is_empty()
                && part.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')),
        "invalid plugin module"
    );
    let source = product
        .parent()
        .and_then(Path::parent)
        .context("missing distribution root")?;
    let dir = source.join(package.replace('.', "/"));
    let manifest = Manifest::parse(&fs::read_to_string(dir.join(FILE_NAME))?)?;
    ensure!(
        manifest.package == package && manifest.exports.iter().any(|name| name == export),
        "module is not a public export of {}",
        manifest.id
    );
    let composition: serde_json::Value =
        serde_json::from_slice(&fs::read(product.join("composition.json"))?)?;
    ensure!(
        composition["abi"] == 1
            && composition["plugins"]
                .as_array()
                .is_some_and(|ids| ids.iter().any(|id| id == &manifest.id)),
        "the composition does not ship {}",
        manifest.id
    );
    ensure!(
        dir.join(format!("{export}.py")).is_file() || dir.join(export).is_dir(),
        "missing implementation of {module}"
    );
    Ok(())
}

#[test]
#[cfg(not(feature = "checkpoint-providers"))]
fn native_build_does_not_discover_installed_python_plugins() {
    assert!(check_module(&format!("{PLUGIN_PACKAGE}.example")).is_err());
    assert!(check_module("external.example").is_ok());
}
