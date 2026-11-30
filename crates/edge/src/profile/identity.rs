//! Identity for persistent memory measurements. Launchers may supply their own version probe.
use crate::{install, probe};
use anyhow::{Context, Result};
use contracts::{Catalog, Plan};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

pub(super) fn cache_file(
    cat: &Catalog,
    plan: &Plan,
    root: &Path,
) -> Result<(String, Option<PathBuf>)> {
    let plugin = &cat.plugins[&plan.plugin];
    let mut hash = Sha256::new();
    hash.update(serde_json::to_vec(&(
        5,
        plan,
        plugin,
        &cat.features,
        root.canonicalize()?,
    ))?);
    for name in std::iter::once(plugin.program.as_path()).chain(plugin.args.iter().map(Path::new)) {
        if let Ok(meta) = root.join(name).metadata() {
            hash.update(serde_json::to_vec(&(meta.len(), meta.modified()?))?);
        }
    }
    let identity_args = plugin.profile_identity_args.clone().or_else(|| {
        // Compatibility for Python script launchers in pre-probe catalogs.
        let exe = plugin.program.file_name()?.to_str()?;
        let version = exe.strip_prefix("python")?;
        let script = plugin.args.first()?;
        (version.chars().all(|c| c.is_ascii_digit() || c == '.')
            && Path::new(script).extension()? == "py")
            .then(|| {
                vec![
                    "-c".into(),
                    include_str!("../../../../plugins/runtime/python_identity.py").into(),
                ]
            })
    });
    let mut reusable = true;
    if let Some(args) = identity_args {
        // A released launcher or argument may be unavailable before acquisition.
        // In that case the actual launch can still calibrate after installation.
        let identity = install::materialize(plugin, plan, root).and_then(|(mut command, _)| {
            command.args = command.profile_identity_args.take().unwrap_or(args);
            probe::provider_sample::<Value>(&command, "runtime identity", root)
        });
        match identity {
            Ok(value) if !value.is_null() => hash.update(serde_json::to_vec(&value)?),
            _ => reusable = false,
        }
    }
    // A static deployment catalog can outlive a driver upgrade.
    hash.update(
        fs::read("/proc/driver/nvidia/version")
            .context("reading the active CUDA driver version")?,
    );
    let key = format!("{:x}", hash.finalize());
    let dir = env::var_os("EDGE_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(".edge-cache"));
    Ok((
        key.clone(),
        reusable.then(|| dir.join("memory-profiles").join(format!("{key}.json"))),
    ))
}
