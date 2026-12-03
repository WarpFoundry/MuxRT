//! Identity for persistent memory measurements. Launchers may supply their own version probe.
use crate::{install, probe};
use anyhow::{Context, Result};
use contracts::{Catalog, Plan};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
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
                    include_str!("../../../../runtime/python_identity.py").into(),
                ]
            })
    });
    let dependencies = &plan
        .memory_profile
        .as_ref()
        .context("missing memory profile")?
        .python_modules;
    let modules: Vec<_> = ["task_runner", "speculative_decoding"]
        .iter()
        .map(|role| &plan.options[*role])
        .filter(|adapter| adapter["source"] == "installed")
        .filter_map(|adapter| adapter["entrypoint"].as_str()?.split_once(':'))
        .map(|(module, _)| module)
        .collect();
    let mut reusable = dependencies.is_empty() && modules.is_empty();
    if let Some(args) = identity_args {
        // A released launcher or argument may be unavailable before acquisition.
        // In that case the actual launch can still calibrate after installation.
        let identity = install::materialize(plugin, plan, root).and_then(|(mut command, _)| {
            command.args = command.profile_identity_args.take().unwrap_or(args);
            if !dependencies.is_empty() {
                command.env.insert(
                    "MUXRT_PROFILE_MODULES".into(),
                    serde_json::to_string(dependencies)?,
                );
            }
            command.env.insert(
                "MUXRT_PROFILE_ADAPTERS".into(),
                serde_json::to_string(&modules)?,
            );
            probe::provider_sample::<Value>(&command, "runtime identity", root)
        });
        match identity {
            Ok(value) if !value.is_null() => {
                // The built-in adapter-only probe uses [interpreter, distributions, sources].
                let sources = value.get("python_modules").or_else(|| value.get(2));
                reusable = dependencies
                    .iter()
                    .map(String::as_str)
                    .chain(modules.iter().copied())
                    .all(|name| {
                        sources
                            .and_then(|map| map.get(name))
                            .and_then(Value::as_array)
                            .is_some_and(|files| !files.is_empty())
                    });
                hash.update(serde_json::to_vec(&value)?);
            }
            _ => reusable = false,
        }
    }
    // A static deployment catalog can outlive a driver upgrade.
    hash.update(
        fs::read("/proc/driver/nvidia/version")
            .context("reading the active CUDA driver version")?,
    );
    let key = format!("{:x}", hash.finalize());
    let dir = crate::settings::cache_dir(root);
    Ok((
        key.clone(),
        reusable.then(|| dir.join("memory-profiles").join(format!("{key}.json"))),
    ))
}
