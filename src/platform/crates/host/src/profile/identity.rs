//! Identity for persistent memory measurements. Launchers may supply their own version probe.
use crate::{install, probe};
use anyhow::{Context, Result};
use contracts::{Catalog, Plan, Plugin};
use rustix::fs::{accessat, Access, AtFlags, CWD};
use rustix::io::Errno;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    env, fs, io,
    path::{Path, PathBuf},
};

/// Resolve an external launcher in the worker's working directory and PATH.
/// A trusted release already identifies its packaged executable by content.
fn launcher_identity(plugin: &Plugin, root: &Path) -> Option<(PathBuf, String)> {
    let program = &plugin.program;
    let path = if program.as_os_str().as_encoded_bytes().contains(&b'/') {
        root.join(program)
    } else {
        let search = plugin
            .env
            .get("PATH")
            .map(Into::into)
            .or_else(|| env::var_os("PATH"))?;
        env::split_paths(&search)
            .map(|dir| root.join(dir).join(program))
            .find(|path| {
                path.is_file() && accessat(CWD, path, Access::EXEC_OK, AtFlags::EACCESS).is_ok()
            })?
    };
    file_identity(&path)
}

fn file_identity(path: &Path) -> Option<(PathBuf, String)> {
    let path = path.canonicalize().ok()?;
    if !path.is_file() {
        return None;
    }
    let mut digest = Sha256::new();
    io::copy(&mut fs::File::open(&path).ok()?, &mut digest).ok()?;
    Some((path, format!("{:x}", digest.finalize())))
}

pub(super) fn cache_file(
    cat: &Catalog,
    plan: &Plan,
    root: &Path,
    domain: &str,
) -> Result<(String, Option<PathBuf>)> {
    let plugin = cat
        .plugins
        .get(&plan.plugin)
        .with_context(|| format!("missing plugin {}", plan.plugin))?;
    let mut hash = Sha256::new();
    hash.update(serde_json::to_vec(&(
        6, // Single-row calibration follows the activated worker protocol.
        plan,
        plugin,
        &cat.features,
        root.canonicalize()?,
    ))?);
    if plan.compute[0] != domain {
        hash.update(serde_json::to_vec(&("physical_domain", domain))?);
    }
    let command =
        install::materialize(plugin, plan, root, Some(domain)).map(|(command, _)| command);
    if plan.fixed_memory.is_some() {
        // Older receipts could identify a different allocator than the measured worker.
        let effective_env = command.as_ref().ok().map(|worker| &worker.env);
        hash.update(serde_json::to_vec(&effective_env)?);
    }
    let mut command_known = if plugin
        .program
        .to_str()
        .is_some_and(|name| name.starts_with("@release/"))
        && !plan.release.is_empty()
    {
        true
    } else if let Some(identity) = command
        .as_ref()
        .ok()
        .and_then(|cmd| launcher_identity(cmd, root))
    {
        hash.update(serde_json::to_vec(&identity)?);
        true
    } else {
        false
    };
    // An external device context may allocate persistent buffers during package startup.
    // Release-local contexts are already identified by the plan's artifact digests.
    if let Some(context) = plan.options["package_context"].as_str() {
        if !context.starts_with("@release/") || plan.release.is_empty() {
            match file_identity(&root.join(context)) {
                Some(identity) => hash.update(serde_json::to_vec(&("package_context", identity))?),
                None => command_known = false,
            }
        }
    }
    for name in &plugin.args {
        if name.starts_with("@release/") && !plan.release.is_empty() {
            continue;
        }
        let path = root.join(name);
        match path.metadata() {
            Ok(meta) if meta.is_file() => match file_identity(&path) {
                Some(identity) => hash.update(serde_json::to_vec(&(name, identity))?),
                None => command_known = false,
            },
            Ok(meta) => hash.update(serde_json::to_vec(&(name, meta.len(), meta.modified()?))?),
            Err(e)
                if matches!(
                    Errno::from_io_error(&e),
                    Some(Errno::NOENT | Errno::NOTDIR | Errno::NAMETOOLONG)
                ) => {}
            Err(_) => command_known = false,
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
                    include_str!("../../../../python/runtime/python_identity.py").into(),
                ]
            })
    });
    let dependencies = &plan
        .memory_profile
        .as_ref()
        .context("missing memory profile")?
        .python_modules;
    // A site-selected worker allocator or sampler can change independently of the model.
    let memory_provider = plugin
        .env
        .get("MUXRT_WORKER_MEMORY_PROVIDER")
        .cloned()
        .or_else(|| env::var("MUXRT_WORKER_MEMORY_PROVIDER").ok());
    // Identity only keys a cache; admission owns rejecting malformed declarations. The plan is
    // already hashed above, so a declaration that does not parse only forfeits profile reuse.
    let (mut modules, declarations_known) = match adapter_modules(plan) {
        Some(modules) => (modules, true),
        None => (Vec::new(), false),
    };
    modules.extend(memory_provider);
    if let (Some(entries), Some(stages)) = (
        plan.options["stage_entrypoints"].as_object(),
        &plan.stage_composition,
    ) {
        for slots in stages.resolve(&plan.compute)?.into_values() {
            for provider in slots.into_values() {
                if let Some(entry) = entries
                    .get(&provider)
                    .filter(|e| e["source"] == "installed")
                {
                    let (module, _) = entry["entrypoint"]
                        .as_str()
                        .and_then(|s| s.split_once(':'))
                        .with_context(|| {
                            format!("missing installed stage entrypoint for {provider}")
                        })?;
                    if !modules.iter().any(|m| m == module) {
                        modules.push(module.to_owned());
                    }
                }
            }
        }
    }
    let mut reusable = declarations_known && dependencies.is_empty() && modules.is_empty();
    if let Some(args) = identity_args {
        // A released launcher or argument may be unavailable before acquisition.
        // In that case the actual launch can still calibrate after installation.
        let identity = command.and_then(|mut command| {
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
                reusable = declarations_known
                    && dependencies
                        .iter()
                        .map(String::as_str)
                        .chain(modules.iter().map(String::as_str))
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
    hash.update(crate::deployment::driver_identity()?);
    let key = format!("{:x}", hash.finalize());
    let dir = crate::settings::cache_dir(root);
    Ok((
        key.clone(),
        (command_known && reusable)
            .then(|| dir.join("memory-profiles").join(format!("{key}.json"))),
    ))
}

/// Modules the worker imports from its own interpreter, read through the typed exports.
/// `None` when the legacy declarations do not parse.
fn adapter_modules(plan: &Plan) -> Option<Vec<String>> {
    let exported =
        plugin_core::legacy::exports(&plan.options, plan.result_encoder.as_deref()).ok()?;
    Some(
        exported
            .iter()
            .filter(|d| {
                d.provider.is_none()
                    && (d.source == plugin_core::legacy::Source::Installed
                        || d.contract.name == "result.encoder")
            })
            .filter_map(|d| d.module().map(str::to_owned))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn malformed_legacy_declarations_forfeit_reuse_instead_of_failing() {
        let plan = |options: serde_json::Value| -> Plan {
            serde_json::from_value(serde_json::json!({
                "id": "p", "model": "m", "tasks": [], "plugin": "w", "compute": ["cuda:0"],
                "resident_mib": {}, "session_mib": {}, "work_mib": {}, "options": options,
            }))
            .unwrap()
        };
        let installed =
            serde_json::json!({"task_runner": {"source": "installed", "entrypoint": "pkg.run:f"}});
        assert_eq!(
            adapter_modules(&plan(installed)),
            Some(vec!["pkg.run".to_owned()])
        );
        let missing = serde_json::json!({"task_runner": {"source": "installed"}});
        assert_eq!(adapter_modules(&plan(missing)), None);
    }

    #[test]
    fn worker_path_uses_executable_candidates_relative_to_its_directory() {
        let root = tempfile::tempdir().unwrap();
        for (dir, mode) in [("first", 0o644), ("second", 0o755)] {
            let dir = root.path().join(dir);
            fs::create_dir(&dir).unwrap();
            let exe = dir.join("worker");
            fs::write(&exe, b"build one").unwrap();
            fs::set_permissions(exe, fs::Permissions::from_mode(mode)).unwrap();
        }
        let plugin: Plugin = serde_json::from_value(serde_json::json!({
            "program": "worker", "env": {"PATH": "first:second"}
        }))
        .unwrap();
        let (path, original) = launcher_identity(&plugin, root.path()).unwrap();
        assert_eq!(
            path,
            root.path().canonicalize().unwrap().join("second/worker")
        );
        fs::write(&path, b"build two").unwrap();
        assert_ne!(launcher_identity(&plugin, root.path()).unwrap().1, original);
    }
}
