//! Identity for persistent memory measurements. Launchers may supply their own version probe.
use crate::{install, probe};
use anyhow::{Context, Result};
use contracts::{Catalog, Plan, Plugin};
use rustix::fs::{accessat, Access, AtFlags, CWD};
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
    let command = install::materialize(plugin, plan, root).map(|(command, _)| command);
    let program_known = if plugin.program.starts_with("@release") && !plan.release.is_empty() {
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
    for name in plugin.args.iter().map(Path::new) {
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
        (program_known && reusable)
            .then(|| dir.join("memory-profiles").join(format!("{key}.json"))),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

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
