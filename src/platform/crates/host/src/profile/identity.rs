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
    let reusable = if let Some(args) = &plugin.profile_identity_args {
        match command.and_then(|mut cmd| {
            cmd.args = args.clone();
            probe::provider_sample::<Value>(&cmd, "runtime identity", root)
        }) {
            Ok(value) if !value.is_null() => {
                hash.update(serde_json::to_vec(&value)?);
                true
            }
            _ => false,
        }
    } else {
        true
    };
    hash.update(crate::deployment::driver_identity()?);
    let key = format!("{:x}", hash.finalize());
    let dir = crate::settings::cache_dir(root);
    Ok((
        key.clone(),
        (command_known && reusable)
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
