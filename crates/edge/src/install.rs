//! Catalogs are trusted deployment inputs; contents are verified before publication.
use anyhow::{ensure, Context, Result};
use contracts::{Object, Plan, Plugin};
use rustix::fs::{flock, FlockOperation};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Read, Seek},
    os::unix::fs::PermissionsExt,
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
};
use tempfile::Builder;

fn hash(mut r: impl Read) -> Result<String> {
    let mut digest = Sha256::new();
    io::copy(&mut r, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}
fn fetch(root: &Path, objects: &Path, item: &Object) -> Result<PathBuf> {
    ensure!(
        item.sha256.len() == 64
            && item
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "bad object hash"
    );
    let key = format!(
        "{}-{}",
        item.sha256,
        if item.executable { "x" } else { "r" }
    );
    let name = objects.join(&key);
    if name.is_file() {
        return Ok(name);
    }
    let transfers = objects.join(".transfers");
    fs::create_dir_all(&transfers)?;
    // Keep a stable lock inode across failures, retries and concurrent releases.
    let owner = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(transfers.join(format!("{key}.lock")))?;
    flock(&owner, FlockOperation::LockExclusive)?;
    if name.is_file() {
        return Ok(name);
    }
    // A killed installer can leave one partial file. Unlink it under the lock
    // so a surviving old file descriptor cannot change the next attempt.
    match fs::remove_file(transfers.join(format!("{key}.part"))) {
        Ok(()) => (),
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    let mut stage = Builder::new()
        .prefix(&key)
        .suffix(".part")
        .rand_bytes(0)
        .tempfile_in(&transfers)?;
    if item.source.starts_with("https://") || item.source.starts_with("http://") {
        let status = Command::new("curl")
            .args([
                "-fsSL",
                "--proto",
                "=http,https",
                "--proto-redir",
                "=http,https",
                "--",
                &item.source,
            ])
            .stdout(Stdio::from(stage.reopen()?))
            .status()?;
        ensure!(status.success(), "fetch failed");
    } else {
        io::copy(&mut fs::File::open(root.join(&item.source))?, &mut stage)?;
    }
    stage.as_file_mut().rewind()?;
    ensure!(
        hash(stage.as_file_mut())? == item.sha256,
        "artifact digest mismatch"
    );
    stage
        .as_file()
        .set_permissions(fs::Permissions::from_mode(if item.executable {
            0o555
        } else {
            0o444
        }))?;
    if let Err(e) = stage.persist_noclobber(&name) {
        if !name.is_file() {
            return Err(e.error.into());
        }
    }
    Ok(name)
}
fn resolve(s: &str, release: &Path) -> Result<String> {
    let Some(rel) = s.strip_prefix("@release/") else {
        return Ok(s.into());
    };
    ensure!(
        Path::new(rel)
            .components()
            .all(|c| matches!(c, Component::Normal(_))),
        "invalid role path"
    );
    Ok(release.join(rel).to_string_lossy().into_owned())
}
fn options(v: &mut Value, dir: &Path) -> Result<()> {
    match v {
        Value::String(s) => *s = resolve(s, dir)?,
        Value::Object(m) => {
            for value in m.values_mut() {
                options(value, dir)?
            }
        }
        Value::Array(a) => {
            for value in a {
                options(value, dir)?
            }
        }
        _ => (),
    };
    Ok(())
}
pub fn materialize(plugin: &Plugin, plan: &Plan, root: &Path) -> Result<(Plugin, Plan)> {
    let mut plugin = Plugin {
        program: plugin.program.clone(),
        args: plugin.args.clone(),
        env: plugin.env.clone(),
    };
    let mut plan = plan.clone();
    if plan.release.is_empty() {
        return Ok((plugin, plan));
    }
    let cache = env::var_os("EDGE_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(".edge-cache"));
    let objects = cache.join("objects");
    fs::create_dir_all(&objects)?;
    let release = cache.join(hash(serde_json::to_vec(&plan.release)?.as_slice())?);
    if !release.is_dir() {
        let mut installed = Vec::with_capacity(plan.release.len());
        for (path, obj) in &plan.release {
            ensure!(
                !path.as_os_str().is_empty()
                    && path.components().all(|c| matches!(c, Component::Normal(_))),
                "invalid artifact path"
            );
            installed.push((path, fetch(root, &objects, obj)?));
        }
        let stage = tempfile::tempdir_in(&cache)?;
        for (path, object) in installed {
            let dest = stage.path().join(path);
            fs::create_dir_all(dest.parent().context("missing parent")?)?;
            fs::hard_link(object, dest)?;
        }
        if let Err(e) = fs::rename(stage.path(), &release) {
            if !release.is_dir() {
                return Err(e.into());
            }
        }
    }
    let release = release.canonicalize()?;
    plugin.program = PathBuf::from(resolve(&plugin.program.to_string_lossy(), &release)?);
    for arg in &mut plugin.args {
        *arg = resolve(arg, &release)?;
    }
    for value in plugin.env.values_mut() {
        *value = resolve(value, &release)?;
    }
    options(&mut plan.options, &release)?;
    Ok((plugin, plan))
}
