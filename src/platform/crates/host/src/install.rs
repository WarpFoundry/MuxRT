//! Catalogs are trusted deployment inputs; contents are verified before publication.
use anyhow::{ensure, Context, Result};
use contracts::{Object, Plan, Plugin};
mod availability;
mod reference;
pub use availability::{ReleaseProbe, ReleaseProbes};
use reference::References;
use rustix::fs::{flock, FlockOperation};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read, Write},
    num::NonZeroU32,
    os::unix::fs::PermissionsExt,
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
};
use tempfile::Builder;

fn copy_digest(mut source: impl Read, stage: &mut impl Write) -> io::Result<String> {
    let mut digest = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        match source.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                stage.write_all(&buf[..n])?;
                digest.update(&buf[..n]);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn download(url: &str, stage: &mut fs::File) -> Result<String> {
    let stall = crate::settings::text("FETCH_STALL_SECS")
        .unwrap_or_else(|| "30".into())
        .parse::<NonZeroU32>()
        .context("MUXRT_FETCH_STALL_SECS must be a positive number of seconds")?
        .to_string();
    let mut child = Command::new("curl")
        .args([
            "-fsSL",
            "--proto",
            "=http,https",
            "--proto-redir",
            "=http,https",
            "--connect-timeout",
            &stall,
            "--speed-limit",
            "1",
            "--speed-time",
            &stall,
            "--",
            url,
        ])
        .stdout(Stdio::piped())
        .spawn()?;
    let result = copy_digest(child.stdout.take().expect("piped curl stdout"), stage);
    if result.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let digest = result?;
    ensure!(
        status.code() != Some(28),
        "artifact transfer timed out (connection or low speed for {stall} s)"
    );
    ensure!(status.success(), "fetch failed ({status})");
    Ok(digest)
}

fn object_key(item: &Object) -> Result<String> {
    ensure!(
        item.sha256.len() == 64
            && item
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "bad object hash"
    );
    Ok(format!(
        "{}-{}",
        item.sha256,
        if item.executable { "x" } else { "r" }
    ))
}

fn remote(source: &str) -> bool {
    source.starts_with("https://") || source.starts_with("http://")
}

/// Materialize a pinned data file in the same object store used by releases.
/// Only the trusted distribution selects URLs. Never confer execute permission.
pub fn prepare_data(root: &Path, source: &str, sha256: &str) -> Result<PathBuf> {
    ensure!(source.starts_with("https://"), "expected HTTPS data URL");
    let objects = crate::settings::cache_dir(root).join("objects");
    fs::create_dir_all(&objects)?;
    fetch(
        root,
        &objects,
        &Object {
            source: source.into(),
            sha256: sha256.into(),
            executable: false,
        },
    )
}

fn fetch(root: &Path, objects: &Path, item: &Object) -> Result<PathBuf> {
    let key = object_key(item)?;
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
    let digest = if remote(&item.source) {
        download(&item.source, stage.as_file_mut())?
    } else {
        copy_digest(
            fs::File::open(root.join(&item.source))?,
            stage.as_file_mut(),
        )?
    };
    ensure!(digest == item.sha256, "artifact digest mismatch");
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
fn release_paths(plan: &Plan, root: &Path) -> Result<(PathBuf, PathBuf, References)> {
    layout(plan, root, reference::enabled()?)
}

fn layout(plan: &Plan, root: &Path, enabled: bool) -> Result<(PathBuf, PathBuf, References)> {
    let cache = crate::settings::cache_dir(root);
    let refs = References::capture(plan, root, enabled)?;
    let key = if refs.empty() {
        format!("{:x}", Sha256::digest(serde_json::to_vec(&plan.release)?))
    } else {
        format!(
            "ref-v1-{:x}",
            Sha256::digest(serde_json::to_vec(&(&plan.release, &refs))?)
        )
    };
    let release = cache.join(key);
    Ok((cache, release, refs))
}

pub(super) fn activation_check(plan: &Plan, root: &Path) -> Result<impl FnOnce() -> Result<()>> {
    let refs = References::capture(plan, root, reference::enabled()?)?;
    Ok(move || refs.check())
}

/// Keep a transient local package usable after its staging directory goes
/// away. Stable object paths also make repeated imports share one installation.
/// Reference mode requires large symlink targets to outlive the package.
pub fn pin_local_release(plan: &mut Plan, root: &Path) -> Result<()> {
    let objects = crate::settings::cache_dir(root).join("objects");
    fs::create_dir_all(&objects)?;
    let refs = References::capture(plan, root, reference::enabled()?)?;
    let mut release = plan.release.clone();
    for (role, item) in &mut release {
        ensure!(!remote(&item.source), "expected a local artifact");
        let file = match refs.source(role) {
            Some(path) if path.is_symlink() => path.canonicalize()?,
            _ => fetch(root, &objects, item)?.canonicalize()?,
        };
        item.source = file.to_str().context("invalid object path")?.to_owned();
    }
    plan.release = release;
    Ok(())
}

/// Stage selected plans in catalog order. An empty selector means all plans.
/// Validate selectors before any transfer. The release cache owns publication
/// and retains successful installations if a later transfer fails.
pub fn prepare_catalog_releases(
    catalog: &contracts::Catalog,
    root: &Path,
    ids: &[String],
) -> Result<Vec<Preparation>> {
    use std::collections::BTreeSet;
    ensure!(catalog.version == contracts::ABI, "incompatible catalog");
    let mut known = BTreeSet::new();
    for plan in &catalog.plans {
        ensure!(known.insert(&plan.id), "duplicate plan {}", plan.id);
    }
    let selected: BTreeSet<_> = ids.iter().collect();
    for id in &selected {
        ensure!(known.contains(id), "unknown plan {id}");
    }
    let mut reports = Vec::new();
    for plan in &catalog.plans {
        if !selected.is_empty() && !selected.contains(&plan.id) {
            continue;
        }
        let probe = ReleaseProbe::new(plan, root)?;
        let before = probe.sample();
        prepare_release(plan, root).with_context(|| format!("preparing plan {}", plan.id))?;
        reports.push(Preparation {
            plan: plan.id.clone(),
            before,
            after: probe.sample(),
        });
    }
    Ok(reports)
}

/// Filesystem observations only. No device reservation or worker startup.
#[derive(Debug, serde::Serialize)]
pub struct Preparation {
    pub plan: String,
    pub before: contracts::ReleaseAvailability,
    pub after: contracts::ReleaseAvailability,
}

/// Install and verify the files of a plan without starting its worker.
pub fn prepare_release(plan: &Plan, root: &Path) -> Result<()> {
    if plan.release.is_empty() {
        return Ok(());
    }
    install_release(plan, root, reference::enabled()?)
}

fn install_release(plan: &Plan, root: &Path, enabled: bool) -> Result<()> {
    let (cache, release, refs) = layout(plan, root, enabled)?;
    if !release.is_dir() {
        let objects = cache.join("objects");
        fs::create_dir_all(&objects)?;
        let stage = tempfile::tempdir_in(&cache)?;
        for path in plan.release.keys() {
            ensure!(
                !path.as_os_str().is_empty()
                    && path.components().all(|c| matches!(c, Component::Normal(_)))
                    && !path
                        .ancestors()
                        .skip(1)
                        .any(|parent| plan.release.contains_key(parent)),
                "invalid artifact path"
            );
        }
        refs.verify(plan)?;
        for (path, obj) in &plan.release {
            let dest = stage.path().join(path);
            fs::create_dir_all(dest.parent().context("missing parent")?)?;
            if let Some(source) = refs.source(path) {
                std::os::unix::fs::symlink(source, dest)?;
            } else {
                fs::hard_link(fetch(root, &objects, obj)?, dest)?;
            }
        }
        refs.check()?;
        if let Err(e) = fs::rename(stage.path(), &release) {
            if !release.is_dir() {
                return Err(e.into());
            }
        }
    }
    refs.check()
}
/// Install a release and resolve the command and options used by a package profiler.
pub fn prepare_worker(plugin: &Plugin, plan: &Plan, root: &Path) -> Result<(Plugin, Plan)> {
    prepare_release(plan, root)?;
    let domain = plan
        .compute
        .first()
        .filter(|id| crate::deployment::has_fixed_pool(id));
    materialize(plugin, plan, root, domain.map(String::as_str))
}

pub(super) fn materialize(
    plugin: &Plugin,
    plan: &Plan,
    root: &Path,
    pool: Option<&str>,
) -> Result<(Plugin, Plan)> {
    materialize_with_source(plugin, plan, root, pool).map(|(plugin, plan, _)| (plugin, plan))
}

/// Like [`materialize`], and also returns the plan's `program_source` with its graph resolved.
/// Workers never see the declaration: it is a host input to the program cache.
pub(super) fn materialize_with_source(
    plugin: &Plugin,
    plan: &Plan,
    root: &Path,
    pool: Option<&str>,
) -> Result<(Plugin, Plan, Option<Value>)> {
    let mut plugin = plugin.clone();
    // Identity probes, calibration and inference must see the same fixed placement.
    if let Some(domain) = pool.filter(|_| plan.fixed_memory.is_some()) {
        crate::deployment::configure_fixed_pool(&mut plugin, domain)?;
    }
    let mut plan = plan.clone();
    let mut source = plan
        .options
        .as_object_mut()
        .and_then(|options| options.remove("program_source"));
    if plan.release.is_empty() {
        return Ok((plugin, plan, source));
    }
    let (_, release, _) = release_paths(&plan, root)?;
    let release = release.canonicalize()?;
    plugin.program = PathBuf::from(resolve(&plugin.program.to_string_lossy(), &release)?);
    for arg in plugin
        .args
        .iter_mut()
        .chain(plugin.profile_identity_args.iter_mut().flatten())
    {
        *arg = resolve(arg, &release)?;
    }
    for value in plugin.env.values_mut() {
        *value = resolve(value, &release)?;
    }
    options(&mut plan.options, &release)?;
    if let Some(source) = source.as_mut() {
        options(source, &release)?;
    }
    Ok((plugin, plan, source))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn preparation_selects_plans_and_retries_failed_publication() -> Result<()> {
        use contracts::ReleaseAvailability::*;
        let root = tempfile::tempdir()?;
        let path = root.path();
        // Each invocation must start cold even with an explicit shared MUXRT_CACHE.
        let payload = |id: &str| path.join(id).into_os_string().into_encoded_bytes();
        let plan = |id: &str| {
            json!({
                "id":id, "model":"m", "tasks":[], "plugin":"w", "compute":["cpu:0"],
                "resident_mib":{}, "session_mib":{}, "work_mib":{},
                "release":{"input":{"source":id,"sha256":format!("{:x}",Sha256::digest(payload(id)))}}
            })
        };
        let mut catalog: contracts::Catalog = serde_json::from_value(json!({
            "version":contracts::ABI,"devices":{},"plugins":{"w":{"program":"never-run"}},
            "plans":[plan("one"),plan("two"),plan("external")]
        }))?;
        catalog.plans[2].release.clear();
        fs::write(path.join("one"), payload("one"))?;
        fs::write(path.join("two"), "invalid")?;
        let first = ReleaseProbe::new(&catalog.plans[0], path)?;
        let second = ReleaseProbe::new(&catalog.plans[1], path)?;
        assert!(
            prepare_catalog_releases(&catalog, path, &["one".into(), "missing".into()]).is_err()
        );
        assert_eq!(first.sample(), Local);
        let selected = prepare_catalog_releases(&catalog, path, &["one".into(), "one".into()])?;
        assert_eq!(selected.len(), 1);
        assert_eq!((selected[0].before, selected[0].after), (Local, Installed));
        fs::remove_file(path.join("one"))?;
        assert!(prepare_catalog_releases(&catalog, path, &[]).is_err());
        assert_eq!((first.sample(), second.sample()), (Installed, Local));
        fs::write(path.join("two"), payload("two"))?;
        let all = prepare_catalog_releases(&catalog, path, &[])?;
        assert_eq!(all[0].before, Installed);
        assert_eq!(all[1].after, Installed);
        assert_eq!(all[2].after, Unmanaged);
        Ok(())
    }

    #[test]
    fn transient_directories_share_one_installation() -> Result<()> {
        let root = tempfile::tempdir()?;
        let mut installed = Vec::new();
        for _ in 0..2 {
            let stage = tempfile::tempdir_in(root.path())?;
            let input = stage.path().join("input");
            fs::write(&input, b"weights")?;
            let mut plan: Plan = serde_json::from_value(json!({
                "id":"p", "model":"m", "tasks":[], "plugin":"w", "compute":["cpu:0"],
                "resident_mib":{}, "session_mib":{}, "work_mib":{},
                "release":{"input":{"source":input,"sha256":format!("{:x}",Sha256::digest(b"weights"))}}
            }))?;
            pin_local_release(&mut plan, root.path())?;
            drop(stage);
            prepare_release(&plan, root.path())?;
            let (_, path, _) = release_paths(&plan, root.path())?;
            assert_eq!(fs::read(path.join("input"))?, b"weights");
            installed.push(path);
        }
        assert_eq!(installed[0], installed[1]);
        Ok(())
    }

    #[test]
    fn workers_never_see_the_program_source() {
        let root = tempfile::tempdir().unwrap();
        let plugin: Plugin = serde_json::from_value(json!({"program": "@release/worker"})).unwrap();
        let mut plan: Plan = serde_json::from_value(json!({
            "id": "p", "model": "m", "tasks": [], "plugin": "w", "compute": ["cpu:0"],
            "resident_mib": {}, "session_mib": {}, "work_mib": {},
            "release": {"native.bin": {"sha256": "h", "source": "native.bin"}},
            "options": {"weights": "@release/native.bin",
                "program_source": {"format": "f", "graph": "@release/native.bin"}},
        }))
        .unwrap();
        let (_, release, _) = release_paths(&plan, root.path()).unwrap();
        fs::create_dir_all(&release).unwrap();
        let release = release.canonicalize().unwrap();
        let graph = release.join("native.bin").to_string_lossy().into_owned();
        let (_, installed, source) =
            materialize_with_source(&plugin, &plan, root.path(), None).unwrap();
        assert!(installed.options.get("program_source").is_none());
        assert_eq!(installed.options["weights"], json!(graph));
        assert_eq!(source.unwrap()["graph"], json!(graph));
        let (_, installed) = materialize(&plugin, &plan, root.path(), None).unwrap();
        assert!(installed.options.get("program_source").is_none());
        plan.release.clear();
        let (_, installed, source) =
            materialize_with_source(&plugin, &plan, root.path(), None).unwrap();
        assert!(installed.options.get("program_source").is_none());
        assert!(source.is_some());
    }
}
