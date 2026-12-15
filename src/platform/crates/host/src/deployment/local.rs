//! Read a local model package into the same `Entry` a release index would give.
//!
//! This is the Rust twin of `runtime.planning.release.read_package`. The content identity of a
//! release is a hash over the hashes of its files, so a package moved to another directory keeps
//! its revision. `tests/local_release_cases.json` pins the revision both sides compute.
use super::{
    index::{digest, Artifact, Entry, DECLARATION},
    Manifest,
};
use anyhow::{bail, ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Read,
    path::{Component, Path},
};

/// Declarations in precedence order. An explicit manifest wins over an embedded one.
const NAMES: [&str; 4] = [
    DECLARATION,
    "edge_model.json",
    "muxrt_model.py",
    "edge_model.py",
];

fn declaration(folder: &Path) -> Option<&'static str> {
    NAMES.into_iter().find(|name| folder.join(name).is_file())
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut file = fs::File::open(path)?;
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            return Ok(format!("{:x}", hasher.finalize()));
        }
        hasher.update(&buffer[..n]);
    }
}

/// The revision of a release: a hash of its role-to-hash table in canonical JSON.
pub fn revision(objects: &BTreeMap<String, Artifact>) -> Result<String> {
    let hashes: BTreeMap<_, _> = objects.iter().map(|(n, a)| (n, &a.sha256)).collect();
    Ok(digest(super::abi_json(&hashes)?))
}

/// Only take over uniform native JSON packages. Embedded declarations and
/// packages with Python profiles still require the catalog adapter.
pub(super) fn native(folder: &Path) -> Result<Option<Entry>> {
    if declaration(folder) != Some(DECLARATION) {
        return Ok(None);
    }
    let source = fs::read(folder.join(DECLARATION))?;
    let spec: Manifest = match serde_json::from_slice(&source) {
        Ok(spec) => spec,
        Err(_) => return Ok(None),
    };
    let native = |target: &serde_json::Value| target.get("native_worker").is_some();
    if !spec.targets.values().all(|target| match target.as_array() {
        Some(profiles) => profiles.iter().all(native),
        None => native(target),
    }) {
        return Ok(None);
    }
    snapshot(folder, DECLARATION, source, spec).map(Some)
}

pub fn read(folder: &Path) -> Result<Entry> {
    let name = declaration(folder)
        .with_context(|| format!("missing model package declaration in {}", folder.display()))?;
    ensure!(
        name.ends_with(".json"),
        "{name}: only a JSON package declaration is read natively"
    );
    let source = fs::read(folder.join(name))?;
    let spec: Manifest = serde_json::from_slice(&source)
        .map_err(|e| anyhow::anyhow!("invalid model manifest: {e}"))?;
    snapshot(folder, name, source, spec)
}

fn snapshot(folder: &Path, name: &str, source: Vec<u8>, spec: Manifest) -> Result<Entry> {
    ensure!(spec.abi == 1, "unsupported model manifest ABI");
    ensure!(
        !spec.tasks.is_empty() && !spec.targets.is_empty(),
        "model package must declare tasks and deployment targets"
    );
    let mut objects = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for role in std::iter::once(name).chain(spec.files.iter().map(String::as_str)) {
        let path = Path::new(role);
        // Python compares the text with the normalized path. `components` normalizes in Rust, so
        // the same check is spelled out: every `/`-separated part must be a plain name.
        let plain = !role.is_empty()
            && role.split('/').all(|part| !matches!(part, "" | "." | ".."))
            && path.components().all(|c| matches!(c, Component::Normal(_)));
        if !plain || !seen.insert(role) {
            bail!("invalid package file {role:?}");
        }
    }
    let describe = |role: &str| -> Result<Artifact> {
        let file = folder.join(role);
        Ok(Artifact {
            source: file.to_string_lossy().into_owned(),
            sha256: if role == name {
                digest(&source)
            } else {
                file_sha256(&file)?
            },
            size: fs::metadata(&file)?.len(),
            executable: false,
        })
    };
    // Bound both open files and SHA buffers. Keep revision order independent
    // of thread completion, and never skip verification on a cache hit.
    let roles: Vec<_> = seen.into_iter().collect();
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    for chunk in roles.chunks(workers) {
        std::thread::scope(|scope| -> Result<()> {
            let mut jobs = Vec::new();
            for &role in chunk {
                if role != name && fs::metadata(folder.join(role))?.len() >= 16 << 20 {
                    jobs.push((
                        role,
                        std::thread::Builder::new().spawn_scoped(scope, move || describe(role))?,
                    ));
                } else {
                    objects.insert(role.to_owned(), describe(role)?);
                }
            }
            for (role, job) in jobs {
                let result = job
                    .join()
                    .map_err(|_| anyhow::anyhow!("hashing {role} panicked"))??;
                objects.insert(role.to_owned(), result);
            }
            Ok(())
        })?;
    }
    let revision = revision(&objects)?;
    Ok(Entry {
        spec,
        objects,
        revision,
        cached_only: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn fixtures() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/local_release")
    }

    /// `runtime.planning.release.read_package` computed these revisions and file hashes.
    #[test]
    fn revisions_and_hashes_match_the_python_reader() {
        let expected: Value =
            serde_json::from_slice(&fs::read(fixtures().join("expected.json")).unwrap()).unwrap();
        let cases = expected.as_object().unwrap();
        assert!(cases.len() >= 3);
        for (name, want) in cases {
            let entry = read(&fixtures().join(name)).unwrap();
            assert_eq!(entry.revision, want["revision"], "{name}: revision");
            let hashes: BTreeMap<_, _> = entry
                .objects
                .iter()
                .map(|(role, a)| (role.clone(), a.sha256.clone()))
                .collect();
            assert_eq!(
                serde_json::to_value(hashes).unwrap(),
                want["hashes"],
                "{name}"
            );
        }
    }

    #[test]
    fn parallel_shards_keep_role_identity_and_detect_changes() {
        let dir = tempfile::tempdir().unwrap();
        let spec = serde_json::json!({"abi":1,"model":"m","tasks":["a"],
            "files":["z","a"],"targets":{"linux-host":{}}});
        fs::write(dir.path().join("muxrt_model.json"), spec.to_string()).unwrap();
        for role in ["a", "z"] {
            let file = fs::File::create(dir.path().join(role)).unwrap();
            file.set_len(16 << 20).unwrap();
        }
        let first = read(dir.path()).unwrap();
        assert_eq!(first.objects["a"].sha256, first.objects["z"].sha256);
        let file = fs::OpenOptions::new()
            .write(true)
            .open(dir.path().join("z"))
            .unwrap();
        std::os::unix::fs::FileExt::write_all_at(&file, b"changed", 1024).unwrap();
        let second = read(dir.path()).unwrap();
        assert_ne!(first.revision, second.revision);
        assert_eq!(first.objects["a"].sha256, second.objects["a"].sha256);
        assert_eq!(
            second.objects["z"].sha256,
            file_sha256(&dir.path().join("z")).unwrap()
        );
    }

    #[test]
    fn a_package_without_a_declaration_or_with_an_unsafe_file_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        assert!(format!("{:#}", read(dir.path()).err().unwrap()).contains("missing model package"));
        for bad in ["../x.py", "/etc/passwd", "a//b.py", "./a.py"] {
            let spec = serde_json::json!({"abi":1,"model":"m","tasks":["a"],"files":[bad],
                "targets":{"linux-host":{}}});
            fs::write(dir.path().join("muxrt_model.json"), spec.to_string()).unwrap();
            let error = format!("{:#}", read(dir.path()).err().unwrap());
            assert!(error.contains("invalid package file"), "{bad}: {error}");
        }
    }
}
