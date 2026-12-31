//! Opt-in views of stable local data. Never publish a source link into
//! the immutable object store or change permissions on the source.
use super::{remote, Plan};
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs, io,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
};

pub(super) fn enabled() -> Result<bool> {
    match crate::settings::text("LOCAL_STORAGE").as_deref() {
        None | Some("copy") => Ok(false),
        Some("reference") => Ok(true),
        _ => anyhow::bail!("MUXRT_LOCAL_STORAGE must be copy or reference"),
    }
}

#[derive(Serialize, PartialEq, Eq)]
struct Stamp {
    device: u64,
    inode: u64,
    bytes: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}
impl Stamp {
    fn read(path: &Path) -> io::Result<Self> {
        let m = fs::metadata(path)?;
        if !m.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a regular file",
            ));
        }
        Ok(Self {
            device: m.dev(),
            inode: m.ino(),
            bytes: m.len(),
            modified: (m.mtime(), m.mtime_nsec()),
            changed: (m.ctime(), m.ctime_nsec()),
        })
    }
}

#[derive(Default, Serialize)]
pub(super) struct References(BTreeMap<PathBuf, (PathBuf, Stamp)>);

impl References {
    // Hash only the captured local data, with the same reader bound as the
    // package snapshot. No links are published until every shard matches.
    pub(super) fn verify(&self, plan: &Plan) -> Result<()> {
        if self.empty() {
            return Ok(());
        }
        let verify = |role: &Path, path: &Path| -> Result<()> {
            let digest = super::copy_digest(fs::File::open(path)?, &mut io::sink())?;
            ensure!(
                digest == plan.release[role].sha256,
                "artifact digest mismatch: {}",
                role.display()
            );
            Ok(())
        };
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
        let shards: Vec<_> = self.0.iter().collect();
        for batch in shards.chunks(workers) {
            if let [(role, (path, _))] = batch {
                verify(role, path)?;
                continue;
            }
            std::thread::scope(|scope| -> Result<()> {
                let mut jobs = Vec::new();
                for &(role, (path, _)) in batch {
                    jobs.push(
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || verify(role, path))?,
                    );
                }
                for job in jobs {
                    job.join()
                        .map_err(|_| anyhow::anyhow!("reference verification panicked"))??;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    pub(super) fn capture(plan: &Plan, root: &Path, enabled: bool) -> Result<Self> {
        let mut result = Self::default();
        if enabled {
            for (role, item) in &plan.release {
                if item.executable || remote(&item.source) {
                    continue;
                }
                let path = std::path::absolute(root.join(&item.source))?;
                // A missing source can still be supplied by a copied object.
                if let Ok(stamp) = Stamp::read(&path) {
                    if stamp.bytes >= 16 << 20 {
                        result.0.insert(role.clone(), (path, stamp));
                    }
                }
            }
        }
        Ok(result)
    }

    pub(super) fn empty(&self) -> bool {
        self.0.is_empty()
    }
    pub(super) fn source(&self, role: &Path) -> Option<&Path> {
        self.0.get(role).map(|(path, _)| path.as_path())
    }
    pub(super) fn check(&self) -> Result<()> {
        for (role, (path, expected)) in &self.0 {
            let actual = Stamp::read(path)
                .with_context(|| format!("reading local artifact {}", role.display()))?;
            ensure!(
                actual == *expected,
                "local artifact changed: {}",
                role.display()
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{install_release, layout};
    use super::*;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::{symlink, FileExt};

    #[test]
    fn referenced_shards_publish_only_after_all_digests_match() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let bytes = vec![3u8; 16 << 20];
        let digest = format!("{:x}", Sha256::digest(&bytes));
        fs::write(root.join("left"), &bytes)?;
        fs::write(root.join("right"), &bytes)?;
        fs::File::options()
            .write(true)
            .open(root.join("right"))?
            .write_all_at(&[7], bytes.len() as u64 - 1)?;
        let plan: Plan = serde_json::from_value(json!({
            "id":"p","model":"m","tasks":[],"plugin":"w","compute":["cpu:0"],
            "resident_mib":{},"session_mib":{},"work_mib":{},
            "release":{
                "shards/a":{"source":"left","sha256":digest},
                "shards/b":{"source":"right","sha256":digest}
            }
        }))?;
        let (_, invalid, _) = layout(&plan, root, true)?;
        let err = install_release(&plan, root, true).unwrap_err();
        assert!(err.to_string().contains("digest mismatch"));
        assert!(!invalid.exists());
        fs::write(root.join("right"), &bytes)?;
        install_release(&plan, root, true)?;
        let (_, valid, _) = layout(&plan, root, true)?;
        assert!(valid.join("shards/a").is_symlink());
        assert!(valid.join("shards/b").is_symlink());
        Ok(())
    }

    #[test]
    fn referenced_data_never_aliases_the_copy_cache() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let weights = root.join("weights");
        // An explicit MUXRT_CACHE may retain a copied object from an earlier run.
        let mut bytes = vec![9u8; 16 << 20];
        let prefix = root.as_os_str().as_encoded_bytes();
        bytes[..prefix.len()].copy_from_slice(prefix);
        let digest = format!("{:x}", Sha256::digest(&bytes));
        fs::write(&weights, &bytes)?;
        symlink(&weights, root.join("entry"))?;
        let plan: Plan = serde_json::from_value(json!({
            "id":"p","model":"m","tasks":[],"plugin":"w","compute":["cpu:0"],
            "resident_mib":{},"session_mib":{},"work_mib":{},
            "release":{"data/blob":{"source":"entry","sha256":digest}}
        }))?;
        let (cache, view, guard) = layout(&plan, root, true)?;
        install_release(&plan, root, true)?;
        assert!(view.join("data/blob").is_symlink());
        assert!(!cache.join("objects").join(format!("{digest}-r")).exists());
        let (_, copy, _) = layout(&plan, root, false)?;
        assert_ne!(view, copy);
        install_release(&plan, root, false)?;
        assert!(!copy.join("data/blob").is_symlink());
        fs::File::options()
            .write(true)
            .open(&weights)?
            .write_all_at(&[0], 0)?;
        assert!(guard.check().is_err());
        let (_, changed, _) = layout(&plan, root, true)?;
        assert_ne!(changed, view);
        let err = install_release(&plan, root, true).unwrap_err();
        assert!(err.to_string().contains("digest mismatch"));
        assert!(!changed.exists());
        assert_eq!(fs::read(copy.join("data/blob"))?, bytes);
        fs::write(root.join("new"), &bytes)?;
        fs::rename(root.join("new"), &weights)?;
        let (_, replaced, after) = layout(&plan, root, true)?;
        assert_ne!(replaced, view);
        install_release(&plan, root, true)?;
        fs::remove_file(&weights)?;
        assert!(after.check().is_err());
        install_release(&plan, root, false)?;
        Ok(())
    }
}
