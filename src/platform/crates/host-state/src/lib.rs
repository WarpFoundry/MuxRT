//! An immutable process-independent snapshot backed by host memory.
use anyhow::{ensure, Result};
use std::{
    fmt, fs,
    path::{Path, PathBuf},
    sync::Arc,
};

struct Image {
    files: Vec<(PathBuf, Box<[u8]>)>,
    bytes: u64,
}

#[derive(Clone)]
pub struct HostCheckpoint(Arc<Image>);

/// Count the complete serialized export without loading tensor contents into memory.
pub fn serialized_bytes(directory: &Path, limit: u64) -> Result<u64> {
    visit_files(directory, limit, |_, _| Ok(()))
}

fn visit_files(
    directory: &Path,
    limit: u64,
    mut visit: impl FnMut(PathBuf, u64) -> Result<()>,
) -> Result<u64> {
    let mut total = 0;
    let mut pending = vec![PathBuf::new()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(directory.join(&dir))? {
            let entry = entry?;
            let relative = dir.join(entry.file_name());
            let kind = entry.file_type()?;
            if kind.is_dir() {
                pending.push(relative);
                continue;
            }
            ensure!(kind.is_file(), "checkpoint entries must be regular files");
            let size = entry.metadata()?.len();
            ensure!(
                size <= limit - total,
                "serialized checkpoint exceeds host quota (allowance {limit} bytes)"
            );
            visit(relative, size)?;
            total += size;
        }
    }
    Ok(total)
}

impl HostCheckpoint {
    pub fn capture(directory: &Path, limit: u64) -> Result<Self> {
        let mut files = Vec::new();
        let bytes = visit_files(directory, limit, |relative, size| {
            let data = fs::read(directory.join(&relative))?.into_boxed_slice();
            ensure!(data.len() as u64 == size, "checkpoint changed after export");
            files.push((relative, data));
            Ok(())
        })?;
        ensure!(!files.is_empty(), "empty checkpoint export");
        Ok(Self(Arc::new(Image { files, bytes })))
    }

    pub fn materialize(&self, directory: &Path) -> Result<()> {
        for (relative, data) in &self.0.files {
            let path = directory.join(relative);
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, data)?;
        }
        Ok(())
    }

    pub fn bytes(&self) -> u64 {
        self.0.bytes
    }
}
impl fmt::Debug for HostCheckpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostCheckpoint")
            .field("bytes", &self.bytes())
            .finish()
    }
}
