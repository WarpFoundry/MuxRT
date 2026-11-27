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

impl HostCheckpoint {
    pub fn capture(directory: &Path, limit: u64) -> Result<Self> {
        let mut image = Image {
            files: Vec::new(),
            bytes: 0,
        };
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
                    size <= limit - image.bytes,
                    "serialized checkpoint exceeds host quota"
                );
                let data = fs::read(entry.path())?.into_boxed_slice();
                ensure!(data.len() as u64 == size, "checkpoint changed after export");
                image.bytes += size;
                image.files.push((relative, data));
            }
        }
        ensure!(!image.files.is_empty(), "empty checkpoint export");
        Ok(Self(Arc::new(image)))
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
