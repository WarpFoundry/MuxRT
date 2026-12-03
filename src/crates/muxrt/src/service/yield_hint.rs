//! One local hint shared by the dispatcher and a single worker lifetime.
use contracts::Plugin;
use std::{io, os::unix::fs::FileExt};
use tempfile::NamedTempFile;

pub(super) struct YieldHint {
    file: NamedTempFile,
    requested: bool,
}

impl YieldHint {
    pub(super) fn attach(plugin: &mut Plugin) -> io::Result<Option<Self>> {
        if std::env::var("MUXRT_COOPERATIVE_YIELD").as_deref() != Ok("1") {
            return Ok(None);
        }
        let file = NamedTempFile::new()?;
        file.as_file().write_all_at(&[0], 0)?;
        plugin.env.insert(
            "MUXRT_WORKER_YIELD_PAGE".into(),
            file.path().to_string_lossy().into_owned(),
        );
        Ok(Some(Self {
            file,
            requested: false,
        }))
    }

    pub(super) fn set(&mut self, requested: bool) {
        if self.requested != requested
            && self
                .file
                .as_file()
                .write_all_at(&[u8::from(requested)], 0)
                .is_ok()
        {
            self.requested = requested;
        }
    }
}
