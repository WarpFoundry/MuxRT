//! One local hint shared by the dispatcher and a single worker lifetime.
use contracts::Plugin;
use dispatch::queue::Action;
use std::{io, os::unix::fs::FileExt};
use tempfile::NamedTempFile;

enum Turn {
    Open,
    Resumable,
    Terminal,
}

pub(super) struct YieldHint {
    file: NamedTempFile,
    requested: bool,
    terminal_opens: bool,
    turn: Turn,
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
            terminal_opens: false,
            turn: Turn::Terminal,
        }))
    }

    pub(super) fn begin(&mut self, action: &Action) {
        self.set(false);
        self.turn = match action {
            Action::Step { start: Some(_), .. } | Action::RenewAndStep { start: Some(_), .. } => {
                Turn::Open
            }
            Action::Step { .. }
            | Action::RenewAndStep { .. }
            | Action::GrowAndStep { .. }
            | Action::Input { .. }
            | Action::Batch { resume: true, .. } => Turn::Resumable,
            _ => Turn::Terminal,
        };
    }

    pub(super) fn can_handoff(&self) -> bool {
        match self.turn {
            Turn::Open => !self.terminal_opens,
            Turn::Resumable => true,
            Turn::Terminal => false,
        }
    }

    /// LOAD can invalidate a tentative hint or make an unsignalled owner ready
    /// while the preferred owner's activation is still pending.
    pub(super) fn loaded(&mut self, terminal_opens: bool) -> bool {
        self.terminal_opens = terminal_opens;
        match self.turn {
            Turn::Open if terminal_opens => self.requested,
            _ => self.can_handoff() && !self.requested,
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_resumed_batches_can_give_back_an_unfinished_turn() {
        let mut hint = YieldHint {
            file: NamedTempFile::new().unwrap(),
            requested: false,
            terminal_opens: false,
            turn: Turn::Terminal,
        };
        for resume in [false, true] {
            hint.begin(&Action::Batch {
                plan: 0,
                jobs: Vec::new(),
                resident_grant: Default::default(),
                resume,
                cold: false,
            });
            assert_eq!(hint.can_handoff(), resume);
        }
    }
}
