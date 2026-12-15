//! One local hint shared by the dispatcher and a single worker lifetime.
use contracts::Plugin;
use dispatch::queue::Action;
use std::{collections::BTreeSet, io, os::unix::fs::FileExt, time::Instant};
use tempfile::NamedTempFile;

enum Turn {
    Open,
    Resumable,
    Terminal,
}

pub(super) struct YieldHint {
    file: NamedTempFile,
    requested: bool,
    published: Option<Instant>,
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
            published: None,
            terminal_opens: false,
            turn: Turn::Terminal,
        }))
    }

    pub(super) fn begin(&mut self, action: &Action, open_batch: &BTreeSet<String>) {
        self.published = None;
        self.set(false);
        self.turn = match action {
            // Like Peer::open_sessions, distinguish open + tick_batch from
            // a terminal batch forward. Only the former owns resumable rows.
            Action::Batch {
                jobs,
                resume: false,
                ..
            } if jobs
                .first()
                .is_some_and(|job| open_batch.contains(&job.task)) =>
            {
                Turn::Open
            }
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
        matches!(self.turn, Turn::Open | Turn::Resumable)
    }

    pub(super) fn take_publication(&mut self) -> Option<Instant> {
        self.published.take()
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
            if requested {
                self.published = Some(Instant::now());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_requests_keep_the_first_successful_publication() {
        let mut hint = YieldHint {
            file: NamedTempFile::new().unwrap(),
            requested: false,
            published: None,
            terminal_opens: false,
            turn: Turn::Resumable,
        };
        hint.set(true);
        let first = hint.published.unwrap();
        hint.set(true);
        assert_eq!(hint.take_publication(), Some(first));
        assert_eq!(hint.take_publication(), None);
        hint.begin(
            &Action::Input {
                plan: 0,
                id: "stream".into(),
                chunk: serde_json::from_value(serde_json::json!({"sequence":0,"data":1})).unwrap(),
            },
            &BTreeSet::new(),
        );
        assert!(hint.can_handoff());
        assert_eq!(hint.take_publication(), None);
        hint.set(true);
        assert!(hint.take_publication().is_some());
    }

    #[test]
    fn only_initial_session_batches_and_resumed_batches_can_yield() {
        let mut hint = YieldHint {
            file: NamedTempFile::new().unwrap(),
            requested: false,
            published: None,
            terminal_opens: false,
            turn: Turn::Terminal,
        };
        let job: contracts::Request = serde_json::from_value(serde_json::json!({
            "id":"one","model":"worker","task":"generate","input":{}
        }))
        .unwrap();
        let tasks = BTreeSet::from(["generate".to_owned()]);
        for resume in [false, true] {
            let batch = Action::Batch {
                plan: 0,
                jobs: vec![job.clone().into()],
                resident_grant: Default::default(),
                resume,
                cold: false,
            };
            hint.begin(&batch, &BTreeSet::new());
            assert_eq!(hint.can_handoff(), resume);
            hint.begin(&batch, &tasks);
            assert!(hint.can_handoff());
            assert!(hint.loaded(true));
            assert_eq!(hint.can_handoff(), resume);
            hint.loaded(false);
        }
    }
}
