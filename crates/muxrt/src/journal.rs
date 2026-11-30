//! Optional JSONL journal. Only the writer thread touches the filesystem.
use rustix::fs::{flock, FlockOperation};
use serde_json::{json, Value};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        mpsc::{self, SyncSender, TrySendError},
        Arc,
    },
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub enum Level {
    Error,
    Info,
    Debug,
}
impl Level {
    fn name(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Info => "info",
            Self::Debug => "debug",
        }
    }
}
#[derive(Default)]
struct Counts {
    written: AtomicU64,
    full: AtomicU64,
    failed: AtomicU64,
    oversize: AtomicU64,
    debug_seen: AtomicU64,
    sampled_out: AtomicU64,
}
enum Message {
    Record(Vec<u8>),
    Flush(mpsc::Sender<()>),
}
struct Writer {
    tx: Option<SyncSender<Message>>,
    join: Option<thread::JoinHandle<()>>,
    counts: Arc<Counts>,
    level: Level,
    sample: u64,
    max_bytes: usize,
}
impl Drop for Writer {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}
#[derive(Clone, Default)]
pub struct Journal(Option<Arc<Writer>>);

struct Files {
    stem: &'static str,
    dir: PathBuf,
    max_bytes: usize,
    keep: usize,
}
fn open(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(path)
}
impl Files {
    fn path(&self, index: usize) -> PathBuf {
        self.dir.join(if index == 0 {
            format!("{}.jsonl", self.stem)
        } else {
            format!("{}.{index}.jsonl", self.stem)
        })
    }
    fn append(&self, line: &[u8]) -> io::Result<()> {
        fs::create_dir_all(&self.dir)?;
        // The lock inode survives rotation. SDKs and services may share a directory.
        let lock = open(&self.dir.join(format!(".{}-journal.lock", self.stem)))?;
        flock(&lock, FlockOperation::LockExclusive)?;
        let path = self.path(0);
        let mut file = open(&path)?;
        if file.metadata()?.len() + line.len() as u64 > self.max_bytes as u64 {
            if self.keep == 1 {
                file.set_len(0)?;
            } else {
                for i in (1..self.keep).rev() {
                    match fs::rename(self.path(i - 1), self.path(i)) {
                        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                        result => result?,
                    }
                }
                file = open(&path)?;
            }
        }
        file.write_all(line)
    }
}

impl Journal {
    /// Set MUXRT_LOG_DIR to opt in. All producers sharing it should use the same rotation settings.
    pub fn from_env() -> Self {
        let Some((dir, stem)) = crate::settings::log_dir() else {
            return Self::default();
        };
        fn number(key: &str, fallback: usize) -> usize {
            crate::settings::text(key)
                .and_then(|s| s.parse().ok())
                .filter(|&n| n > 0)
                .unwrap_or(fallback)
        }
        let level = match crate::settings::text("LOG_LEVEL").as_deref() {
            Some("error") => Level::Error,
            Some("debug") => Level::Debug,
            _ => Level::Info,
        };
        let files = Files {
            dir,
            stem,
            max_bytes: number("LOG_FILE_BYTES", 1 << 20),
            keep: number("LOG_FILES", 4).min(128),
        };
        Self::start(
            files,
            number("LOG_QUEUE", 256).min(65536),
            level,
            number("LOG_SAMPLE_EVERY", 1) as u64,
        )
    }
    fn start(files: Files, capacity: usize, level: Level, sample: u64) -> Self {
        let max_bytes = files.max_bytes;
        Self::with_sink(
            move |line| files.append(line),
            capacity,
            level,
            sample,
            max_bytes,
        )
    }
    /// Install an SDK sink that consumes one complete UTF-8 JSON line per call on its own thread.
    pub fn with_sink(
        mut append: impl FnMut(&[u8]) -> io::Result<()> + Send + 'static,
        capacity: usize,
        level: Level,
        sample_every: u64,
        max_bytes: usize,
    ) -> Self {
        let sample = sample_every.max(1);
        let (tx, rx) = mpsc::sync_channel(capacity.max(1));
        let counts = Arc::new(Counts::default());
        let metrics = counts.clone();
        let join = thread::spawn(move || {
            for message in rx {
                match message {
                    Message::Record(line) => {
                        let counter = if append(&line).is_ok() {
                            &metrics.written
                        } else {
                            &metrics.failed
                        };
                        counter.fetch_add(1, Relaxed);
                    }
                    Message::Flush(reply) => {
                        let _ = reply.send(());
                    }
                }
            }
        });
        Self(Some(Arc::new(Writer {
            tx: Some(tx),
            join: Some(join),
            counts,
            level,
            sample,
            max_bytes,
        })))
    }
    pub fn enabled(&self) -> bool {
        self.0.is_some()
    }
    pub fn record(&self, level: Level, event: &'static str, fields: impl FnOnce() -> Value) {
        let Some(w) = &self.0 else {
            return;
        };
        if level > w.level {
            return;
        }
        if level == Level::Debug && w.counts.debug_seen.fetch_add(1, Relaxed) % w.sample != 0 {
            w.counts.sampled_out.fetch_add(1, Relaxed);
            return;
        }
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros();
        let mut line = json!({"time_us":timestamp,"pid":std::process::id(),"level":level.name(),
            "event":event,"fields":fields()})
        .to_string()
        .into_bytes();
        line.push(b'\n');
        if line.len() > w.max_bytes.min(64 << 10) {
            w.counts.oversize.fetch_add(1, Relaxed);
            return;
        }
        match w.tx.as_ref().unwrap().try_send(Message::Record(line)) {
            Ok(()) => (),
            Err(TrySendError::Full(_)) => {
                w.counts.full.fetch_add(1, Relaxed);
            }
            Err(TrySendError::Disconnected(_)) => {
                w.counts.failed.fetch_add(1, Relaxed);
            }
        }
    }
    /// Barrier for orderly shutdown and tests. Routine inference only uses try_send.
    pub fn flush(&self) {
        if let Some(w) = &self.0 {
            let (tx, rx) = mpsc::channel();
            if w.tx.as_ref().unwrap().send(Message::Flush(tx)).is_ok() {
                let _ = rx.recv();
            }
        }
    }
    pub fn status(&self) -> Value {
        let Some(w) = &self.0 else {
            return json!({"enabled":false});
        };
        let c = &w.counts;
        json!({"enabled":true,"level":w.level.name(),"written":c.written.load(Relaxed),
            "queue_dropped":c.full.load(Relaxed),"write_failed":c.failed.load(Relaxed),
            "oversize":c.oversize.load(Relaxed),"sampled_out":c.sampled_out.load(Relaxed)})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn writer(dir: &Path, bytes: usize, capacity: usize) -> Journal {
        Journal::start(
            Files {
                dir: dir.to_owned(),
                stem: "muxrt",
                max_bytes: bytes,
                keep: 2,
            },
            capacity,
            Level::Debug,
            2,
        )
    }
    #[test]
    fn rotates_and_two_writers_retain_complete_lines() {
        let tmp = tempfile::tempdir().unwrap();
        let a = writer(tmp.path(), 300, 64);
        let b = writer(tmp.path(), 300, 64);
        for i in 0..12 {
            for w in [&a, &b] {
                w.record(Level::Info, "example", || json!({"i":i}));
            }
        }
        a.flush();
        b.flush();
        assert_eq!(a.status()["written"], 12);
        assert_eq!(b.status()["written"], 12);
        for name in ["muxrt.jsonl", "muxrt.1.jsonl"] {
            let s = fs::read_to_string(tmp.path().join(name)).unwrap();
            assert!(!s.is_empty() && s.len() <= 300);
            for line in s.lines() {
                assert_eq!(
                    serde_json::from_str::<Value>(line).unwrap()["event"],
                    "example"
                );
            }
        }
        assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 3);
    }
    #[test]
    fn saturated_or_unwritable_sink_does_not_block_producers() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = open(&tmp.path().join(".muxrt-journal.lock")).unwrap();
        flock(&lock, FlockOperation::LockExclusive).unwrap();
        let w = writer(tmp.path(), 200, 1);
        for _ in 0..10 {
            w.record(Level::Info, "load", || Value::Null);
        }
        assert!(w.status()["queue_dropped"].as_u64().unwrap() >= 8);
        drop(lock);
        w.flush();
        let s = w.status();
        assert_eq!(
            s["written"].as_u64().unwrap() + s["queue_dropped"].as_u64().unwrap(),
            10
        );
        let bad = writer(&tmp.path().join("muxrt.jsonl"), 200, 4);
        for _ in 0..2 {
            bad.record(Level::Debug, "step", || Value::Null);
        }
        bad.record(Level::Error, "large", || json!("x".repeat(300)));
        bad.flush();
        let s = bad.status();
        assert_eq!(s["write_failed"], 1);
        assert_eq!(s["oversize"], 1);
        assert_eq!(s["sampled_out"], 1);
    }
}
