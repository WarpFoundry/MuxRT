use crate::{
    journal::{Journal, Level},
    worker_log::WorkerLog,
    worker_pipe::CommandBudget,
};
use anyhow::{anyhow, ensure, Context, Result};
use contracts::{Plan, Plugin, Progress, ABI};
mod command;
mod scheduled;
pub(crate) use command::InstanceCommand;
use contracts::{InputChunk, Request, RequestFailure, StepBudget};
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, BufReader},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver},
    thread,
    time::{Duration, Instant},
};

struct BoundaryOutput {
    bytes: Vec<u8>,
    limit: u64,
}

impl io::Write for BoundaryOutput {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() as u64 > self.limit.saturating_sub(self.bytes.len() as u64) {
            return Err(io::Error::other(
                "published output exceeds checkpoint allowance",
            ));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct ReplyMetadata {
    batch_report: Option<Value>,
    plan_input_mismatch: bool,
    model_output_error: bool,
    session_owner: Option<String>,
}

pub(crate) struct Peer {
    child: Child,
    log: WorkerLog,
    lines: Receiver<std::io::Result<String>>,
    timeout: Duration,
    bounded_staging: bool,
    step_budget: bool,
    warmup_report: Value,
    load_report: Value,
}
impl Peer {
    pub(crate) fn start(plugin: &Plugin, plan: &Plan, root: &Path, log: WorkerLog) -> Result<Self> {
        let mut child = Command::new(&plugin.program)
            .args(&plugin.args)
            .envs(&plugin.env)
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let reader = BufReader::new(child.stdout.take().context("missing worker stdout")?);
        let (send, lines) = mpsc::sync_channel(1);
        thread::spawn(move || {
            for line in reader.lines() {
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        let timeout = Duration::from_millis(
            plan.options["worker_timeout_ms"]
                .as_u64()
                .unwrap_or(300_000)
                .max(1),
        );
        let mut peer = Peer {
            child,
            log,
            lines,
            timeout,
            bounded_staging: false,
            step_budget: false,
            warmup_report: Value::Null,
            load_report: Value::Null,
        };
        let pipe = peer.child.stdin.as_ref().context("missing worker stdin")?;
        let flags = rustix::fs::fcntl_getfl(pipe)?;
        rustix::fs::fcntl_setfl(pipe, flags | rustix::fs::OFlags::NONBLOCK)?;
        let hello = peer.call(json!({"op":"hello"}))?.map_err(|s| anyhow!(s))?;
        ensure!(hello["abi"] == ABI, "worker ABI mismatch");
        peer.step_budget = hello["step_budget"].as_bool().unwrap_or(false);
        peer.bounded_staging = hello["bounded_snapshot_staging"].as_bool().unwrap_or(false);
        Ok(peer)
    }
    pub(crate) fn checked(&mut self, command: Value) -> Result<Value> {
        self.call(command)?.map_err(|reason| anyhow!(reason))
    }
    pub(crate) fn load_model(&mut self, plan: &Plan) -> Result<()> {
        self.load_report = self
            .call(json!({"op":"load","plan":plan}))?
            .map_err(|s| anyhow!(s))?;
        if !self.bounded_staging {
            if let Some(report) = self.load_report.as_object_mut() {
                report.remove("snapshot_group");
                report.remove("snapshot_protocol");
                report.remove("host_checkpoint");
            }
        }
        if let Some(config) = &plan.warmup {
            self.warmup_report = self
                .call(json!({"op":"warmup","config":config}))?
                .map_err(|error| anyhow!("warmup failed: {error}"))?;
        }
        Ok(())
    }
    fn call(&mut self, q: Value) -> Result<Result<Value, String>> {
        self.call_reported(q, &mut ReplyMetadata::default())
    }
    fn call_reported(
        &mut self,
        q: Value,
        report: &mut ReplyMetadata,
    ) -> Result<Result<Value, String>> {
        ensure!(self.child.stdin.is_some(), "worker transport is closed");
        let since = Instant::now();
        let reply = self.exchange(&q, report);
        if self.log.journal.enabled() {
            self.log.command(self.child.id(), &q, &reply, since);
        }
        if reply.is_err() {
            // The child may still execute a partial or timed-out command. Retire this channel
            // before a caller can issue another command or release its admission.
            self.terminate();
        }
        reply
    }
    fn exchange(&mut self, q: &Value, report: &mut ReplyMetadata) -> Result<Result<Value, String>> {
        let budget = CommandBudget::new(self.timeout);
        let op = q["op"].as_str().unwrap_or("command");
        let timed_out = || {
            anyhow!(
                "worker timed out during {op} after {} ms",
                self.timeout.as_millis()
            )
        };
        let input = self.child.stdin.as_mut().context("worker stdin closed")?;
        if let Err(e) = budget.send(input, q) {
            return Err(if e.kind() == io::ErrorKind::TimedOut {
                timed_out()
            } else {
                e.into()
            });
        }
        let s = match self
            .lines
            .recv_timeout(budget.remaining().map_err(|_| timed_out())?)
        {
            Ok(line) => line?,
            Err(mpsc::RecvTimeoutError::Timeout) => return Err(timed_out()),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(match self.child.try_wait()? {
                    Some(status) => anyhow!("worker exited during {op} ({status})"),
                    None => anyhow!("worker closed its reply channel during {op}"),
                });
            }
        };
        let mut v: Value = serde_json::from_str(&s)?;
        if let Some(error) = v["error"].as_str() {
            report.model_output_error = v["error_kind"] == "model_output_error";
            report.plan_input_mismatch = v["error_kind"] == "plan_input_mismatch";
            if v["error_kind"] == "session_busy" {
                report.session_owner = v["owner"].as_str().map(str::to_owned);
            }
            return Ok(Err(error.into()));
        }
        ensure!(v.get("ok").is_some(), "malformed worker reply");
        report.batch_report = v
            .get_mut("batch_report")
            .filter(|r| r.is_object())
            .map(Value::take);
        Ok(Ok(v["ok"].take()))
    }
    fn terminate(&mut self) {
        if self.child.stdin.take().is_some() {
            let retiring = Instant::now();
            let _ = self.child.kill();
            self.reap(retiring);
        }
    }
    fn reap(&mut self, since: Instant) {
        if self.child.wait().is_ok() {
            self.log
                .lifecycle("worker_reaped", Some(self.child.id()), Level::Info, since);
        }
    }
}
impl Drop for Peer {
    fn drop(&mut self) {
        let since = Instant::now();
        if self.child.stdin.take().is_none() {
            return;
        }
        let until = Instant::now() + Duration::from_millis(500);
        while self.child.try_wait().ok().flatten().is_none() && Instant::now() < until {
            thread::sleep(Duration::from_millis(5));
        }
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
        }
        self.reap(since);
    }
}

pub enum Outcome {
    RenewalDeclined,
    Parked(Vec<host_state::HostCheckpoint>),
    ParkRejected(String),
    Restored(Value),
    Ready(Value),
    Batch(Vec<Result<Progress, RequestFailure>>),
    ReportedBatch(Vec<Result<Progress, RequestFailure>>, Value),
    Advanced(Progress),
    OpenDeclined(String),
    SessionBusy { owner: String, reason: String },
    Rejected(RequestFailure),
    InputRejected(String),
    Lost(String),
}
pub struct Instance {
    pub(crate) peer: Peer,
}
impl Instance {
    pub(crate) fn terminate(&mut self) {
        self.peer.terminate();
    }
    /// Nonblocking status of this specific child. Some means the OS has reaped it.
    pub fn try_wait(&mut self) -> io::Result<Option<std::process::ExitStatus>> {
        self.peer.child.try_wait()
    }
    pub fn load_report(&self) -> &Value {
        &self.peer.load_report
    }
    pub fn warmup_report(&self) -> &Value {
        &self.peer.warmup_report
    }
    pub fn load(plugin: &Plugin, plan: &Plan, root: &Path) -> Result<Self> {
        Self::load_with_journal(plugin, plan, root, Journal::from_env())
    }
    pub fn journal(&self) -> &Journal {
        &self.peer.log.journal
    }
    pub fn load_with_journal(
        plugin: &Plugin,
        plan: &Plan,
        root: &Path,
        journal: Journal,
    ) -> Result<Self> {
        Self::launch(plugin, plan, root, journal, true)
    }

    /// Launch after the host received the install receipt. This path uses local files only.
    pub fn load_prepared(
        plugin: &Plugin,
        plan: &Plan,
        root: &Path,
        journal: Journal,
    ) -> Result<Self> {
        Self::launch(plugin, plan, root, journal, false)
    }

    fn launch(
        plugin: &Plugin,
        plan: &Plan,
        root: &Path,
        journal: Journal,
        install: bool,
    ) -> Result<Self> {
        let since = Instant::now();
        let log = WorkerLog::new(journal.clone(), plan);
        let peer = (|| {
            if install {
                crate::prepare_release(plan, root)?;
            }
            let (program, installed) = crate::install::materialize(plugin, plan, root)?;
            let mut peer = Peer::start(&program, &installed, root, log)?;
            peer.load_model(&installed)?;
            Ok::<_, anyhow::Error>(peer)
        })();
        match peer {
            Ok(peer) => {
                peer.log
                    .lifecycle("instance_loaded", Some(peer.child.id()), Level::Info, since);
                Ok(Self { peer })
            }
            Err(e) => {
                WorkerLog::new(journal, plan).lifecycle(
                    "instance_load_failed",
                    None,
                    Level::Error,
                    since,
                );
                Err(e)
            }
        }
    }
    pub(crate) fn transfer(
        &mut self,
        op: &str,
        id: &str,
        directory: &Path,
        staging_bytes: Option<u64>,
    ) -> Result<Value> {
        self.snapshot_command(op, id, directory, staging_bytes)?
            .map_err(|e| anyhow!("{e}"))
    }

    /// An inner error is a recoverable protocol rejection. A transport failure
    /// invalidates the worker, including any other sessions bound to it.
    pub fn snapshot_command(
        &mut self,
        op: &str,
        id: &str,
        directory: &Path,
        staging_bytes: Option<u64>,
    ) -> Result<Result<Value, String>> {
        if op == "export" {
            return Ok(self
                .export_snapshot(id, directory, staging_bytes)?
                .map(|(receipt, _)| receipt));
        }
        self.snapshot_reported(
            op,
            id,
            directory,
            staging_bytes,
            &mut ReplyMetadata::default(),
        )
    }

    /// The directory lives only for this export; transfer ownership of the verified image to the scheduler.
    pub fn capture_service_boundary(
        &mut self,
        task: &dispatch::queue::BoundaryCapture,
    ) -> Result<Result<dispatch::queue::SavedBoundary, String>> {
        if !self.peer.bounded_staging {
            return Ok(Err("worker cannot bound checkpoint staging".into()));
        }
        let mut partial = BoundaryOutput {
            bytes: Vec::new(),
            limit: task.bytes,
        };
        if let Err(e) = serde_json::to_writer(&mut partial, task.partial.as_ref()) {
            return Ok(Err(e.to_string()));
        }
        let partial = partial.bytes.into();
        let dir = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(e) => return Ok(Err(e.to_string())),
        };
        let expected = json!({"next_sequence":task.sequence, "partial":task.partial.as_ref()});
        let command = json!({"op":"export","id":task.id,"directory":dir.path(),"staging_bytes":task.bytes,
                             "expected_boundary":expected});
        if let Err(reason) = self.peer.call(command)? {
            return Ok(Err(reason));
        }
        let saved = (|| -> Result<_> {
            let image = host_state::HostCheckpoint::capture(dir.path(), task.bytes)?;
            Ok(dispatch::queue::SavedBoundary { image, partial })
        })();
        Ok(saved.map_err(|e| e.to_string()))
    }

    pub(crate) fn boundary_snapshot(
        &mut self,
        op: &str,
        id: &str,
        directory: &Path,
        bytes: u64,
        sequence: u64,
        partial: &Value,
    ) -> Result<Value> {
        ensure!(
            self.peer.bounded_staging && self.load_report()["verified_input_snapshot"] == true,
            "worker does not support verified input checkpoints"
        );
        self.peer
            .call(
                json!({"op":op, "id":id, "directory":directory, "staging_bytes":bytes,
                              "expected_boundary":{"next_sequence":sequence, "partial":partial}}),
            )?
            .map_err(|e| anyhow!(e))
    }

    /// The exporter's receipt and, for bounded moves, the verified serialized byte count.
    pub fn export_snapshot(
        &mut self,
        id: &str,
        directory: &Path,
        staging_bytes: Option<u64>,
    ) -> Result<Result<(Value, Option<u64>), String>> {
        let reply = self.snapshot_reported(
            "export",
            id,
            directory,
            staging_bytes,
            &mut ReplyMetadata::default(),
        )?;
        Ok(reply.and_then(|receipt| {
            let bytes = staging_bytes
                .map(|limit| host_state::serialized_bytes(directory, limit))
                .transpose()
                .map_err(|error| error.to_string())?;
            Ok((receipt, bytes))
        }))
    }

    fn snapshot_reported(
        &mut self,
        op: &str,
        id: &str,
        directory: &Path,
        staging_bytes: Option<u64>,
        metadata: &mut ReplyMetadata,
    ) -> Result<Result<Value, String>> {
        if staging_bytes.is_some() && !self.peer.bounded_staging {
            return Ok(Err(
                "worker does not support bounded snapshot staging".into()
            ));
        }
        self.peer.call_reported(
            json!({"op":op,"id":id,"directory":directory,"staging_bytes":staging_bytes}),
            metadata,
        )
    }
    pub fn renew_resident(&mut self, domain: &str, object: &str, mib: u64) -> Result<bool> {
        let ack = self
            .peer
            .call(json!({"op":"renew_resident","domain":domain,"object":object,"mib":mib}))?
            .map_err(|e| anyhow!(e))?;
        ensure!(
            ack["object"] == object,
            "worker acknowledged a different resident object"
        );
        match ack["granted_mib"].as_u64() {
            Some(0) => Ok(false),
            Some(n) if n == mib => Ok(true),
            _ => Err(anyhow!("worker did not confirm resident grant")),
        }
    }
}
