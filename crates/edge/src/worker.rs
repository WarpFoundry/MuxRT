use crate::{
    journal::{Journal, Level},
    worker_log::WorkerLog,
    worker_pipe::CommandBudget,
};
use anyhow::{anyhow, ensure, Context, Result};
use contracts::{Plan, Plugin, Progress, ABI};
use dispatch::queue::{Action, RequestFailure};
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
    pub fn process(&mut self, a: &Action) -> Result<Outcome> {
        self.process_with_budget(a, None)
    }

    pub fn process_with_budget(
        &mut self,
        a: &Action,
        budget: Option<dispatch::queue::StepBudget>,
    ) -> Result<Outcome> {
        let p = &mut self.peer;
        let id = match a {
            Action::Park(task) => {
                let mut images = Vec::with_capacity(task.sessions.len());
                for (id, allowance) in task.session_budgets() {
                    let Some(limit) = allowance.checked_mul(1 << 20) else {
                        return Ok(Outcome::ParkRejected("host image quota overflow".into()));
                    };
                    let dir = match tempfile::tempdir() {
                        Ok(dir) => dir,
                        Err(e) => return Ok(Outcome::ParkRejected(e.to_string())),
                    };
                    if let Err(reason) = self.snapshot_reported(
                        "export",
                        id,
                        dir.path(),
                        Some(limit),
                        &mut ReplyMetadata::default(),
                    )? {
                        return Ok(Outcome::ParkRejected(reason));
                    }
                    match host_state::HostCheckpoint::capture(dir.path(), limit) {
                        Ok(image) => images.push(image),
                        Err(e) => return Ok(Outcome::ParkRejected(e.to_string())),
                    }
                }
                // Every image is in supervisor memory. The actor reaps this worker before acknowledgment.
                return Ok(Outcome::Parked(images));
            }
            Action::RenewAndStep {
                start,
                plan,
                id,
                domain,
                object,
                mib,
            } => {
                if !self.renew_resident(domain, object, *mib)? {
                    return Ok(Outcome::RenewalDeclined);
                }
                return self.process_with_budget(
                    &Action::Step {
                        plan: *plan,
                        id: id.clone(),
                        start: start.clone(),
                        cold: false,
                    },
                    budget,
                );
            }
            Action::GrowAndStep {
                plan,
                id,
                domain,
                mib,
            } => {
                // The actor owns this device turn through the waiting session's next safe point.
                self.process(&Action::GrowCache {
                    plan: *plan,
                    domain: domain.clone(),
                    mib: *mib,
                })?;
                return self.process_with_budget(
                    &Action::Step {
                        plan: *plan,
                        id: id.clone(),
                        start: None,
                        cold: false,
                    },
                    budget,
                );
            }
            Action::Restore(task) => {
                for (domain, mib) in &task.growth {
                    self.process(&Action::GrowCache {
                        plan: task.plan,
                        domain: domain.clone(),
                        mib: *mib,
                    })?;
                }
                let dir = match tempfile::tempdir().and_then(|dir| {
                    task.checkpoint
                        .materialize(dir.path())
                        .map_err(std::io::Error::other)?;
                    Ok(dir)
                }) {
                    Ok(dir) => dir,
                    Err(error) => {
                        return Ok(Outcome::Rejected(RequestFailure::InvalidRequest(format!(
                            "materializing host checkpoint: {error}"
                        ))))
                    }
                };
                let mut command = json!({"op":"restore","id":task.id,
                    "directory":dir.path(),"staging_bytes":task.checkpoint.bytes()});
                if !self.peer.bounded_staging {
                    return Ok(Outcome::Rejected(RequestFailure::InvalidRequest(
                        "worker does not support bounded snapshot staging".into(),
                    )));
                }
                if let Some(position) = &task.boundary {
                    if self.load_report()["verified_input_snapshot"] != true
                        || contracts::snapshot_compatibility(&position.codec, self.load_report())
                            != Some(true)
                    {
                        return Ok(Outcome::Rejected(RequestFailure::InvalidRequest(
                            "destination has incompatible verified input checkpoint codec".into(),
                        )));
                    }
                    let partial: Value = serde_json::from_slice(&position.partial)?;
                    command["expected_boundary"] =
                        json!({"next_sequence":position.sequence,"partial":partial});
                }
                let mut metadata = ReplyMetadata::default();
                return Ok(match self.peer.call_reported(command, &mut metadata)? {
                    Ok(report) => Outcome::Restored(report),
                    Err(reason) => match metadata.session_owner {
                        Some(owner) => Outcome::SessionBusy { owner, reason },
                        None => Outcome::Rejected(RequestFailure::InvalidRequest(reason)),
                    },
                });
            }
            Action::Prepare { .. } => {
                return Err(anyhow!("release preparation belongs to the host"))
            }
            Action::Consolidate(_) => {
                return Err(anyhow!("migration requires two admitted workers"))
            }
            Action::Prewarm { .. } => return Ok(Outcome::Ready(p.warmup_report.clone())),
            Action::Batch {
                jobs,
                resume,
                resident_grant,
                ..
            } => {
                let mut command = if *resume {
                    json!({"op":"tick_batch","ids":jobs.iter().map(|j|&j.id).collect::<Vec<_>>()})
                } else {
                    json!({"op":"batch","requests":jobs})
                };
                if !resident_grant.is_empty() {
                    command["resident_grant_mib"] = json!(resident_grant);
                }
                let mut report = ReplyMetadata::default();
                let mut raw = p
                    .call_reported(command, &mut report)?
                    .map_err(|e| anyhow!("{e}"))?;
                if !resident_grant.is_empty() {
                    ensure!(
                        report
                            .batch_report
                            .as_ref()
                            .and_then(|v| v["batch_resident_ready"].as_bool())
                            .is_some(),
                        "missing batch resident grant receipt"
                    );
                }
                let replies = raw
                    .as_array_mut()
                    .context("expected one reply per batch member")?;
                ensure!(jobs.len() == replies.len(), "invalid batch length");
                let mut items = Vec::with_capacity(jobs.len());
                for (job, reply) in jobs.iter().zip(replies) {
                    ensure!(reply["id"] == job.id, "mismatched batch member");
                    if let Some(e) = reply["error"].as_str() {
                        items.push(Err(if reply["error_kind"] == "model_output_error" {
                            RequestFailure::ModelOutput(e.into())
                        } else {
                            RequestFailure::InvalidRequest(e.into())
                        }))
                    } else {
                        let p: Progress = serde_json::from_value(reply["ok"].take())?;
                        ensure!(*resume || p.output.is_some(), "batch work must be terminal");
                        items.push(Ok(p))
                    }
                }
                return Ok(match report.batch_report {
                    Some(report) => Outcome::ReportedBatch(items, report),
                    None => Outcome::Batch(items),
                });
            }
            Action::Step { id, start, .. } => {
                if let Some(job) = start {
                    let mut metadata = ReplyMetadata::default();
                    if let Err(reason) =
                        p.call_reported(json!({"op":"open","request":job}), &mut metadata)?
                    {
                        return Ok(if metadata.plan_input_mismatch {
                            Outcome::OpenDeclined(reason)
                        } else if let Some(owner) = metadata.session_owner {
                            Outcome::SessionBusy { owner, reason }
                        } else {
                            Outcome::Rejected(RequestFailure::InvalidRequest(reason))
                        });
                    }
                }
                id
            }
            Action::Input { id, chunk, .. } => {
                if let Err(e) = p.call(json!({"op":"input","id":id,"chunk":chunk}))? {
                    return Ok(Outcome::InputRejected(e));
                }
                id
            }
            Action::Cancel { id, .. } => {
                let report = p
                    .call(json!({"op":"cancel","id":id}))?
                    .map_err(|s| anyhow!(s))?;
                return Ok(Outcome::Advanced(Progress {
                    remaining_steps: None,
                    batch_key: None,
                    work: None,
                    input_boundary: None,
                    next_phase: None,
                    telemetry: report,
                    phase: "cancel".into(),
                    tokens: 0,
                    output: None,
                }));
            }
            Action::GrowCache { domain, mib, .. } => {
                let report = p
                    .call(json!({"op":"grow_cache","domain":domain,"mib":mib}))?
                    .map_err(|s| anyhow!(s))?;
                ensure!(
                    report["granted_mib"].as_u64() == Some(*mib),
                    "worker did not confirm cache grant"
                );
                return Ok(Outcome::Advanced(Progress {
                    remaining_steps: None,
                    batch_key: None,
                    work: None,
                    input_boundary: None,
                    next_phase: None,
                    phase: "grow_cache".into(),
                    tokens: 0,
                    output: None,
                    telemetry: report,
                }));
            }
            Action::RevokePool { domain, mib, .. }
            | Action::TrimWeights { domain, mib, .. }
            | Action::TrimMemory { domain, mib, .. } => {
                let op = match a {
                    Action::RevokePool { .. } => "revoke_pool",
                    Action::TrimMemory { .. } => "trim_memory",
                    _ => "trim_weights",
                };
                let keep_pages = matches!(
                    a,
                    Action::TrimMemory {
                        keep_page_quota: true,
                        ..
                    }
                );
                let mut command = json!({"op":op,"domain":domain,"mib":mib});
                if keep_pages {
                    command["keep_page_quota"] = json!(true);
                }
                let report = match p.call(command)? {
                    Ok(report) => report,
                    Err(error) => json!({"error":error}),
                };
                return Ok(Outcome::Advanced(Progress {
                    remaining_steps: None,
                    batch_key: None,
                    work: None,
                    input_boundary: None,
                    next_phase: None,
                    phase: op.into(),
                    tokens: 0,
                    output: None,
                    telemetry: report,
                }));
            }
            Action::Unload { .. } => {
                p.call(json!({"op":"unload"}))?.map_err(|s| anyhow!(s))?;
                return Ok(Outcome::Advanced(Progress {
                    remaining_steps: None,
                    batch_key: None,
                    work: None,
                    input_boundary: None,
                    next_phase: None,
                    telemetry: Default::default(),
                    phase: "unload".into(),
                    tokens: 0,
                    output: None,
                }));
            }
        };
        let mut command = json!({"op":"tick","id":id});
        if p.step_budget {
            if let Some(budget) = budget {
                command["budget_ms"] = json!(budget.remaining_ms());
            }
        }
        let mut meta = ReplyMetadata::default();
        match p.call_reported(command, &mut meta)? {
            Ok(v) => Ok(Outcome::Advanced(serde_json::from_value(v)?)),
            Err(e) => {
                p.call(json!({"op":"cancel","id":id}))?
                    .map_err(|s| anyhow!(s))?;
                Ok(Outcome::Rejected(if meta.model_output_error {
                    RequestFailure::ModelOutput(e)
                } else {
                    RequestFailure::InvalidRequest(e)
                }))
            }
        }
    }
}
