use crate::{
    journal::{Journal, Level},
    worker_log::WorkerLog,
    worker_pipe::CommandBudget,
};
use anyhow::{anyhow, ensure, Context, Result};
use contracts::{Plan, Plugin, Progress, ABI};
mod command;
#[cfg(feature = "scheduler")]
mod scheduled;
pub(crate) use command::InstanceCommand;
use contracts::{InputChunk, Request, RequestFailure, StepBudget};
use serde_json::{json, Value};
use std::{
    io::{self, BufReader},
    path::Path,
    process::{Child, ChildStdout, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

// Terminal outputs, partial updates and telemetry are model-owned JSON. The transport has already
// parsed them. Decode the typed scheduling fields while retaining those trees.
fn decode_progress(mut frame: Value) -> serde_json::Result<Progress> {
    let Some(fields) = frame.as_object_mut() else {
        return serde_json::from_value(frame);
    };
    let output = fields.remove("output").filter(|value| !value.is_null());
    let telemetry = fields.remove("telemetry").unwrap_or(Value::Null);
    let partial = fields
        .get_mut("input_boundary")
        .and_then(Value::as_object_mut)
        .and_then(|boundary| boundary.remove("update"));
    let mut progress: Progress = serde_json::from_value(frame)?;
    if let (Some(boundary), Some(update)) = (&mut progress.input_boundary, partial) {
        boundary.update = update;
    }
    progress.output = output;
    progress.telemetry = telemetry;
    Ok(progress)
}

#[derive(serde::Serialize)]
struct ExpectedBoundary<'a> {
    next_sequence: u64,
    partial: &'a Value,
}

#[derive(Default)]
struct ReplyMetadata {
    batch_report: Option<Value>,
    plan_input_mismatch: bool,
    model_output_error: bool,
    input_rejected: bool,
    session_owner: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RequestStart {
    Open,
    StatelessWorker,
    TerminalRunner,
}

pub(crate) struct Peer {
    child: Child,
    log: WorkerLog,
    stdout: BufReader<ChildStdout>,
    timeout: Duration,
    start_mode: RequestStart,
    open_tick: bool,
    input_tick: bool,
    bounded_staging: bool,
    step_budget: bool,
    warmup_report: Value,
    load_report: Value,
}
impl Peer {
    pub(crate) fn start(plugin: &Plugin, plan: &Plan, root: &Path, log: WorkerLog) -> Result<Self> {
        let mut command = if plan.worker_cpus.is_empty() {
            Command::new(&plugin.program)
        } else {
            // Set the affinity before the model runtime creates its CPU or driver threads.
            let mut taskset = Command::new("taskset");
            let cpus = plan
                .worker_cpus
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            taskset.arg("--cpu-list").arg(cpus).arg(&plugin.program);
            taskset
        };
        command.args(&plugin.args).envs(&plugin.env);
        let mut child = command
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let stdout = BufReader::new(child.stdout.take().context("missing worker stdout")?);
        let timeout = Duration::from_millis(
            plan.options["worker_timeout_ms"]
                .as_u64()
                .unwrap_or(300_000)
                .max(1),
        );
        let mut peer = Peer {
            child,
            log,
            stdout,
            timeout,
            start_mode: RequestStart::Open,
            open_tick: false,
            input_tick: false,
            bounded_staging: false,
            step_budget: false,
            warmup_report: Value::Null,
            load_report: Value::Null,
        };
        let pipe = peer.child.stdin.as_ref().context("missing worker stdin")?;
        let flags = rustix::fs::fcntl_getfl(pipe)?;
        rustix::fs::fcntl_setfl(pipe, flags | rustix::fs::OFlags::NONBLOCK)?;
        let pipe = peer.stdout.get_ref();
        let flags = rustix::fs::fcntl_getfl(pipe)?;
        rustix::fs::fcntl_setfl(pipe, flags | rustix::fs::OFlags::NONBLOCK)?;
        let hello = peer.call(json!({"op":"hello"}))?.map_err(|s| anyhow!(s))?;
        ensure!(hello["abi"] == ABI, "worker ABI mismatch");
        if hello["stateless_infer"].as_bool() == Some(true) {
            peer.start_mode = RequestStart::StatelessWorker;
        }
        peer.open_tick = hello["open_tick"].as_bool().unwrap_or(false);
        peer.step_budget = hello["step_budget"].as_bool().unwrap_or(false);
        peer.bounded_staging = hello["bounded_snapshot_staging"].as_bool().unwrap_or(false);
        Ok(peer)
    }
    pub(crate) fn checked(&mut self, command: Value) -> Result<Value> {
        self.call(command)?.map_err(|reason| anyhow!(reason))
    }
    fn record_load_evidence(&mut self, key: &str, value: Value) {
        if !self.load_report.is_null() && !self.load_report.is_object() {
            self.load_report = json!({"model_report": self.load_report.take()});
        }
        self.load_report[key] = value;
    }

    fn probe_plugin(&mut self, plugin: &str, config: &Value, plan_id: &str) -> Result<Value> {
        let receipt = self
            .checked(json!({"op":"warmup_plugin","plugin":plugin,"config":config}))
            .with_context(|| format!("startup probe failed for plugin {plugin} in {plan_id}"))?;
        ensure!(
            receipt["ready"] == true,
            "plugin {plugin} did not confirm readiness for {plan_id}"
        );
        Ok(receipt)
    }

    pub(crate) fn load_model(&mut self, plan: &Plan) -> Result<()> {
        let mut command = json!({"op":"load","plan":plan});
        if !plan.plugin_warmup_cases.is_empty() {
            command["plan"]
                .as_object_mut()
                .unwrap()
                .remove("plugin_warmup_cases");
        }
        let (bindings, warmups) = if let Some(composition) = &plan.stage_composition {
            let (selected, warmups) =
                composition.activation(&plan.compute, &plan.plugin_warmups)?;
            let selected = serde_json::to_value(selected)?;
            let wire_plan = &mut command["plan"];
            wire_plan
                .as_object_mut()
                .unwrap()
                .remove("stage_composition");
            wire_plan["stage_bindings"] = selected.clone();
            wire_plan["plugin_warmups"] = json!(warmups);
            (Some(selected), std::borrow::Cow::Owned(warmups))
        } else {
            (None, std::borrow::Cow::Borrowed(&plan.plugin_warmups))
        };
        self.load_report = self.call(command)?.map_err(|s| anyhow!(s))?;
        if let Some(selected) = bindings {
            ensure!(
                self.load_report.get("stage_bindings") == Some(&selected),
                "worker did not confirm the selected stage bindings for {}",
                plan.id
            );
        }
        if let Some(report) = self.load_report.as_object_mut() {
            // Only the host knows which probe frames it sent for this activation.
            report.remove("plugin_warmup_cases");
            if !self.bounded_staging {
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
        if !warmups.is_empty() {
            let mut receipts = serde_json::Map::new();
            let mut case_receipts = serde_json::Map::new();
            for (plugin, config) in warmups.iter() {
                receipts.insert(plugin.clone(), self.probe_plugin(plugin, config, &plan.id)?);
                if let Some(cases) = plan.plugin_warmup_cases.get(plugin) {
                    let mut results = Vec::with_capacity(cases.len());
                    for (index, input) in cases.iter().enumerate() {
                        results.push(self.probe_plugin(plugin, input, &plan.id).with_context(
                            || format!("plugin {plugin} startup case {}", index + 1),
                        )?);
                    }
                    case_receipts.insert(plugin.clone(), Value::Array(results));
                }
            }
            if !case_receipts.is_empty() {
                self.record_load_evidence("plugin_warmup_cases", Value::Object(case_receipts));
            }
            self.record_load_evidence("plugin_warmups", Value::Object(receipts));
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
        let op = q["op"].as_str().unwrap_or("command");
        self.call_frame(op, &q, self.log.journal.enabled().then_some(&q), report)
    }
    fn call_frame(
        &mut self,
        op: &str,
        frame: &impl serde::Serialize,
        journal_fields: Option<&Value>,
        report: &mut ReplyMetadata,
    ) -> Result<Result<Value, String>> {
        ensure!(self.child.stdin.is_some(), "worker transport is closed");
        let since = Instant::now();
        let reply = self.exchange(op, frame, report);
        if let Some(fields) = journal_fields {
            self.log.command(self.child.id(), fields, &reply, since);
        }
        if reply.is_err() {
            // The child may still execute a partial or timed-out command. Retire this channel
            // before a caller can issue another command or release its admission.
            self.terminate();
        }
        reply
    }
    fn exchange(
        &mut self,
        op: &str,
        frame: &impl serde::Serialize,
        report: &mut ReplyMetadata,
    ) -> Result<Result<Value, String>> {
        let budget = CommandBudget::new(self.timeout);
        let timed_out = || {
            anyhow!(
                "worker timed out during {op} after {} ms",
                self.timeout.as_millis()
            )
        };
        let input = self.child.stdin.as_mut().context("worker stdin closed")?;
        if let Err(e) = budget.send(input, frame) {
            return Err(if e.kind() == io::ErrorKind::TimedOut {
                timed_out()
            } else {
                e.into()
            });
        }
        let reply = budget.receive(&mut self.stdout).map_err(|e| {
            if e.kind() == io::ErrorKind::TimedOut {
                timed_out()
            } else {
                e.into()
            }
        })?;
        let Some(mut v) = reply else {
            return Err(match self.child.try_wait()? {
                Some(status) => anyhow!("worker exited during {op} ({status})"),
                None => anyhow!("worker closed its reply channel during {op}"),
            });
        };
        if v["error_kind"] == "fixed_memory_exhausted" {
            anyhow::bail!("fixed memory exhausted during {op}: {}", v["error"]);
        }
        if let Some(error) = v["error"].as_str() {
            report.input_rejected = v["error_kind"] == "input_rejected";
            report.model_output_error = v["error_kind"] == "model_output_error";
            report.plan_input_mismatch = v["error_kind"] == "plan_input_mismatch";
            if v["error_kind"] == "session_busy" {
                report.session_owner = v["owner"].as_str().map(str::to_owned);
            }
            return Ok(Err(error.into()));
        }
        ensure!(v.get("ok").is_some(), "malformed worker reply");
        // A generic worker can identify a terminal forward only after binding its runner.
        if op == "load" {
            self.input_tick = v["input_tick"].as_bool().unwrap_or(false);
        }
        if op == "load" && self.start_mode != RequestStart::StatelessWorker {
            self.start_mode = if v["stateless_infer"].as_bool() == Some(true) {
                RequestStart::TerminalRunner
            } else {
                RequestStart::Open
            };
        }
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
        if let Ok(status) = self.child.wait() {
            self.log.reaped(self.child.id(), status, since);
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
    pub(crate) tier_domain: Option<String>,
    grants: Vec<tempfile::NamedTempFile>,
}
impl Instance {
    pub fn worker_pid(&self) -> u32 {
        self.peer.child.id()
    }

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
        ensure!(
            plan.fixed_memory.is_none(),
            "fixed instance requires catalog admission"
        );
        Self::launch(plugin, plan, root, journal, true, None)
    }

    /// Launch after the host received the install receipt. This path uses local files only.
    pub fn load_prepared(
        plugin: &Plugin,
        plan: &Plan,
        root: &Path,
        journal: Journal,
    ) -> Result<Self> {
        ensure!(
            plan.fixed_memory.is_none(),
            "fixed instance requires catalog admission"
        );
        Self::launch(plugin, plan, root, journal, false, None)
    }

    pub fn load_admitted(
        catalog: &contracts::Catalog,
        plugin: &Plugin,
        plan: &Plan,
        need: &contracts::Memory,
        root: &Path,
        journal: Journal,
    ) -> Result<Self> {
        let _locks = crate::launch::launch_grant(catalog, plan, need, root)?;
        let pool = if plan.fixed_memory.is_some() || !plan.execution_tiers.is_empty() {
            catalog.cuda_pool_domain(
                plan.compute
                    .first()
                    .context("memory measurement or fixed backing needs a compute queue")?,
            )?
        } else {
            None
        };
        let mut worker = Self::launch(plugin, plan, root, journal, false, pool)?;
        if plan.fixed_memory.is_some() {
            worker.grants = crate::launch_leases::publish(&plan.fixed_peak(), worker.worker_pid())?;
        }
        Ok(worker)
    }
    fn launch(
        plugin: &Plugin,
        plan: &Plan,
        root: &Path,
        journal: Journal,
        install: bool,
        cuda_pool_domain: Option<&str>,
    ) -> Result<Self> {
        let since = Instant::now();
        let log = WorkerLog::new(journal.clone(), plan);
        let peer = (|| {
            if install {
                crate::prepare_release(plan, root)?;
            }
            let (program, installed) =
                crate::install::materialize(plugin, plan, root, cuda_pool_domain)?;
            let mut peer = Peer::start(&program, &installed, root, log)?;
            if let Some(fixed) = &installed.fixed_memory {
                let mut prepared = installed.clone();
                let peak = installed.fixed_peak();
                // Deferred pools and graph widths can use their full grant from the first command.
                for (domain, amount) in std::mem::take(&mut prepared.cache_growth_mib)
                    .into_iter()
                    .chain(
                        std::mem::take(&mut prepared.batch_resident_mib)
                            .into_values()
                            .flatten(),
                    )
                {
                    *prepared.resident_mib.entry(domain).or_default() += amount;
                }
                let domain = &prepared.compute[0];
                if let Some(pool) = cuda_pool_domain {
                    let mib = peak
                        .get(pool)
                        .context("fixed CUDA plan requires a peak budget for its physical pool")?;
                    peer.checked(
                        json!({"op":"prepare_fixed_pool", "domain":pool, "peak_mib":mib,
                        "outside_pool_mib":fixed.outside_pool_mib}),
                    )?;
                }
                peer.load_model(&prepared)?;
                if let Some(profile) = &prepared.memory_profile {
                    for (i, case) in profile.cases.iter().enumerate() {
                        crate::profile::run_case(&mut peer, &prepared, i, case).with_context(
                            || format!("fixed-memory readiness case {i} for {}", prepared.id),
                        )?;
                    }
                }
                let receipt = peer.checked(json!({"op":"fixed_ready", "peak_mib":peak}))?;
                ensure!(
                    receipt["backed_bytes"].as_u64().is_some_and(|n| n > 0),
                    "worker cannot confirm physical backing"
                );
                peer.record_load_evidence(
                    "fixed_memory",
                    json!({"reserved_mib":peak,"device":domain,"receipt":receipt}),
                );
            } else {
                peer.load_model(&installed)?;
            }
            Ok::<_, anyhow::Error>(peer)
        })();
        match peer {
            Ok(peer) => {
                peer.log
                    .lifecycle("instance_loaded", Some(peer.child.id()), Level::Info, since);
                Ok(Self {
                    peer,
                    tier_domain: cuda_pool_domain
                        .filter(|_| !plan.execution_tiers.is_empty())
                        .map(str::to_owned),
                    grants: Vec::new(),
                })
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
            None,
            &mut ReplyMetadata::default(),
        )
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
        self.snapshot_reported(
            op,
            id,
            directory,
            Some(bytes),
            Some(ExpectedBoundary {
                next_sequence: sequence,
                partial,
            }),
            &mut ReplyMetadata::default(),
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
            None,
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
        expected_boundary: Option<ExpectedBoundary<'_>>,
        metadata: &mut ReplyMetadata,
    ) -> Result<Result<Value, String>> {
        if staging_bytes.is_some() && !self.peer.bounded_staging {
            return Ok(Err(
                "worker does not support bounded snapshot staging".into()
            ));
        }
        #[derive(serde::Serialize)]
        struct Snapshot<'a> {
            op: &'a str,
            id: &'a str,
            directory: &'a Path,
            staging_bytes: Option<u64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            expected_boundary: Option<ExpectedBoundary<'a>>,
        }
        let frame = Snapshot {
            op,
            id,
            directory,
            staging_bytes,
            expected_boundary,
        };
        let fields = self
            .peer
            .log
            .journal
            .enabled()
            .then(|| json!({"op":op,"id":id}));
        self.peer.call_frame(op, &frame, fields.as_ref(), metadata)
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

#[cfg(test)]
mod progress_tests {
    use super::*;

    #[test]
    fn move_partial_results_without_changing_boundary_validation() {
        let frame = json!({"phase":"listen","input_boundary":{"update":{"samples":[1,2,3]}}});
        let original = frame["input_boundary"]["update"]["samples"]
            .as_array()
            .unwrap()
            .as_ptr();
        let update = decode_progress(frame)
            .unwrap()
            .input_boundary
            .unwrap()
            .update;
        assert_eq!(update["samples"].as_array().unwrap().as_ptr(), original);
        for boundary in [json!({}), json!({"update":null})] {
            assert!(
                decode_progress(json!({"phase":"listen","input_boundary":boundary}))
                    .unwrap()
                    .input_boundary
                    .unwrap()
                    .update
                    .is_null()
            );
        }
        assert!(decode_progress(json!({"phase":"listen","input_boundary":42})).is_err());
    }

    #[test]
    fn move_package_payloads_and_validate_scheduling_fields() {
        let frame = json!({"phase":"forward", "output":{"vectors":[1,2,3]},
                           "telemetry":{"samples":[7,11]}, "tokens":4});
        let vectors = frame["output"]["vectors"].as_array().unwrap().as_ptr();
        let samples = frame["telemetry"]["samples"].as_array().unwrap().as_ptr();
        let progress = decode_progress(frame).unwrap();
        assert_eq!(
            progress.output.unwrap()["vectors"]
                .as_array()
                .unwrap()
                .as_ptr(),
            vectors
        );
        assert_eq!(
            progress.telemetry["samples"].as_array().unwrap().as_ptr(),
            samples
        );
        assert_eq!(progress.tokens, 4);
        for frame in [
            json!({"phase":"forward"}),
            json!({"phase":"forward","output":null}),
        ] {
            let progress = decode_progress(frame).unwrap();
            assert!(progress.output.is_none() && progress.telemetry.is_null());
        }
        assert!(decode_progress(json!({"phase":"forward","tokens":"four","output":[]})).is_err());
    }
}
