//! Native SDK for single-application execution and a machine-wide scheduler service.
mod affinity;
pub use affinity::{with_cpu_placement, with_stream_placement};
#[cfg(feature = "scheduler")]
pub mod cli;
mod deployment;
mod install;
#[cfg(feature = "scheduler")]
mod service;
mod settings;
mod stream;
pub use deployment::{load_catalog, resolve_cloud};
pub use stream::stream_jsonl;
pub mod launch;
mod launch_leases;
pub mod probe;
pub mod profile;
mod recovery;
pub use install::{
    pin_local_release, prepare_catalog_releases, prepare_data, prepare_release, prepare_worker,
    Preparation, ReleaseProbe, ReleaseProbes,
};
pub mod journal;
pub mod worker;
mod worker_log;
mod worker_pipe;
use anyhow::{anyhow, ensure, Context, Result};
pub use contracts::RequestFailure;
pub use contracts::{Catalog, InputChunk, Plan, Progress, Request};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{BufRead, BufReader, BufWriter, Write},
    os::unix::net::UnixStream,
    path::{Path, PathBuf},
};
use worker::InstanceCommand;
use worker::{Instance, Outcome};

/// A shared service worker failed. The receipt includes any published stream boundary.
#[derive(Debug)]
pub struct WorkerFailure {
    pub response: Value,
}

impl std::fmt::Display for WorkerFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.response["error"].as_str().unwrap_or("worker failure"))
    }
}
impl std::error::Error for WorkerFailure {}

pub struct Client(pub PathBuf);
impl Client {
    fn exchange(&self, value: impl serde::Serialize) -> Result<Value> {
        let conn = UnixStream::connect(&self.0)?;
        {
            let mut frame = BufWriter::new(&conn);
            serde_json::to_writer(&mut frame, &value)?;
            frame.write_all(b"\n")?;
            frame.flush()?;
        }
        let mut line = String::new();
        BufReader::new(conn).read_line(&mut line)?;
        let reply: Value = serde_json::from_str(&line)?;
        if let Some(error) = reply["error"].as_str() {
            return Err(if reply["error_kind"] == "model_output_error" {
                RequestFailure::ModelOutput(error.to_owned()).into()
            } else if reply["error_kind"] == "launch_capacity_denied" {
                serde_json::from_value::<launch::LaunchDenied>(reply)?.into()
            } else if reply["error_kind"] == "worker_failure" {
                WorkerFailure { response: reply }.into()
            } else {
                anyhow!("{error}")
            });
        }
        Ok(reply)
    }
    pub fn submit(&self, request: &Request) -> Result<Value> {
        self.exchange(request)
    }
    pub fn append_input(&self, id: &str, chunk: &InputChunk) -> Result<Value> {
        self.send_input(id, chunk, None)
    }
    /// Ask the shared scheduler to serve this append within a soft response target.
    pub fn append_input_with_target(
        &self,
        id: &str,
        chunk: &InputChunk,
        target_ms: std::num::NonZeroU64,
    ) -> Result<Value> {
        self.send_input(id, chunk, Some(target_ms))
    }
    fn send_input(
        &self,
        id: &str,
        chunk: &InputChunk,
        response_target_ms: Option<std::num::NonZeroU64>,
    ) -> Result<Value> {
        #[derive(serde::Serialize)]
        struct Append<'a> {
            append_input: &'a str,
            chunk: &'a InputChunk,
            #[serde(skip_serializing_if = "Option::is_none")]
            response_target_ms: Option<std::num::NonZeroU64>,
        }
        self.exchange(Append {
            append_input: id,
            chunk,
            response_target_ms,
        })
    }
    /// Move a live session at its next safe point to a compatible resident plan.
    pub fn relocate(&self, id: &str, target: &str, staging_mib: u64) -> Result<Value> {
        self.exchange(json!({"relocate":id, "target":target, "staging_mib":staging_mib}))
    }
    /// Domain budgets, reservation owners, sampled headroom and live request deadline estimates.
    pub fn resources(&self) -> Result<Value> {
        self.exchange(json!({"resources":true}))
    }
    pub fn observability(&self) -> Result<Value> {
        self.exchange(json!({"observability":true}))
    }
    /// Inspect compatible plans and their initial input constraints before loading any model.
    pub fn models(&self) -> Result<Value> {
        self.exchange(json!({"models":true}))
    }
    pub fn instances(&self) -> Result<Value> {
        self.exchange(json!({"instances":true}))
    }
    pub fn stop_model(&self, plan: &str) -> Result<Value> {
        self.exchange(json!({"stop_model":plan}))
    }
    pub fn start_model(&self, plan: &str) -> Result<Value> {
        self.exchange(json!({"start_model":plan}))
    }
    pub fn cancel(&self, id: &str) -> Result<Value> {
        self.exchange(json!({"cancel":id}))
    }
}

#[derive(Clone)]
struct SessionAdmission {
    checkpoint: Option<host_state::HostCheckpoint>,
    task: String,
    matched: BTreeMap<String, Option<Value>>,
    array_lengths: BTreeMap<String, usize>,
}

/// A direct caller can advance or cancel the owner, then retry the original start.
#[derive(Debug)]
pub struct SessionBusy {
    pub owner: String,
    pub reason: String,
}
impl std::fmt::Display for SessionBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "instance busy with session {}: {}",
            self.owner, self.reason
        )
    }
}
impl std::error::Error for SessionBusy {}

pub struct Executor {
    stream_turns: u64,
    instance: Instance,
    step_slice_ms: Option<std::num::NonZeroU64>,
    plan: Plan,
    candidate_inputs: Vec<(String, Value)>,
    candidate_arrays: BTreeSet<String>,
    sessions: BTreeMap<String, SessionAdmission>,
}
impl Executor {
    pub fn observability(&self) -> Value {
        self.instance.journal().status()
    }
    pub fn load_report(&self) -> &Value {
        self.instance.load_report()
    }
    /// Receipt from the model's startup hook, or null when it supplied no report.
    pub fn warmup_report(&self) -> &Value {
        self.instance.warmup_report()
    }
    pub fn load(catalog: &Catalog, id: &str, catalog_root: &Path) -> Result<Self> {
        Self::load_with_journal(catalog, id, catalog_root, journal::Journal::from_env())
    }
    pub fn load_with_journal(
        catalog: &Catalog,
        id: &str,
        catalog_root: &Path,
        journal: journal::Journal,
    ) -> Result<Self> {
        let mut matching = catalog.plans.iter().filter(|p| p.id == id);
        let plan = matching.next().ok_or_else(|| anyhow!("unknown plan"))?;
        ensure!(matching.next().is_none(), "duplicate plan {id}");
        plan.validate_resources(catalog)?;
        ensure!(plan.compatible(catalog), "incompatible device or ABI");
        let plugin = catalog
            .plugins
            .get(&plan.plugin)
            .ok_or_else(|| anyhow!("missing plugin"))?;
        ensure!(catalog.version == contracts::ABI, "incompatible catalog");
        crate::prepare_release(plan, catalog_root)?;
        let effective = if plan.needs_memory_profile() {
            let report = match profile::cached(catalog, plan, catalog_root)? {
                Some(r) => r,
                None => profile::calibrate(catalog, plan, catalog_root, journal.clone(), None)?,
            };
            profile::apply(plan, &report)
        } else {
            plan.clone()
        };
        let need = launch::startup_need(&effective);
        Ok(Self {
            stream_turns: catalog.direct_stream.map_or(1, |s| s.turns),
            step_slice_ms: catalog.step_slice_ms,
            instance: Instance::load_admitted(
                catalog,
                plugin,
                &effective,
                &need,
                catalog_root,
                journal,
            )?,
            plan: effective,
            candidate_inputs: catalog
                .plans
                .iter()
                .filter(|p| p.model == plan.model && p.revision() == plan.revision())
                .flat_map(|p| p.input_equals.clone())
                .collect(),
            candidate_arrays: catalog
                .plans
                .iter()
                .filter(|p| p.model == plan.model && p.revision() == plan.revision())
                .flat_map(|p| {
                    p.input_max_items
                        .values()
                        .flat_map(|bounds| bounds.keys().cloned())
                })
                .collect(),
            sessions: BTreeMap::new(),
        })
    }
    fn apply(&mut self, action: InstanceCommand<'_>) -> Result<Progress> {
        let budget = self.step_slice_ms.map(contracts::StepBudget::from_slice);
        match self.instance.execute(action, budget)? {
            Outcome::RenewalDeclined
            | Outcome::Parked(_)
            | Outcome::ParkRejected(_)
            | Outcome::Restored(_)
            | Outcome::Batch(_)
            | Outcome::ReportedBatch(_, _)
            | Outcome::Ready(_) => Err(anyhow!("unexpected worker reply to direct request")),
            Outcome::Advanced(progress) => {
                match action {
                    InstanceCommand::Cancel { id, .. } => {
                        self.sessions.remove(id);
                    }
                    InstanceCommand::Step { id, .. }
                    | InstanceCommand::StreamTurns { id, .. }
                    | InstanceCommand::Input { id, .. }
                        if progress.output.is_some() =>
                    {
                        self.sessions.remove(id);
                    }
                    InstanceCommand::Step {
                        id, start: None, ..
                    }
                    | InstanceCommand::StreamTurns { id, .. }
                    | InstanceCommand::Input { id, .. } => {
                        if let Some(session) = self.sessions.get_mut(id) {
                            session.checkpoint = None;
                        }
                    }
                    _ => {}
                }
                Ok(progress)
            }
            Outcome::Rejected(e) => {
                if let InstanceCommand::Step {
                    id, start: None, ..
                }
                | InstanceCommand::StreamTurns { id, .. }
                | InstanceCommand::Input { id, .. } = action
                {
                    self.sessions.remove(id);
                }
                Err(e.into())
            }
            Outcome::SessionBusy { owner, reason } => Err(SessionBusy { owner, reason }.into()),
            Outcome::OpenDeclined(e) | Outcome::InputRejected(e) | Outcome::Lost(e) => {
                Err(anyhow!("{e}"))
            }
        }
    }
    fn check_session_capacity(&self) -> Result<()> {
        ensure!(
            self.plan.fixed_memory.is_none()
                || self
                    .plan
                    .max_sessions
                    .is_some_and(|s| self.sessions.len() < s.get()),
            "fixed instance session limit reached"
        );
        Ok(())
    }
    pub fn start(&mut self, request: Request) -> Result<Progress> {
        ensure!(
            self.plan.matches_deployment(&request),
            "plan cannot serve request"
        );
        ensure!(
            self.plan.tasks.contains(&request.task),
            "plan cannot serve request: unsupported task {}, expected one of {}",
            request.task,
            self.plan.tasks.join(", ")
        );
        if let Some(reason) = self.plan.input_error(&request) {
            anyhow::bail!("plan cannot serve request: {reason}");
        }
        self.check_session_capacity()?;
        // Record absent paths and matched values. Do not retain the full input for relocation.
        let admission = SessionAdmission {
            checkpoint: None,
            task: request.task.clone(),
            array_lengths: self
                .candidate_arrays
                .iter()
                .filter_map(|path| {
                    Some((path.clone(), request.input.pointer(path)?.as_array()?.len()))
                })
                .collect(),
            matched: self
                .candidate_inputs
                .iter()
                .filter_map(|(path, expected)| match request.input.pointer(path) {
                    None => Some((path.clone(), None)),
                    Some(v) if v == expected => Some((path.clone(), Some(v.clone()))),
                    _ => None,
                })
                .collect(),
        };
        let id = request.id.clone();
        let progress = self.apply(InstanceCommand::Step {
            id: &id,
            start: Some(&request),
        })?;
        if progress.output.is_none() {
            self.sessions.insert(id, admission);
        }
        Ok(progress)
    }
    /// Ask an elastic worker to return resident memory at a safe point.
    /// The host may reassign only the confirmed released_mib in the report.
    pub fn trim_memory(&mut self, domain: &str, mib: u64) -> Result<Value> {
        ensure!(
            self.plan.fixed_memory.is_none(),
            "fixed instance owns its grant until unload"
        );
        let progress = self.apply(InstanceCommand::TrimMemory {
            keep_page_quota: false,
            domain,
            mib,
        })?;
        if let Some(message) = progress.telemetry["error"].as_str() {
            return Err(anyhow!("{message}"));
        }
        Ok(progress.telemetry)
    }
    /// Return only unused pool quota. The caller keeps physical memory samples unchanged.
    pub fn revoke_pool(&mut self, domain: &str, mib: u64) -> Result<u64> {
        ensure!(
            self.plan.fixed_memory.is_none(),
            "fixed instance owns its grant until unload"
        );
        let progress = self.apply(InstanceCommand::RevokePool { domain, mib })?;
        if let Some(message) = progress.telemetry["error"].as_str() {
            return Err(anyhow!("{message}"));
        }
        progress.telemetry["revoked_mib"]
            .as_u64()
            .filter(|n| *n <= mib)
            .context("worker did not confirm the revoked quota")
    }

    /// Return the confirmed loan for one resident object after reserving capacity in the host.
    pub fn renew_resident(&mut self, domain: &str, object: &str, mib: u64) -> Result<()> {
        ensure!(
            self.instance.renew_resident(domain, object, mib)?,
            "worker declined resident grant"
        );
        Ok(())
    }
    /// Grant cache capacity up to the plan ceiling after the host has reserved it.
    pub fn grant_cache(&mut self, domain: &str, mib: u64) -> Result<()> {
        ensure!(
            self.plan.fixed_memory.is_none(),
            "fixed instance already owns its full grant"
        );
        self.apply(InstanceCommand::GrowCache { domain, mib })?;
        Ok(())
    }
    /// Transfer an idle session between two admitted direct executors. Commit on restore acknowledgment.
    pub fn relocate(&mut self, id: &str, target: &mut Executor) -> Result<Value> {
        self.relocate_with_staging_limit(id, target, None)
    }
    /// Bound the serialized session directory, including tensor and model metadata.
    pub fn relocate_with_staging_limit(
        &mut self,
        id: &str,
        target: &mut Executor,
        staging_bytes: Option<u64>,
    ) -> Result<Value> {
        target.check_session_capacity()?;
        let admission = self.check_destination(id, target)?;
        let folder = tempfile::tempdir()?;
        let (written, serialized) = self
            .instance
            .export_snapshot(id, folder.path(), staging_bytes)?
            .map_err(|reason| anyhow!(reason))?;
        let restored = target
            .instance
            .transfer("restore", id, folder.path(), staging_bytes)?;
        // The destination now owns a restored session even if source cancellation subsequently fails.
        target.sessions.insert(id.to_owned(), admission);
        let released = self.apply(InstanceCommand::Cancel { id });
        let mut receipt = json!({"snapshot":written,"destination":restored,"source_release":null});
        if let Some(bytes) = serialized {
            receipt["serialized_bytes"] = bytes.into();
        }
        match released {
            Ok(progress) => receipt["source_release"] = progress.telemetry,
            Err(reason) => {
                // Restore has committed. An ambiguous release cannot leave two runnable copies.
                self.instance.terminate();
                self.sessions.remove(id);
                let mut lost = Vec::new();
                self.sessions.retain(|name, session| {
                    if session.checkpoint.is_some() {
                        return true;
                    }
                    lost.push(name.clone());
                    false
                });
                receipt["retired_source"] = json!({"reason":format!("{reason:#}"),"lost_sessions":lost,
                           "recoverable_sessions":self.sessions.keys().collect::<Vec<_>>()});
            }
        }
        Ok(receipt)
    }
    pub fn append_input(&mut self, id: &str, chunk: InputChunk) -> Result<Progress> {
        self.apply(InstanceCommand::Input { id, chunk: &chunk })
    }
    pub fn step(&mut self, id: &str) -> Result<Progress> {
        self.apply(InstanceCommand::Step { id, start: None })
    }
    pub fn cancel(&mut self, id: &str) -> Result<()> {
        self.apply(InstanceCommand::Cancel { id })?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../../../tests/support/linear.rs"]
mod linear;
#[cfg(test)]
use linear::worker as native;
