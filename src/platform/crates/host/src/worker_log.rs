//! Translate the worker ABI into metadata before crossing the journal boundary.
use crate::journal::{Journal, Level};
use contracts::Plan;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{os::unix::process::ExitStatusExt, process::ExitStatus, time::Instant};

pub(super) struct WorkerLog {
    pub journal: Journal,
    identity: Value,
}
impl WorkerLog {
    pub fn new(journal: Journal, plan: &Plan) -> Self {
        let identity = if journal.enabled() {
            let digest = Sha256::digest(serde_json::to_vec(plan).expect("serializable plan"));
            json!({"model":plan.model,"plan":plan.id,"plugin":plan.plugin,"compute":plan.compute,
                "plan_sha256":format!("{digest:x}")})
        } else {
            Value::Null
        };
        Self { journal, identity }
    }
    pub fn lifecycle(&self, event: &'static str, pid: Option<u32>, level: Level, since: Instant) {
        self.journal.record(level, event, || {
            json!({"instance":self.identity,"worker_pid":pid,
            "duration_us":since.elapsed().as_micros()})
        });
    }
    /// A background program build: `program_build_started` at launch, and
    /// `program_build_retired` with the final progress when the instance drops and revokes it.
    pub fn program_build(&self, event: &'static str, pid: u32, report: impl FnOnce() -> Value) {
        self.journal.record(
            Level::Info,
            event,
            || json!({"instance":self.identity,"worker_pid":pid,"program_build":report()}),
        );
    }
    pub fn reaped(&self, pid: u32, status: ExitStatus, since: Instant) {
        self.journal.record(Level::Info, "worker_reaped", || {
            json!({"instance":self.identity, "worker_pid":pid,
                "duration_us":since.elapsed().as_micros(),
                "exit_code":status.code(), "signal":status.signal()})
        });
    }
    pub fn command(
        &self,
        pid: u32,
        q: &Value,
        reply: &anyhow::Result<Result<Value, String>>,
        since: Instant,
    ) {
        // snapshot_command is public. A caller-supplied operation name is not a log field.
        #[allow(clippy::manual_unwrap_or)]
        // An allowlist, not a default: unknown names become "other".
        let op = match q["op"].as_str() {
            Some(
                op @ ("hello" | "load" | "warmup_plugin" | "warmup" | "unload" | "open"
                | "open_tick" | "input_tick" | "infer" | "tick" | "input" | "cancel"
                | "batch" | "tick_batch" | "open_tick_batch" | "revoke_pool" | "grow_cache"
                | "renew_resident" | "trim_memory" | "trim_weights" | "export" | "restore"),
            ) => op,
            _ => "other",
        };
        let data = reply.as_ref().ok().and_then(|v| v.as_ref().ok());
        let batch = matches!(op, "batch" | "tick_batch" | "open_tick_batch");
        let status = match reply {
            Err(_) => "transport_failure",
            Ok(Err(_)) => "rejected",
            Ok(Ok(v))
                if batch
                    && v.as_array()
                        .is_some_and(|rows| rows.iter().any(|r| r.get("error").is_some())) =>
            {
                "member_rejected"
            }
            Ok(Ok(_)) => "ok",
        };
        let level = if status != "ok" {
            Level::Error
        } else if (op == "tick"
            && data.is_some_and(|v| v["output"].is_null() && v["input_boundary"].is_null()))
            || (op == "tick_batch"
                && data.and_then(Value::as_array).is_some_and(|rows| {
                    rows.iter()
                        .all(|r| r["ok"]["output"].is_null() && r["ok"]["input_boundary"].is_null())
                }))
        {
            // An idle tick carries neither output nor an input boundary.
            Level::Debug
        } else {
            Level::Info
        };
        self.journal.record(level,"worker_command",|| {
            let mut fields = json!({"instance":self.identity,"worker_pid":pid,"op":op,"status":status,
                "duration_us":since.elapsed().as_micros()});
            if let Some(id) = q["id"].as_str().or_else(||q["request"]["id"].as_str()) {
                fields["request_id"] = json!(id);
            }
            if batch {
                fields["request_ids"] = json!(if let Some(ids) = q["ids"].as_array() {
                    ids.iter().filter_map(Value::as_str).collect::<Vec<_>>()
                } else {
                    q["requests"].as_array().into_iter().flatten().filter_map(|r|r["id"].as_str()).collect()
                });
            }
            if matches!(op, "tick" | "open_tick" | "input_tick" | "infer") {
                if let Some(ms) = q["budget_ms"].as_f64() {
                    fields["budget_ms"] = json!(ms);
                }
                if let Some(v) = data {
                    fields["terminal"] = json!(!v["output"].is_null());
                    fields["tokens"] = json!(v["tokens"].as_u64());
                }
            }
            if matches!(op,"revoke_pool"|"grow_cache"|"renew_resident"|"trim_memory"|"trim_weights") {
                fields["domain"] = json!(q["domain"].as_str());
                fields["requested_mib"] = json!(q["mib"].as_u64());
                if op == "renew_resident" { fields["object"] = json!(q["object"].as_str()); }
                if let Some(v) = data {
                    for key in ["released_mib","granted_mib","revoked_mib"] {
                        if let Some(n) = v[key].as_u64() { fields[key] = json!(n); }
                    }
                }
            }
            fields
        });
    }
}
