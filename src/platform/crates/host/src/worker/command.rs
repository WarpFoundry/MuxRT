//! Operations on one already selected instance. Session and memory commands have no scheduler plan index.
use super::*;
#[cfg(feature = "scheduler")]
use std::sync::Arc;

#[derive(Clone, Copy)]
pub(crate) enum InstanceCommand<'a> {
    Step {
        id: &'a str,
        start: Option<&'a Request>,
    },
    StreamTurns {
        id: &'a str,
        limit: u64,
        chunk: Option<&'a InputChunk>,
    },
    Input {
        id: &'a str,
        chunk: &'a InputChunk,
    },
    Cancel {
        id: &'a str,
    },
    GrowCache {
        domain: &'a str,
        mib: u64,
    },
    RevokePool {
        domain: &'a str,
        mib: u64,
    },
    TrimMemory {
        domain: &'a str,
        mib: u64,
        keep_page_quota: bool,
    },
}

// The direct JSONL client consumes only the last progress, but validate
// every intervening turn before returning control to the executor.
fn stream_progress(rows: Value, limit: u64) -> Result<Progress> {
    let Value::Array(mut turns) = rows else {
        anyhow::bail!("expected a list of stream turns");
    };
    ensure!(turns.len() <= limit as usize, "too many stream turns");
    let last = turns.pop().context("missing stream progress")?;
    for frame in turns {
        let row = decode_progress(frame)?;
        ensure!(
            row.output.is_none()
                && row.input_boundary.is_none()
                && row.delta.is_none()
                && row.telemetry.is_null(),
            "stream advanced past a client event"
        );
    }
    Ok(decode_progress(last)?)
}

impl Peer {
    fn can_combine(&self, budget: Option<StepBudget>) -> bool {
        self.timed_turns || !budget.is_some_and(|b| b.has_competitor())
    }

    pub(super) fn start_request(
        &mut self,
        job: &Request,
        op: &'static str,
        budget: Option<StepBudget>,
        metadata: &mut ReplyMetadata,
    ) -> Result<Result<Value, String>> {
        // Audio samples and token arrays can be serialized straight from the caller.
        #[derive(serde::Serialize)]
        struct Start<'a> {
            op: &'static str,
            request: &'a Request,
            #[serde(skip_serializing_if = "Option::is_none")]
            budget_ms: Option<f64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            deadline_monotonic_ns: Option<u64>,
        }
        let frame = Start {
            op,
            budget_ms: budget
                .filter(|_| op != "open" && self.step_budget)
                .map(|b| b.remaining_ms()),
            deadline_monotonic_ns: budget
                .filter(|b| op == "open_tick" && b.has_competitor())
                .map(clock::cutoff_ns),
            request: job,
        };
        let fields = self
            .log
            .journal
            .enabled()
            .then(|| json!({"op":frame.op, "id":job.id, "budget_ms":frame.budget_ms}));
        self.call_frame(frame.op, &frame, fields.as_ref(), metadata)
    }

    /// Write the admitted rows directly to the pipe. Only an enabled journal needs
    /// a separate list of row identifiers, independent of the model inputs.
    pub(crate) fn start_batch<'a>(
        &mut self,
        requests: &[impl serde::Serialize],
        ids: impl Iterator<Item = &'a str>,
        grant: Option<&contracts::Memory>,
    ) -> Result<(Value, Option<Value>)> {
        self.request_batch_frame("batch", requests, ids, grant, None)
    }

    pub(super) fn request_batch_frame<'a>(
        &mut self,
        op: &'static str,
        requests: &[impl serde::Serialize],
        ids: impl Iterator<Item = &'a str>,
        grant: Option<&contracts::Memory>,
        budget: Option<StepBudget>,
    ) -> Result<(Value, Option<Value>)> {
        #[derive(serde::Serialize)]
        struct Batch<'a, T> {
            op: &'static str,
            requests: &'a [T],
            #[serde(skip_serializing_if = "Option::is_none")]
            budget_ms: Option<f64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            deadline_monotonic_ns: Option<u64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            resident_grant_mib: Option<&'a contracts::Memory>,
        }
        let frame = Batch {
            op,
            requests,
            budget_ms: budget
                .filter(|_| self.batch_budget)
                .map(|b| b.remaining_ms()),
            deadline_monotonic_ns: budget
                .filter(|b| op == "open_tick_batch" && b.has_competitor())
                .map(clock::cutoff_ns),
            resident_grant_mib: grant,
        };
        let fields = self
            .log
            .journal
            .enabled()
            .then(|| json!({"op":frame.op, "ids":ids.collect::<Vec<_>>()}));
        self.batch_frame(frame.op, &frame, fields.as_ref())
    }

    #[cfg(feature = "scheduler")]
    pub(super) fn resume_batch(
        &mut self,
        jobs: &[Arc<Request>],
        grant: Option<&contracts::Memory>,
        budget: Option<StepBudget>,
    ) -> Result<(Value, Option<Value>)> {
        #[derive(serde::Serialize)]
        struct Resume<'a> {
            op: &'static str,
            #[serde(serialize_with = "session_ids")]
            ids: &'a [Arc<Request>],
            #[serde(skip_serializing_if = "Option::is_none")]
            budget_ms: Option<f64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            deadline_monotonic_ns: Option<u64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            resident_grant_mib: Option<&'a contracts::Memory>,
        }
        fn session_ids<S: serde::Serializer>(
            jobs: &[Arc<Request>],
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            serializer.collect_seq(jobs.iter().map(|job| &job.id))
        }
        let budget = budget.filter(|_| self.batch_budget);
        let frame = Resume {
            op: "tick_batch",
            budget_ms: budget.map(|b| b.remaining_ms()),
            deadline_monotonic_ns: budget
                .filter(|b| self.tick_deadline && b.has_competitor())
                .map(clock::cutoff_ns),
            ids: jobs,
            resident_grant_mib: grant,
        };
        let fields = self.log.journal.enabled().then(|| json!(&frame));
        self.batch_frame(frame.op, &frame, fields.as_ref())
    }

    fn batch_frame(
        &mut self,
        op: &str,
        frame: &impl serde::Serialize,
        fields: Option<&Value>,
    ) -> Result<(Value, Option<Value>)> {
        let mut metadata = ReplyMetadata::default();
        let rows = self
            .call_frame(op, frame, fields, &mut metadata)?
            .map_err(|reason| anyhow!(reason))?;
        Ok((rows, metadata.batch_report))
    }

    fn append_input(
        &mut self,
        op: &'static str,
        id: &str,
        chunk: &InputChunk,
        budget: Option<StepBudget>,
        metadata: &mut ReplyMetadata,
    ) -> Result<Result<Value, String>> {
        #[derive(serde::Serialize)]
        struct Input<'a> {
            op: &'static str,
            id: &'a str,
            chunk: &'a InputChunk,
            #[serde(skip_serializing_if = "Option::is_none")]
            budget_ms: Option<f64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            deadline_monotonic_ns: Option<u64>,
        }
        let frame = Input {
            op,
            budget_ms: budget
                .filter(|_| self.step_budget)
                .map(|b| b.remaining_ms()),
            id,
            chunk,
            deadline_monotonic_ns: budget.filter(|b| b.has_competitor()).map(clock::cutoff_ns),
        };
        let fields = self
            .log
            .journal
            .enabled()
            .then(|| json!({"op":frame.op, "id":id, "budget_ms":frame.budget_ms}));
        self.call_frame(frame.op, &frame, fields.as_ref(), metadata)
    }

    fn finish_tick(
        &mut self,
        id: &str,
        result: Result<Value, String>,
        meta: ReplyMetadata,
    ) -> Result<Outcome> {
        match result {
            Ok(value) => Ok(Outcome::Advanced(decode_progress(value)?)),
            Err(reason) => {
                self.call(json!({"op":"cancel","id":id}))?
                    .map_err(|s| anyhow!(s))?;
                Ok(Outcome::Rejected(if meta.model_output_error {
                    RequestFailure::ModelOutput(reason)
                } else {
                    RequestFailure::InvalidRequest(reason)
                }))
            }
        }
    }
}

impl Instance {
    pub(crate) fn execute(
        &mut self,
        a: InstanceCommand<'_>,
        budget: Option<StepBudget>,
    ) -> Result<Outcome> {
        let p = &mut self.peer;
        let id = match a {
            InstanceCommand::Step { id, start, .. } => {
                if let Some(job) = start {
                    let mut metadata = ReplyMetadata::default();
                    // Both combined operations must preserve the competitor clock across setup.
                    let start_op = match p.start_mode {
                        RequestStart::Open if p.open_tick && p.can_combine(budget) => "open_tick",
                        RequestStart::Open => "open",
                        _ => "infer",
                    };
                    let reply = if p.start_mode == RequestStart::StatelessWorker {
                        let mut command = json!({"op":"infer","request":job});
                        if let Some(limit) = budget.filter(|_| p.step_budget) {
                            command["budget_ms"] = json!(limit.remaining_ms());
                        }
                        p.call_reported(command, &mut metadata)?
                    } else {
                        p.start_request(job, start_op, budget, &mut metadata)?
                    };
                    match reply {
                        Ok(value) if start_op != "open" => {
                            let progress = if start_op == "infer" {
                                terminal_progress(value)?
                            } else {
                                decode_progress(value)?
                            };
                            return Ok(Outcome::Advanced(progress));
                        }
                        Ok(_) => {}
                        Err(reason) => {
                            return Ok(if metadata.plan_input_mismatch {
                                Outcome::OpenDeclined(reason)
                            } else if let Some(owner) = metadata.session_owner {
                                Outcome::SessionBusy { owner, reason }
                            } else if start_op != "open" && metadata.model_output_error {
                                Outcome::Rejected(RequestFailure::ModelOutput(reason))
                            } else {
                                Outcome::Rejected(RequestFailure::InvalidRequest(reason))
                            });
                        }
                    }
                }
                id
            }
            InstanceCommand::StreamTurns { id, limit, chunk } => {
                let limit = limit.min(p.stream_turns);
                if limit > 1
                    && budget.is_none()
                    && !p.log.journal.enabled()
                    && (chunk.is_none() || p.input_turns)
                {
                    let mut meta = ReplyMetadata::default();
                    let frame = match chunk {
                        Some(input) => {
                            json!({"op":"input_turns","id":id,"limit":limit,"chunk":input})
                        }
                        None => json!({"op":"stream_turns","id":id,"limit":limit}),
                    };
                    let reply = p.call_reported(frame, &mut meta)?;
                    return match reply {
                        Ok(rows) => Ok(Outcome::Advanced(stream_progress(rows, limit)?)),
                        Err(error) if chunk.is_some() && meta.input_rejected => {
                            Ok(Outcome::InputRejected(error))
                        }
                        Err(error) => p.finish_tick(id, Err(error), meta),
                    };
                }
                if let Some(chunk) = chunk {
                    return self.execute(InstanceCommand::Input { id, chunk }, budget);
                }
                id
            }
            InstanceCommand::Input { id, chunk, .. } => {
                let combined = p.input_tick && p.can_combine(budget);
                let mut meta = ReplyMetadata::default();
                let op = if combined { "input_tick" } else { "input" };
                let reply =
                    p.append_input(op, id, chunk, budget.filter(|_| combined), &mut meta)?;
                match reply {
                    Err(error) if !combined || meta.input_rejected => {
                        return Ok(Outcome::InputRejected(error));
                    }
                    result if combined => return p.finish_tick(id, result, meta),
                    _ => {}
                }
                id
            }
            InstanceCommand::Cancel { id, .. } => {
                let report = p
                    .call(json!({"op":"cancel","id":id}))?
                    .map_err(|s| anyhow!(s))?;
                return Ok(Outcome::Advanced(Progress {
                    remaining_steps: None,
                    batch_key: None,
                    work: None,
                    delta: None,
                    input_boundary: None,
                    next_phase: None,
                    telemetry: report,
                    phase: "cancel".into(),
                    tokens: 0,
                    output: None,
                }));
            }
            InstanceCommand::GrowCache { domain, mib, .. } => {
                let report = p
                    .call(json!({"op":"grow_cache","domain":domain,"mib":mib}))?
                    .map_err(|s| anyhow!(s))?;
                ensure!(
                    report["granted_mib"].as_u64() == Some(mib),
                    "worker did not confirm cache grant"
                );
                return Ok(Outcome::Advanced(Progress {
                    remaining_steps: None,
                    batch_key: None,
                    work: None,
                    delta: None,
                    input_boundary: None,
                    next_phase: None,
                    phase: "grow_cache".into(),
                    tokens: 0,
                    output: None,
                    telemetry: report,
                }));
            }
            InstanceCommand::RevokePool { domain, mib } => {
                return self.reclaim("revoke_pool", domain, mib, false)
            }
            InstanceCommand::TrimMemory {
                domain,
                mib,
                keep_page_quota,
            } => return self.reclaim("trim_memory", domain, mib, keep_page_quota),
        };
        #[derive(serde::Serialize)]
        struct Tick<'a> {
            op: &'static str,
            id: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            budget_ms: Option<f64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            deadline_monotonic_ns: Option<u64>,
        }
        let budget = budget.filter(|_| p.step_budget);
        let frame = Tick {
            op: "tick",
            id,
            budget_ms: budget.map(|b| b.remaining_ms()),
            deadline_monotonic_ns: budget
                .filter(|b| p.tick_deadline && b.has_competitor())
                .map(clock::cutoff_ns),
        };
        let fields = p
            .log
            .journal
            .enabled()
            .then(|| json!({"op":frame.op, "id":id, "budget_ms":frame.budget_ms}));
        let mut meta = ReplyMetadata::default();
        let reply = p.call_frame(frame.op, &frame, fields.as_ref(), &mut meta)?;
        p.finish_tick(id, reply, meta)
    }

    pub(super) fn reclaim(
        &mut self,
        op: &str,
        domain: &str,
        mib: u64,
        keep_pages: bool,
    ) -> Result<Outcome> {
        let mut command = json!({"op":op,"domain":domain,"mib":mib});
        if keep_pages {
            command["keep_page_quota"] = json!(true);
        }
        let report = match self.peer.call(command)? {
            Ok(report) => report,
            Err(error) => json!({"error":error}),
        };
        Ok(Outcome::Advanced(Progress {
            remaining_steps: None,
            batch_key: None,
            work: None,
            delta: None,
            input_boundary: None,
            next_phase: None,
            phase: op.into(),
            tokens: 0,
            output: None,
            telemetry: report,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_turns_preserve_client_events() {
        let last = json!({"phase":"done","output":1});
        for event in [
            json!({"output":1}),
            json!({"telemetry":{"count":1}}),
            json!({"delta":"x"}),
            json!({"input_boundary":{}}),
        ] {
            let mut row = event;
            row["phase"] = json!("first");
            assert!(stream_progress(json!([row, last]), 2).is_err());
        }
        for bad in [
            json!([]),
            json!([{}, last]),
            json!([last, last]),
            json!(null),
        ] {
            assert!(stream_progress(bad, 1).is_err());
        }
        assert!(stream_progress(json!([{}, last]), 2).is_err());
        assert!(stream_progress(json!([{"phase":"first"},last]), 2).is_ok());
    }

    #[test]
    fn standalone_tick_uses_only_the_clock_protocol_this_worker_confirmed() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let script = dir.path().join("echo.py");
        std::fs::write(
            &script,
            r#"import json, sys
hello = json.loads(sys.argv[1])
for line in sys.stdin:
    frame = json.loads(line)
    op = frame["op"]
    result = {}
    if op == "hello":
        result = hello
    elif op == "tick":
        result = {"phase":"echo","output":frame}
    elif op in ("stream_turns", "input_turns"):
        result = [{"phase":"first"},{"phase":"echo","output":frame}]
    elif op == "tick_batch":
        result = frame
    print(json.dumps({"ok":result}), flush=True)
    if op == "unload": break
"#,
        )?;
        let clock = format!(
            "{}/{}",
            std::fs::read_to_string("/proc/sys/kernel/random/boot_id")?.trim(),
            std::fs::read_link("/proc/self/ns/time")?.display()
        );
        let plan = serde_json::from_value(json!({
            "id":"echo", "model":"example", "plugin":"worker", "compute":["cpu:0"],
            "tasks":["run"], "resident_mib":{}, "work_mib":{}, "session_mib":{}
        }))?;
        for (capabilities, accepts_budget, accepts_cutoff) in [
            (
                json!({"step_budget":true,"batch_budget":true,"monotonic_clock":clock,"tick_deadline":true,"stream_turns":4,"input_turns":true}),
                true,
                true,
            ),
            (
                json!({"step_budget":true,"monotonic_clock":clock,"stream_turns":4}),
                true,
                false,
            ),
            (
                json!({"step_budget":true,"batch_budget":true,"monotonic_clock":"other","tick_deadline":true}),
                true,
                false,
            ),
            (
                json!({"monotonic_clock":clock,"tick_deadline":true}),
                false,
                false,
            ),
        ] {
            let mut hello = capabilities;
            hello["abi"] = json!(1);
            let plugin = serde_json::from_value(json!({
                "program":"python3", "args":[script, hello.to_string()]
            }))?;
            let mut instance = Instance::load(&plugin, &plan, dir.path())?;
            for budget in [None, Some(StepBudget::with_competitor(42., None))] {
                let grouped = InstanceCommand::StreamTurns {
                    id: "echo",
                    limit: 16,
                    chunk: None,
                };
                let Outcome::Advanced(progress) = instance.execute(grouped, budget)? else {
                    anyhow::bail!("expected progress")
                };
                let frame = progress.output.context("missing wire frame")?;
                if hello["stream_turns"] == 4 && budget.is_none() {
                    assert_eq!(frame["op"], "stream_turns");
                    assert_eq!(frame["limit"], 4);
                } else {
                    assert_eq!(frame["op"], "tick");
                }
            }
            for budget in [None, Some(StepBudget::with_competitor(42., None))] {
                let chunk = serde_json::from_value(
                    json!({"sequence":0,"end":true,"data":{"max_new_tokens":3}}),
                )?;
                let resume = InstanceCommand::StreamTurns {
                    id: "echo",
                    limit: 16,
                    chunk: Some(&chunk),
                };
                let Outcome::Advanced(progress) = instance.execute(resume, budget)? else {
                    anyhow::bail!("expected resumed progress")
                };
                let frame = progress.output.context("missing resume frame")?;
                if hello["input_turns"] == true && budget.is_none() {
                    assert_eq!(frame["op"], "input_turns");
                    assert_eq!(frame["limit"], 4);
                    assert_eq!(frame["chunk"], json!(chunk));
                } else {
                    assert_eq!(frame["op"], "tick");
                }
            }
            for competing in [false, true] {
                let deadline = competing.then(|| (Instant::now(), 1000.));
                let budget = StepBudget::with_competitor(42., deadline);
                let command = InstanceCommand::Step {
                    id: "echo",
                    start: None,
                };
                let Outcome::Advanced(progress) = instance.execute(command, Some(budget))? else {
                    anyhow::bail!("echo worker did not return its tick");
                };
                let frame = progress.output.context("missing wire frame")?;
                assert_eq!(frame.get("budget_ms").is_some(), accepts_budget);
                assert_eq!(
                    frame.get("deadline_monotonic_ns").is_some(),
                    competing && accepts_cutoff
                );
                #[cfg(feature = "scheduler")]
                {
                    let jobs = ["a", "b"].map(|id| {
                        Arc::new(serde_json::from_value(json!({"id":id,"task":"run"})).unwrap())
                    });
                    let (batch, _) = instance.peer.resume_batch(&jobs, None, Some(budget))?;
                    assert_eq!(batch["ids"], json!(["a", "b"]));
                    let enabled = hello["batch_budget"] == true;
                    assert_eq!(batch.get("budget_ms").is_some(), enabled);
                    assert_eq!(
                        batch.get("deadline_monotonic_ns").is_some(),
                        enabled && competing && accepts_cutoff
                    );
                }
            }
        }
        Ok(())
    }
}
