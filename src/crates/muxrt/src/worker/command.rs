//! Operations on one already selected instance. Session and memory commands have no scheduler plan index.
use super::*;

#[derive(Clone, Copy)]
pub(crate) enum InstanceCommand<'a> {
    Step {
        id: &'a str,
        start: Option<&'a Request>,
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

impl Peer {
    fn open(
        &mut self,
        job: &Request,
        metadata: &mut ReplyMetadata,
    ) -> Result<Result<Value, String>> {
        // Audio samples and token arrays can be serialized straight from the caller.
        #[derive(serde::Serialize)]
        struct Open<'a> {
            op: &'static str,
            request: &'a Request,
        }
        let frame = Open {
            op: "open",
            request: job,
        };
        let fields = self
            .log
            .journal
            .enabled()
            .then(|| json!({"op":"open", "id":job.id}));
        self.call_frame(frame.op, &frame, fields.as_ref(), metadata)
    }

    fn append_input(&mut self, id: &str, chunk: &InputChunk) -> Result<Result<Value, String>> {
        #[derive(serde::Serialize)]
        struct Input<'a> {
            op: &'static str,
            id: &'a str,
            chunk: &'a InputChunk,
        }
        let frame = Input {
            op: "input",
            id,
            chunk,
        };
        let fields = self
            .log
            .journal
            .enabled()
            .then(|| json!({"op":frame.op, "id":id}));
        self.call_frame(
            frame.op,
            &frame,
            fields.as_ref(),
            &mut ReplyMetadata::default(),
        )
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
                    let reply = if p.stateless_infer {
                        let mut command = json!({"op":"infer","request":job});
                        if let Some(limit) = budget.filter(|_| p.step_budget) {
                            command["budget_ms"] = json!(limit.remaining_ms());
                        }
                        p.call_reported(command, &mut metadata)?
                    } else {
                        p.open(job, &mut metadata)?
                    };
                    match reply {
                        Ok(value) if p.stateless_infer => {
                            let progress: Progress = serde_json::from_value(value)?;
                            ensure!(
                                progress.output.is_some(),
                                "stateless inference returned no output"
                            );
                            return Ok(Outcome::Advanced(progress));
                        }
                        Ok(_) => {}
                        Err(reason) => {
                            return Ok(if metadata.plan_input_mismatch {
                                Outcome::OpenDeclined(reason)
                            } else if let Some(owner) = metadata.session_owner {
                                Outcome::SessionBusy { owner, reason }
                            } else if p.stateless_infer && metadata.model_output_error {
                                Outcome::Rejected(RequestFailure::ModelOutput(reason))
                            } else {
                                Outcome::Rejected(RequestFailure::InvalidRequest(reason))
                            });
                        }
                    }
                }
                id
            }
            InstanceCommand::Input { id, chunk, .. } => {
                if let Err(e) = p.append_input(id, chunk)? {
                    return Ok(Outcome::InputRejected(e));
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
            input_boundary: None,
            next_phase: None,
            phase: op.into(),
            tokens: 0,
            output: None,
            telemetry: report,
        }))
    }
}
