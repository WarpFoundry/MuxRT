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
    TrimWeights {
        domain: &'a str,
        mib: u64,
    },
    TrimMemory {
        domain: &'a str,
        mib: u64,
        keep_page_quota: bool,
    },
    Unload,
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
            InstanceCommand::Input { id, chunk, .. } => {
                if let Err(e) = p.call(json!({"op":"input","id":id,"chunk":chunk}))? {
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
            InstanceCommand::RevokePool { domain, mib, .. }
            | InstanceCommand::TrimWeights { domain, mib, .. }
            | InstanceCommand::TrimMemory { domain, mib, .. } => {
                let op = match a {
                    InstanceCommand::RevokePool { .. } => "revoke_pool",
                    InstanceCommand::TrimMemory { .. } => "trim_memory",
                    _ => "trim_weights",
                };
                let keep_pages = matches!(
                    a,
                    InstanceCommand::TrimMemory {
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
            InstanceCommand::Unload => {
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
