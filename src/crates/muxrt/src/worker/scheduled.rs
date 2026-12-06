//! Translate machine-wide scheduling decisions into operations on this worker.
use super::*;
use dispatch::queue::Action;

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

impl Instance {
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
        let expected = ExpectedBoundary {
            next_sequence: task.sequence,
            partial: &task.partial,
        };
        if let Err(reason) = self.snapshot_reported(
            "export",
            &task.id,
            dir.path(),
            Some(task.bytes),
            Some(expected),
            &mut ReplyMetadata::default(),
        )? {
            return Ok(Err(reason));
        }
        let saved = (|| -> Result<_> {
            let image = host_state::HostCheckpoint::capture(dir.path(), task.bytes)?;
            Ok(dispatch::queue::SavedBoundary { image, partial })
        })();
        Ok(saved.map_err(|e| e.to_string()))
    }

    pub fn process(&mut self, a: &Action) -> Result<Outcome> {
        self.process_with_budget(a, None)
    }

    pub fn process_with_budget(
        &mut self,
        a: &Action,
        budget: Option<StepBudget>,
    ) -> Result<Outcome> {
        let p = &mut self.peer;
        match a {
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
                        None,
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
                id,

                domain,
                object,
                mib,
                ..
            } => {
                if !self.renew_resident(domain, object, *mib)? {
                    return Ok(Outcome::RenewalDeclined);
                }
                return self.execute(
                    InstanceCommand::Step {
                        id,
                        start: start.as_deref(),
                    },
                    budget,
                );
            }
            Action::GrowAndStep {
                id, domain, mib, ..
            } => {
                self.execute(InstanceCommand::GrowCache { domain, mib: *mib }, None)?;
                return self.execute(InstanceCommand::Step { id, start: None }, budget);
            }
            Action::Restore(task) => {
                for (domain, mib) in &task.growth {
                    self.execute(InstanceCommand::GrowCache { domain, mib: *mib }, None)?;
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
                if !self.peer.bounded_staging {
                    return Ok(Outcome::Rejected(RequestFailure::InvalidRequest(
                        "worker does not support bounded snapshot staging".into(),
                    )));
                }
                let partial;
                let expected = if let Some(position) = &task.boundary {
                    if self.load_report()["verified_input_snapshot"] != true
                        || contracts::snapshot_compatibility(&position.codec, self.load_report())
                            != Some(true)
                    {
                        return Ok(Outcome::Rejected(RequestFailure::InvalidRequest(
                            "destination has incompatible verified input checkpoint codec".into(),
                        )));
                    }
                    partial = serde_json::from_slice(&position.partial)?;
                    Some(ExpectedBoundary {
                        next_sequence: position.sequence,
                        partial: &partial,
                    })
                } else {
                    None
                };
                let mut metadata = ReplyMetadata::default();
                let restored = self.snapshot_reported(
                    "restore",
                    &task.id,
                    dir.path(),
                    Some(task.checkpoint.bytes()),
                    expected,
                    &mut metadata,
                )?;
                return Ok(match restored {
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
                let grant = (!resident_grant.is_empty()).then_some(resident_grant);
                let ids = jobs.iter().map(|job| job.id.as_str());
                let (mut raw, batch_report) = if *resume {
                    let mut command = json!({"op":"tick_batch","ids":ids.collect::<Vec<_>>()});
                    if let Some(amount) = grant {
                        command["resident_grant_mib"] = json!(amount);
                    }
                    let mut metadata = ReplyMetadata::default();
                    let rows = p.call_reported(command, &mut metadata)?.map_err(|e| anyhow!(e))?;
                    (rows, metadata.batch_report)
                } else {
                    p.start_batch(jobs, ids, grant)?
                };
                if grant.is_some() {
                    ensure!(
                        batch_report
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
                        let p = decode_progress(reply["ok"].take())?;
                        ensure!(*resume || p.output.is_some(), "batch work must be terminal");
                        items.push(Ok(p))
                    }
                }
                return Ok(match batch_report {
                    Some(report) => Outcome::ReportedBatch(items, report),
                    None => Outcome::Batch(items),
                });
            }
            Action::Step { id, start, .. } => self.execute(
                InstanceCommand::Step {
                    id,
                    start: start.as_deref(),
                },
                budget,
            ),
            Action::Input { id, chunk, .. } => {
                self.execute(InstanceCommand::Input { id, chunk }, budget)
            }
            Action::Cancel { id, .. } => self.execute(InstanceCommand::Cancel { id }, budget),
            Action::GrowCache { domain, mib, .. } => {
                self.execute(InstanceCommand::GrowCache { domain, mib: *mib }, budget)
            }
            Action::RevokePool { domain, mib, .. } => {
                self.execute(InstanceCommand::RevokePool { domain, mib: *mib }, budget)
            }
            Action::TrimWeights { domain, mib, .. } => {
                self.reclaim("trim_weights", domain, *mib, false)
            }
            Action::TrimMemory {
                domain,
                mib,
                keep_page_quota,
                ..
            } => self.execute(
                InstanceCommand::TrimMemory {
                    domain,
                    mib: *mib,
                    keep_page_quota: *keep_page_quota,
                },
                budget,
            ),
            Action::Unload { .. } => {
                p.call(json!({"op":"unload"}))?.map_err(|s| anyhow!(s))?;
                Ok(Outcome::Advanced(Progress {
                    remaining_steps: None,
                    batch_key: None,
                    work: None,
                    input_boundary: None,
                    next_phase: None,
                    telemetry: Default::default(),
                    phase: "unload".into(),
                    tokens: 0,
                    output: None,
                }))
            }
        }
    }
}
