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

impl Peer {
    // Preserve submission order and exclude failed opens from the step callback.
    fn open_sessions(
        &mut self,
        jobs: &[std::sync::Arc<Request>],
        budget: Option<StepBudget>,
    ) -> Result<(Value, Option<Value>)> {
        ensure!(
            self.start_mode == RequestStart::Open,
            "session batching requires open"
        );
        // Only a peer sharing our clock and sampling after all opens can
        // keep a competing cutoff in a single round trip.
        if self.open_tick_batch
            && (self.open_tick_batch_deadline || !budget.is_some_and(|b| b.has_competitor()))
        {
            return self.request_batch_frame(
                "open_tick_batch",
                jobs,
                jobs.iter().map(|job| job.id.as_str()),
                None,
                budget,
            );
        }
        let mut live = Vec::new();
        let mut slots = Vec::new();
        let mut replies = vec![Value::Null; jobs.len()];
        for (i, job) in jobs.iter().enumerate() {
            let mut meta = ReplyMetadata::default();
            match self.start_request(job, "open", None, &mut meta)? {
                Ok(_) => {
                    live.push(job.clone());
                    slots.push(i);
                }
                Err(error) => {
                    replies[i] = json!({"id":job.id,"error":error});
                }
            }
        }
        if live.is_empty() {
            return Ok((Value::Array(replies), None));
        }
        let (raw, report) = self.resume_batch(&live, None, budget)?;
        let Value::Array(rows) = raw else {
            return Err(anyhow!("expected initial step replies"));
        };
        ensure!(
            rows.len() == slots.len(),
            "invalid initial step batch length"
        );
        for (i, row) in slots.into_iter().zip(rows) {
            replies[i] = row;
        }
        Ok((Value::Array(replies), report))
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
                Ok(Outcome::Parked(images))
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
                self.execute(
                    InstanceCommand::Step {
                        id,
                        start: start.as_deref(),
                    },
                    budget,
                )
            }
            Action::GrowAndStep {
                id, domain, mib, ..
            } => {
                self.execute(InstanceCommand::GrowCache { domain, mib: *mib }, None)?;
                self.execute(InstanceCommand::Step { id, start: None }, budget)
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
                Ok(match restored {
                    Ok(report) => Outcome::Restored(report),
                    Err(reason) => match metadata.session_owner {
                        Some(owner) => Outcome::SessionBusy { owner, reason },
                        None => Outcome::Rejected(RequestFailure::InvalidRequest(reason)),
                    },
                })
            }
            Action::Prepare { .. } => Err(anyhow!("release preparation belongs to the host")),
            Action::Consolidate(_) => Err(anyhow!("migration requires two admitted workers")),
            Action::Prewarm { .. } => Ok(Outcome::Ready(p.warmup_report.clone())),
            Action::Batch {
                jobs,
                resume,
                resident_grant,
                ..
            } => {
                let grant = (!resident_grant.is_empty()).then_some(resident_grant);
                let opening = !resume && p.open_batch.contains(&jobs[0].task);
                let (mut raw, batch_report) = if opening {
                    ensure!(
                        grant.is_none(),
                        "initial steps cannot acquire resident grants"
                    );
                    p.open_sessions(jobs, budget)?
                } else if *resume {
                    p.resume_batch(jobs, grant, budget)?
                } else {
                    p.start_batch(jobs, jobs.iter().map(|job| job.id.as_str()), grant)?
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
                        ensure!(
                            *resume || opening || p.output.is_some(),
                            "batch work must be terminal"
                        );
                        items.push(Ok(p))
                    }
                }
                Ok(match batch_report {
                    Some(report) => Outcome::ReportedBatch(items, report),
                    None => Outcome::Batch(items),
                })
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
                    delta: None,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_batch_respects_negotiated_competitor_clock() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let script = dir.path().join("open.py");
        std::fs::write(
            &script,
            r#"import json, sys
opens = []
for line in sys.stdin:
    frame = json.loads(line)
    op = frame["op"]
    result = {}
    if op == "hello":
        import os
        mode = sys.argv[1]
        clock = open("/proc/sys/kernel/random/boot_id").read().strip()+"/"+os.readlink("/proc/self/ns/time")
        result = dict(abi=1, batch_budget=True, step_budget=True, open_tick_batch=mode!="no",
                      monotonic_clock=clock if mode!="foreign" else "other",
                      open_tick_batch_deadline=mode in ("timed", "foreign"))
    elif op == "open":
        opens.append(frame["request"]["id"])
    elif op in ("tick_batch", "open_tick_batch"):
        ids = frame["ids"] if op == "tick_batch" else [r["id"] for r in frame["requests"]]
        result = [dict(id=i, calls=len(opens)+1, op=op, ms=frame["budget_ms"],
                       cutoff=frame.get("deadline_monotonic_ns")) for i in ids]
    print(json.dumps(dict(ok=result)), flush=True)
    if op == "unload": break
"#,
        )?;
        let plan = serde_json::from_value(json!({
            "id":"batch", "model":"example", "plugin":"worker", "compute":["cpu:0"],
            "tasks":["run"], "resident_mib":{}, "work_mib":{}, "session_mib":{}
        }))?;
        let jobs = ["a", "b", "c", "d"].map(|id| {
            std::sync::Arc::new(serde_json::from_value(json!({"id":id,"task":"run"})).unwrap())
        });
        for (enabled, competitor, calls) in [
            ("no", false, 5),
            ("yes", true, 5),
            ("yes", false, 1),
            ("foreign", true, 5),
            ("timed", true, 1),
            ("timed", false, 1),
        ] {
            let plugin = serde_json::from_value(json!({
                "program":"python3", "args":[script, enabled]
            }))?;
            let mut instance = Instance::load(&plugin, &plan, dir.path())?;
            let budget =
                StepBudget::with_competitor(42., competitor.then(|| (Instant::now(), 1000.)));
            let (rows, _) = instance.peer.open_sessions(&jobs, Some(budget))?;
            for (i, job) in jobs.iter().enumerate() {
                assert_eq!(rows[i]["id"], job.id);
                assert_eq!(rows[i]["calls"], calls);
                assert_eq!(rows[i]["ms"], 42.);
                assert_eq!(
                    rows[i]["cutoff"].is_u64(),
                    enabled == "timed" && competitor
                );
                assert_eq!(
                    rows[i]["op"],
                    if calls == 1 {
                        "open_tick_batch"
                    } else {
                        "tick_batch"
                    }
                );
            }
        }
        Ok(())
    }
}
