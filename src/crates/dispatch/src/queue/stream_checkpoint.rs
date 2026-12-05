//! Opt-in service checkpoints. Publish an input boundary only after capture settles.
use super::*;
use host_state::HostCheckpoint;

#[derive(Default)]
pub(super) struct Protection {
    pub(super) pending: Option<Arc<Value>>,
    pub(super) saved: Option<parking::Parked>,
    replay: Option<InputChunk>,
}

pub struct BoundaryCapture {
    pub plan: usize,
    pub id: String,
    pub sequence: u64,
    pub partial: Arc<Value>,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct SavedPosition {
    pub sequence: u64,
    pub partial: Arc<[u8]>,
    pub codec: Value,
}

pub struct SavedBoundary {
    pub image: HostCheckpoint,
    pub partial: Arc<[u8]>,
}

pub enum BoundaryWork {
    Capture(BoundaryCapture),
    Reply(String, Value),
}

impl Entry {
    pub(super) fn awaiting_capture(&self) -> bool {
        self.protection
            .as_ref()
            .is_some_and(|p| p.pending.is_some())
    }

    pub(super) fn recover_saved_boundary(&mut self, target: usize) {
        if self.cancelled || self.parked.is_some() || self.remaining_ms(Instant::now()) == Some(0.)
        {
            return;
        }
        let Some(p) = &mut self.protection else {
            return;
        };
        // Either waiting for input, or able to replay the entire outstanding append.
        if !self.input_wait && self.pending_input.is_none() && p.replay.is_none() {
            return;
        }
        let Some(mut recovered) = p.saved.take() else {
            return;
        };
        if target != recovered.plan {
            recovered.plan = target;
            // Cache quotas on different device plans can have unrelated domains and layouts.
            recovered.cache_debt.clear();
        }
        self.parked = Some(recovered);
        p.pending = None;
        if self.pending_input.is_none() {
            self.pending_input = p.replay.take();
        }
        self.bound = None;
        self.in_step = false;
        self.first_ack = None;
        self.batch_group = None;
        self.cache_wait = None;
        self.optional_cache_growth = None;
        self.wanted_object = None;
        self.next_phase = None;
        self.next_work_mib = None;
        self.remaining_steps = None;
        self.checkpoint_staging_bytes = None;
        self.session_backing.clear();
        self.open_blockers.clear();
        if self.job.trace {
            self.history.push(
                json!({"phase":"stream_recovery","next_sequence":self.last_boundary_next_sequence}),
            );
        }
    }

    fn publish_boundary(&mut self, result: Value) -> Value {
        let protection = self.protection.as_mut().unwrap();
        let partial = Arc::unwrap_or_clone(protection.pending.take().unwrap());
        protection.replay = None;
        let mut reply = self.input_boundary_reply(partial);
        reply["checkpoint"] = result;
        reply
    }

    pub(super) fn input_boundary_reply(&mut self, partial: Value) -> Value {
        self.input_target_ms = None;
        self.input_wait = true;
        self.last_boundary_next_sequence = Some(self.next_input);
        let mut reply = json!({"await_input":true,"next_sequence":self.next_input});
        reply["partial"] = partial;
        reply
    }
}

impl Dispatcher {
    pub(super) fn recover_streams(&mut self, source: usize) {
        if !self.entries.values().any(|e| {
            e.bound == Some(source) && e.protection.as_ref().is_some_and(|p| p.saved.is_some())
        }) {
            return;
        }
        let mut ledger = self.ledger();
        for _ in self.entries.values().filter(|e| e.bound == Some(source)) {
            ledger.release(&self.catalog.plans[source].session_mib);
        }
        let free = self.available_for_grants();
        let mut routes = Vec::new();
        for (id, e) in &self.entries {
            let Some(saved) = e.protection.as_ref().and_then(|p| p.saved.as_ref()) else {
                continue;
            };
            if e.bound != Some(source) || e.cancelled || e.parked.is_some() {
                continue;
            }
            let position = saved.boundary.as_ref().unwrap();
            let src = &self.catalog.plans[saved.plan];
            let alternate = self
                .residents
                .iter()
                .filter_map(|(&i, resident)| {
                    let target = &self.catalog.plans[i];
                    if !self.at_safe_point(i)
                        || self.free_session_slots(i) == 0
                        || target.model != src.model
                        || target.revision() != src.revision()
                        || !e.can_restore_input(i, target)
                        || resident.load_report["verified_input_snapshot"] != true
                        || contracts::snapshot_compatibility(&position.codec, &resident.load_report)
                            != Some(true)
                    {
                        return None;
                    }
                    let restore = saved.restore(id, target, Some(resident));
                    let needs = [
                        &restore.workspace,
                        &target.session_mib,
                        &resident.cache_debt,
                    ];
                    if self.unobserved_domains(&needs, false)
                        || !ledger.shortage(&needs).is_empty()
                        || free.iter().any(|(d, free)| {
                            needs.iter().fold(0u64, |sum, m| {
                                sum.saturating_add(m.get(d).copied().unwrap_or(0))
                            }) > *free
                        })
                    {
                        return None;
                    }
                    let ms = self
                        .measured
                        .get(&i)
                        .and_then(|m| m.estimate(&e.next_stage(), 1));
                    Some((self.policy.route_key(target, true, ms, None), i))
                })
                .min()
                .map(|(_, i)| i);
            let target = alternate.or_else(|| {
                self.catalog
                    .plans
                    .iter()
                    .enumerate()
                    .filter_map(|(i, target)| {
                        let original = i == saved.plan;
                        if self.residents.contains_key(&i)
                            || !target.compatible(&self.catalog)
                            || self.awaiting_queue_probe(target)
                            || e.excluded_plans.contains_key(&i)
                            || !e.can_restore_input(i, target)
                            || (!original
                                && (src.revision().is_none()
                                    || target.model != src.model
                                    || target.revision() != src.revision()
                                    || contracts::snapshot_compatibility(
                                        &position.codec,
                                        &target.options["input_snapshot_codec"],
                                    ) != Some(true)))
                        {
                            return None;
                        }
                        let restore = saved.restore(id, target, None);
                        let cold_work = target.dispatch_workspace(true, &restore.workspace);
                        let growth = if original {
                            &restore.growth
                        } else {
                            &target.cache_growth_mib
                        };
                        if !Ledger::new(&self.catalog.devices)
                            .shortage(&[
                                &saved.charge,
                                &target.resident_mib,
                                &target.session_mib,
                                &cold_work,
                                growth,
                            ])
                            .is_empty()
                        {
                            return None;
                        }
                        let ms = self
                            .measured
                            .get(&i)
                            .and_then(|m| m.estimate(&e.next_stage(), 1));
                        Some((
                            !original,
                            self.policy
                                .route_key(target, false, ms, self.last_load_ms(i)),
                            i,
                        ))
                    })
                    .min()
                    .map(|(_, _, i)| i)
            });
            if let Some(target) = target {
                routes.push((id.clone(), target));
            }
        }
        for (id, target) in routes {
            self.entries
                .get_mut(&id)
                .unwrap()
                .recover_saved_boundary(target);
        }
    }

    /// Retain the original append across private worker steps until the next externally visible result.
    pub fn keep_stream_input(&mut self, action: Action) {
        if let Action::Input { id, chunk, .. } = action {
            if let Some(p) = self
                .entries
                .get_mut(&id)
                .and_then(|e| e.protection.as_mut())
            {
                if p.saved.is_some() {
                    p.replay = Some(chunk);
                }
            }
        }
    }

    pub fn next_boundary_work(&mut self) -> Option<BoundaryWork> {
        let e = self
            .entries
            .values()
            .filter(|e| !e.cancelled && !e.in_step && e.awaiting_capture())
            .filter(|e| {
                e.bound
                    .is_some_and(|i| self.at_safe_point(i) && !self.device_invalidated(i))
            })
            .min_by_key(|e| e.ticket)?;
        let id = e.job.id.clone();
        let plan = e.bound?;
        let cap = e.job.stream_checkpoint_bytes?.get();
        let bytes = cap.min(e.checkpoint_staging_bytes.unwrap_or(cap));
        // The export directory, immutable image and serialized copy of the published partial can coexist.
        let mut peak = self.catalog.plans[plan].work_mib.clone();
        let host = peak.entry("cpu:0".into()).or_default();
        *host = host.saturating_add(bytes.div_ceil(MIB).saturating_mul(3));
        let free = self.available_for_grants();
        let reason = if self.residents[&plan].load_report["verified_input_snapshot"] != true
            || contracts::snapshot_compatibility(
                &self.residents[&plan].load_report,
                &self.residents[&plan].load_report,
            ) != Some(true)
        {
            Some("unsupported")
        } else if self.unobserved_domains(&[&peak], false)
            || !self.ledger().shortage(&[&peak]).is_empty()
            || peak.iter().any(|(d, n)| free.get(d).is_some_and(|f| n > f))
        {
            Some("capacity")
        } else {
            None
        };
        let e = self.entries.get_mut(&id)?;
        if let Some(reason) = reason {
            e.protection.as_mut()?.saved = None;
            return Some(BoundaryWork::Reply(
                id,
                e.publish_boundary(json!({"saved":false,"reason":reason})),
            ));
        }
        let capture = BoundaryCapture {
            plan,
            id,
            sequence: e.next_input,
            partial: e.protection.as_ref()?.pending.clone()?,
            bytes,
        };
        e.in_step = true;
        let overlap = self.begin_staging();
        let r = self.residents.get_mut(&plan)?;
        r.staging_peak = overlap;
        r.workspace = peak;
        r.busy = Some(capture.id.clone());
        Some(BoundaryWork::Capture(capture))
    }

    pub fn finish_boundary_capture(
        &mut self,
        capture: BoundaryCapture,
        result: Result<SavedBoundary, String>,
    ) -> Option<(String, Value)> {
        let r = self.residents.get_mut(&capture.plan)?;
        r.busy = None;
        r.staging_peak = 0;
        let e = self.entries.get_mut(&capture.id)?;
        e.in_step = false;
        let cancelled = e.cancelled || e.remaining_ms(Instant::now()) == Some(0.);
        let protection = e.protection.as_mut()?;
        protection.saved = None;
        if cancelled {
            protection.pending = None;
            e.cancelled = true;
            return None;
        }
        drop(capture.partial);
        let receipt = match result {
            Ok(saved) => {
                let bytes = saved.image.bytes();
                let host = bytes
                    .saturating_add(saved.partial.len() as u64)
                    .div_ceil(MIB);
                protection.saved = Some(parking::Parked {
                    plan: capture.plan,
                    checkpoint: saved.image,
                    boundary: Some(SavedPosition {
                        sequence: capture.sequence,
                        partial: saved.partial,
                        codec: json!({"snapshot_protocol":r.load_report["snapshot_protocol"],"snapshot_group":r.load_report["snapshot_group"]}),
                    }),
                    charge: [("cpu:0".into(), host)].into(),
                    saved_at: Instant::now(),
                    retried: true,
                    cache_debt: r.cache_debt.clone(),
                });
                json!({"saved":true,"bytes":bytes})
            }
            Err(reason) => json!({"saved":false,"reason":reason}),
        };
        Some((capture.id, e.publish_boundary(receipt)))
    }
}
