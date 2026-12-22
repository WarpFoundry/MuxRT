//! Applies service events to the scheduler and delivers results to waiting clients.
use super::{
    actor::{Actor, Owner},
    relocation, Event, Reply,
};
use crate::{
    journal::{Journal, Level},
    worker::Outcome,
};
use dispatch::queue::{Action, Dispatcher};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub(super) fn request_yield(actors: &mut BTreeMap<usize, Actor>, index: usize) {
    if let Some(hint) = actors
        .get_mut(&index)
        .and_then(|actor| actor.yield_hint.as_mut())
    {
        hint.set(true);
    }
}

fn notify_busy_workers(core: &Dispatcher, actors: &mut BTreeMap<usize, Actor>, id: &str) {
    if !actors.values().any(|actor| actor.yield_hint.is_some()) {
        return;
    }
    let targets = core.yield_targets_with_load_receipts(id, |i| {
        actors
            .get(&i)
            .and_then(|a| a.yield_hint.as_ref())
            .is_some_and(|hint| hint.can_handoff())
    });
    for index in targets {
        request_yield(actors, index);
    }
}

fn reconsider_fixed_handoffs(core: &Dispatcher, actors: &mut BTreeMap<usize, Actor>) {
    if actors.values().any(|actor| actor.yield_hint.is_some()) {
        for id in core.waiting_for_fixed_handoff() {
            notify_busy_workers(core, actors, id);
        }
    }
}

// A delta still owns a live session. Cancel on the dispatch thread while the
// reply channel is known to belong to this request. A queued cancel by ID
// could otherwise hit a new request reusing the same ID.
pub(super) fn deliver_step(
    journal: &Journal,
    core: &mut Dispatcher,
    clients: &mut BTreeMap<String, Reply>,
    actors: &mut BTreeMap<usize, Actor>,
    id: &str,
    mut response: Value,
) {
    if response.get("delta").is_none() {
        deliver(journal, clients, id, response);
        return;
    }
    if let Some(reply) = clients.get(id) {
        response["id"] = json!(id);
        if reply.send(response).is_err() {
            // A committed delta is bound. Let the normal cancellation receipt
            // retire the session and release the worker's state.
            if let Ok(queued) = core.cancel_with_yield(id, |i| request_yield(actors, i)) {
                journal.record(
                    Level::Info,
                    "stream_disconnected",
                    || json!({"request_id":id}),
                );
                if queued {
                    clients.remove(id);
                }
            }
        }
    }
}

pub(super) fn deliver(
    journal: &Journal,
    clients: &mut BTreeMap<String, Reply>,
    id: &str,
    mut response: Value,
) {
    let status = if response["await_input"] == true {
        "await_input"
    } else if response.get("next_sequence").is_some() {
        "input_rejected"
    } else if response.get("error").is_none() {
        "completed"
    } else {
        response["error_kind"].as_str().unwrap_or("failed")
    };
    let level = if matches!(
        status,
        "artifact_failure" | "worker_failure" | "model_output_error" | "failed" | "input_rejected"
    ) {
        Level::Error
    } else {
        Level::Info
    };
    journal.record(level, "request_result", || {
        let mut fields = json!({"request_id":id, "status":status});
        for key in ["elapsed_ms", "first_dispatch_ms", "work_ms", "overdue_ms"] {
            if let Some(time) = response[key].as_f64() {
                fields[key] = json!(time);
            }
        }
        if let Some(limit) = response["deadline_ms"].as_u64() {
            fields["deadline_ms"] = json!(limit);
            fields["release_state"] = response["release_state"].clone();
        }
        if let Some(plan) = response["plan"].as_str() {
            fields["plan"] = json!(plan);
        }
        fields
    });
    if let Some(reply) = clients.remove(id) {
        response["id"] = json!(id);
        let _ = reply.send(response);
    }
}

fn retire(
    journal: &Journal,
    core: &mut Dispatcher,
    clients: &mut BTreeMap<String, Reply>,
    actors: &mut BTreeMap<usize, Actor>,
    plan: usize,
    error: String,
    ms: f64,
) {
    actors.remove(&plan);
    journal.record(
        Level::Error,
        "instance_fault",
        || json!({"plan":core.catalog.plans[plan].id,"duration_ms":ms}),
    );
    let device_loss = core.device_invalidated(plan);
    for (id, response) in core.lost_replies(plan, &error, ms) {
        deliver(journal, clients, &id, response);
    }
    if device_loss {
        // Unbound requests still have their original queue position and deadline.
        return;
    }
    for (id, reason) in core.take_unroutable_after_loss(plan) {
        deliver(journal, clients, &id, json!({"error":reason}));
    }
}

// Only inspect acknowledged workers between commands. An executing command or migration
// settles its own result before a process exit can invalidate other sessions on the plan.
pub(super) fn reap_idle_workers(
    journal: &Journal,
    core: &mut Dispatcher,
    clients: &mut BTreeMap<String, Reply>,
    actors: &mut BTreeMap<usize, Actor>,
) {
    let mut exits = Vec::new();
    for (&index, actor) in actors.iter() {
        if !core.between_commands(index) {
            continue;
        }
        if let Some((status, elapsed_ms)) = actor.reap_if_exited() {
            exits.push((index, status, elapsed_ms));
        }
    }
    for (index, status, ms) in exits {
        retire(
            journal,
            core,
            clients,
            actors,
            index,
            format!("worker exited between commands ({status})"),
            ms,
        );
    }
}

pub(super) fn event(
    e: Event,
    core: &mut Dispatcher,
    clients: &mut BTreeMap<String, Reply>,
    actors: &mut BTreeMap<usize, Actor>,
    pending: &mut BTreeMap<String, relocation::Move>,
    draining: &mut bool,
    journal: &Journal,
) {
    match e {
        Event::QueueHealth(owner, sample) => {
            for t in core.observe_queues(&owner, sample) {
                let level = if t.state == "ready" {
                    Level::Info
                } else {
                    Level::Error
                };
                journal.record(level, "queue_probe", || {
                    json!({"provider":owner, "queue":t.queue, "state":t.state, "reason":t.reason})
                });
            }
        }
        Event::DeviceRetired(Owner { plan: index, .. }, reason, ms) => {
            retire(journal, core, clients, actors, index, reason, ms)
        }
        Event::LaunchDenied(Owner { plan: index, .. }, denial, ms) => {
            actors.remove(&index);
            let reason = denial.to_string();
            journal.record(Level::Info, "launch_capacity_denied", || {
                json!({
                    "plan":core.catalog.plans[index].id, "domain":denial.domain, "reason":reason,
                })
            });
            for (id, response) in core.launch_denied(index, &denial.domain, &reason, ms) {
                deliver(journal, clients, &id, response);
            }
        }
        Event::Headroom(start, m) => {
            core.observe_headroom(start, m);
            reconsider_fixed_handoffs(core, actors);
        }
        Event::ProviderHeadroom(provider, start, sample) => {
            core.observe_provider(&provider, start, sample);
            reconsider_fixed_handoffs(core, actors);
        }
        Event::Observability(reply) => {
            let _ = reply.send(journal.status());
        }
        Event::Resources(reply) => {
            let _ = reply.send(core.resources());
        }
        Event::Models(reply) => {
            let _ = reply.send(super::model_directory::snapshot(&core.catalog));
        }
        Event::StopModel(id, reply) => {
            let result = core
                .stop_model(&id)
                .unwrap_or_else(|e| json!({"error": e.to_string()}));
            let _ = reply.send(result);
        }
        Event::StartModel(id, reply) => {
            let result = core
                .start_model(&id)
                .unwrap_or_else(|e| json!({"error":e.to_string()}));
            let _ = reply.send(result);
        }
        Event::Profiled(Owner { plan: i, .. }, p, report) => {
            actors.remove(&i);
            core.profiled(i, *p, report.receipt());
            for (id, cause) in core.take_unroutable_after_loss(i) {
                deliver(journal, clients, &id, json!({"error":cause}));
            }
        }
        Event::TierMeasured(Owner { plan: i, .. }, id, sample) => core.observe_tier(i, &id, sample),
        Event::Instances(reply) => {
            let mut snapshot = core.instances();
            for (&i, actor) in actors.iter() {
                if let Some(cpu) = actor.host_cpu.get().and_then(|h| h.sample()) {
                    snapshot["instances"][&core.catalog.plans[i].id]["host_cpu"] = cpu;
                }
                if let Some(build) = actor.program_build.get() {
                    snapshot["instances"][&core.catalog.plans[i].id]["program_build"] =
                        build.to_json();
                }
            }
            let _ = reply.send(snapshot);
        }
        Event::Relocate(request) => {
            if pending.contains_key(&request.id) {
                if let Some(reply) = request.reply {
                    let _ = reply.send(json!({"id":request.id,"error":"transfer already pending"}));
                }
            } else {
                pending.insert(request.id.clone(), request);
            }
        }
        Event::Moved(done) => {
            let success = done.result.is_ok();
            let transfer = done.result.as_ref().unwrap_or(&Value::Null);
            journal.record(if success {Level::Info} else {Level::Error},"relocation_finished",
                || json!({"request_id":done.request.id,"target":done.request.target,"success":success,"duration_ms":done.ms,"serialized_bytes":transfer["serialized_bytes"]}));
            let id = done.request.id;
            core.finish_measured_relocation(
                &id,
                success,
                done.ms,
                &transfer["source_release"],
                &transfer["destination"],
                transfer["serialized_bytes"].as_u64(),
            );
            if let Some((plan, error)) = done.fault {
                retire(journal, core, clients, actors, plan, error, done.ms);
            }
            let answer = done
                .result
                .unwrap_or_else(|e| json!({"id":id,"error":e.to_string()}));
            if let Some(reply) = done.request.reply {
                let _ = reply.send(answer);
            }
        }
        Event::Prepared(plan, result, ms) => {
            let error = result.err();
            journal.record(if error.is_some() {Level::Error} else {Level::Info}, "artifacts_prepared", ||
                json!({"plan":core.catalog.plans[plan].id,"duration_ms":ms,"success":error.is_none()}));
            for id in core.finish_preparation(plan, error.as_deref(), ms) {
                deliver(
                    journal,
                    clients,
                    &id,
                    json!({"error":error,"error_kind":"artifact_failure","plan":core.catalog.plans[plan].id}),
                );
            }
            if error.is_none() && actors.values().any(|actor| actor.yield_hint.is_some()) {
                for id in core.waiting_for_prepared_plan(plan) {
                    notify_busy_workers(core, actors, id);
                }
            }
        }
        Event::Captured(_, task, saved) => {
            if let Some((id, response)) = core.finish_boundary_capture(task, saved) {
                deliver(journal, clients, &id, response);
            }
        }
        Event::Drain => *draining = true,
        Event::Group(jobs, reply) => {
            for job in jobs {
                event(
                    Event::Submit(job, reply.clone(), false),
                    core,
                    clients,
                    actors,
                    pending,
                    draining,
                    journal,
                );
            }
        }
        Event::Submit(job, reply, acknowledge) => {
            let id = job.id.clone();
            match core.add(job) {
                Ok(()) => {
                    journal.record(Level::Info, "request_accepted", || json!({"request_id":id}));
                    notify_busy_workers(core, actors, &id);
                    if acknowledge {
                        let _ = reply.send(json!({"id":id,"accepted":true}));
                    }
                    clients.insert(id, reply);
                }
                Err(e) => {
                    journal.record(
                        Level::Error,
                        "request_rejected",
                        || json!({"request_id":id}),
                    );
                    let _ = reply.send(json!({"id":id,"error":e.to_string()}));
                }
            }
        }
        Event::Append(id, chunk, target, reply) => {
            match core.append_input_with_target(&id, chunk, target) {
                Ok(()) => {
                    notify_busy_workers(core, actors, &id);
                    clients.insert(id, reply);
                }
                Err(e) => {
                    let mut response = e
                        .downcast_ref::<dispatch::queue::StreamDeadline>()
                        .map(|expiry| expiry.response.clone())
                        .unwrap_or_else(|| json!({"error":e.to_string()}));
                    if let Some(loss) = e.downcast_ref::<dispatch::queue::StreamLoss>() {
                        response = loss.response();
                        response["error"] = json!(e.to_string());
                    }
                    response["id"] = json!(id);
                    let _ = reply.send(response);
                }
            }
        }
        Event::Cancel(id, reply) => {
            let answer = match core.cancel_with_yield(&id, |i| request_yield(actors, i)) {
                Ok(queued) => {
                    if queued {
                        deliver(
                            journal,
                            clients,
                            &id,
                            json!({"error":"cancelled","error_kind":"cancelled"}),
                        );
                    }
                    json!({"id":id,"cancel_requested":true})
                }
                Err(e) => json!({"id":id,"error":e.to_string()}),
            };
            let _ = reply.send(answer);
        }
        Event::Loaded(Owner { plan: index, .. }, startup) => {
            core.loaded(index, startup.elapsed_ms, startup.load);
            if actors
                .get_mut(&index)
                .and_then(|a| a.yield_hint.as_mut())
                .is_some_and(|hint| hint.loaded(startup.terminal_opens))
            {
                for id in core.waiting_for_handoff() {
                    notify_busy_workers(core, actors, id);
                }
            }
            if let Some(receipt) = startup.demand_warmup {
                core.record_warmup(index, receipt);
            }
        }
        Event::Done(_, a, out, ms, retirement_ms) => {
            if let Some(at) = actors
                .get_mut(&a.plan())
                .and_then(|actor| actor.yield_hint.as_mut())
                .and_then(|hint| hint.take_publication())
            {
                core.observe_turn_yield(a.plan(), at);
            }
            if matches!(a, Action::Unload { .. }) {
                actors.remove(&a.plan());
            }
            match out {
                Outcome::RenewalDeclined => {
                    if let Some((id, answer)) = core.renewal_declined(&a) {
                        deliver(journal, clients, &id, answer);
                    }
                }
                Outcome::Parked(images) => {
                    actors.remove(&a.plan());
                    if let Action::Park(p) = a {
                        core.parked_with_retirement(&p, images, ms, retirement_ms);
                    }
                }
                Outcome::ParkRejected(error) => {
                    if let Action::Park(p) = a {
                        core.park_rejected(&p, &error);
                    }
                }
                Outcome::Restored(report) => {
                    if let Action::Restore(t) = a {
                        core.restored_with_report(&t, ms, &report);
                    }
                }
                Outcome::Ready(report) => core.ready(a.plan(), report),
                Outcome::ReportedBatch(items, report) => {
                    for (id, v) in core.finish_worker_batch(&a, items, ms, Some(&report)) {
                        deliver_step(journal, core, clients, actors, &id, v);
                    }
                }
                Outcome::Batch(items) => {
                    for (id, v) in core.finish_worker_batch(&a, items, ms, None) {
                        deliver_step(journal, core, clients, actors, &id, v);
                    }
                }
                Outcome::InputRejected(error) => {
                    if !core.retry_rejected_input(&a, ms) {
                        return;
                    }
                    if let Action::Input { id, chunk, .. } = a {
                        deliver(
                            journal,
                            clients,
                            &id,
                            json!({"error":error,"next_sequence":chunk.sequence}),
                        );
                    }
                }
                Outcome::Lost(error) => {
                    let plan = a.plan();
                    core.keep_stream_input(a);
                    retire(journal, core, clients, actors, plan, error, ms);
                }
                outcome => {
                    let settled = match outcome {
                        Outcome::Advanced(p) => core.complete(&a, p, ms),
                        Outcome::Rejected(error) => core.request_failed(&a, error, ms),
                        Outcome::OpenDeclined(error) => core.open_declined(&a, error, ms),
                        Outcome::SessionBusy { owner, reason } => {
                            core.open_busy(&a, owner, reason, ms)
                        }
                        _ => unreachable!(),
                    };
                    if settled
                        .as_ref()
                        .is_none_or(|(_, v)| v.get("delta").is_some())
                    {
                        core.keep_stream_input(a);
                    }
                    if let Some((id, v)) = settled {
                        deliver_step(journal, core, clients, actors, &id, v);
                    }
                }
            }
        }
    }
}
