use dispatch::queue::{BoundaryCapture, BoundaryWork, SavedBoundary};
use edge::probe;
mod relocation;
use anyhow::{anyhow, bail, ensure, Context, Result};
use contracts::{Catalog, InputChunk, Request};
use dispatch::{
    policy::{Interactive, Policy, RoundRobin},
    queue::{Action, Dispatcher},
};
use edge::journal::{Journal, Level};
use edge::worker::{Instance, Outcome};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, BufReader, Write},
    os::unix::net::UnixListener,
    path::{Path, PathBuf},
    sync::{
        mpsc::{self, Receiver, Sender},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

type Reply = Sender<Value>;
struct Startup {
    elapsed_ms: f64,
    load: Value,
    demand_warmup: Option<Value>,
}
enum Event {
    Models(Reply),
    StartModel(String, Reply),
    Profiled(usize, contracts::Plan, edge::profile::Report),
    TierMeasured(usize, String, Result<contracts::TierObservation, String>),
    Instances(Reply),
    Resources(Reply),
    Observability(Reply),
    Relocate(relocation::Move),
    Moved(relocation::Finished),
    Submit(Request, Reply, bool),
    Append(String, InputChunk, Reply),
    Cancel(String, Reply),
    Prepared(usize, Result<(), String>, f64),
    Captured(BoundaryCapture, Result<SavedBoundary, String>),
    Done(Action, Outcome, f64, Option<Startup>, Option<f64>),
    Drain,
    Headroom(Instant, contracts::Memory),
    QueueHealth(
        String,
        Result<BTreeMap<String, contracts::QueueHealth>, String>,
    ),
    DeviceRetired(usize, String, f64),
    LaunchDenied(usize, edge::profile::LaunchDenied, f64),
    ProviderHeadroom(String, Instant, Result<contracts::Memory, String>),
}
fn request(text: String, tx: &Sender<Event>, reply: Reply) -> Result<()> {
    let mut v: Value = serde_json::from_str(&text)?;
    drop(text);
    let event = if v["models"] == true {
        Event::Models(reply)
    } else if let Some(id) = v["start_model"].as_str() {
        Event::StartModel(id.into(), reply)
    } else if v["instances"] == true {
        Event::Instances(reply)
    } else if v["observability"] == true {
        Event::Observability(reply)
    } else if v["resources"] == true {
        Event::Resources(reply)
    } else if let Some(id) = v["relocate"].as_str() {
        Event::Relocate(relocation::Move {
            id: id.into(),
            target: v["target"].as_str().context("missing target plan")?.into(),
            staging_mib: v["staging_mib"].as_u64().context("missing staging_mib")?,
            reply: Some(reply),
        })
    } else if let Some(id) = v.get("cancel").and_then(Value::as_str) {
        Event::Cancel(id.into(), reply)
    } else if let Some(id) = v["append_input"].as_str() {
        Event::Append(id.into(), serde_json::from_value(v["chunk"].take())?, reply)
    } else {
        if let Some(job) = v.get_mut("submit") {
            Event::Submit(serde_json::from_value(job.take())?, reply, true)
        } else {
            Event::Submit(serde_json::from_value(v)?, reply, false)
        }
    };
    tx.send(event).map_err(|_| anyhow!("dispatcher stopped"))
}
enum ActorCommand {
    Capture(BoundaryCapture),
    Run(Action, Option<dispatch::queue::StepBudget>, Option<String>),
    Retire(String),
}
struct Actor {
    commands: Sender<ActorCommand>,
    slot: Arc<Mutex<Option<Instance>>>,
}
fn actor(
    index: usize,
    need: contracts::Memory,
    profiling: bool,
    cat: Arc<Catalog>,
    root: PathBuf,
    events: Sender<Event>,
    journal: Journal,
) -> Actor {
    let (tx, rx) = mpsc::channel::<ActorCommand>();
    let slot = Arc::new(Mutex::new(None::<Instance>));
    let worker = slot.clone();
    thread::spawn(move || {
        for command in rx {
            let mut instance = worker.lock().unwrap();
            let start = Instant::now();
            let (a, budget, tier_id) = match command {
                ActorCommand::Run(a, budget, tier_id) => (a, budget, tier_id),
                ActorCommand::Capture(task) => {
                    let result = instance
                        .as_mut()
                        .context("missing checkpoint worker")
                        .and_then(|worker| worker.capture_service_boundary(&task));
                    match result {
                        Ok(saved) => {
                            let _ = events.send(Event::Captured(task, saved));
                        }
                        Err(error) => {
                            drop(instance.take());
                            let _ = events.send(Event::DeviceRetired(
                                index,
                                format!("{error:#}"),
                                start.elapsed().as_secs_f64() * 1000.,
                            ));
                            break;
                        }
                    }
                    continue;
                }
                ActorCommand::Retire(reason) => {
                    drop(instance.take());
                    let _ = events.send(Event::DeviceRetired(
                        index,
                        reason,
                        start.elapsed().as_secs_f64() * 1000.,
                    ));
                    break;
                }
            };
            if profiling {
                let result = edge::profile::calibrate(
                    &cat,
                    &cat.plans[index],
                    &root,
                    journal.clone(),
                    Some(&need),
                );
                let event = match result {
                    Ok(report) => Event::Profiled(
                        index,
                        edge::profile::apply(&cat.plans[index], &report),
                        report,
                    ),
                    Err(error) if error.is::<edge::profile::LaunchDenied>() => Event::LaunchDenied(
                        index,
                        error.downcast().unwrap(),
                        start.elapsed().as_secs_f64() * 1000.,
                    ),
                    Err(error) => Event::DeviceRetired(
                        index,
                        format!("GPU profiling failed: {error:#}"),
                        start.elapsed().as_secs_f64() * 1000.,
                    ),
                };
                let _ = events.send(event);
                break;
            }
            let mut loaded = None;
            let result: Result<Outcome> = (|| {
                if instance.is_none() {
                    let p = &cat.plans[index];
                    let _grant = edge::profile::launch_grant(&cat, p, &need, &root)?;
                    let worker = Instance::load_prepared(
                        &cat.plugins[&p.plugin],
                        p,
                        &root,
                        journal.clone(),
                    )?;
                    loaded = Some(Startup {
                        elapsed_ms: start.elapsed().as_secs_f64() * 1000.,
                        load: worker.load_report().clone(),
                        // A scheduled prewarm delivers its own receipt via Outcome::Ready.
                        demand_warmup: (!matches!(a, Action::Prewarm { .. })
                            && !worker.warmup_report().is_null())
                        .then(|| worker.warmup_report().clone()),
                    });
                    *instance = Some(worker);
                }
                let instance = instance.as_mut().context("missing instance")?;
                if let Some(id) = tier_id {
                    let plan = &cat.plans[index];
                    let tier = plan
                        .execution_tiers
                        .iter()
                        .find(|t| t.id == id)
                        .context("missing execution tier")?;
                    let (out, observed) =
                        edge::profile::measure_dispatch(instance, plan, tier, &a, budget)?;
                    if let Some(sample) = observed {
                        let _ = events.send(Event::TierMeasured(index, id, sample));
                    }
                    Ok(out)
                } else {
                    instance.process_with_budget(&a, budget)
                }
            })();
            if let Err(error) = &result {
                if let Some(denial) = error.downcast_ref::<edge::profile::LaunchDenied>() {
                    let _ = events.send(Event::LaunchDenied(
                        index,
                        denial.clone(),
                        start.elapsed().as_secs_f64() * 1000.,
                    ));
                    break;
                }
            }
            let stop = matches!(a, Action::Unload { .. })
                || matches!(result, Ok(Outcome::Parked(_)))
                || result.is_err();
            let retirement_ms = stop.then(|| {
                let retiring = Instant::now();
                drop(instance.take());
                retiring.elapsed().as_secs_f64() * 1000.
            });
            let out = result.unwrap_or_else(|e: anyhow::Error| Outcome::Lost(format!("{e:#}")));
            if events
                .send(Event::Done(
                    a,
                    out,
                    start.elapsed().as_secs_f64() * 1000.0,
                    loaded,
                    retirement_ms,
                ))
                .is_err()
                || stop
            {
                break;
            }
        }
    });
    Actor { commands: tx, slot }
}

fn deliver(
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
fn reap_idle_workers(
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
        let Ok(mut slot) = actor.slot.try_lock() else {
            continue;
        };
        let Some(instance) = slot.as_mut() else {
            continue;
        };
        let start = Instant::now();
        if let Ok(Some(status)) = instance.try_wait() {
            drop(slot.take());
            exits.push((index, status, start.elapsed().as_secs_f64() * 1000.));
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

fn event(
    e: Event,
    core: &mut Dispatcher,
    clients: &mut BTreeMap<String, Reply>,
    actors: &mut BTreeMap<usize, Actor>,
    pending: &mut BTreeMap<String, relocation::Move>,
    draining: &mut bool,
    journal: &Journal,
) {
    match e {
        Event::QueueHealth(owner, sample) => core.observe_queues(&owner, sample),
        Event::DeviceRetired(index, reason, ms) => {
            retire(journal, core, clients, actors, index, reason, ms)
        }
        Event::LaunchDenied(index, denial, ms) => {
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
        Event::Headroom(start, m) => core.observe_headroom(start, m),
        Event::ProviderHeadroom(provider, start, sample) => {
            core.observe_provider(&provider, start, sample)
        }
        Event::Observability(reply) => {
            let _ = reply.send(journal.status());
        }
        Event::Resources(reply) => {
            let _ = reply.send(core.resources());
        }
        Event::Models(reply) => {
            let mut models = BTreeMap::<_, std::collections::BTreeSet<_>>::new();
            let mut revisions = BTreeMap::<_, std::collections::BTreeSet<_>>::new();
            let mut plans = BTreeMap::new();
            for plan in core
                .catalog
                .plans
                .iter()
                .filter(|p| p.compatible(&core.catalog))
            {
                let mut description = json!({
                    "model":plan.model, "revision":plan.revision(), "profile":plan.profile,
                    "tasks":plan.tasks, "compute":plan.compute, "input_equals":plan.input_equals
                });
                if !plan.input_workspace.is_empty() {
                    description["input_workspace"] = json!(plan.input_workspace);
                }
                if !plan.input_max_items.is_empty() {
                    description["input_max_items"] = json!(plan.input_max_items);
                }
                if !plan.input_optional.is_empty() {
                    description["input_optional"] = json!(plan.input_optional);
                }
                plans.insert(&plan.id, description);
                models.entry(&plan.model).or_default().extend(&plan.tasks);
                if let Some(revision) = plan.revision() {
                    revisions.entry(&plan.model).or_default().insert(revision);
                }
            }
            let _ = reply.send(json!({"models":models,"revisions":revisions,"plans":plans}));
        }
        Event::StartModel(id, reply) => {
            let result = core
                .start_model(&id)
                .unwrap_or_else(|e| json!({"error":e.to_string()}));
            let _ = reply.send(result);
        }
        Event::Profiled(i, p, report) => {
            actors.remove(&i);
            core.profiled(i, p, report.receipt());
            for (id, cause) in core.take_unroutable_after_loss(i) {
                deliver(journal, clients, &id, json!({"error":cause}));
            }
        }
        Event::TierMeasured(i, id, sample) => core.observe_tier(i, &id, sample),
        Event::Instances(reply) => {
            let _ = reply.send(core.instances());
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
        }
        Event::Captured(task, saved) => {
            if let Some((id, response)) = core.finish_boundary_capture(task, saved) {
                deliver(journal, clients, &id, response);
            }
        }
        Event::Drain => *draining = true,
        Event::Submit(job, reply, acknowledge) => {
            let id = job.id.clone();
            match core.add(job) {
                Ok(()) => {
                    journal.record(Level::Info, "request_accepted", || json!({"request_id":id}));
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
        Event::Append(id, chunk, reply) => match core.append_input(&id, chunk) {
            Ok(()) => {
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
        },
        Event::Cancel(id, reply) => {
            let answer = match core.cancel(&id) {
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
        Event::Done(a, out, ms, loaded, retirement_ms) => {
            if let Some(startup) = loaded {
                core.loaded(a.plan(), startup.elapsed_ms, startup.load);
                if let Some(receipt) = startup.demand_warmup {
                    core.record_warmup(a.plan(), receipt);
                }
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
                        deliver(journal, clients, &id, v);
                    }
                }
                Outcome::Batch(items) => {
                    for (id, v) in core.finish_worker_batch(&a, items, ms, None) {
                        deliver(journal, clients, &id, v);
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
                    if settled.is_none() {
                        core.keep_stream_input(a);
                    }
                    if let Some((id, v)) = settled {
                        deliver(journal, clients, &id, v);
                    }
                }
            }
        }
    }
}
fn drive(
    catalog_path: &Path,
    rx: Receiver<Event>,
    tx: Sender<Event>,
    policy: Box<dyn Policy>,
) -> Result<()> {
    let path = catalog_path.canonicalize()?;
    let root = path.parent().context("catalog parent")?.to_owned();
    let content = fs::read(&path)?;
    let cat: Arc<Catalog> = Arc::new(serde_json::from_slice(&content)?);
    let mut accounting: Catalog = serde_json::from_slice(&content)?;
    let mut receipts = Vec::new();
    for (i, (p, raw)) in accounting.plans.iter_mut().zip(&cat.plans).enumerate() {
        if raw.memory_profile.is_some() {
            *p = match edge::profile::cached(&cat, raw, &root) {
                Ok(Some(report)) => {
                    receipts.push((i, report.receipt()));
                    edge::profile::apply(raw, &report)
                }
                Ok(None) => edge::profile::bootstrap(raw)?,
                Err(error) => {
                    receipts.push((
                        i,
                        json!({"source":"unavailable","error":format!("{error:#}")}),
                    ));
                    edge::profile::bootstrap(raw)?
                }
            };
        }
    }
    let mut core = Dispatcher::new(accounting, policy)?;
    for (i, report) in receipts {
        core.record_memory_profile(i, report);
    }
    let probes = cat
        .plans
        .iter()
        .map(|p| edge::ReleaseProbe::new(p, &root))
        .collect::<Result<Vec<_>>>()?;
    let (mut actors, mut clients) = (BTreeMap::new(), BTreeMap::new());
    let mut pending = BTreeMap::new();
    let mut drain = false;
    let journal = Journal::from_env();
    let mut memory_samplers = Vec::new();
    if cat.live_probe {
        core.begin_memory_probes()?;
        core.begin_compute_probes();
        for owner in cat.compute_probes.keys() {
            let (owner, catalog, root, events) =
                (owner.clone(), cat.clone(), root.clone(), tx.clone());
            thread::spawn(move || loop {
                let command = &catalog.compute_probes[&owner].command;
                let sample =
                    probe::provider_sample(command, "compute", &root).map_err(|e| format!("{e:#}"));
                if events
                    .send(Event::QueueHealth(owner.clone(), sample))
                    .is_err()
                {
                    break;
                }
                thread::sleep(Duration::from_secs(1));
            });
        }
        for (provider, descriptor) in cat.memory_probes.iter().flat_map(|probes| probes.iter()) {
            let (owner, catalog, root, events) =
                (provider.clone(), cat.clone(), root.clone(), tx.clone());
            let sampler = probe::MemorySampler::start(move |started| {
                let command = &catalog.memory_probes.as_ref().unwrap()[&owner].command;
                let sample =
                    probe::provider_sample(command, "memory", &root).map_err(|e| format!("{e:#}"));
                events
                    .send(Event::ProviderHeadroom(owner.clone(), started, sample))
                    .is_ok()
            });
            memory_samplers.push((descriptor.domains.clone(), sampler));
        }
    }
    if cat.live_probe && cat.memory_probes.is_none() {
        if !cat.prewarm.is_empty() {
            core.observe_headroom(Instant::now(), probe::available(&cat.devices));
        }
        let events = tx.clone();
        let devices = cat.devices.clone();
        let sampler = probe::MemorySampler::start(move |started| {
            events
                .send(Event::Headroom(started, probe::available(&devices)))
                .is_ok()
        });
        memory_samplers.push((cat.devices.keys().cloned().collect(), sampler));
    }
    let probe_interval = Duration::from_millis(250);
    let mut last_probe = Instant::now();
    loop {
        let idle = core.idle();
        let first = if idle && actors.is_empty() {
            Some(rx.recv()?)
        } else {
            let poll = if idle {
                probe_interval.saturating_sub(last_probe.elapsed())
            } else {
                Duration::from_millis(25)
            };
            let wait = core.next_deadline_in().map_or(poll, |left| left.min(poll));
            match rx.recv_timeout(wait) {
                Ok(ev) => Some(ev),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(e) => return Err(e.into()),
            }
        };
        for ev in first.into_iter().chain(rx.try_iter()) {
            match &ev {
                Event::Submit(job, ..) => {
                    for (i, _) in cat
                        .plans
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| p.accepts(job) && p.compatible(&cat))
                    {
                        core.observe_release(i, probes[i].sample());
                    }
                }
                Event::Instances(_) | Event::Prepared(..) => {
                    for (i, probe) in probes.iter().enumerate() {
                        core.observe_release(i, probe.sample());
                    }
                }
                _ => (),
            }
            event(
                ev,
                &mut core,
                &mut clients,
                &mut actors,
                &mut pending,
                &mut drain,
                &journal,
            );
        }
        if last_probe.elapsed() >= probe_interval {
            reap_idle_workers(&journal, &mut core, &mut clients, &mut actors);
            for i in core.waiting_release_alternatives() {
                core.observe_release(i, probes[i].sample());
            }
            last_probe = Instant::now();
        }
        if drain {
            core.close_input_on_eof();
        }
        for (id, result) in core.expire_replies() {
            deliver(&journal, &mut clients, &id, result);
        }
        for id in core.drop_cancelled_checkpoints() {
            deliver(
                &journal,
                &mut clients,
                &id,
                json!({"error":"cancelled","error_kind":"cancelled"}),
            );
        }
        for (index, reason) in core.begin_device_retirements() {
            actors[&index].commands.send(ActorCommand::Retire(reason))?;
        }
        while let Some(work) = core.next_boundary_work() {
            match work {
                BoundaryWork::Capture(task) => {
                    actors[&task.plan]
                        .commands
                        .send(ActorCommand::Capture(task))
                        .map_err(|_| anyhow!("checkpoint actor stopped"))?;
                }
                BoundaryWork::Reply(id, response) => deliver(&journal, &mut clients, &id, response),
            }
        }
        relocation::dispatch(&mut pending, &mut core, &actors, &tx);
        while let Some(a) = core.next_action() {
            if let Action::Prepare { plan } = a {
                let (catalog, root, events) = (cat.clone(), root.clone(), tx.clone());
                thread::spawn(move || {
                    let start = Instant::now();
                    let result = edge::prepare_release(&catalog.plans[plan], &root)
                        .map_err(|e| format!("{e:#}"));
                    let _ = events.send(Event::Prepared(
                        plan,
                        result,
                        start.elapsed().as_secs_f64() * 1000.,
                    ));
                });
                continue;
            }
            if let Action::Consolidate(m) = a {
                let request = relocation::Move {
                    id: m.id,
                    target: cat.plans[m.target].id.clone(),
                    staging_mib: m.staging_mib,
                    reply: None,
                };
                relocation::start_move(request, m.source, m.target, &actors, &tx);
                continue;
            }
            let a = core.coalesce(a);
            let budget = core.step_budget(&a);
            let tier = core.pending_tier(&a);
            actors
                .entry(a.plan())
                .or_insert_with(|| {
                    actor(
                        a.plan(),
                        core.launch_need(a.plan()),
                        core.catalog.plans[a.plan()].memory_profile.is_some(),
                        cat.clone(),
                        root.clone(),
                        tx.clone(),
                        journal.clone(),
                    )
                })
                .commands
                .send(ActorCommand::Run(a, budget, tier))
                .map_err(|_| anyhow!("instance actor stopped"))?;
        }
        if journal.enabled() {
            for risk in core.take_deadline_risks() {
                journal.record(Level::Info, "deadline_at_risk", || risk);
            }
        }
        let refreshes = core.take_memory_refreshes();
        if !refreshes.is_empty() {
            for (domains, sampler) in &mut memory_samplers {
                if let Some(receipt) = domains
                    .iter()
                    .filter_map(|domain| refreshes.get(domain))
                    .max()
                {
                    sampler.refresh_after(*receipt);
                }
            }
        }
        if drain && core.idle() {
            journal.flush();
            return Ok(());
        }
    }
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    ensure!(
        args.len() >= 3,
        "edge run CATALOG | edge serve CATALOG SOCKET"
    );
    if args[1] == "start" {
        let client = edge::Client(PathBuf::from(&args[2]));
        let plan = args.get(3).context("edge start SOCKET PLAN")?;
        client.start_model(plan)?;
        loop {
            let state = client.instances()?["instances"][plan].clone();
            match state["state"].as_str() {
                Some("ready" | "busy") => {
                    println!("{state}");
                    return Ok(());
                }
                Some("unloaded" | "backoff") => bail!("model start did not complete: {state}"),
                _ => thread::sleep(Duration::from_millis(50)),
            }
        }
    }
    let (tx, rx) = mpsc::channel();
    let events = tx.clone();
    let policy: Box<dyn Policy> = match env::var("EDGE_POLICY").as_deref() {
        Ok("round-robin") => Box::new(RoundRobin),
        Ok("interactive") | Err(_) => Box::new(Interactive),
        Ok(v) => bail!("unknown policy {v}"),
    };
    let mut printer = None;
    match args[1].as_str() {
        "run" => {
            let (reply, answers) = mpsc::channel::<Value>();
            printer = Some(thread::spawn(move || {
                for v in answers {
                    println!("{v}");
                }
            }));
            thread::spawn(move || {
                for line in io::stdin().lock().lines().map_while(Result::ok) {
                    if let Err(e) = request(line, &events, reply.clone()) {
                        let _ = reply.send(json!({"error":e.to_string()}));
                    }
                }
                let _ = events.send(Event::Drain);
            });
        }
        "serve" => {
            let listener = UnixListener::bind(args.get(3).context("missing Unix socket path")?)?;
            thread::spawn(move || {
                for conn in listener.incoming().flatten() {
                    let events = events.clone();
                    thread::spawn(move || -> Result<()> {
                        let mut conn = conn;
                        let mut line = String::new();
                        BufReader::new(&conn).read_line(&mut line)?;
                        let (reply, answer) = mpsc::channel();
                        let out = match request(line, &events, reply) {
                            Ok(()) => answer.recv()?,
                            Err(e) => json!({"error":e.to_string()}),
                        };
                        if out["accepted"] == true {
                            // The submitter can cancel its own admitted request before inference ends.
                            writeln!(conn, "{out}")?;
                            writeln!(conn, "{}", answer.recv()?)?;
                        } else {
                            writeln!(conn, "{out}")?;
                        }
                        Ok(())
                    });
                }
            });
        }
        _ => bail!("expected run or serve"),
    }
    drive(Path::new(&args[2]), rx, tx, policy)?;
    if let Some(h) = printer {
        h.join().map_err(|_| anyhow!("stdout thread stopped"))?;
    }
    Ok(())
}
