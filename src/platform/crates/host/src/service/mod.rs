//! Shared-service orchestration. The SDK uses the instance runtime directly.
mod actor;
mod events;
mod host_cpu;
mod model_directory;
mod priors;
mod providers;
mod relocation;
mod startup;
#[cfg(test)]
mod tests;
mod transport;
mod yield_hint;

use crate::{
    affinity,
    journal::{Journal, Level},
    probe,
    worker::Outcome,
};
use actor::{Actor, ActorCommand, Owner};
use anyhow::{anyhow, Result};
use contracts::{InputChunk, Request};
use dispatch::queue::{Action, BoundaryCapture, BoundaryWork, SavedBoundary};
use events::{deliver, event, reap_idle_workers};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::mpsc::{self, Receiver, Sender},
    thread,
    time::{Duration, Instant},
};

// Give scheduling and release processing a turn even while control clients keep sending events.
const EVENTS_PER_TURN: usize = 64;

type Reply = Sender<Value>;
struct Startup {
    terminal_opens: bool,
    elapsed_ms: f64,
    load: Value,
    demand_warmup: Option<Value>,
    /// The provider activations the worker serves; `None` when the process already exited.
    providers: Option<providers::Admission>,
}
enum Event {
    Models(Reply),
    StartModel(String, Reply),
    StopModel(String, Reply),
    // Boxed: every event crosses the actor channel at the size of the largest variant.
    Profiled(Owner, Box<contracts::Plan>, Box<crate::profile::Report>),
    TierMeasured(Owner, String, Result<contracts::TierObservation, String>),
    Instances(Reply),
    Resources(Reply),
    Observability(Reply),
    Relocate(relocation::Move),
    Moved(relocation::Finished),
    Submit(Request, Reply, bool),
    Group(Vec<Request>, Reply),
    Append(String, InputChunk, Option<std::num::NonZeroU64>, Reply),
    Cancel(String, Reply),
    Prepared(usize, Result<(), String>, f64),
    Captured(Owner, BoundaryCapture, Result<SavedBoundary, String>),
    Loaded(Owner, Startup),
    Done(Owner, Action, Outcome, f64, Option<f64>),
    Drain,
    Headroom(Instant, contracts::Memory),
    QueueHealth(
        String,
        Result<BTreeMap<String, contracts::QueueHealth>, String>,
    ),
    DeviceRetired(Owner, String, f64),
    LaunchDenied(Owner, crate::launch::LaunchDenied, f64),
    ProviderHeadroom(String, Instant, Result<contracts::Memory, String>),
}

impl Event {
    /// Check before provider admission, timing updates, delivery or any ledger mutation.
    fn current(&self, actors: &BTreeMap<usize, Actor>) -> bool {
        match self {
            Self::Profiled(owner, ..)
            | Self::TierMeasured(owner, ..)
            | Self::Loaded(owner, ..)
            | Self::DeviceRetired(owner, ..)
            | Self::LaunchDenied(owner, ..) => owner.current(actors),
            Self::Captured(owner, task, _) => owner.plan == task.plan && owner.current(actors),
            Self::Done(owner, action, ..) => owner.plan == action.plan() && owner.current(actors),
            Self::Moved(done) => done.owners.iter().all(|owner| owner.current(actors)),
            _ => true,
        }
    }
}

pub(super) fn run(
    catalog: &Path,
    socket: Option<&Path>,
    scheduler: Option<contracts::Scheduler>,
) -> Result<()> {
    let prepared = startup::prepare(catalog, scheduler)?;
    let _placement = affinity::enter_service(&prepared.catalog, socket.is_none())?;
    let (tx, rx) = mpsc::channel();
    let printer = transport::start(socket, tx.clone())?;
    drive(prepared, rx, tx)?;
    if let Some(h) = printer {
        h.join().map_err(|_| anyhow!("stdout thread stopped"))?;
    }
    Ok(())
}

fn drive(prepared: startup::PreparedService, rx: Receiver<Event>, tx: Sender<Event>) -> Result<()> {
    let startup::PreparedService {
        catalog: cat,
        root,
        dispatcher: mut core,
        mut probes,
        release_routes,
    } = prepared;
    let mut timing_cache = priors::Cache::start(&root, &mut core);
    let (mut actors, mut clients) = (BTreeMap::new(), BTreeMap::new());
    #[cfg(feature = "opening-replay")]
    let replay = std::env::var_os("MUXRT_REPLAY_OPENING").is_some_and(|v| v == "fill");
    let mut pending = BTreeMap::new();
    let mut providers = providers::Providers::default();
    let mut drain = false;
    let journal = Journal::from_env();
    let mut memory_samplers = Vec::new();
    if cat.live_probe {
        for owner in cat.compute_probes.keys() {
            let (owner, catalog, root, events) =
                (owner.clone(), cat.clone(), root.clone(), tx.clone());
            thread::spawn(move || loop {
                let command = &catalog.compute_probes[&owner].command;
                let sample = device_api::installed()
                    .iter()
                    .find(|provider| provider.id() == owner)
                    .and_then(|provider| provider.compute_health(command))
                    .unwrap_or_else(|| probe::provider_sample(command, "compute", &root))
                    .map_err(|e| format!("{e:#}"));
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
    let mut cold_routes = Vec::new();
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
            let poll = core.next_prewarm_in().map_or(poll, |left| left.min(poll));
            let wait = core.next_deadline_in().map_or(poll, |left| left.min(poll));
            match rx.recv_timeout(wait) {
                Ok(ev) => Some(ev),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(e) => return Err(e.into()),
            }
        };
        let mut consumed = 0;
        // A grouped stdin line is admitted before dispatch. Charge each
        // member against the per-turn budget without splitting the line.
        let mut incoming = first.into_iter().chain(rx.try_iter());
        while consumed < EVENTS_PER_TURN {
            let Some(mut ev) = incoming.next() else { break };
            consumed += match &ev {
                Event::Group(jobs, _) => jobs.len(),
                _ => 1,
            };
            if !ev.current(&actors) {
                if let Event::Moved(done) = ev {
                    if let Some(reply) = done.request.reply {
                        let _ = reply
                            .send(json!({"id":done.request.id,"error":"relocation owner retired"}));
                    }
                }
                continue;
            }
            if let Event::Loaded(Owner { plan: index, .. }, startup) = &mut ev {
                if let Some(admission) = startup.providers.take() {
                    if let Err(error) = providers.admit(*index, admission) {
                        journal.record(
                            Level::Debug,
                            "provider_admission_failed",
                            || json!({"plan":cat.plans[*index].id,"error":format!("{error:#}")}),
                        );
                    }
                }
            }
            match &ev {
                Event::Submit(..) | Event::Group(..) => {
                    let jobs = match &ev {
                        Event::Submit(job, ..) => std::slice::from_ref(job),
                        Event::Group(jobs, _) => jobs.as_slice(),
                        _ => unreachable!(),
                    };
                    for job in jobs {
                        let pinned;
                        let candidates = if let Some(id) = &job.plan {
                            pinned = core.plan_position(id);
                            pinned.as_slice()
                        } else {
                            release_routes.candidates(job)
                        };
                        cold_routes.extend(
                            candidates
                                .iter()
                                .copied()
                                .filter(|&i| core.needs_release_observation(i, job)),
                        );
                    }
                    probes.observe(cold_routes.drain(..), |i, state| {
                        core.observe_release(i, state)
                    });
                }
                Event::Instances(_) | Event::Prepared(..) => {
                    probes.observe(0..cat.plans.len(), |i, state| {
                        core.observe_release(i, state)
                    });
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
            probes.observe(core.waiting_release_alternatives(), |i, state| {
                core.observe_release(i, state)
            });
            last_probe = Instant::now();
        }
        // A worker the service stopped tracking took its providers with it.
        providers.reconcile(|plan| actors.contains_key(&plan));
        if drain {
            core.close_input_on_eof();
        }
        for (id, result) in core
            .expire_replies_with_yield(|i| events::request_yield(&mut actors, i))
            .into_iter()
            .chain(core.fixed_capacity_denials())
        {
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
        while let Some(a) = core.next_action_with_observer(|request, plan, observation| {
            journal.record(Level::Info, "timed_admission", || {
                json!({
                    "request_id": request, "plan": plan, "decision": observation
                })
            });
        }) {
            if let Action::Prepare { plan } = a {
                let (catalog, root, events) = (cat.clone(), root.clone(), tx.clone());
                thread::spawn(move || {
                    let start = Instant::now();
                    let result = crate::prepare_release(&catalog.plans[plan], &root)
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
            #[cfg(feature = "opening-replay")]
            let a = if replay {
                core.replay_opening(a)
            } else {
                core.coalesce(a)
            };
            #[cfg(not(feature = "opening-replay"))]
            let a = core.coalesce(a);
            let budget = core.step_budget(&a);
            let tier = core.pending_tier(&a);
            let actor = actors.entry(a.plan()).or_insert_with(|| {
                Actor::spawn(
                    a.plan(),
                    core.launch_need(a.plan()),
                    core.catalog.plans[a.plan()].for_worker().clone(),
                    cat.clone(),
                    root.clone(),
                    tx.clone(),
                    journal.clone(),
                )
            });
            if let Some(hint) = &mut actor.yield_hint {
                hint.begin(&a, &core.catalog.plans[a.plan()].open_batch);
                if hint.can_handoff() && core.queued_open_needs_yield(a.plan()) {
                    hint.set(true);
                }
            }
            actor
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
        if let Some(cache) = timing_cache.as_mut() {
            cache.flush(&core, drain && core.idle());
        }
        if drain && core.idle() {
            // Signal all workers before waiting so device teardown overlaps across plans.
            let threads: Vec<_> = actors.into_values().map(Actor::close).collect();
            let mut failed = false;
            for handle in threads {
                failed |= handle.join().is_err();
            }
            journal.flush();
            anyhow::ensure!(!failed, "instance actor panicked while draining");
            return Ok(());
        }
    }
}
