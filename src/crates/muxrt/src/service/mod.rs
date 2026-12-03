//! Shared-service orchestration. The SDK uses the instance runtime directly.
mod actor;
mod events;
mod host_cpu;
mod relocation;
#[cfg(test)]
mod tests;
mod transport;
mod yield_hint;

use actor::{Actor, ActorCommand};
use anyhow::{anyhow, Context, Result};
use contracts::{Catalog, InputChunk, Request};
use dispatch::{
    policy::Policy,
    queue::{Action, BoundaryCapture, BoundaryWork, Dispatcher, SavedBoundary},
};
use muxrt::{
    journal::{Journal, Level},
    probe,
    worker::Outcome,
};
use events::{deliver, event, reap_idle_workers};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

// Give scheduling and release processing a turn even while control clients keep sending events.
const EVENTS_PER_TURN: usize = 64;

type Reply = Sender<Value>;
struct Startup {
    elapsed_ms: f64,
    load: Value,
    demand_warmup: Option<Value>,
}
enum Event {
    Models(Reply),
    StartModel(String, Reply),
    StopModel(String, Reply),
    Profiled(usize, contracts::Plan, muxrt::profile::Report),
    TierMeasured(usize, String, Result<contracts::TierObservation, String>),
    Instances(Reply),
    Resources(Reply),
    Observability(Reply),
    Relocate(relocation::Move),
    Moved(relocation::Finished),
    Submit(Request, Reply, bool),
    Append(String, InputChunk, Option<std::num::NonZeroU64>, Reply),
    Cancel(String, Reply),
    Prepared(usize, Result<(), String>, f64),
    Captured(BoundaryCapture, Result<SavedBoundary, String>),
    Loaded(usize, Startup),
    Done(Action, Outcome, f64, Option<f64>),
    Drain,
    Headroom(Instant, contracts::Memory),
    QueueHealth(
        String,
        Result<BTreeMap<String, contracts::QueueHealth>, String>,
    ),
    DeviceRetired(usize, String, f64),
    LaunchDenied(usize, muxrt::launch::LaunchDenied, f64),
    ProviderHeadroom(String, Instant, Result<contracts::Memory, String>),
}

pub(super) fn run(catalog: &Path, socket: Option<&Path>, policy: Box<dyn Policy>) -> Result<()> {
    let (tx, rx) = mpsc::channel();
    let printer = transport::start(socket, tx.clone())?;
    drive(catalog, rx, tx, policy)?;
    if let Some(h) = printer {
        h.join().map_err(|_| anyhow!("stdout thread stopped"))?;
    }
    Ok(())
}

fn drive(
    catalog_path: &Path,
    rx: Receiver<Event>,
    tx: Sender<Event>,
    policy: Box<dyn Policy>,
) -> Result<()> {
    let path = catalog_path.canonicalize()?;
    let root = path.parent().context("catalog parent")?.to_owned();
    let cat = Arc::new(muxrt::load_catalog(&path)?);
    let mut accounting: Catalog = serde_json::from_value(serde_json::to_value(&*cat)?)?;
    let mut receipts = Vec::new();
    for (i, (p, raw)) in accounting.plans.iter_mut().zip(&cat.plans).enumerate() {
        if raw.memory_profile.is_some() {
            *p = match muxrt::profile::cached(&cat, raw, &root) {
                Ok(Some(report)) => {
                    receipts.push((i, report.receipt()));
                    muxrt::profile::apply(raw, &report)
                }
                Ok(None) => muxrt::profile::bootstrap(raw)?,
                Err(error) => {
                    receipts.push((
                        i,
                        json!({"source":"unavailable","error":format!("{error:#}")}),
                    ));
                    muxrt::profile::bootstrap(raw)?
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
        .map(|p| muxrt::ReleaseProbe::new(p, &root))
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
        for ev in first.into_iter().chain(rx.try_iter()).take(EVENTS_PER_TURN) {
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
                    let result = muxrt::prepare_release(&catalog.plans[plan], &root)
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
                hint.set(false);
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
        if drain && core.idle() {
            journal.flush();
            return Ok(());
        }
    }
}
