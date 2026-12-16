//! Executes commands for one plan and reports their outcomes to the service.
use super::{host_cpu::HostCpu, yield_hint::YieldHint, Event, Startup};
use crate::{
    journal::Journal,
    worker::{Instance, Outcome},
};
use anyhow::{Context, Result};
use contracts::Catalog;
use dispatch::queue::{Action, BoundaryCapture};
use std::{
    path::PathBuf,
    sync::{
        mpsc::{self, Sender},
        Arc, Mutex, OnceLock,
    },
    thread,
    time::Instant,
};

pub(super) enum ActorCommand {
    Capture(BoundaryCapture),
    Run(Action, Option<dispatch::queue::StepBudget>, Option<String>),
    Retire(String),
}
/// One allocation per actor lifetime, including the interval before LOAD.
/// A weak reference prevents address reuse without retaining the worker or its grant.
#[derive(Clone)]
pub(super) struct Owner {
    pub(super) plan: usize,
    slot: std::sync::Weak<Mutex<Option<Instance>>>,
}

impl Owner {
    pub(super) fn new(plan: usize, slot: &Arc<Mutex<Option<Instance>>>) -> Self {
        Self {
            plan,
            slot: Arc::downgrade(slot),
        }
    }

    pub(super) fn current(&self, actors: &std::collections::BTreeMap<usize, Actor>) -> bool {
        actors
            .get(&self.plan)
            .is_some_and(|actor| self.slot.as_ptr() == Arc::as_ptr(&actor.slot))
    }
}

pub(super) struct Actor {
    pub(super) yield_hint: Option<YieldHint>,
    pub(super) host_cpu: Arc<OnceLock<HostCpu>>,
    /// Progress of the program build the instance's launch started, set once it loads.
    pub(super) program_build: Arc<OnceLock<device_api::BuildProgress>>,
    pub(super) commands: Sender<ActorCommand>,
    thread: thread::JoinHandle<()>,
    pub(super) slot: Arc<Mutex<Option<Instance>>>,
}
impl Actor {
    /// Disconnect the command queue and release the service reference to the worker.
    pub(super) fn close(self) -> thread::JoinHandle<()> {
        self.thread
    }

    pub(super) fn reap_if_exited(&self) -> Option<(std::process::ExitStatus, f64)> {
        let mut slot = self.slot.try_lock().ok()?;
        let start = Instant::now();
        let status = slot.as_mut()?.try_wait().ok()??;
        drop(slot.take());
        Some((status, start.elapsed().as_secs_f64() * 1000.))
    }

    pub(super) fn spawn(
        index: usize,
        need: contracts::Memory,
        plan: contracts::Plan,
        cat: Arc<Catalog>,
        root: PathBuf,
        events: Sender<Event>,
        journal: Journal,
    ) -> Actor {
        let (tx, rx) = mpsc::channel::<ActorCommand>();
        let slot = Arc::new(Mutex::new(None::<Instance>));
        let host_cpu = Arc::new(OnceLock::new());
        let counters = host_cpu.clone();
        let program_build = Arc::new(OnceLock::new());
        let build_progress = program_build.clone();
        let worker = slot.clone();
        let owner = Owner::new(index, &slot);
        let mut plugin = cat.plugins[&plan.plugin].clone();
        let yield_hint = YieldHint::attach(&mut plugin).unwrap_or_else(|err| {
            journal.record(
                crate::journal::Level::Info,
                "yield_hint_unavailable",
                || serde_json::json!({"plan": plan.id, "error": err.to_string()}),
            );
            None
        });
        let thread = thread::spawn(move || {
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
                                let _ = events.send(Event::Captured(owner.clone(), task, saved));
                            }
                            Err(error) => {
                                drop(instance.take());
                                let _ = events.send(Event::DeviceRetired(
                                    owner.clone(),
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
                            owner.clone(),
                            reason,
                            start.elapsed().as_secs_f64() * 1000.,
                        ));
                        break;
                    }
                };
                if plan.needs_memory_profile() {
                    let result = crate::profile::calibrate(
                        &cat,
                        &cat.plans[index],
                        &root,
                        journal.clone(),
                        Some(&need),
                    );
                    let event = match result {
                        Ok(report) => Event::Profiled(
                            owner.clone(),
                            Box::new(crate::profile::apply(&cat.plans[index], &report)),
                            Box::new(report),
                        ),
                        Err(error) if error.is::<crate::launch::LaunchDenied>() => {
                            Event::LaunchDenied(
                                owner.clone(),
                                error.downcast().unwrap(),
                                start.elapsed().as_secs_f64() * 1000.,
                            )
                        }
                        Err(error) => Event::DeviceRetired(
                            owner.clone(),
                            format!("GPU profiling failed: {error:#}"),
                            start.elapsed().as_secs_f64() * 1000.,
                        ),
                    };
                    let _ = events.send(event);
                    break;
                }
                let result: Result<Outcome> = (|| {
                    if instance.is_none() {
                        let worker = Instance::load_admitted(
                            &cat,
                            &plugin,
                            &plan,
                            &need,
                            &root,
                            journal.clone(),
                        )?;
                        let startup = Startup {
                            terminal_opens: worker.uses_terminal_forward(),
                            elapsed_ms: start.elapsed().as_secs_f64() * 1000.,
                            load: worker.load_report().clone(),
                            // A scheduled prewarm delivers its own receipt via Outcome::Ready.
                            demand_warmup: (!matches!(a, Action::Prewarm { .. })
                                && !worker.warmup_report().is_null())
                            .then(|| worker.warmup_report().clone()),
                            providers: worker.activation().ok().flatten().and_then(|activation| {
                                let order = plan.provider_order(&cat).ok()?;
                                Some(super::providers::Admission { activation, order })
                            }),
                        };
                        if let Some(handle) = HostCpu::open(worker.worker_pid()) {
                            let _ = counters.set(handle);
                        }
                        if let Some(progress) = worker.program_build_progress() {
                            let _ = build_progress.set(progress);
                        }
                        *instance = Some(worker);
                        events
                            .send(Event::Loaded(owner.clone(), startup))
                            .map_err(|_| anyhow::anyhow!("service stopped during model load"))?;
                    }
                    let instance = instance.as_mut().context("missing instance")?;
                    if let Some(id) = tier_id {
                        let tier = plan
                            .execution_tiers
                            .iter()
                            .find(|t| t.id == id)
                            .context("missing execution tier")?;
                        let (out, observed) =
                            crate::profile::measure_dispatch(instance, &plan, tier, &a, budget)?;
                        if let Some(sample) = observed {
                            let _ = events.send(Event::TierMeasured(owner.clone(), id, sample));
                        }
                        Ok(out)
                    } else {
                        instance.process_with_budget(&a, budget)
                    }
                })();
                if let Err(error) = &result {
                    if let Some(denial) = error.downcast_ref::<crate::launch::LaunchDenied>() {
                        let _ = events.send(Event::LaunchDenied(
                            owner.clone(),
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
                        owner.clone(),
                        a,
                        out,
                        start.elapsed().as_secs_f64() * 1000.0,
                        retirement_ms,
                    ))
                    .is_err()
                    || stop
                {
                    break;
                }
            }
        });
        Actor {
            commands: tx,
            thread,
            yield_hint,
            slot,
            host_cpu,
            program_build,
        }
    }
}
