use super::{
    actor::{Actor, Owner},
    Event, Reply,
};
use crate::worker::{Instance, Outcome};
use anyhow::{anyhow, Context, Result};
use dispatch::queue::{Action, Dispatcher};
use serde_json::{json, Value};
use std::{collections::BTreeMap, sync::mpsc::Sender, thread, time::Instant};

pub(super) struct Move {
    pub id: String,
    pub target: String,
    pub staging_mib: u64,
    pub reply: Option<Reply>,
}

pub(super) struct Finished {
    pub owners: [Owner; 2],
    pub request: Move,
    pub result: Result<Value>,
    pub fault: Option<(usize, String)>,
    pub ms: f64,
}

// Drop a broken transport before reporting its memory as free.
fn snapshot<T>(
    slot: &mut Option<Instance>,
    index: usize,
    fault: &mut Option<(usize, String)>,
    operation: impl FnOnce(&mut Instance) -> Result<Result<T, String>>,
) -> Result<T> {
    match operation(slot.as_mut().context("missing resident")?) {
        Ok(reply) => reply.map_err(|e| anyhow!(e)),
        Err(e) => {
            slot.take();
            *fault = Some((index, format!("{e:#}")));
            Err(e)
        }
    }
}

pub(super) fn dispatch(
    pending: &mut BTreeMap<String, Move>,
    core: &mut Dispatcher,
    actors: &BTreeMap<usize, Actor>,
    events: &Sender<Event>,
) {
    // Process controls before granting the next model step on these devices.
    for (id, request) in std::mem::take(pending) {
        let (src, dst) = match core.reserve_relocation(&id, &request.target, request.staging_mib) {
            Ok(Some(pair)) => pair,
            Ok(None) => {
                pending.insert(id, request);
                continue;
            }
            Err(e) => {
                if let Some(reply) = request.reply {
                    let _ = reply.send(json!({"id":id,"error":e.to_string()}));
                }
                continue;
            }
        };
        start_move(request, src, dst, actors, events);
    }
}

pub(super) fn start_move(
    request: Move,
    src: usize,
    dst: usize,
    actors: &BTreeMap<usize, Actor>,
    events: &Sender<Event>,
) {
    let id = request.id.clone();
    let (source, target) = (actors[&src].slot.clone(), actors[&dst].slot.clone());
    let owners = [Owner::new(src, &source), Owner::new(dst, &target)];
    let events = events.clone();
    thread::spawn(move || {
        let start = Instant::now();
        let mut fault = None;
        let result = (|| {
            let bytes = request
                .staging_mib
                .checked_mul(1 << 20)
                .context("staging budget overflow")?;
            let dir = tempfile::tempdir()?;
            // Reservations exclude every other command on both endpoints.
            let mut from = source.lock().unwrap();
            let mut to = target.lock().unwrap();
            let (written, serialized) = snapshot(&mut from, src, &mut fault, |worker| {
                worker.export_snapshot(&id, dir.path(), Some(bytes))
            })?;
            let restored = snapshot(&mut to, dst, &mut fault, |worker| {
                worker.snapshot_command("restore", &id, dir.path(), Some(bytes))
            })?;
            let cancel = Action::Cancel {
                plan: src,
                id: id.clone(),
            };
            let released =
                from.as_mut()
                    .unwrap()
                    .process(&cancel)
                    .and_then(|outcome| match outcome {
                        Outcome::Advanced(progress) => Ok(progress.telemetry),
                        _ => Err(anyhow!("unexpected source cancellation reply")),
                    });
            let source_release = released.unwrap_or_else(|e| {
                from.take();
                fault = Some((src, format!("failed to release migrated source: {e:#}")));
                Value::Null
            });
            Ok(
                json!({"id":id,"target":request.target,"snapshot":written,"serialized_bytes":serialized,"destination":restored,"source_release":source_release}),
            )
        })();
        let _ = events.send(Event::Moved(Finished {
            owners,
            request,
            result,
            fault,
            ms: start.elapsed().as_secs_f64() * 1000.,
        }));
    });
}
