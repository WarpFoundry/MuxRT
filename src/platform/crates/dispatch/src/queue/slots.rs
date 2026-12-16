//! Compare one final resident turn with the transfers caused by a fresh open.
//! These are ordering hints only. Normal routing, grants and reservations still apply.
use super::*;
use crate::policy::SlotCost;

#[derive(Default)]
pub(super) struct History {
    pub(super) clean_turns: Timings,
    capacity: u64,
    owners: BTreeMap<u64, (String, u64)>,
    saves: VecDeque<(u64, f64)>,
    restores: VecDeque<(u64, f64)>,
}

fn record(samples: &mut VecDeque<(u64, f64)>, bytes: &Value, ms: &Value) {
    if let (Some(n), Some(t)) = (bytes.as_u64(), ms.as_f64()) {
        if n > 0 && t > 0. && t.is_finite() {
            if samples.len() == 32 {
                samples.pop_front();
            }
            samples.push_back((n, t));
        }
    }
}

impl Resident {
    pub(super) fn observe_slot(&mut self, id: &str, report: &Value, done: bool) {
        let slot = &report["state_slot"];
        let Some((capacity, index)) = slot["capacity"]
            .as_u64()
            .zip(slot["index"].as_u64())
            .filter(|(cap, i)| i < cap)
        else {
            if let Some(h) = self.slots.as_mut() {
                h.owners.clear();
            }
            return;
        };
        let h = self.slots.get_or_insert_with(Default::default);
        if h.capacity != capacity {
            h.owners.clear();
            h.capacity = capacity;
        }
        record(
            &mut h.saves,
            &report["slot_saved_bytes"],
            &report["slot_save_ms"],
        );
        record(
            &mut h.restores,
            &report["slot_restored_bytes"],
            &report["slot_restore_ms"],
        );
        let bytes = slot["bytes"].as_u64().unwrap_or(0);
        if done || bytes == 0 {
            h.owners.remove(&index);
        } else {
            let owner = h.owners.entry(index).or_default();
            if owner.0 != id {
                id.clone_into(&mut owner.0);
            }
            owner.1 = bytes;
        }
    }
}

impl Dispatcher {
    pub(super) fn finish_before_swap(
        &self,
        ranked: &mut [(QueueRank, &Entry)],
    ) -> Option<(usize, String, Value)> {
        let waiting = ranked.first()?.1;
        if waiting.cancelled
            || waiting.bound.is_some()
            || waiting.parked.is_some()
            || !self.residents.values().any(|r| r.slots.is_some())
        {
            return None;
        }
        let mut routes = self.candidate_routes(waiting);
        let (plan, _) = routes.next()?;
        let h = self.residents.get(&plan)?.slots.as_ref()?;
        if routes.next().is_some()
            || h.owners.len() as u64 != h.capacity
            || !self.has_session_slot(waiting, plan)
        {
            return None;
        }
        let bytes = h.owners.values().map(|(_, size)| *size).min()?;
        let latest = |samples: &VecDeque<(u64, f64)>| {
            samples
                .iter()
                .rev()
                .find(|(n, _)| *n == bytes)
                .map(|(_, t)| *t)
        };
        let save_ms = latest(&h.saves)?;
        let restore_ms = latest(&h.restores)?;
        let profile = &h.clean_turns;
        let mut best: Option<(&String, SlotCost)> = None;
        for (id, _) in h.owners.values() {
            let row = self.entries.get(id)?;
            if row.bound != Some(plan) || row.cancelled || row.in_step || row.parked.is_some() {
                return None;
            }
            if !row.ready_for_dispatch()
                || row.next_phase.is_none()
                || row.cache_wait.is_some()
                || row.pending_input.is_some()
                || row.remaining_steps.map(|n| n.get()) != Some(1)
                || self.has_resume_peers(plan, id)
            {
                continue;
            }
            let Some(finish_ms) = profile.estimate(&row.stage(false), 1) else {
                continue;
            };
            let cost = SlotCost {
                finish_ms,
                save_ms,
                restore_ms,
                waited_ms: waiting.submitted.elapsed().as_secs_f64() * 1000.,
                foreground: waiting.job.priority > row.job.priority,
            };
            if self.policy.prefer_slot_finish(&waiting.job, &cost)
                && best
                    .as_ref()
                    .is_none_or(|(_, current)| finish_ms < current.finish_ms)
            {
                best = Some((id, cost));
            }
        }
        let (id, cost) = best?;
        let index = ranked.iter().position(|(_, row)| row.job.id == *id)?;
        ranked[..=index].rotate_right(1);
        let report = json!({"waiting_request":waiting.job.id, "finishing_request":id,
            "image_bytes":bytes, "save_ms":save_ms, "restore_ms":restore_ms,
            "finish_ms":cost.finish_ms, "already_waited_ms":cost.waited_ms});
        Some((plan, id.clone(), report))
    }
}
