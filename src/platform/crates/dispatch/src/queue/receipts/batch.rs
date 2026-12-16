//! Settle all rows from one instance before publishing shared capacity.
use super::{Action, Dispatcher, Progress, RequestFailure, RowResult, Value};
use std::time::Instant;

impl Dispatcher {
    pub fn finish_batch(
        &mut self,
        action: &Action,
        items: Vec<Result<Progress, String>>,
        ms: f64,
    ) -> Vec<(String, Value)> {
        self.finish_batch_with_report(action, items, ms, None)
    }

    pub fn finish_batch_with_report(
        &mut self,
        action: &Action,
        items: Vec<Result<Progress, String>>,
        ms: f64,
        report: Option<&Value>,
    ) -> Vec<(String, Value)> {
        let items = items
            .into_iter()
            .map(|row| row.map_err(RequestFailure::InvalidRequest))
            .collect();
        self.finish_worker_batch(action, items, ms, report)
    }

    pub fn finish_worker_batch(
        &mut self,
        action: &Action,
        items: Vec<Result<Progress, RequestFailure>>,
        ms: f64,
        report: Option<&Value>,
    ) -> Vec<(String, Value)> {
        let Action::Batch {
            plan,
            jobs,
            cold,
            resume,
            resident_grant,
        } = action
        else {
            return Vec::new();
        };
        // Coalescing reserved the grant alongside workspace before dispatch. Transfer
        // it into the instance charge on retention. Keep an ambiguous embedded
        // caller receipt charged until teardown. The service requires an explicit receipt.
        if !resident_grant.is_empty()
            && report.and_then(|v| v["batch_resident_ready"].as_bool()) != Some(false)
        {
            self.catalog.plans[*plan].forget_tier_measurements();
            let resident = self.residents.get_mut(plan).unwrap();
            resident
                .resident_widths
                .entry(jobs.len())
                .or_default()
                .extend(resident_grant.clone());
            let object = format!("batch-width-{}", jobs.len());
            for (domain, mib) in resident_grant {
                resident.reserve_object(domain, &object, *mib);
                if let Some(growth) = resident.recent_growth.get_mut(domain) {
                    growth.last_ack = Some(Instant::now());
                }
            }
        }
        if !*cold
            && resident_grant.is_empty()
            && items
                .iter()
                .all(|item| item.as_ref().is_ok_and(|p| self.timing_sample(*plan, p)))
        {
            if !resume {
                self.observe_warm_tier(*plan, ms);
            }
            let p = &self.catalog.plans[*plan];
            let mut stage = self.entries[&jobs[0].id].planned_stage(!resume, p);
            if *resume || p.open_batch_work.contains_key(&jobs[0].task) {
                for (i, job) in jobs.iter().enumerate().skip(1) {
                    stage.include(self.entries[&job.id].planned_stage(!resume, p), i + 1);
                }
            }
            self.measured
                .entry(*plan)
                .or_default()
                .observe(stage, jobs.len(), ms);
        }
        self.tick += 1;
        let any_rejected = items.iter().any(Result::is_err);
        let mut replies = Vec::new();
        let mut released = false;
        for (job, item) in jobs.iter().zip(items) {
            self.residents.get_mut(plan).unwrap().busy = Some(job.id.clone());
            let result = match item {
                Ok(progress) => self.complete_row(action, progress, ms, RowResult::Advanced),
                Err(error) => self.reject_row(action, error, ms),
            };
            if let Some(row) = result {
                released |= row.released_session;
                replies.push(row.into_reply());
            }
        }
        // Capacity becomes visible after every row has installed its next wait state.
        if released {
            self.wake_peer_waiters(*plan);
        }
        // Row-local observations cannot confirm backing after a sibling fails.
        // Only an instance-wide sample taken after the whole batch can restore the credit.
        let resident = self.residents.get_mut(plan).unwrap();
        if any_rejected {
            resident.forget_pool_backing();
        }
        if let Some(report) = report {
            resident.report_pools(report);
            if let Some(values) = report["reclaimable_mib"].as_object() {
                resident.trim_memory = true;
                for (domain, amount) in values {
                    resident.record_reclaimable(
                        domain,
                        amount,
                        &report["reclaim_reload_ms_per_mib"],
                    );
                }
            }
        }
        replies
    }
}
