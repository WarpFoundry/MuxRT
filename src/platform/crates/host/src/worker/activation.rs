//! Instance startup before its connection is published for dispatch.
use super::Peer;
use anyhow::{anyhow, ensure, Context, Result};
use contracts::Plan;
use plugin_core::load::{Expectation, Pending};
use serde_json::{json, Value};
use std::collections::BTreeMap;

impl Peer {
    pub(super) fn activate(&mut self, mut plan: Plan, pool_domain: Option<&str>) -> Result<()> {
        let Some(fixed) = &plan.fixed_memory else {
            self.load_model(&plan)?;
            ensure!(
                self.load_report.get("program").is_none(),
                "worker loaded a step program for {} without a fixed memory grant",
                plan.id
            );
            return Ok(());
        };
        let peak = plan.fixed_peak();
        // Deferred pools and graph widths can use their full grant from the first command.
        for (domain, amount) in std::mem::take(&mut plan.cache_growth_mib)
            .into_iter()
            .chain(
                std::mem::take(&mut plan.batch_resident_mib)
                    .into_values()
                    .flatten(),
            )
        {
            *plan.resident_mib.entry(domain).or_default() += amount;
        }
        let domain = &plan.compute[0];
        if let Some(pool) = pool_domain {
            let mib = peak
                .get(pool)
                .context("fixed-pool plan requires a peak budget for its physical pool")?;
            self.checked(
                json!({"op":"prepare_fixed_pool", "domain":pool, "peak_mib":mib,
                "outside_pool_mib":fixed.outside_pool_mib}),
            )?;
        }
        self.load_model(&plan)?;
        if let Some(profile) = &plan.memory_profile {
            for (i, case) in profile.cases.iter().enumerate() {
                crate::profile::run_case(self, &plan, i, case)
                    .with_context(|| format!("fixed-memory readiness case {i} for {}", plan.id))?;
            }
        }
        let receipt = self.checked(json!({"op":"fixed_ready", "peak_mib":peak}))?;
        ensure!(
            receipt["backed_bytes"].as_u64().is_some_and(|n| n > 0),
            "worker cannot confirm physical backing"
        );
        self.check_program_receipt(&plan, pool_domain.and_then(|pool| peak.get(pool)))?;
        self.record_load_evidence(
            "fixed_memory",
            json!({"reserved_mib":peak,"device":domain,"receipt":receipt}),
        );
        Ok(())
    }

    /// A worker that runs a generated step program must report it with memory inside the grant.
    fn check_program_receipt(&self, plan: &Plan, peak_mib: Option<&u64>) -> Result<()> {
        let Some(report) = self.load_report.get("program") else {
            return Ok(());
        };
        let receipt = device_api::ProgramReceipt::from_json(report)
            .with_context(|| format!("step program receipt for {}", plan.id))?;
        let digest = plan
            .state_spec
            .as_ref()
            .map(|spec| device_api::program::sha256(spec.canonical().as_bytes()));
        receipt
            .check(None, digest.as_deref())
            .with_context(|| format!("step program receipt for {}", plan.id))?;
        if let Some(mib) = peak_mib {
            ensure!(
                receipt.grant_bytes <= mib << 20,
                "step program for {} was granted {} bytes, more than the {mib} MiB peak",
                plan.id,
                receipt.grant_bytes
            );
        }
        Ok(())
    }

    pub(super) fn record_load_evidence(&mut self, key: &str, value: Value) {
        if !self.load_report.is_null() && !self.load_report.is_object() {
            self.load_report = json!({"model_report": self.load_report.take()});
        }
        self.load_report[key] = value;
    }

    fn probe_plugin(&mut self, plugin: &str, config: &Value, plan_id: &str) -> Result<Value> {
        let receipt = self
            .checked(json!({"op":"warmup_plugin","plugin":plugin,"config":config}))
            .with_context(|| format!("startup probe failed for plugin {plugin} in {plan_id}"))?;
        ensure!(
            receipt["ready"] == true,
            "plugin {plugin} did not confirm readiness for {plan_id}"
        );
        Ok(receipt)
    }

    pub(crate) fn load_model(&mut self, plan: &Plan) -> Result<()> {
        let mut command = json!({"op":"load","plan":plan});
        if !plan.plugin_warmup_cases.is_empty() {
            command["plan"]
                .as_object_mut()
                .unwrap()
                .remove("plugin_warmup_cases");
        }
        let (bindings, warmups) = if let Some(composition) = &plan.stage_composition {
            let (selected, warmups) =
                composition.activation(&plan.compute, &plan.plugin_warmups)?;
            let selected = serde_json::to_value(selected)?;
            let wire_plan = &mut command["plan"];
            wire_plan
                .as_object_mut()
                .unwrap()
                .remove("stage_composition");
            wire_plan["stage_bindings"] = selected.clone();
            wire_plan["plugin_warmups"] = json!(warmups);
            (Some(selected), std::borrow::Cow::Owned(warmups))
        } else {
            (None, std::borrow::Cow::Borrowed(&plan.plugin_warmups))
        };
        let mut pending = Pending::new(plan.id.clone());
        if let Some(encoder) = &plan.result_encoder {
            pending
                .expectations
                .push(Expectation::ResultEncoder(encoder.clone()));
        }
        if let Some(selected) = bindings {
            pending
                .expectations
                .push(Expectation::StageBindings(selected));
        }
        pending.probes = warmups
            .iter()
            .map(|(plugin, config)| (plugin.clone(), config.clone()))
            .collect();
        self.load_report = self.checked(command)?;
        pending.confirm_load(&self.load_report)?;
        if let Some(report) = self.load_report.as_object_mut() {
            // Publish host-owned evidence only after this activation completes its checks.
            pending.scrub(report);
            report.remove("plugin_warmups");
            report.remove("plugin_warmup_cases");
            report.remove("fixed_memory");
            if !self.bounded_staging {
                report.remove("snapshot_group");
                report.remove("snapshot_protocol");
                report.remove("host_checkpoint");
                report.remove("verified_input_snapshot");
            }
        }
        if let Some(config) = &plan.warmup {
            self.warmup_report = self
                .call(json!({"op":"warmup","config":config}))?
                .map_err(|error| anyhow!("warmup failed: {error}"))?;
        }
        if !warmups.is_empty() {
            let mut receipts = BTreeMap::new();
            let mut case_receipts = serde_json::Map::new();
            for (plugin, config) in warmups.iter() {
                receipts.insert(plugin.clone(), self.probe_plugin(plugin, config, &plan.id)?);
                if let Some(cases) = plan.plugin_warmup_cases.get(plugin) {
                    let mut results = Vec::with_capacity(cases.len());
                    for (index, input) in cases.iter().enumerate() {
                        results.push(self.probe_plugin(plugin, input, &plan.id).with_context(
                            || format!("plugin {plugin} startup case {}", index + 1),
                        )?);
                    }
                    case_receipts.insert(plugin.clone(), Value::Array(results));
                }
            }
            let active = pending.publish(receipts)?;
            if !case_receipts.is_empty() {
                self.record_load_evidence("plugin_warmup_cases", Value::Object(case_receipts));
            }
            self.record_load_evidence(
                "plugin_warmups",
                Value::Object(active.probe_receipts.into_iter().collect()),
            );
        }
        Ok(())
    }
}
