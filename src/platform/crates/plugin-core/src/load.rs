//! Load-time publication: everything a plan declares must be confirmed before it goes live.
//!
//! A plan states what the worker has to confirm at LOAD: the selected stage bindings, the
//! result encoder and each startup probe. [`Pending`] collects those expectations in one
//! place. [`Pending::publish`] checks every confirmation against the receipts and either
//! returns an [`Active`] value or rejects the whole batch. Nothing is partly live.
//!
//! This runs once per activation. It adds nothing to the per-call path inside the worker.
use anyhow::{bail, Result};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// One thing the worker has to confirm before the activation is published.
#[derive(Clone, Debug, PartialEq)]
pub enum Expectation {
    /// The selected stage providers, echoed back exactly as sent.
    StageBindings(Value),
    /// The worker accepted both the incremental graph and its state layouts.
    ExecutionPlan(Value),
    /// The result encoder the plan selected.
    ResultEncoder(String),
}

/// Declared expectations for one activation, in the order they are checked.
#[derive(Clone, Debug, Default)]
pub struct Pending {
    /// Descriptive plan id used in rejection messages.
    pub plan: String,
    pub expectations: Vec<Expectation>,
    /// Startup probes by plugin ID. Each must answer `ready: true`.
    pub probes: BTreeMap<String, Value>,
}

/// An activation whose declarations were all confirmed.
#[derive(Clone, Debug, PartialEq)]
pub struct Active {
    pub plan: String,
    pub probe_receipts: BTreeMap<String, Value>,
}

impl Pending {
    pub fn new(plan: impl Into<String>) -> Self {
        Self {
            plan: plan.into(),
            ..Self::default()
        }
    }

    /// Check the LOAD receipt against every expectation.
    pub fn confirm_load(&self, report: &Value) -> Result<()> {
        for expectation in &self.expectations {
            match expectation {
                Expectation::ResultEncoder(encoder) => {
                    if report["result_encoder"].as_str() != Some(encoder.as_str()) {
                        bail!(
                            "worker did not confirm the selected result encoder for {}",
                            self.plan
                        );
                    }
                }
                Expectation::ExecutionPlan(expected) => {
                    if report.get("execution_plan") != Some(expected) {
                        bail!(
                            "worker did not confirm execution_plan and state_spec for {}",
                            self.plan
                        );
                    }
                }
                Expectation::StageBindings(selected) => {
                    if report.get("stage_bindings") != Some(selected) {
                        bail!(
                            "worker did not confirm the selected stage bindings for {}",
                            self.plan
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Publish once every probe receipt reports ready. A single failure rejects the batch.
    pub fn publish(self, receipts: BTreeMap<String, Value>) -> Result<Active> {
        for plugin in self.probes.keys() {
            match receipts.get(plugin) {
                Some(receipt) if receipt["ready"] == true => {}
                _ => bail!(
                    "plugin {plugin} did not confirm readiness for {}",
                    self.plan
                ),
            }
        }
        Ok(Active {
            plan: self.plan,
            probe_receipts: receipts,
        })
    }

    /// Fields the worker reports back that the host publishes as its own evidence.
    pub fn retained_fields(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.expectations.iter().map(|e| match e {
            Expectation::StageBindings(_) => "stage_bindings",
            Expectation::ExecutionPlan(_) => "execution_plan",
            Expectation::ResultEncoder(_) => "result_encoder",
        })
    }

    /// Drop worker-reported fields no expectation owns, so one activation never shows another's.
    pub fn scrub(&self, report: &mut Map<String, Value>) {
        let owned: Vec<_> = self.retained_fields().collect();
        for key in ["stage_bindings", "result_encoder", "execution_plan"] {
            if !owned.contains(&key) {
                report.remove(key);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn pending() -> Pending {
        let mut p = Pending::new("m@r@gpu");
        p.expectations
            .push(Expectation::StageBindings(json!({"s": {"op": "a"}})));
        p.expectations
            .push(Expectation::ResultEncoder("pkg.enc:encode".into()));
        p.probes.insert("a".into(), json!({}));
        p.probes.insert("b".into(), json!({}));
        p
    }

    #[test]
    fn execution_receipt_must_cover_the_plan_and_state_layout() {
        let mut p = Pending::new("graph");
        let expected = json!({"ir":{"version":1},"state_spec":{"groups":[{"format":"a"}]}});
        p.expectations
            .push(Expectation::ExecutionPlan(expected.clone()));
        let mut report = json!({"execution_plan":expected});
        p.confirm_load(&report).unwrap();
        report["execution_plan"]["state_spec"]["groups"][0]["format"] = json!("b");
        assert!(p.confirm_load(&report).is_err());
        Pending::new("legacy").scrub(report.as_object_mut().unwrap());
        assert!(report.get("execution_plan").is_none());
        assert!(p.confirm_load(&report).is_err());
    }

    #[test]
    fn a_matching_load_receipt_is_confirmed() {
        let report =
            json!({"stage_bindings": {"s": {"op": "a"}}, "result_encoder": "pkg.enc:encode"});
        assert!(pending().confirm_load(&report).is_ok());
    }

    #[test]
    fn a_missing_or_different_confirmation_rejects_the_load() {
        let wrong_binding =
            json!({"stage_bindings": {"s": {"op": "b"}}, "result_encoder": "pkg.enc:encode"});
        assert!(
            format!("{:#}", pending().confirm_load(&wrong_binding).unwrap_err())
                .contains("did not confirm the selected stage bindings")
        );
        let no_encoder = json!({"stage_bindings": {"s": {"op": "a"}}});
        assert!(
            format!("{:#}", pending().confirm_load(&no_encoder).unwrap_err())
                .contains("did not confirm the selected result encoder")
        );
    }

    #[test]
    fn publication_needs_every_probe_ready_and_rejects_the_batch_otherwise() {
        let ready = BTreeMap::from([
            ("a".into(), json!({"ready": true})),
            ("b".into(), json!({"ready": true})),
        ]);
        assert_eq!(pending().publish(ready).unwrap().plan, "m@r@gpu");
        let one_not_ready = BTreeMap::from([
            ("a".into(), json!({"ready": true})),
            ("b".into(), json!({"ready": false})),
        ]);
        assert!(
            format!("{:#}", pending().publish(one_not_ready).unwrap_err())
                .contains("plugin b did not confirm readiness")
        );
        let one_missing = BTreeMap::from([("a".into(), json!({"ready": true}))]);
        assert!(pending().publish(one_missing).is_err());
    }

    #[test]
    fn fields_the_plan_did_not_declare_are_scrubbed() {
        let mut declared = Pending::new("p");
        declared
            .expectations
            .push(Expectation::ResultEncoder("e".into()));
        let mut report = json!({"stage_bindings": {}, "result_encoder": "e", "other": 1})
            .as_object()
            .unwrap()
            .clone();
        declared.scrub(&mut report);
        assert!(!report.contains_key("stage_bindings"));
        assert!(report.contains_key("result_encoder") && report.contains_key("other"));
    }
}
