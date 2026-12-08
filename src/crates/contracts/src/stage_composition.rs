//! Resolve package-defined stage slots before a worker accepts inference.
use crate::MemoryBacking;
use anyhow::{ensure, Context, Result};
use plugin_core::{
    composition::{Export, Import, Input},
    contract::Cardinality,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub use plugin_core::contract::Contract as StageContract;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Slot {
    requires: StageContract,
    provider: Option<String>,
    #[serde(default)]
    optional: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Provider {
    offers: StageContract,
    devices: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    memory_backings: Option<Vec<MemoryBacking>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    warmup: Option<Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    requires_slots: BTreeMap<String, BTreeMap<String, StageContract>>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StageComposition {
    stages: BTreeMap<String, BTreeMap<String, Slot>>,
    providers: BTreeMap<String, Provider>,
}

pub type StageBindings = BTreeMap<String, BTreeMap<String, String>>;

/// Cases belong to a declared probe. An unbound provider's cases stay dormant.
pub fn validate_probe_cases(
    cases: &BTreeMap<String, Vec<Value>>,
    unconditional: &BTreeMap<String, Value>,
    composition: Option<&StageComposition>,
) -> Result<()> {
    for (id, inputs) in cases {
        ensure!(!inputs.is_empty(), "empty startup cases for plugin {id}");
        ensure!(
            unconditional.contains_key(id)
                || composition
                    .and_then(|c| c.providers.get(id))
                    .is_some_and(|p| p.warmup.is_some()),
            "startup cases require a declared probe for plugin {id}"
        );
    }
    Ok(())
}

impl StageComposition {
    pub fn provider_ids(&self) -> impl Iterator<Item = &str> {
        self.providers.keys().map(String::as_str)
    }

    /// Only bound slots constrain the host protocol used for this instance.
    pub fn placement(
        &self,
        compute: &[String],
        unconditional: &BTreeMap<String, Value>,
        backing: MemoryBacking,
    ) -> Result<StageBindings> {
        let bindings = self.resolve(compute)?;
        self.check_bound(&bindings, unconditional, backing)?;
        Ok(bindings)
    }

    /// Everything judged after binding: one probe configuration per provider and the backing.
    /// Production admission and [`Self::placement`] share this so they cannot drift apart.
    pub fn check_bound(
        &self,
        bindings: &StageBindings,
        unconditional: &BTreeMap<String, Value>,
        backing: MemoryBacking,
    ) -> Result<()> {
        self.bound_warmups(bindings, unconditional)?;
        self.check_backing(bindings, backing)
    }

    /// Every bound provider must support the memory backing the host will use.
    pub fn check_backing(&self, bindings: &StageBindings, backing: MemoryBacking) -> Result<()> {
        for (stage, slots) in bindings {
            for (slot, id) in slots {
                let provider = self.provider(id)?;
                if let Some(allowed) = &provider.memory_backings {
                    ensure!(
                        allowed.contains(&backing),
                        "provider {id} at {stage}.{slot} does not support memory backing {}",
                        serde_json::to_value(backing)?
                    );
                }
            }
        }
        Ok(())
    }

    /// Reused providers are prepared once per worker, even if several slots bind them.
    pub fn activation(
        &self,
        compute: &[String],
        unconditional: &BTreeMap<String, Value>,
    ) -> Result<(StageBindings, BTreeMap<String, Value>)> {
        let bindings = self.resolve(compute)?;
        let warmups = self.bound_warmups(&bindings, unconditional)?;
        Ok((bindings, warmups))
    }

    /// The unconditional probes plus those of bound providers; a provider gets one configuration.
    fn bound_warmups(
        &self,
        bindings: &StageBindings,
        unconditional: &BTreeMap<String, Value>,
    ) -> Result<BTreeMap<String, Value>> {
        let mut warmups = unconditional.clone();
        for id in bindings.values().flat_map(|slots| slots.values()) {
            if let Some(config) = &self.provider(id)?.warmup {
                ensure!(
                    warmups.entry(id.clone()).or_insert_with(|| config.clone()) == config,
                    "conflicting startup probe configuration for provider {id}"
                );
            }
        }
        Ok(warmups)
    }

    fn provider(&self, id: &str) -> Result<&Provider> {
        self.providers
            .get(id)
            .with_context(|| format!("binding names undeclared provider {id}"))
    }

    /// Translate the declared wire format into the shared composition input.
    pub fn to_input(&self) -> Input {
        let nodes = self
            .stages
            .iter()
            .map(|(stage, slots)| {
                let slots = slots
                    .iter()
                    .map(|(name, slot)| {
                        let import = Import {
                            requires: slot.requires.clone(),
                            provider: slot.provider.clone(),
                            cardinality: Cardinality::from_optional(slot.optional),
                            needs_warmup: false,
                        };
                        (name.clone(), import)
                    })
                    .collect();
                (stage.clone(), slots)
            })
            .collect();
        let exports = self
            .providers
            .iter()
            .map(|(id, p)| {
                let export = Export {
                    offers: p.offers.clone(),
                    devices: p.devices.clone(),
                    requires_slots: p.requires_slots.clone(),
                    warmup: p.warmup.clone(),
                };
                (id.clone(), export)
            })
            .collect();
        Input { nodes, exports }
    }

    /// Provider IDs select implementations in this immutable model release.
    pub fn resolve(&self, compute: &[String]) -> Result<StageBindings> {
        Ok(self.to_input().plan(compute)?.bindings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn fixture() -> Value {
        let contract = json!({"name":"verify","version":1,"attributes":{
            "dtype":"int4","kv":"paged-f16","semantics":"target-greedy"}});
        json!({"stages":{"decode":{"verify":{"requires":contract,"provider":"packed"},
            "draft":{"requires":contract,"optional":true}}},
            "providers":{"packed":{"offers":contract,"devices":["cuda"]}}})
    }

    fn resolve(spec: Value, device: &str) -> Result<StageBindings> {
        serde_json::from_value::<StageComposition>(spec)?.resolve(&[device.into()])
    }

    #[test]
    fn supplemental_cases_do_not_activate_an_unselected_provider() {
        let mut spec = fixture();
        spec["providers"]["unused"] = spec["providers"]["packed"].clone();
        spec["providers"]["unused"]["warmup"] = json!({"rows":1});
        let comp: StageComposition = serde_json::from_value(spec).unwrap();
        let cases = BTreeMap::from([("unused".into(), vec![json!({"rows":8})])]);
        validate_probe_cases(&cases, &BTreeMap::new(), Some(&comp)).unwrap();
        assert!(comp
            .activation(&["cuda:0".into()], &BTreeMap::new())
            .unwrap()
            .1
            .is_empty());
        assert!(validate_probe_cases(&cases, &BTreeMap::new(), None).is_err());
        let declared = BTreeMap::from([("unused".into(), json!({}))]);
        assert!(validate_probe_cases(
            &BTreeMap::from([("unused".into(), vec![])]),
            &declared,
            None
        )
        .is_err());
    }

    #[test]
    fn binds_only_selected_slots_and_accepts_exact_device() {
        let expected = json!({"decode":{"verify":"packed"}});
        let mut spec = fixture();
        assert_eq!(json!(resolve(spec.clone(), "cuda:0").unwrap()), expected);
        spec["providers"]["packed"]["devices"] = json!(["npu:1"]);
        assert!(resolve(spec.clone(), "npu:0").is_err());
        assert_eq!(json!(resolve(spec, "npu:1").unwrap()), expected);
    }

    #[test]
    fn readiness_follows_provider_replacement_and_rejects_ambiguous_configs() {
        let mut spec = fixture();
        spec["providers"]["packed"]["warmup"] = json!({"width": 4});
        spec["providers"]["small"] = spec["providers"]["packed"].clone();
        spec["providers"]["small"]["warmup"] = json!({"width": 2});
        let queue = ["cuda:0".to_owned()];
        for (id, width) in [("packed", 4), ("small", 2)] {
            spec["stages"]["decode"]["verify"]["provider"] = json!(id);
            let composition: StageComposition = serde_json::from_value(spec.clone()).unwrap();
            let unconditional = BTreeMap::from([("device".into(), json!({}))]);
            let (_, probes) = composition.activation(&queue, &unconditional).unwrap();
            assert_eq!(json!(probes), json!({"device": {}, id: {"width": width}}));
            assert!(composition.activation(&queue, &probes).is_ok());
            let conflicting = BTreeMap::from([(id.into(), json!({"width": 9}))]);
            assert!(composition.activation(&queue, &conflicting).is_err());
        }
    }

    #[test]
    fn mismatched_layout_precision_or_verification_is_ineligible() {
        for key in ["dtype", "kv", "semantics"] {
            let mut spec = fixture();
            spec["providers"]["packed"]["offers"]["attributes"][key] = json!("other");
            assert!(resolve(spec, "cuda:0").is_err(), "{key}");
        }
        assert!(resolve(fixture(), "npu:1").is_err());
    }

    #[test]
    fn selected_provider_can_require_another_bound_slot_by_contract() {
        let mut spec = fixture();
        let required = json!({"name":"token-rows","version":1,"attributes":{"layout":"padded"}});
        spec["providers"]["packed"]["requires_slots"] = json!({"prepare":{"rows":required}});
        let missing = resolve(spec.clone(), "cuda:0").unwrap_err().to_string();
        assert!(missing.contains("prepare.rows"));
        spec["stages"]["prepare"] = json!({"rows":{"requires":required,"optional":true}});
        assert!(resolve(spec.clone(), "cuda:0").is_err());
        for id in ["first", "replacement"] {
            spec["providers"][id] = json!({"offers":required,"devices":["cuda"]});
            spec["stages"]["prepare"]["rows"]["provider"] = json!(id);
            assert_eq!(
                resolve(spec.clone(), "cuda:0").unwrap()["prepare"]["rows"],
                id
            );
        }
        spec["providers"]["packed"]["requires_slots"]["prepare"]["rows"]["attributes"]["layout"] =
            json!("packed");
        assert!(resolve(spec.clone(), "cuda:0").is_err());
        spec["stages"]["decode"]
            .as_object_mut()
            .unwrap()
            .remove("verify");
        assert!(resolve(spec, "cuda:0").is_ok());
    }

    #[test]
    fn requires_explicit_compatible_providers() {
        let mut spec = fixture();
        spec["stages"]["decode"]["draft"]["optional"] = json!(false);
        assert!(resolve(spec, "cuda:0").is_err());
        let mut spec = fixture();
        spec["stages"]["decode"]["draft"]["provider"] = json!("unknown");
        assert!(resolve(spec, "cuda:0").is_err());
    }
}
