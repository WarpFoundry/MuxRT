//! Resolve package-defined stage slots before a worker accepts inference.
use crate::MemoryBacking;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, num::NonZeroU32};

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StageContract {
    name: String,
    version: NonZeroU32,
    #[serde(default)]
    attributes: BTreeMap<String, String>,
}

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
    /// Only bound slots constrain the host protocol used for this instance.
    pub fn placement(
        &self,
        compute: &[String],
        unconditional: &BTreeMap<String, Value>,
        backing: MemoryBacking,
    ) -> Result<StageBindings> {
        let (bindings, _) = self.activation(compute, unconditional)?;
        for (stage, slots) in &bindings {
            for (slot, id) in slots {
                let provider = &self.providers[id];
                if let Some(allowed) = &provider.memory_backings {
                    ensure!(
                        allowed.contains(&backing),
                        "provider {id} at {stage}.{slot} does not support memory backing {}",
                        serde_json::to_value(backing)?
                    );
                }
            }
        }
        Ok(bindings)
    }

    /// Reused providers are prepared once per worker, even if several slots bind them.
    pub fn activation(
        &self,
        compute: &[String],
        unconditional: &BTreeMap<String, Value>,
    ) -> Result<(StageBindings, BTreeMap<String, Value>)> {
        let bindings = self.resolve(compute)?;
        let mut warmups = unconditional.clone();
        for id in bindings.values().flat_map(|slots| slots.values()) {
            if let Some(config) = &self.providers[id].warmup {
                ensure!(
                    warmups.entry(id.clone()).or_insert_with(|| config.clone()) == config,
                    "conflicting startup probe configuration for provider {id}"
                );
            }
        }
        Ok((bindings, warmups))
    }

    /// Provider IDs select implementations in this immutable model release.
    pub fn resolve(&self, compute: &[String]) -> Result<StageBindings> {
        let mut result = StageBindings::new();
        for (stage, slots) in &self.stages {
            for (slot, import) in slots {
                ensure!(
                    !stage.is_empty() && !slot.is_empty() && !import.requires.name.is_empty(),
                    "empty stage, slot or contract name"
                );
                let Some(id) = &import.provider else {
                    ensure!(import.optional, "missing provider for {stage}.{slot}");
                    continue;
                };
                let provider = self
                    .providers
                    .get(id)
                    .with_context(|| format!("unknown provider {id} for {stage}.{slot}"))?;
                ensure!(
                    !id.is_empty() && provider.offers == import.requires,
                    "incompatible contract at {stage}.{slot} for {id}"
                );
                ensure!(
                    !compute.is_empty()
                        && compute.iter().all(|device| {
                            let family = device.split(':').next().unwrap_or(device);
                            provider.devices.iter().any(|d| d == device || d == family)
                        }),
                    "provider {id} does not support {compute:?} at {stage}.{slot}"
                );
                for (peer_stage, slots) in &provider.requires_slots {
                    for (peer_slot, required) in slots {
                        let peer = self.stages.get(peer_stage).and_then(|s| s.get(peer_slot));
                        ensure!(
                            peer.is_some_and(|s| s.provider.is_some() && &s.requires == required),
                            "provider {id} at {stage}.{slot} requires bound slot {peer_stage}.{peer_slot} with contract {required:?}"
                        );
                    }
                }
                result
                    .entry(stage.clone())
                    .or_default()
                    .insert(slot.clone(), id.clone());
            }
        }
        Ok(result)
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
