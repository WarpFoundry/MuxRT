//! Resolve package-defined stage slots before a worker accepts inference.
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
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
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StageComposition {
    stages: BTreeMap<String, BTreeMap<String, Slot>>,
    providers: BTreeMap<String, Provider>,
}

pub type StageBindings = BTreeMap<String, BTreeMap<String, String>>;

impl StageComposition {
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
    fn binds_only_selected_slots_and_accepts_exact_device() {
        let expected = json!({"decode":{"verify":"packed"}});
        let mut spec = fixture();
        assert_eq!(json!(resolve(spec.clone(), "cuda:0").unwrap()), expected);
        spec["providers"]["packed"]["devices"] = json!(["npu:1"]);
        assert!(resolve(spec.clone(), "npu:0").is_err());
        assert_eq!(json!(resolve(spec, "npu:1").unwrap()), expected);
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
    fn requires_explicit_compatible_providers() {
        let mut spec = fixture();
        spec["stages"]["decode"]["draft"]["optional"] = json!(false);
        assert!(resolve(spec, "cuda:0").is_err());
        let mut spec = fixture();
        spec["stages"]["decode"]["draft"]["provider"] = json!("unknown");
        assert!(resolve(spec, "cuda:0").is_err());
    }
}
