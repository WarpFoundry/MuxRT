//! Lower package alternatives to a single ordinary stage binding per queue.
//! The worker receives only concrete slots and the original provider table.
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::BTreeSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Variant {
    features: Vec<String>,
    provider: String,
}

pub(in crate::deployment) fn specialize<'a>(
    target: &'a Value,
    queue: &Value,
) -> Result<Cow<'a, Value>> {
    let composition = &target["stage_composition"];
    let Some(stages) = composition["stages"].as_object() else {
        return Ok(Cow::Borrowed(target));
    };
    let mut result = Cow::Borrowed(target);
    let mut required = BTreeSet::new();
    for (stage, slots) in stages {
        for (name, slot) in slots.as_object().context("invalid stage slots")? {
            let Some(raw) = slot.get("variants") else {
                continue;
            };
            let variants: Vec<Variant> = serde_json::from_value(raw.clone())
                .with_context(|| format!("invalid variants at {stage}.{name}"))?;
            ensure!(!variants.is_empty(), "empty variants at {stage}.{name}");
            let bound = &mut result.to_mut()["stage_composition"]["stages"][stage][name];
            bound.as_object_mut().unwrap().remove("variants");
            let mut selected = false;
            for variant in variants {
                ensure!(
                    !variant.provider.trim().is_empty()
                        && composition["providers"].get(&variant.provider).is_some()
                        && !variant.features.is_empty()
                        && variant.features.iter().all(|f| !f.trim().is_empty()),
                    "invalid feature condition or undeclared provider at {stage}.{name}"
                );
                if !selected
                    && queue["features"].as_array().is_some_and(|available| {
                        variant
                            .features
                            .iter()
                            .all(|f| available.iter().any(|v| v == f))
                    })
                {
                    bound["provider"] = json!(variant.provider);
                    required.extend(variant.features);
                    selected = true;
                }
            }
        }
    }
    if !required.is_empty() {
        let tags = result
            .to_mut()
            .as_object_mut()
            .unwrap()
            .entry("requires")
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .context("invalid target features")?;
        for feature in required {
            if !tags.iter().any(|tag| tag == &feature) {
                tags.push(json!(feature));
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deployment::selection::resolve_stages;

    fn target() -> Value {
        let contract = json!({"name":"project","version":1,"attributes":{"dtype":"bf16"}});
        let provider = json!({"offers":contract,"devices":["accel"]});
        json!({"requires":["base"],"stage_composition":{
            "providers":{"generic":provider,"vector":provider,"wide":provider},
            "stages":{"encode":{"linear":{"requires":contract,"provider":"generic",
                "variants":[{"features":["base","vector","wide"],"provider":"wide"},
                            {"features":["vector"],"provider":"vector"}]}}}
        }})
    }

    #[test]
    fn queue_specific_choices_keep_priority_and_pin_the_selected_features() {
        let source = target();
        for (features, expected, pinned) in [
            (
                json!(["base", "vector", "wide"]),
                "wide",
                json!(["base", "vector", "wide"]),
            ),
            (
                json!(["base", "vector"]),
                "vector",
                json!(["base", "vector"]),
            ),
            (json!(["base", "wide"]), "generic", json!(["base"])),
        ] {
            let queue = json!({"provider":"accel","features":features,"ready":true,
                               "memory_domains":["accel:0"],"pool_domain":"accel:0"});
            let resolved = specialize(&source, &queue).unwrap();
            assert_eq!(resolved["requires"], pinned);
            let bound = resolve_stages(&resolved, "accel:0", &queue).unwrap();
            assert_eq!(bound["encode"]["linear"], expected);
        }
        assert_eq!(source, target());
    }

    #[test]
    fn no_match_cannot_activate_a_required_slot_or_hide_a_bad_contract() {
        let queue = json!({"provider":"accel","features":["base"],"ready":true,
                           "memory_domains":["accel:0"],"pool_domain":"accel:0"});
        let mut spec = target();
        spec["stage_composition"]["stages"]["encode"]["linear"]
            .as_object_mut()
            .unwrap()
            .remove("provider");
        let resolved = specialize(&spec, &queue).unwrap();
        assert!(resolve_stages(&resolved, "accel:0", &queue).is_err());
        spec["stage_composition"]["providers"]["vector"]["offers"]["version"] = json!(2);
        let resolved = specialize(&spec, &json!({"features":["base","vector"]})).unwrap();
        assert!(resolve_stages(&resolved, "accel:0", &queue).is_err());
    }

    #[test]
    fn validate_unselected_alternatives_too() {
        for bad in [
            json!({"features":[],"provider":"vector"}),
            json!({"features":["unknown"],"provider":"missing"}),
            json!({"features":["wide"],"provider":"vector","typo":1}),
        ] {
            let mut spec = target();
            spec["stage_composition"]["stages"]["encode"]["linear"]["variants"][1] = bad;
            assert!(specialize(&spec, &json!({"features":["base","vector","wide"]})).is_err());
        }
    }
}
