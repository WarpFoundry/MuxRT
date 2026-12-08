//! Device providers as exports of the one composition a worker is planned from.
//!
//! The host reserves node [`NODE`]. Each compute queue a worker runs on is a slot of that node
//! which requires [`CONTRACT`] and binds exactly one provider: the device provider the catalog
//! assigned to the queue. Adding these slots to the same [`Input`] that carries the release's
//! roles and stages lets one [`Input::plan`] judge roles, stages and devices together, and the
//! resulting [`crate::composition::Plan`] says which device provider serves each queue.
use crate::composition::{Export, Import, Input};
use crate::contract::{Cardinality, Contract};
use anyhow::{ensure, Result};
use std::collections::BTreeMap;

/// The host-reserved node whose slots are compute queues.
pub const NODE: &str = "@device";
/// The contract every device provider offers for the queues it serves.
pub const CONTRACT: &str = "device.queue";

/// The export ID of device provider `provider`.
pub fn export_id(provider: &str) -> String {
    format!("device:{provider}")
}

fn contract() -> Contract {
    Contract::named(CONTRACT, 1.try_into().expect("nonzero"))
}

/// Bind each `queue -> provider` assignment into `input` under the reserved device node.
///
/// A provider serving several queues is exported once. The provider is placed on every compute
/// queue of the worker so the device check judges role and stage providers, not the queue
/// assignment itself, which the catalog already made.
pub fn bind(
    input: &mut Input,
    queues: &BTreeMap<String, String>,
    compute: &[String],
) -> Result<()> {
    ensure!(
        !input.nodes.contains_key(NODE),
        "node {NODE} is already declared"
    );
    for (queue, provider) in queues {
        ensure!(
            !queue.is_empty() && !provider.is_empty(),
            "queue {queue:?} needs a device provider"
        );
        let id = export_id(provider);
        input.nodes.entry(NODE.into()).or_default().insert(
            queue.clone(),
            Import {
                requires: contract(),
                providers: vec![id.clone()],
                cardinality: Cardinality::One,
                needs_warmup: false,
            },
        );
        if let Some(existing) = input.exports.get(&id) {
            ensure!(
                existing.offers.name == CONTRACT,
                "provider {id} is declared twice"
            );
            continue;
        }
        input.exports.insert(
            id,
            Export {
                offers: contract(),
                devices: compute.to_vec(),
                requires_slots: BTreeMap::new(),
                warmup: None,
            },
        );
    }
    Ok(())
}

/// The device provider bound to each queue in `plan`.
pub fn assignments(plan: &crate::composition::Plan) -> BTreeMap<&str, &str> {
    plan.bindings
        .get(NODE)
        .into_iter()
        .flatten()
        .filter_map(|(queue, id)| Some((queue.as_str(), id.strip_prefix("device:")?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queues_bind_their_provider_in_the_same_plan_as_everything_else() {
        let compute = ["gpu:0".to_string(), "gpu:1".to_string()];
        let mut input = Input::default();
        let queues = BTreeMap::from([
            ("gpu:0".to_string(), "cuda".to_string()),
            ("gpu:1".to_string(), "cuda".to_string()),
        ]);
        bind(&mut input, &queues, &compute).unwrap();
        assert_eq!(input.exports.len(), 1);
        let plan = input.plan(&compute).unwrap();
        assert_eq!(
            assignments(&plan),
            BTreeMap::from([("gpu:0", "cuda"), ("gpu:1", "cuda")])
        );
        assert!(bind(&mut input, &queues, &compute).is_err());
        let mut empty = Input::default();
        let unnamed = BTreeMap::from([("gpu:0".to_string(), String::new())]);
        assert!(bind(&mut empty, &unnamed, &compute).is_err());
    }

    #[test]
    fn a_release_cannot_shadow_a_device_provider() {
        let mut input = Input::default();
        input.exports.insert(
            export_id("cuda"),
            Export {
                offers: Contract::named("rows", 1.try_into().unwrap()),
                devices: vec![],
                requires_slots: BTreeMap::new(),
                warmup: None,
            },
        );
        let queues = BTreeMap::from([("gpu:0".to_string(), "cuda".to_string())]);
        assert!(bind(&mut input, &queues, &["gpu:0".into()]).is_err());
    }
}
