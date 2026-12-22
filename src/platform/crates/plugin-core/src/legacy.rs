//! Read-only translation of the pre-registry plugin declarations into typed exports.
//!
use crate::composition::{Export, Import, Input};
use crate::contract::{Cardinality, Contract};
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::{collections::BTreeMap, num::NonZeroU32};

/// One legacy field and the contract it exports.
#[derive(Clone, Copy, Debug)]
pub struct Role {
    pub field: &'static str,
    pub contract: &'static str,
    /// The role only works once a startup probe is registered for it.
    pub needs_probe: bool,
}

/// Every legacy field that declares an implementation, in the order they are read.
pub const ROLES: [Role; 4] = [
    Role {
        field: "task_runner",
        contract: "task.runner",
        needs_probe: false,
    },
    Role {
        field: "speculative_decoding",
        contract: "decode.verify",
        needs_probe: true,
    },
    Role {
        field: "result_encoder",
        contract: "result.encoder",
        needs_probe: false,
    },
    Role {
        field: "stage_entrypoints",
        contract: "stage.entrypoint",
        needs_probe: false,
    },
];

fn contract(name: &str) -> Contract {
    Contract::named(name, NonZeroU32::MIN)
}

/// Node that holds the whole-worker roles. The `@` keeps it apart from any stage a package names.
pub const WORKER_NODE: &str = "@worker";

/// Provider ID of a whole-worker role inside a combined [`Input`].
pub fn role_provider(field: &str) -> String {
    format!("{WORKER_NODE}.{field}")
}

/// Every `stage_entrypoints` key must name a provider the release declares. An entry for an
/// unknown provider could never be bound and is almost always a typo.
pub fn check_entrypoint_owners<'a>(
    options: &Value,
    providers: impl IntoIterator<Item = &'a str>,
) -> Result<()> {
    let Some(entries) = options.get("stage_entrypoints") else {
        return Ok(());
    };
    let entries = entries
        .as_object()
        .context("stage_entrypoints must map declared stage provider IDs to entrypoints")?;
    let known: std::collections::BTreeSet<&str> = providers.into_iter().collect();
    if let Some(unknown) = entries.keys().find(|k| !known.contains(k.as_str())) {
        bail!("stage_entrypoints must map declared stage provider IDs to entrypoints: {unknown} is not declared");
    }
    Ok(())
}

/// Express the whole-worker roles a target declares as an [`Input`], so one planner judges them.
///
/// Each declared role is a node slot that requires the role's contract and is bound to the
/// export the same declaration provides. The role needs a startup probe when the table says so,
/// and the export carries the probe the plan registered for it. `stage_entrypoints` is not
/// here: its providers are bound by the stage composition.
pub fn input(
    options: &Value,
    result_encoder: Option<&str>,
    probes: &BTreeMap<String, Value>,
    compute: &[String],
) -> Input {
    let mut input = Input::default();
    for role in ROLES.iter().filter(|r| r.field != "stage_entrypoints") {
        let declared = if role.field == "result_encoder" {
            result_encoder.is_some()
        } else {
            options.get(role.field).is_some()
        };
        if !declared {
            continue;
        }
        input.nodes.entry(WORKER_NODE.into()).or_default().insert(
            role.field.into(),
            Import {
                requires: contract(role.contract),
                providers: vec![role_provider(role.field)],
                cardinality: Cardinality::One,
                needs_warmup: role.needs_probe,
            },
        );
        input.exports.insert(
            role_provider(role.field),
            Export {
                offers: contract(role.contract),
                devices: compute.to_vec(),
                requires_slots: BTreeMap::new(),
                warmup: probes.get(role.field).cloned(),
            },
        );
    }
    input
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_planner_rejects_a_role_that_needs_a_probe_when_none_is_registered() {
        let compute = vec!["cpu:0".to_string()];
        let options = json!({"speculative_decoding": {"entrypoint": "s:a"}, "task_runner": {"entrypoint": "t:a"}});
        let none = BTreeMap::new();
        let error = input(&options, None, &none, &compute)
            .plan(&compute)
            .unwrap_err();
        assert!(format!("{error:#}")
            .contains("speculative_decoding requires a registered startup probe"));
        let probed = BTreeMap::from([("speculative_decoding".to_string(), json!({}))]);
        let plan = input(&options, None, &probed, &compute)
            .plan(&compute)
            .unwrap();
        assert_eq!(plan.providers().count(), 2);
        let runner_only = json!({"task_runner": {"entrypoint": "t:a"}});
        assert!(input(&runner_only, None, &none, &compute)
            .plan(&compute)
            .is_ok());
        assert!(input(&Value::Null, None, &none, &compute)
            .plan(&compute)
            .is_ok());
    }

    #[test]
    fn a_declared_result_encoder_binds_without_a_probe() {
        let compute = vec!["cpu:0".to_string()];
        let plan = input(
            &Value::Null,
            Some("pkg.enc:encode"),
            &BTreeMap::new(),
            &compute,
        )
        .plan(&compute)
        .unwrap();
        assert_eq!(
            plan.bindings[WORKER_NODE]["result_encoder"],
            "@worker.result_encoder"
        );
    }

    #[test]
    fn a_stage_entrypoint_must_belong_to_a_declared_provider() {
        let options = json!({"stage_entrypoints": {"known": "a:f", "typo": "b:g"}});
        assert!(check_entrypoint_owners(&options, ["known", "typo", "more"]).is_ok());
        let error = check_entrypoint_owners(&options, ["known"]).unwrap_err();
        assert!(format!("{error:#}").contains("typo is not declared"));
        assert!(check_entrypoint_owners(&Value::Null, []).is_ok());
        assert!(check_entrypoint_owners(&json!({"stage_entrypoints": []}), []).is_err());
    }

    #[test]
    fn a_package_naming_the_worker_node_is_refused_instead_of_overwriting_a_role() {
        let compute = vec!["cpu:0".to_string()];
        let role = input(
            &json!({"task_runner": {"entrypoint": "t:a"}}),
            None,
            &BTreeMap::new(),
            &compute,
        );
        assert!(role.clone().merge(Input::default()).is_ok());
        let mut squatter = Input::default();
        squatter.nodes.insert(WORKER_NODE.into(), BTreeMap::new());
        let error = role.clone().merge(squatter).unwrap_err();
        assert!(format!("{error:#}").contains("reserved name"));
        assert!(role.clone().merge(role).is_err());
    }
}
