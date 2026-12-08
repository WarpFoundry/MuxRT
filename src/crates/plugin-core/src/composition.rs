//! Declared composition (`Input`) and the bindings derived from it (`Plan`).
use crate::contract::{Cardinality, Contract};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

/// A consumer slot inside a node.
#[derive(Clone, Debug)]
pub struct Import {
    pub requires: Contract,
    /// The providers selected for the slot, in the order the consumer sees them.
    pub providers: Vec<String>,
    /// How many providers the slot binds; `providers` must fall inside the range.
    pub cardinality: Cardinality,
    /// The consumer only works with a provider that registered a startup probe.
    pub needs_warmup: bool,
}

impl Import {
    /// A slot that binds at most one provider.
    pub fn single(requires: Contract, provider: Option<String>, optional: bool) -> Import {
        Import {
            requires,
            providers: provider.into_iter().collect(),
            cardinality: Cardinality::from_optional(optional),
            needs_warmup: false,
        }
    }
}

/// A provider that can be bound to compatible slots.
#[derive(Clone, Debug)]
pub struct Export {
    pub offers: Contract,
    /// Exact devices (`gpu:0`) or device families (`gpu`).
    pub devices: Vec<String>,
    /// Slots of other nodes that must be bound, each with a contract that satisfies the one named.
    pub requires_slots: BTreeMap<String, BTreeMap<String, Contract>>,
    /// The startup probe this provider registered, if any.
    pub warmup: Option<serde_json::Value>,
}

/// The composition a release declares. Provider IDs select implementations explicitly.
#[derive(Clone, Debug, Default)]
pub struct Input {
    pub nodes: BTreeMap<String, BTreeMap<String, Import>>,
    pub exports: BTreeMap<String, Export>,
}

/// `node -> slot -> provider id` for every single-provider slot that ended up bound.
pub type Bindings = BTreeMap<String, BTreeMap<String, String>>;
/// `node -> slot -> provider ids` for every multi-provider slot, in declaration order.
pub type MultiBindings = BTreeMap<String, BTreeMap<String, Vec<String>>>;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub bindings: Bindings,
    pub multi: MultiBindings,
}

impl Plan {
    /// Every `(node, slot, provider)` binding, single slots first.
    pub fn bound(&self) -> impl Iterator<Item = (&String, &String, &String)> {
        let single = self
            .bindings
            .iter()
            .flat_map(|(node, slots)| slots.iter().map(move |(slot, id)| (node, slot, id)));
        let multi = self.multi.iter().flat_map(|(node, slots)| {
            slots
                .iter()
                .flat_map(move |(slot, ids)| ids.iter().map(move |id| (node, slot, id)))
        });
        single.chain(multi)
    }

    /// Distinct providers bound at least once. A provider shared by several slots appears once.
    pub fn providers(&self) -> impl Iterator<Item = &String> {
        let mut seen = std::collections::BTreeSet::new();
        self.bound()
            .map(|(_, _, id)| id)
            .filter(move |id| seen.insert(*id))
    }
}

fn supports(export: &Export, device: &str) -> bool {
    let family = device.split(':').next().unwrap_or(device);
    export.devices.iter().any(|d| d == device || d == family)
}

impl Input {
    /// Combine two declarations into one that a single `plan` judges. Node names and provider
    /// IDs must not collide: a silent overwrite would let one declaration change the other.
    pub fn merge(mut self, other: Input) -> Result<Input> {
        for (node, slots) in other.nodes {
            ensure!(
                !node.starts_with('@'),
                "node {node} uses a reserved name; names starting with @ belong to the host"
            );
            ensure!(
                !self.nodes.contains_key(&node),
                "node {node} is declared twice"
            );
            self.nodes.insert(node, slots);
        }
        for (id, export) in other.exports {
            ensure!(
                !self.exports.contains_key(&id),
                "provider {id} is declared twice"
            );
            self.exports.insert(id, export);
        }
        Ok(self)
    }

    /// For each bound provider, the providers bound in the slots it requires.
    ///
    /// A provider that declares `requires_slots` consumes what another bound provider supplies,
    /// so it cannot outlive that provider. Order the result by dependency: a provider always
    /// appears after everything it depends on.
    pub fn dependencies(&self, plan: &Plan) -> Result<Vec<(String, Vec<String>)>> {
        let mut deps: BTreeMap<String, std::collections::BTreeSet<String>> = BTreeMap::new();
        for (node, slot, id) in plan.bound() {
            let required = &self
                .exports
                .get(id)
                .with_context(|| format!("{node}.{slot} is bound to undeclared provider {id}"))?
                .requires_slots;
            let entry = deps.entry(id.clone()).or_default();
            for (peer_node, peer_slots) in required {
                for peer_slot in peer_slots.keys() {
                    let bound = plan
                        .bindings
                        .get(peer_node)
                        .and_then(|s| s.get(peer_slot))
                        .with_context(|| {
                            format!(
                                "{id} at {node}.{slot} requires unbound {peer_node}.{peer_slot}"
                            )
                        })?;
                    if bound != id {
                        entry.insert(bound.clone());
                    }
                }
            }
        }
        let mut ordered: Vec<(String, Vec<String>)> = Vec::new();
        let mut placed = std::collections::BTreeSet::new();
        while ordered.len() < deps.len() {
            let before = ordered.len();
            for (id, needs) in &deps {
                if !placed.contains(id) && needs.iter().all(|n| placed.contains(n)) {
                    placed.insert(id.clone());
                    ordered.push((id.clone(), needs.iter().cloned().collect()));
                }
            }
            ensure!(
                ordered.len() > before,
                "providers depend on each other in a cycle"
            );
        }
        Ok(ordered)
    }

    /// Check every selected provider against its slot and the devices, then bind them.
    pub fn plan(&self, compute: &[String]) -> Result<Plan> {
        let mut plan = Plan::default();
        for (node, slots) in &self.nodes {
            for (slot, import) in slots {
                ensure!(
                    !node.is_empty() && !slot.is_empty() && !import.requires.name.is_empty(),
                    "empty stage, slot or contract name"
                );
                let count = import.providers.len();
                ensure!(
                    import.cardinality.is_valid(),
                    "{node}.{slot} declares an unsatisfiable provider count"
                );
                if count == 0 && import.cardinality.min() > 0 {
                    anyhow::bail!("missing provider for {node}.{slot}");
                }
                ensure!(
                    import.cardinality.admits(count),
                    "{node}.{slot} binds {count} providers, outside {:?}",
                    import.cardinality
                );
                let mut seen = std::collections::BTreeSet::new();
                for id in &import.providers {
                    ensure!(seen.insert(id), "{node}.{slot} binds {id} twice");
                    self.check(node, slot, import, id, compute)?;
                }
                if let Cardinality::Many { .. } = import.cardinality {
                    if count > 0 {
                        plan.multi
                            .entry(node.clone())
                            .or_default()
                            .insert(slot.clone(), import.providers.clone());
                    }
                } else if let Some(id) = import.providers.first() {
                    plan.bindings
                        .entry(node.clone())
                        .or_default()
                        .insert(slot.clone(), id.clone());
                }
            }
        }
        Ok(plan)
    }

    /// Check one selected provider against its slot, the devices and the peers it requires.
    fn check(
        &self,
        node: &str,
        slot: &str,
        import: &Import,
        id: &String,
        compute: &[String],
    ) -> Result<()> {
        let export = self
            .exports
            .get(id)
            .with_context(|| format!("unknown provider {id} for {node}.{slot}"))?;
        import.requires.validate()?;
        export.offers.validate()?;
        ensure!(
            !id.is_empty() && import.requires.accepts(&export.offers),
            "incompatible contract at {node}.{slot} for {id}"
        );
        ensure!(
            !import.needs_warmup || export.warmup.is_some(),
            "{slot} requires a registered startup probe for {id}"
        );
        ensure!(
            !compute.is_empty() && compute.iter().all(|d| supports(export, d)),
            "provider {id} does not support {compute:?} at {node}.{slot}"
        );
        for (peer_node, peer_slots) in &export.requires_slots {
            for (peer_slot, required) in peer_slots {
                let peer = self.nodes.get(peer_node).and_then(|s| s.get(peer_slot));
                ensure!(
                    peer.is_some_and(|s| s.cardinality.max() == 1
                        && !s.providers.is_empty()
                        && required.accepts(&s.requires)),
                    "provider {id} at {node}.{slot} requires bound slot {peer_node}.{peer_slot} with contract {required:?}"
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contract(layout: &str) -> Contract {
        let mut c = Contract::named("rows", 1.try_into().unwrap());
        c.attributes.insert("layout".into(), layout.into());
        c
    }

    fn export(layout: &str, devices: &[&str]) -> Export {
        Export {
            offers: contract(layout),
            devices: devices.iter().map(|d| d.to_string()).collect(),
            requires_slots: BTreeMap::new(),
            warmup: None,
        }
    }

    fn import(layout: &str, provider: Option<&str>, cardinality: Cardinality) -> Import {
        Import {
            requires: contract(layout),
            providers: provider.into_iter().map(str::to_owned).collect(),
            cardinality,
            needs_warmup: false,
        }
    }

    fn input(slots: Vec<(&str, &str, Import)>, exports: Vec<(&str, Export)>) -> Input {
        let mut input = Input::default();
        for (node, slot, import) in slots {
            input
                .nodes
                .entry(node.into())
                .or_default()
                .insert(slot.into(), import);
        }
        input.exports = exports
            .into_iter()
            .map(|(id, e)| (id.to_owned(), e))
            .collect();
        input
    }

    #[test]
    fn unbound_optional_slot_is_skipped_but_required_slot_fails() {
        let exports = vec![("p", export("padded", &["cuda"]))];
        let optional = input(
            vec![("a", "x", import("padded", None, Cardinality::ZeroOrOne))],
            exports.clone(),
        );
        assert!(optional
            .plan(&["cuda:0".into()])
            .unwrap()
            .bindings
            .is_empty());
        let required = input(
            vec![("a", "x", import("padded", None, Cardinality::One))],
            exports,
        );
        assert!(required.plan(&["cuda:0".into()]).is_err());
    }

    #[test]
    fn provider_shared_by_two_slots_is_reported_once() {
        let imports = vec![
            ("a", "x", import("padded", Some("p"), Cardinality::One)),
            ("b", "y", import("padded", Some("p"), Cardinality::One)),
        ];
        let plan = input(imports, vec![("p", export("padded", &["cuda"]))])
            .plan(&["cuda:0".into()])
            .unwrap();
        assert_eq!(plan.bindings.len(), 2);
        assert_eq!(plan.providers().collect::<Vec<_>>(), ["p"]);
    }

    #[test]
    fn every_compute_device_must_be_supported() {
        let i = input(
            vec![("a", "x", import("padded", Some("p"), Cardinality::One))],
            vec![("p", export("padded", &["cuda"]))],
        );
        assert!(i.plan(&["cuda:0".into(), "cuda:1".into()]).is_ok());
        assert!(i.plan(&["cuda:0".into(), "cpu:0".into()]).is_err());
        assert!(i.plan(&[]).is_err());
    }

    #[test]
    fn an_import_that_needs_a_probe_rejects_a_provider_without_one() {
        let mut needy = import("padded", Some("p"), Cardinality::One);
        needy.needs_warmup = true;
        let mut probed = export("padded", &["cuda"]);
        let unprobed = probed.clone();
        probed.warmup = Some(serde_json::json!({"prompt": [1]}));
        let with = |e: Export| input(vec![("a", "x", needy.clone())], vec![("p", e)]);
        assert!(with(probed).plan(&["cuda:0".into()]).is_ok());
        let error = with(unprobed).plan(&["cuda:0".into()]).unwrap_err();
        assert!(format!("{error:#}").contains("requires a registered startup probe"));
    }

    #[test]
    fn merging_refuses_a_name_declared_twice_and_plans_both_halves_at_once() {
        let one = input(
            vec![("a", "x", import("rows", Some("p"), Cardinality::One))],
            vec![("p", export("rows", &["cuda"]))],
        );
        let two = input(
            vec![("b", "y", import("rows", Some("q"), Cardinality::One))],
            vec![("q", export("rows", &["cuda"]))],
        );
        let merged = one.clone().merge(two.clone()).unwrap();
        let plan = merged.plan(&["cuda:0".into()]).unwrap();
        assert_eq!(plan.bindings.len(), 2);
        assert!(format!("{:#}", one.clone().merge(one).unwrap_err()).contains("declared twice"));
        let clash = input(vec![], vec![("p", export("rows", &["cuda"]))]);
        assert!(two.merge(clash.clone()).is_ok());
        assert!(input(vec![], vec![("p", export("rows", &["cuda"]))])
            .merge(clash)
            .is_err());
    }

    #[test]
    fn dependencies_follow_requires_slots_and_come_out_in_dependency_order() {
        let mut consumer = export("rows", &["cuda"]);
        consumer.requires_slots = BTreeMap::from([(
            "enc".into(),
            BTreeMap::from([("turn".into(), contract("rows"))]),
        )]);
        let i = input(
            vec![
                ("in", "prep", import("rows", Some("prep"), Cardinality::One)),
                (
                    "enc",
                    "turn",
                    import("rows", Some("encoder"), Cardinality::One),
                ),
            ],
            vec![("prep", consumer), ("encoder", export("rows", &["cuda"]))],
        );
        let plan = i.plan(&["cuda:0".into()]).unwrap();
        let deps = i.dependencies(&plan).unwrap();
        assert_eq!(
            deps,
            [
                ("encoder".to_string(), vec![]),
                ("prep".to_string(), vec!["encoder".to_string()])
            ]
        );
    }

    #[test]
    fn providers_that_need_each_other_are_a_cycle() {
        let need = |node: &str, slot: &str| {
            BTreeMap::from([(
                node.to_string(),
                BTreeMap::from([(slot.to_string(), contract("rows"))]),
            )])
        };
        let mut a = export("rows", &["cuda"]);
        a.requires_slots = need("b", "y");
        let mut b = export("rows", &["cuda"]);
        b.requires_slots = need("a", "x");
        let i = input(
            vec![
                ("a", "x", import("rows", Some("pa"), Cardinality::One)),
                ("b", "y", import("rows", Some("pb"), Cardinality::One)),
            ],
            vec![("pa", a), ("pb", b)],
        );
        let plan = i.plan(&["cuda:0".into()]).unwrap();
        assert!(format!("{:#}", i.dependencies(&plan).unwrap_err()).contains("cycle"));
    }

    #[test]
    fn a_multi_provider_slot_binds_every_selected_provider_in_order() {
        let many = Cardinality::Many { min: 1, max: 2 };
        let slot = |ids: &[&str]| {
            let mut i = import("rows", None, many);
            i.providers = ids.iter().map(|s| s.to_string()).collect();
            input(
                vec![("a", "x", i)],
                vec![
                    ("p", export("rows", &["cuda"])),
                    ("q", export("rows", &["cuda"])),
                    ("r", export("packed", &["cuda"])),
                ],
            )
        };
        let cuda = ["cuda:0".to_string()];
        let plan = slot(&["q", "p"]).plan(&cuda).unwrap();
        assert!(plan.bindings.is_empty());
        assert_eq!(plan.multi["a"]["x"], ["q", "p"]);
        assert_eq!(plan.providers().collect::<Vec<_>>(), ["q", "p"]);
        let error = |ids: &[&str]| format!("{:#}", slot(ids).plan(&cuda).unwrap_err());
        assert!(error(&[]).contains("missing provider"));
        assert!(error(&["p", "q", "p"]).contains("outside"));
        assert!(error(&["p", "p"]).contains("twice"));
        assert!(error(&["p", "r"]).contains("incompatible contract"));
        let mut empty = import("rows", None, Cardinality::Many { min: 0, max: 0 });
        empty.providers.clear();
        let invalid = input(vec![("a", "x", empty)], vec![]);
        assert!(format!("{:#}", invalid.plan(&cuda).unwrap_err()).contains("unsatisfiable"));
        let optional = input(
            vec![(
                "a",
                "x",
                import("rows", None, Cardinality::Many { min: 0, max: 3 }),
            )],
            vec![],
        );
        assert_eq!(optional.plan(&cuda).unwrap(), Plan::default());
    }

    #[test]
    fn a_binding_to_an_undeclared_provider_is_an_error_not_a_panic() {
        let i = input(vec![], vec![]);
        let plan = Plan {
            bindings: BTreeMap::from([(
                "a".into(),
                BTreeMap::from([("x".into(), "ghost".into())]),
            )]),
            ..Plan::default()
        };
        assert!(format!("{:#}", i.dependencies(&plan).unwrap_err())
            .contains("undeclared provider ghost"));
    }

    #[test]
    fn host_reserved_node_names_cannot_be_merged_in() {
        let mut squatter = Input::default();
        squatter.nodes.insert("@mine".into(), BTreeMap::new());
        assert!(
            format!("{:#}", Input::default().merge(squatter).unwrap_err())
                .contains("reserved name")
        );
    }

    #[test]
    fn layout_mismatch_is_rejected() {
        let i = input(
            vec![("a", "x", import("padded", Some("p"), Cardinality::One))],
            vec![("p", export("packed", &["cuda"]))],
        );
        assert!(i.plan(&["cuda:0".into()]).is_err());
    }
}
