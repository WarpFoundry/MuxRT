//! The Python planner keeps its own copy of the legacy role table. Both read this file.
use plugin_core::legacy::ROLES;
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize, PartialEq, Debug)]
struct Row {
    contract: String,
    needs_probe: bool,
}

#[test]
fn the_role_table_matches_the_shared_file() {
    let shared: BTreeMap<String, Row> =
        serde_json::from_str(include_str!("legacy_roles.json")).unwrap();
    let own: BTreeMap<String, Row> = ROLES
        .iter()
        .map(|r| {
            (
                r.field.to_string(),
                Row {
                    contract: r.contract.to_string(),
                    needs_probe: r.needs_probe,
                },
            )
        })
        .collect();
    assert_eq!(own, shared);
}
