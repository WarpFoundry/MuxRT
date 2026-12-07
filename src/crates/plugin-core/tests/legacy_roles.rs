//! The Python planner keeps its own copy of the legacy role table. Both read this file.
use plugin_core::legacy::ROLES;
use serde_json::Value;
use std::collections::BTreeMap;

#[test]
fn the_role_table_matches_the_shared_file() {
    let shared: Value = serde_json::from_str(include_str!("legacy_roles.json")).unwrap();
    let shared: BTreeMap<String, String> = serde_json::from_value(shared).unwrap();
    let own: BTreeMap<String, String> = ROLES
        .iter()
        .map(|r| (r.field.to_string(), r.contract.to_string()))
        .collect();
    assert_eq!(own, shared);
}
