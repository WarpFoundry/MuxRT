//! The Python registry (`runtime.operator_registry`) resolves the same cases. Both read this file.
use plugin_core::operators::{
    resolve, Capability, Choice, Lock, Rejection, Requirement, LOCK_VERSION,
};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    requirements: Vec<Requirement>,
    capabilities: Vec<Capability>,
    #[serde(default)]
    lock: Option<BTreeMap<String, Choice>>,
    #[serde(default)]
    rejections: Option<Vec<Rejection>>,
}

#[test]
fn the_resolver_matches_the_shared_cases() {
    let cases: Vec<Case> = serde_json::from_str(include_str!("operator_cases.json")).unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let got = resolve(&case.requirements, &case.capabilities);
        match (case.lock, case.rejections) {
            (Some(operators), None) => {
                let lock = got.unwrap_or_else(|e| panic!("{}: {e:?}", case.name));
                assert_eq!(
                    lock,
                    Lock {
                        version: LOCK_VERSION,
                        operators
                    },
                    "{}",
                    case.name
                );
                assert_eq!(
                    Lock::from_json(&lock.to_json()).unwrap(),
                    lock,
                    "{}",
                    case.name
                );
            }
            (None, Some(rejections)) => assert_eq!(got.unwrap_err(), rejections, "{}", case.name),
            _ => panic!("{}: a case expects either a lock or rejections", case.name),
        }
    }
}
