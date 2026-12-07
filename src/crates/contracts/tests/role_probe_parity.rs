//! The Rust role-probe rule must give the Python planner's verdict on every shared case.
use plugin_core::legacy::missing_probe;
use serde_json::Value;

#[test]
fn rust_role_probe_rule_matches_the_python_planner_on_every_case() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("role_probe_cases.json")).unwrap();
    assert!(cases.len() >= 8);
    let mut mismatches = Vec::new();
    for case in &cases {
        let target = &case["target"];
        let registered = target["plugin_warmups"].as_object();
        let accepted =
            missing_probe(target, |id| registered.is_some_and(|m| m.contains_key(id))).is_none();
        if accepted != case["accept"].as_bool().unwrap() {
            mismatches.push(format!(
                "{}: python={} rust={accepted}",
                case["name"], case["accept"]
            ));
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}
