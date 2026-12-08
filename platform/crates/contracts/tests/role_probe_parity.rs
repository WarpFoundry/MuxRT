//! The Rust role-probe rule must give the Python planner's verdict on every shared case.
use plugin_core::legacy::input;
use serde_json::Value;

#[test]
fn rust_role_probe_rule_matches_the_python_planner_on_every_case() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("role_probe_cases.json")).unwrap();
    assert!(cases.len() >= 8);
    let mut mismatches = Vec::new();
    for case in &cases {
        let target = &case["target"];
        let probes = target["plugin_warmups"]
            .as_object()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        let compute = vec!["cpu:0".to_string()];
        let accepted = input(target, None, &probes, &compute)
            .plan(&compute)
            .is_ok();
        if accepted != case["accept"].as_bool().unwrap() {
            mismatches.push(format!(
                "{}: python={} rust={accepted}",
                case["name"], case["accept"]
            ));
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}
