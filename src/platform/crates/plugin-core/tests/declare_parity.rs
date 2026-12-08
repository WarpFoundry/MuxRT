//! `declare::configure` must compile every recorded declaration to the same plan data, or fail
//! with the same message, as `runtime.planning.plugins.configure_plugins`. Both read
//! `tests/fixtures/configure_plugins_cases.json`, which was recorded from the original planner.
use plugin_core::declare::configure;
use serde_json::Value;

#[test]
fn every_recorded_case_compiles_or_fails_as_the_python_planner_did() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../../tests/fixtures/configure_plugins_cases.json"
    );
    let recorded: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let release = recorded["release"].as_object().unwrap();
    let cases = recorded["cases"].as_array().unwrap();
    assert!(cases.len() >= 36);
    let mut mismatches = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let mut plan = case["plan"].as_object().unwrap().clone();
        let target = case["target"].as_object().unwrap();
        let outcome = configure(&mut plan, target, release);
        match (&case["expect"]["error"], outcome) {
            (Value::String(expected), Err(error)) => {
                let message = expected
                    .split_once(": ")
                    .map_or(expected.as_str(), |(_, m)| m);
                if format!("{error:#}") != message {
                    mismatches.push(format!("{name}: expected {message:?}, got {error:#}"));
                }
            }
            (Value::String(expected), Ok(())) => mismatches.push(format!(
                "{name}: expected failure {expected:?}, but it compiled"
            )),
            (Value::Null, Ok(())) => {
                if Value::Object(plan.clone()) != case["expect"]["plan"] {
                    mismatches.push(format!("{name}: plan differs: {}", Value::Object(plan)));
                }
            }
            (_, Err(error)) => mismatches.push(format!("{name}: unexpected error {error:#}")),
            (other, Ok(())) => mismatches.push(format!("{name}: bad expectation {other}")),
        }
    }
    assert!(mismatches.is_empty(), "\n{}", mismatches.join("\n"));
}
