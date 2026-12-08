//! The Rust placement check must accept and reject exactly what the Python catalog planner did.
//! Cases are generated from `runtime.planning.stage_placement.check_stage_placement`.
//! The check runs through `Plan::validate_stage_backing`, the entry production admission uses.
use contracts::{MemoryBacking, Plan, StageComposition};
use serde_json::{json, Value};

fn backing(name: Option<&str>) -> MemoryBacking {
    match name {
        None | Some("unmanaged") => MemoryBacking::Unmanaged,
        Some(other) => serde_json::from_value(Value::String(other.into())).expect("known backing"),
    }
}

#[test]
fn rust_placement_matches_the_python_planner_on_every_case() {
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("stage_placement_cases.json")).unwrap();
    assert!(cases.len() >= 24);
    let mut mismatches = Vec::new();
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        let accepted = match serde_json::from_value::<StageComposition>(case["composition"].clone())
        {
            // The native plan reader rejects malformed declarations before placement runs.
            Err(_) => false,
            Ok(_) => {
                let plan: Plan = serde_json::from_value(json!({
                    "id": name, "model": "m", "tasks": [], "plugin": "p",
                    "compute": [case["device"]], "resident_mib": {}, "session_mib": {},
                    "work_mib": {}, "plugin_warmups": case["warmups"],
                    "stage_composition": case["composition"],
                }))
                .unwrap();
                plan.validate_stage_backing(backing(case["backing"].as_str()))
                    .is_ok()
            }
        };
        if accepted != case["accept"].as_bool().unwrap() {
            mismatches.push(format!("{name}: python={} rust={accepted}", case["accept"]));
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}
