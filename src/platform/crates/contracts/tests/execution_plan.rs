use contracts::Plan;
use serde_json::{json, Value};

fn plan() -> Value {
    json!({"id":"p","model":"any","tasks":["run"],"plugin":"native",
    "compute":["gpu"],"resident_mib":{},"session_mib":{},"work_mib":{},
    "state_spec":{"groups":[{"kind":"recurrent","layers":1,"bytes_per_seq":4,"dtype":"f32","format":"scalar"}]},
    "execution_plan":{"version":1,"states":{"carry":{"group":0,"recovery":"exact"}},
        "tasks":{"run":{"entry":"open","phases":{
            "open":{"nodes":[{"id":"seed","op":"initial","write":"carry"}],"next":["update"],"terminal":false},
            "update":{"nodes":[{"id":"a","op":"step","reads":["carry"],"write":"carry"},
                 {"id":"b","op":"emit","inputs":["a"]}],"next":["update"],"terminal":true}
        }}}}})
}

fn valid(v: Value) -> bool {
    serde_json::from_value::<Plan>(v).is_ok_and(|p| p.validate_execution_plan().is_ok())
}

#[test]
fn accepts_loops_and_distinguishes_full_history_from_fixed_state() {
    let mut p = plan();
    assert!(valid(p.clone()));
    p["execution_plan"]["states"]["carry"]["recovery"] = json!("truncate");
    assert!(!valid(p.clone()));
    p["state_spec"]["groups"][0] = json!({"kind":"paged_kv","layers":1,"bytes_per_token":4,"page_tokens":16,"dtype":"f32","format":"paged"});
    assert!(valid(p));
}

#[test]
fn rejects_broken_dependencies_and_control_flow() {
    for (path, replacement) in [
        ("/execution_plan/version", json!(2)),
        ("/tasks", json!(["unknown"])),
        ("/execution_plan/states/carry/group", json!(1)),
        ("/execution_plan/tasks/run/entry", json!("update")),
        (
            "/execution_plan/tasks/run/phases/open/next",
            json!(["missing"]),
        ),
        (
            "/execution_plan/tasks/run/phases/update/terminal",
            json!(false),
        ),
        (
            "/execution_plan/tasks/run/phases/update/nodes/1/id",
            json!("a"),
        ),
        (
            "/execution_plan/tasks/run/phases/update/nodes/1/inputs",
            json!(["b"]),
        ),
        (
            "/execution_plan/tasks/run/phases/update/nodes/0/reads",
            json!(["unknown"]),
        ),
    ] {
        let mut p = plan();
        *p.pointer_mut(path).unwrap() = replacement;
        assert!(!valid(p), "{path}");
    }
    for field in ["slot", "write", "typo"] {
        let mut p = plan();
        p["execution_plan"]["tasks"]["run"]["phases"]["update"]["nodes"][1][field] = json!("carry");
        assert!(!valid(p), "{field}");
    }
}

#[test]
fn reuse_requires_a_closed_read_only_subgraph() {
    let mut p = plan();
    let nodes = "/execution_plan/tasks/run/phases/update/nodes";
    *p.pointer_mut(nodes).unwrap() = json!([
        {"id":"seed","op":"read","reads":["carry"],"reuse":"dependencies"},
        {"id":"scale","op":"mul","inputs":["seed"],"reuse":"dependencies"},
        {"id":"output","op":"step","inputs":["scale"],"write":"carry"}
    ]);
    assert!(valid(p.clone()));
    for (i, mode) in [
        (0, json!(null)),
        (1, json!("always")),
        (2, json!("dependencies")),
    ] {
        let mut bad = p.clone();
        bad.pointer_mut(nodes).unwrap()[i]["reuse"] = mode;
        assert!(!valid(bad));
    }
}
