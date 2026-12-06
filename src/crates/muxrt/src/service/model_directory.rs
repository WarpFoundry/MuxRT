//! Describe executable plans for clients, using the dispatcher's current device inventory.
use contracts::{Catalog, Plan};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn snapshot(catalog: &Catalog) -> Value {
    let mut models = BTreeMap::<_, BTreeSet<_>>::new();
    let mut revisions = BTreeMap::<_, BTreeSet<_>>::new();
    let mut plans = Map::new();
    for accounting in &catalog.plans {
        if !accounting.compatible(catalog) {
            continue;
        }
        // Fixed accounting folds the worker's shape-specific budgets into one reservation.
        let plan = accounting.for_worker();
        plans.insert(plan.id.clone(), describe(plan));
        models.entry(&plan.model).or_default().extend(&plan.tasks);
        if let Some(revision) = plan.revision() {
            revisions.entry(&plan.model).or_default().insert(revision);
        }
    }
    let mut directory = json!({"models":models,"revisions":revisions});
    directory["plans"] = Value::Object(plans);
    directory
}

fn describe(plan: &Plan) -> Value {
    let mut description = json!({
        "model":plan.model, "revision":plan.revision(), "profile":plan.profile,
        "tasks":plan.tasks, "compute":plan.compute, "input_equals":plan.input_equals
    });
    if let Some(selection) = plan.options.get("muxrt_resolution") {
        description["resolution"] = selection.clone();
    }
    if let Some(encoder) = &plan.result_encoder {
        description["result_encoder"] = json!(encoder);
    }
    if let Some(composition) = &plan.stage_composition {
        description["stage_bindings"] = json!(composition
            .resolve(&plan.compute)
            .expect("validated stage composition"));
    }
    if !plan.worker_cpus.is_empty() {
        description["worker_cpus"] = json!(plan.worker_cpus);
    }
    if !plan.input_workspace.is_empty() {
        description["input_workspace"] = json!(plan.input_workspace);
    }
    if !plan.input_max_items.is_empty() {
        description["input_max_items"] = json!(plan.input_max_items);
    }
    if !plan.input_optional.is_empty() {
        description["input_optional"] = json!(plan.input_optional);
    }
    description
}
