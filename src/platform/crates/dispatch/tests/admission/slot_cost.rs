use super::{catalog, done, job, step, Action, Dispatcher, Interactive};
use serde_json::json;

fn warmed(finish_ms: f64, steps: u64, bytes: u64, capacity: u32) -> Dispatcher {
    let mut c = catalog();
    c.plans[0].max_sessions = std::num::NonZeroUsize::new(3);
    let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
    let advance =
        |d: &mut Dispatcher, id: &str, remaining, size, telemetry: serde_json::Value, ms| {
            let action = step(d, id);
            let mut p = json!({"phase":"compute","tokens":1,"telemetry":telemetry});
            p["telemetry"]["state_slot"] = json!({"index":0,"capacity":capacity,"bytes":size});
            if remaining == 0 {
                p["output"] = json!(true);
            } else {
                p["remaining_steps"] = json!(remaining);
                p["next_phase"] = json!("compute");
            }
            d.complete(&action, serde_json::from_value(p).unwrap(), ms);
        };
    d.add(job("background", "large", 0)).unwrap();
    advance(&mut d, "background", steps + 2, 64, json!({}), 1.);
    d.add(job("first", "large", 8)).unwrap();
    advance(
        &mut d,
        "first",
        0,
        0,
        json!({"slot_saved_bytes":64,"slot_save_ms":20.}),
        21.,
    );
    advance(
        &mut d,
        "background",
        steps + 1,
        64,
        json!({"slot_restored_bytes":64,"slot_restore_ms":15.}),
        16.,
    );
    advance(&mut d, "background", steps, bytes, json!({}), finish_ms);
    d
}

#[test]
fn slot_cost_finishes_one_last_turn_before_more_expensive_save() {
    let mut d = warmed(1., 1, 64, 1);
    d.add(job("arrival", "large", 8)).unwrap();
    let last = step(&mut d, "background");
    let event = &d.instances()["instances"]["large"]["lifecycle"]["last_slot_finish"];
    assert_eq!(event["finish_ms"], 1.);
    assert_eq!(event["save_ms"], 20.);
    assert_eq!(event["restore_ms"], 15.);
    assert_eq!(event["finishing_request"], "background");
    assert_eq!(event["waiting_request"], "arrival");
    done(&mut d, &last, true);
    assert!(matches!(
        step(&mut d, "arrival"),
        Action::Step { start: Some(_), .. }
    ));
}

#[test]
fn slot_cost_keeps_priority_without_a_clear_foreground_saving() {
    for (ms, steps, bytes, slots, deadline) in [
        (24., 1, 64, 1, None), // below round-trip, above foreground save
        (1., 2, 64, 1, None),
        (1., 1, 65, 1, None), // no sample for the new size
        (1., 1, 64, 2, None), // a free slot
        (1., 1, 64, 1, Some(5000)),
    ] {
        let mut d = warmed(ms, steps, bytes, slots);
        let mut arrival = job("arrival", "large", 8);
        arrival.deadline_ms = deadline;
        d.add(arrival).unwrap();
        let a = d.next_action().unwrap();
        assert!(
            matches!(&a, Action::Step{id, ..} if id=="arrival"),
            "{ms} {steps} {bytes} {slots} {deadline:?} {a:?}"
        );
    }
}

#[test]
fn slot_cost_charges_return_transfer_only_to_peers() {
    use dispatch::policy::{Policy, SlotCost};
    let mut cost = SlotCost {
        waited_ms: 2.,
        finish_ms: 8.,
        save_ms: 7.,
        restore_ms: 5.,
        foreground: false,
    };
    let request = job("peer", "large", 0);
    assert!(Interactive.prefer_slot_finish(&request, &cost));
    assert!(!super::RoundRobin.prefer_slot_finish(&request, &cost));
    cost.foreground = true;
    assert!(!Interactive.prefer_slot_finish(&request, &cost));
    cost.foreground = false;
    cost.waited_ms = 4.;
    assert!(!Interactive.prefer_slot_finish(&request, &cost));
}
