use contracts::{Catalog, Progress, Request};
use dispatch::{
    policy::{Interactive, ResidentInteractive, RoundRobin},
    queue::{Action, Dispatcher},
};
use serde_json::{json, Value};

fn plan(id: &str, device: &str, memory: u64) -> Value {
    json!({"id":id,"model":id,"tasks":["test"],"plugin":"p","compute":[device],
        "resident_mib":{device:memory},"session_mib":{device:5},"work_mib":{device:5},
        "context":64,"chunk":4})
}
fn catalog() -> Catalog {
    serde_json::from_value(json!({"version":1,"devices":{"gpu":100,"cpu":100},
        "plugins":{"p":{"program":"unused"}},
        "plans":[plan("large","gpu",80),plan("other","gpu",70),plan("small","cpu",50)]}))
    .unwrap()
}
fn job(id: &str, model: &str, priority: i32) -> Request {
    serde_json::from_value(
        json!({"id":id,"model":model,"task":"test","priority":priority,"trace":true}),
    )
    .unwrap()
}
fn step(d: &mut Dispatcher, id: &str) -> Action {
    let a = d.next_action().unwrap();
    assert!(matches!(&a,Action::Step{id:i,..} if i==id));
    a
}
fn done(d: &mut Dispatcher, a: &Action, finished: bool) {
    d.complete(
        a,
        Progress {
            remaining_steps: None,
            batch_key: None,
            work: None,
            delta: None,
            input_boundary: None,
            next_phase: None,
            telemetry: Default::default(),
            phase: "step".into(),
            tokens: 1,
            output: finished.then_some(json!(true)),
        },
        1.,
    );
}
#[test]
fn separate_devices_run_concurrently_and_same_device_waits_for_boundary() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    d.add(job("background", "large", 0)).unwrap();
    let long = step(&mut d, "background");
    d.add(job("foreground", "large", 4)).unwrap();
    d.add(job("classify", "small", 0)).unwrap();
    let other = step(&mut d, "classify");
    assert!(d.next_action().is_none());
    done(&mut d, &long, false);
    let short = step(&mut d, "foreground");
    done(&mut d, &short, true);
    let resumed = step(&mut d, "background");
    assert!(matches!(
        resumed,
        Action::Step {
            start: None,
            cold: false,
            ..
        }
    ));
    done(&mut d, &other, true);
    done(&mut d, &resumed, true);
    assert!(d.idle());
}
#[test]
fn busy_replica_diagnostics_stay_with_their_request_in_one_admission_pass() {
    let mut c = catalog();
    c.plans[1].model = "large".into();
    let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
    let mut holder = job("holder", "large", 0);
    holder.plan = Some("large".into());
    d.add(holder).unwrap();
    let busy = step(&mut d, "holder");

    let mut urgent = job("waiting", "large", 8);
    urgent.deadline_ms = Some(10_000);
    d.add(urgent).unwrap();
    let mut independent = job("independent", "small", 0);
    independent.deadline_ms = Some(20_000);
    d.add(independent).unwrap();

    let mut observed = Vec::new();
    let selected = d
        .next_action_with_observer(|id, plan, reason| {
            if let dispatch::queue::AdmissionObservation::ComputeBusy { queue } = reason {
                observed.push((id.to_owned(), plan.to_owned(), queue.to_owned()));
            }
        })
        .unwrap();
    observed.sort();
    assert_eq!(
        observed,
        [
            ("waiting".into(), "large".into(), "gpu".into()),
            ("waiting".into(), "other".into(), "gpu".into()),
        ]
    );
    assert!(matches!(&selected, Action::Step { id, plan: 2, .. } if id == "independent"));
    done(&mut d, &selected, true);
    done(&mut d, &busy, true);
    let waiting = step(&mut d, "waiting");
    done(&mut d, &waiting, true);
    assert!(d.idle());
}

#[test]
fn eviction_requires_ack_and_cancellation_retains_active_reservation() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    d.add(job("a", "large", 0)).unwrap();
    let a = step(&mut d, "a");
    d.add(job("b", "other", 2)).unwrap();
    assert!(!d.cancel("a").unwrap());
    assert!(d.next_action().is_none());
    done(&mut d, &a, false);
    let cancel = d.next_action().unwrap();
    assert!(matches!(cancel, Action::Cancel { .. }));
    assert!(d.next_action().is_none());
    done(&mut d, &cancel, false);
    let evict = d.next_action().unwrap();
    assert!(matches!(evict, Action::Unload { .. }));
    assert!(d.next_action().is_none());
    done(&mut d, &evict, false);
    let b = step(&mut d, "b");
    done(&mut d, &b, true);
}
#[test]
fn alternative_policy_changes_order_without_changing_the_executor() {
    for (mut d, first) in [
        (
            Dispatcher::new(catalog(), Box::new(Interactive)).unwrap(),
            "second",
        ),
        (
            Dispatcher::new(catalog(), Box::new(RoundRobin)).unwrap(),
            "first",
        ),
    ] {
        d.add(job("first", "large", 0)).unwrap();
        d.add(job("second", "large", 2)).unwrap();
        step(&mut d, first);
    }
}

#[test]
fn request_can_pin_plan_devices_and_expire_before_loading() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    let mut req = job("expired", "large", 0);
    req.devices = vec!["cpu".into()];
    assert!(d.add(req.clone()).is_err());
    req.devices = vec!["gpu".into()];
    req.plan = Some("wrong".into());
    assert!(d.add(req.clone()).is_err());
    req.plan = Some("large".into());
    req.deadline_ms = Some(0);
    d.add(req).unwrap();
    assert_eq!(d.expire(), ["expired"]);
    assert!(d.next_action().is_none());
}
#[test]
fn transient_external_pressure_defers_admission_and_resumes_after_release() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    d.add(job("held", "large", 0)).unwrap();
    d.headroom.insert("gpu".into(), 20);
    assert!(d.next_action().is_none());
    d.headroom.insert("gpu".into(), 100);
    step(&mut d, "held");
}
#[test]
fn npu_and_tpu_are_explicit_protocol_targets_and_require_matching_features() {
    for device in ["npu:test", "tpu:test"] {
        let mut cat = catalog();
        cat.devices.insert(device.into(), 200);
        cat.features
            .insert(device.into(), vec!["test-abi-42".into()]);
        let mut p = plan("accelerated", device, 10);
        p["requires"] = json!({device:["test-abi-42"]});
        cat.plans.push(serde_json::from_value(p.clone()).unwrap());
        p["id"] = json!("incompatible");
        p["requires"] = json!({device:["wrong-abi"]});
        cat.plans.push(serde_json::from_value(p).unwrap());
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let mut j = job("test", "accelerated", 0);
        j.plan = Some("incompatible".into());
        assert!(d.add(j.clone()).is_err());
        j.plan = Some("accelerated".into());
        d.add(j).unwrap();
        step(&mut d, "test");
    }
}
#[test]
fn retirement_policy_can_favor_expensive_to_reload_instances() {
    let mut expensive: contracts::Plan = serde_json::from_value(plan("warm", "gpu", 10)).unwrap();
    expensive.load_ms = 5000;
    expensive.step_ms = 100;
    let mut cheap = expensive.clone();
    cheap.load_ms = 10;
    use dispatch::policy::Policy;
    assert!(Interactive.eviction_key(&expensive, 1) > Interactive.eviction_key(&cheap, 4));
    assert!(RoundRobin.eviction_key(&expensive, 1) < RoundRobin.eviction_key(&cheap, 4));
}

#[test]
fn bound_session_rechecks_headroom_with_next_phase_workspace() {
    let mut cat = catalog();
    let domain = "gpu".to_string();
    cat.plans[0]
        .phase_work_mib
        .insert("decode".into(), [(domain.clone(), 2)].into());
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("asr", "large", 0)).unwrap();
    let encode = step(&mut d, "asr");
    d.complete(
        &encode,
        Progress {
            remaining_steps: None,
            phase: "encode".into(),
            batch_key: None,
            work: None,
            delta: None,
            input_boundary: None,
            next_phase: Some("decode".into()),
            tokens: 0,
            telemetry: Value::Null,
            output: None,
        },
        1.,
    );
    d.observe_headroom(std::time::Instant::now(), [(domain.clone(), 1)].into());
    assert!(d.next_action().is_none());
    d.observe_headroom(std::time::Instant::now(), [(domain.clone(), 2)].into());
    let decode = step(&mut d, "asr");
    let (_, result) = d
        .complete(
            &decode,
            Progress {
                remaining_steps: None,
                phase: "decode".into(),
                batch_key: None,
                work: None,
                delta: None,
                input_boundary: None,
                next_phase: None,
                tokens: 1,
                telemetry: Value::Null,
                output: Some(json!(true)),
            },
            1.,
        )
        .unwrap();
    assert_eq!(result["trace"][0]["reserved_work_mib"][&domain], 5);
    assert_eq!(result["trace"][1]["reserved_work_mib"][&domain], 2);
}

#[test]
fn input_workspace_applies_only_to_matching_single_opens() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.input_workspace = serde_json::from_value(json!({"test":{"array":"/x~1y","tiers":[
        {"max_items":2,"work_mib":{"gpu":1}}]}}))
    .unwrap();
    let mut small = job("first", "large", 0);
    small.input = json!({"x/y":[1,2]});
    for data in [json!({"x/y":[1,2,3]}), json!({}), json!({"x/y":1})] {
        let mut request = small.clone();
        request.input = data;
        assert_eq!(p.opening_workspace(&request)["gpu"], 5);
    }
    p.batch.insert("test".into(), 2);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(small.clone()).unwrap();
    let cold = step(&mut d, "first");
    let (_, reply) = d
        .complete(
            &cold,
            serde_json::from_value(json!({"phase":"apply","output":1})).unwrap(),
            1.,
        )
        .unwrap();
    // An unspecified cold load retains its previous single-row peak.
    assert_eq!(reply["trace"][0]["reserved_work_mib"]["gpu"], 5);
    small.id = "second".into();
    d.add(small.clone()).unwrap();
    small.id = "peer".into();
    d.add(small).unwrap();
    let later = step(&mut d, "second");
    d.observe_headroom(std::time::Instant::now(), [("gpu".into(), 0)].into());
    assert!(matches!(d.coalesce(later.clone()), Action::Step { .. }));
    done(&mut d, &later, false);
    d.observe_headroom(std::time::Instant::now(), [("gpu".into(), 1)].into());
    // The next step has no new estimate. Its original input cannot reduce the full 5 MiB again.
    assert!(d.next_action().is_none());
}

#[test]
fn input_workspace_requires_unambiguous_thresholds_and_complete_physical_bounds() {
    for rule in [
        json!({"array":"x","tiers":[{"max_items":2,"work_mib":{"gpu":1}}]}),
        json!({"array":"","tiers":[]}),
        json!({"array":"","tiers":[{"max_items":2,"work_mib":{"gpu":1}},{"max_items":2,"work_mib":{"gpu":3}}]}),
        json!({"array":"","tiers":[{"max_items":2,"work_mib":{}}]}),
        json!({"array":"","tiers":[{"max_items":2,"work_mib":{"gpu":6}}]}),
    ] {
        let mut cat = catalog();
        cat.plans[0].input_workspace = serde_json::from_value(json!({"test":rule})).unwrap();
        assert!(Dispatcher::new(cat, Box::new(Interactive)).is_err());
    }
}

#[test]
fn current_row_workspace_requires_a_complete_estimate_within_the_single_row_limit() {
    let mut cat = catalog();
    let plan = &mut cat.plans[0];
    plan.work_mib = [("gpu".into(), 10), ("cpu".into(), 5)].into();
    plan.batch_work_mib = vec![[("gpu".into(), 4), ("cpu".into(), 2)].into()];
    plan.phase_work_mib.insert(
        "apply".into(),
        [("gpu".into(), 3), ("cpu".into(), 1)].into(),
    );
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("a", "large", 0)).unwrap();
    let mut a = step(&mut d, "a");
    for bound in [
        Value::Null,
        json!({"gpu":2}),
        json!({"gpu":2,"other":1}),
        json!({"gpu":2,"cpu":false}),
        json!({"gpu":5,"cpu":1}),
    ] {
        let row = |hint: Value| {
            serde_json::from_value(json!({"phase":"apply","next_phase":"apply",
                                "telemetry":{"next_work_mib":hint}}))
            .unwrap()
        };
        d.complete(&a, row(json!({"gpu":1,"cpu":0})), 1.);
        d.observe_headroom(
            std::time::Instant::now(),
            [("gpu".into(), 1), ("cpu".into(), 0)].into(),
        );
        let small = step(&mut d, "a");
        d.complete(&small, row(bound), 1.);
        assert!(d.next_action().is_none());
        d.observe_headroom(
            std::time::Instant::now(),
            [("gpu".into(), 3), ("cpu".into(), 1)].into(),
        );
        a = step(&mut d, "a");
    }
}

#[test]
fn migration_uses_the_restoring_workers_workspace_estimate() {
    let mut c = catalog();
    c.devices.insert("cpu:0".into(), 8);
    c.plans[0].resident_mib.insert("gpu".into(), 20);
    let mut dest = c.plans[0].clone();
    dest.id = "replica".into();
    c.plans.push(dest);
    c.prewarm = vec!["large".into(), "replica".into()];
    let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
    for i in [0, 3] {
        assert!(matches!(d.next_action(), Some(Action::Prewarm{plan}) if plan == i));
        d.loaded(i, 1., json!({"snapshot_group":"g"}));
        d.ready(i, Value::Null);
    }
    d.add(job("a", "large", 0)).unwrap();
    let a = step(&mut d, "a");
    let (first, second) = if a.plan() == 0 {
        ("large", "replica")
    } else {
        ("replica", "large")
    };
    let row =
        serde_json::from_value(json!({"phase":"apply","telemetry":{"next_work_mib":{"gpu":0}}}))
            .unwrap();
    d.complete(&a, row, 1.);
    for (target, report, required) in [
        (second, Value::Null, 5),
        (first, json!({"next_work_mib":{"gpu":2}}), 2),
    ] {
        d.observe_headroom(std::time::Instant::now(), [("gpu".into(), 65)].into());
        assert!(d.reserve_relocation("a", target, 1).unwrap().is_some());
        d.finish_relocation_with_report("a", true, 1., &report);
        d.observe_headroom(
            std::time::Instant::now(),
            [("gpu".into(), required - 1)].into(),
        );
        assert!(d.next_action().is_none());
        d.observe_headroom(std::time::Instant::now(), [("gpu".into(), required)].into());
        let next = step(&mut d, "a");
        done(&mut d, &next, false);
    }
}

#[test]
fn workers_on_distinct_devices_cannot_spend_the_same_host_headroom() {
    let mut cat = catalog();
    cat.plans[0].resident_mib.insert("cpu".into(), 30);
    // The logical host limit permits both plans, but the live sample permits only one.
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let sampled = std::time::Instant::now();
    d.observe_headroom(sampled, [("cpu".into(), 75)].into());
    d.add(job("first", "large", 0)).unwrap();
    let first = step(&mut d, "first");
    d.add(job("next", "small", 0)).unwrap();
    assert!(d.next_action().is_none());
    done(&mut d, &first, true);
    // A sample taken during loading can arrive after the acknowledgement.
    d.observe_headroom(sampled, [("cpu".into(), 75)].into());
    assert!(d.next_action().is_none());
    d.observe_headroom(std::time::Instant::now(), [("cpu".into(), 65)].into());
    step(&mut d, "next");
}

#[test]
fn trim_requires_ack_and_only_credits_confirmed_release() {
    for field in ["reclaimable_weight_mib", "reclaimable_mib"] {
        for confirmed in [0, 10, 30] {
            let mut cat = catalog();
            cat.plans[1].resident_mib.insert("gpu".into(), 35);
            let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
            d.add(job("generating", "large", 0)).unwrap();
            let first = step(&mut d, "generating");
            d.complete(
                &first,
                Progress {
                    remaining_steps: None,
                    phase: "prefill".into(),
                    batch_key: None,
                    work: None,
                    delta: None,
                    input_boundary: None,
                    next_phase: None,
                    tokens: 1,
                    output: None,
                    telemetry: json!({(field):{"gpu":40}}),
                },
                1.,
            );
            d.add(job("short", "other", 8)).unwrap();
            let trim = d.next_action().unwrap();
            let expected = match &trim {
                Action::TrimWeights {
                    plan: 0, mib: 30, ..
                } => "reclaimable_weight_mib",
                Action::TrimMemory {
                    plan: 0, mib: 30, ..
                } => "reclaimable_mib",
                _ => panic!("unexpected action {trim:?}"),
            };
            assert_eq!(field, expected);
            assert!(d.next_action().is_none());
            d.complete(
                &trim,
                Progress {
                    remaining_steps: None,
                    phase: "trim_weights".into(),
                    batch_key: None,
                    work: None,
                    delta: None,
                    input_boundary: None,
                    next_phase: None,
                    tokens: 0,
                    output: None,
                    telemetry: if confirmed == 0 {
                        json!({"released_mib":0,(field):{"gpu":40}})
                    } else {
                        json!({"released_mib":confirmed})
                    },
                },
                1.,
            );
            step(
                &mut d,
                if confirmed == 30 {
                    "short"
                } else {
                    "generating"
                },
            );
        }
    }
}

#[test]
fn cache_growth_requires_headroom_and_waiting_session_can_cancel() {
    for cancel in [false, true] {
        let mut cat = catalog();
        cat.plans[1].resident_mib.insert("gpu".into(), 35);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let report = |phase: &str, telemetry| Progress {
            remaining_steps: None,
            phase: phase.into(),
            tokens: 0,
            batch_key: None,
            work: None,
            delta: None,
            input_boundary: None,
            next_phase: None,
            output: None,
            telemetry,
        };
        d.add(job("gen", "large", 0)).unwrap();
        let first = step(&mut d, "gen");
        d.complete(
            &first,
            report("prefill", json!({"reclaimable_mib":{"gpu":40}})),
            1.,
        );
        d.add(job("other", "other", 8)).unwrap();
        let trim = d.next_action().unwrap();
        assert!(matches!(trim, Action::TrimMemory { mib: 30, .. }));
        d.complete(
            &trim,
            report(
                "trim_memory",
                json!({"released_mib":30,"page_released_mib":25}),
            ),
            1.,
        );
        let other = step(&mut d, "other");
        done(&mut d, &other, true);
        let resumed = step(&mut d, "gen");
        d.complete(
            &resumed,
            report(
                "cache_wait",
                json!({"cache_wait_domain":"gpu","cache_debt_target_mib":10}),
            ),
            1.,
        );
        let unload = d.next_action().unwrap();
        assert!(matches!(unload, Action::Unload { plan: 1 }));
        d.complete(&unload, report("unload", json!({})), 1.);
        // Growth needs 15 MiB plus the next 5 MiB of work. The host only has 19.
        d.observe_headroom(std::time::Instant::now(), [("gpu".into(), 19)].into());
        assert!(d.next_action().is_none());
        if cancel {
            assert!(!d.cancel("gen").unwrap());
            let stop = d.next_action().unwrap();
            assert!(matches!(stop, Action::Cancel { .. }));
            done(&mut d, &stop, false);
        } else {
            d.observe_headroom(std::time::Instant::now(), [("gpu".into(), 20)].into());
            let grant = d.next_action().unwrap();
            assert!(matches!(
                grant,
                Action::GrowAndStep {
                    plan: 0,
                    mib: 15,
                    ..
                }
            ));
            assert!(d.next_action().is_none());
            d.add(job("rival", "other", 8)).unwrap();
            assert!(d.next_action().is_none());
            assert!(d.cancel("rival").unwrap());
            let (_, result) = d
                .complete(
                    &grant,
                    Progress {
                        output: Some(json!(true)),
                        ..report("decode", json!({}))
                    },
                    1.,
                )
                .unwrap();
            assert_eq!(
                result["instance_lifecycle"]["large"]["last_cache_grant"]["remaining_debt_mib"],
                10
            );
        }
        assert!(d.idle());
    }
}

#[test]
fn cache_requester_can_trim_its_own_storage_while_a_peer_holds_a_session() {
    for general_trim in [false, true] {
        let mut cat = catalog();
        cat.devices.insert("gpu".into(), 107);
        cat.plans[1].resident_mib.insert("gpu".into(), 10);
        cat.plans[0].cache_growth_mib.insert("gpu".into(), 10);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("peer", "other", 0)).unwrap();
        let first = step(&mut d, "peer");
        let progress = serde_json::from_value(json!({
            "phase":"await-input", "tokens":0, "input_boundary":{"update":null}
        }))
        .unwrap();
        d.complete(&first, progress, 1.);
        d.add(job("text", "large", 0)).unwrap();
        let first = step(&mut d, "text");
        let field = if general_trim {
            "reclaimable_mib"
        } else {
            "reclaimable_weight_mib"
        };
        let waiting = serde_json::from_value(json!({
            "phase":"cache_wait", "tokens":0, "telemetry":{
                "cache_wait_domain":"gpu", "cache_debt_target_mib":6, field:{"gpu":4}
            }
        }))
        .unwrap();
        d.complete(&first, waiting, 1.);
        let action = d.next_action().unwrap();
        if general_trim {
            assert!(matches!(
                action,
                Action::TrimMemory {
                    plan: 0,
                    mib: 2,
                    keep_page_quota: true,
                    ..
                }
            ));
        } else {
            assert!(matches!(
                action,
                Action::TrimWeights {
                    plan: 0,
                    mib: 2,
                    ..
                }
            ));
        }
        let reclaimed = serde_json::from_value(json!({
            "phase":"trimmed", "tokens":0, "telemetry":{"released_mib":2,"released_objects_mib":{"weights":2}}
        }))
        .unwrap();
        d.complete(&action, reclaimed, 1.);
        let view = d.resources();
        let owner = view["owners"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["kind"] == "resident" && r["plan"] == "large")
            .unwrap();
        assert_eq!(owner["released_objects_mib"]["gpu"]["weights"], 2);
        let grant = d.next_action().unwrap();
        assert!(matches!(
            grant,
            Action::GrowAndStep {
                plan: 0,
                mib: 4,
                ..
            }
        ));
        done(&mut d, &grant, true);
    }
}

#[test]
fn mandatory_pool_growth_accepts_a_larger_grant_only_with_spare_headroom() {
    for (capacity, observed, grant) in [(100, 7, 2), (100, 14, 9), (100, 15, 10), (92, 15, 2)] {
        let mut cat = catalog();
        cat.devices.insert("gpu".into(), capacity);
        cat.plans[0].cache_growth_mib.insert("gpu".into(), 10);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("row", "large", 0)).unwrap();
        let open = step(&mut d, "row");
        let progress = serde_json::from_value(json!({
            "phase":"cache_wait", "tokens":0, "telemetry":{
                "cache_wait_domain":"gpu","cache_debt_target_mib":8,
                "optional_cache_growth":{"domain":"gpu","debt_target_mib":0}
            }
        }))
        .unwrap();
        d.complete(&open, progress, 1.);
        d.observe_headroom(std::time::Instant::now(), [("gpu".into(), observed)].into());
        let run = d.next_action().unwrap();
        assert!(matches!(run, Action::GrowAndStep { mib, .. } if mib == grant));
        done(&mut d, &run, true);
        assert!(d.idle());
    }
}

#[test]
fn optional_pool_growth_runs_the_step_even_when_only_workspace_fits() {
    for (observed, grant) in [(5, false), (14, false), (15, true)] {
        let mut cat = catalog();
        cat.plans[0].cache_growth_mib.insert("gpu".into(), 10);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("row", "large", 0)).unwrap();
        let open = step(&mut d, "row");
        let progress: Progress = serde_json::from_value(json!({
            "phase":"sample", "tokens":0, "telemetry":{
                "optional_cache_growth":{"domain":"gpu","debt_target_mib":0}
            }
        }))
        .unwrap();
        d.complete(&open, progress, 1.);
        d.observe_headroom(std::time::Instant::now(), [("gpu".into(), observed)].into());
        let run = d.next_action().unwrap();
        if grant {
            assert!(matches!(run, Action::GrowAndStep { mib: 10, .. }));
        } else {
            assert!(matches!(run, Action::Step { start: None, .. }));
        }
        done(&mut d, &run, true);
        assert!(d.idle());
    }
}

#[test]
fn input_boundary_keeps_session_and_wakes_once_in_sequence() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    d.add(job("mic", "large", 0)).unwrap();
    let open = step(&mut d, "mic");
    let progress = || Progress {
        remaining_steps: None,
        phase: "checkpoint".into(),
        tokens: 0,
        batch_key: None,
        work: None,
        delta: None,
        input_boundary: Some(contracts::InputBoundary {
            update: json!({"accepted":4}),
        }),
        next_phase: None,
        output: None,
        telemetry: Default::default(),
    };
    let (_, ready) = d.complete(&open, progress(), 0.1).unwrap();
    assert_eq!(ready["next_sequence"], 0);
    assert!(d.next_action().is_none());
    // This same-device request can run while the open stream is parked.
    d.add(job("peer", "large", 1)).unwrap();
    let peer = step(&mut d, "peer");
    done(&mut d, &peer, true);
    let chunk = |sequence| contracts::InputChunk {
        sequence,
        end: false,
        data: json!([1, 2]),
    };
    assert!(d.append_input("mic", chunk(1)).is_err());
    d.append_input("mic", chunk(0)).unwrap();
    assert!(d.append_input("mic", chunk(0)).is_err());
    let input = d.next_action().unwrap();
    assert!(matches!(input, Action::Input { .. }));
    assert!(d.next_action().is_none());
    let (_, ready) = d.complete(&input, progress(), 0.1).unwrap();
    assert_eq!(ready["next_sequence"], 1);
    assert!(!d.cancel("mic").unwrap());
    assert!(d.append_input("mic", chunk(1)).is_err());
    let cancel = d.next_action().unwrap();
    assert!(matches!(cancel, Action::Cancel { .. }));
    done(&mut d, &cancel, false);
    assert!(d.idle());
}

#[test]
fn resumed_work_skips_oversized_rows_without_reserving_them() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.resident_mib.insert("gpu".into(), 20);
    p.step_batch.insert("test".into(), 4);
    let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
    for id in ["a", "b", "c", "d"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    for (id, units, limit) in [("a", 4, 10), ("b", 5, 8), ("c", 3, 7), ("d", 1, 10)] {
        let open = step(&mut d, id);
        d.complete(&open,serde_json::from_value(json!({
            "phase":"compute","batch_key":"k","telemetry":{"next_batch_work":{"units":units,"limit":limit}}
        })).unwrap(),1.);
    }
    let first = step(&mut d, "a");
    let batch = d.coalesce(first);
    assert!(matches!(&batch,Action::Batch{jobs,..} if jobs.len()==2 && jobs[1].id=="c"));
    let next = || Ok(serde_json::from_value(json!({"phase":"compute","batch_key":"k"})).unwrap());
    d.finish_batch(&batch, vec![next(), next()], 1.);
    let second = step(&mut d, "b");
    assert!(
        matches!(d.coalesce(second),Action::Batch{jobs,..} if jobs.len()==2 && jobs[1].id=="d")
    );
}

#[test]
fn malformed_work_and_unmetered_rows_do_not_join_a_metered_batch() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.resident_mib.insert("gpu".into(), 20);
    p.step_batch.insert("test".into(), 4);
    let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
    for id in ["a", "b", "c"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    for (id, telemetry) in [
        ("a", json!({"next_batch_work":{"units":1,"limit":10}})),
        ("b", json!({})),
        ("c", json!({"next_batch_work":null})),
    ] {
        let open = step(&mut d, id);
        d.complete(
            &open,
            serde_json::from_value(json!({
                "phase":"compute","batch_key":"k","telemetry":telemetry
            }))
            .unwrap(),
            1.,
        );
    }
    for id in ["a", "b", "c"] {
        let first = step(&mut d, id);
        let single = d.coalesce(first);
        assert!(matches!(single, Action::Step { .. }));
        d.complete(
            &single,
            serde_json::from_value(json!({"phase":"compute"})).unwrap(),
            1.,
        );
    }
}

#[test]
fn arbitrary_architecture_groups_only_matching_next_steps() {
    let mut cat = catalog();
    cat.step_slice_ms = std::num::NonZeroU64::new(7);
    let p = &mut cat.plans[0];
    p.resident_mib.insert("gpu".into(), 20);
    p.step_batch.insert("test".into(), 4);
    let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
    for id in ["a", "b", "c"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    for (id, key) in [("a", "project:32"), ("b", "aggregate"), ("c", "project:32")] {
        let start = step(&mut d, id);
        d.complete(
            &start,
            serde_json::from_value(json!({
                "phase":"compute","batch_key":key,"work":{"unit":"observations","count":3}
            }))
            .unwrap(),
            1.,
        );
    }
    let next = step(&mut d, "a");
    let batch = d.coalesce(next);
    assert_eq!(d.step_budget(&batch).unwrap().remaining_ms(), 7.);
    match batch {
        Action::Batch {
            jobs, resume: true, ..
        } => assert_eq!(
            jobs.iter().map(|j| j.id.as_str()).collect::<Vec<_>>(),
            ["a", "c"]
        ),
        act => panic!("expected compatible step batch, got {act:?}"),
    }
}

#[test]
fn batch_session_release_wakes_waiters_after_all_rows_settle() {
    for reply_first in [true, false] {
        for outcome in ["finished", "rejected", "input_boundary"] {
            let mut cat = catalog();
            let p = &mut cat.plans[0];
            p.resident_mib.insert("gpu".into(), 20);
            p.step_batch.insert("test".into(), 2);
            let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
            let next =
                || serde_json::from_value(json!({"phase":"compute","batch_key":"next"})).unwrap();
            for id in ["a", "b", "c"] {
                d.add(job(id, "large", 0)).unwrap();
            }
            for id in ["a", "b", "c"] {
                let action = step(&mut d, id);
                d.complete(&action, next(), 1.);
            }
            let first = step(&mut d, "a");
            let batch = d.coalesce(first);
            let Action::Batch { jobs, .. } = &batch else {
                panic!("expected batch")
            };
            assert_eq!([jobs[0].id.as_str(), jobs[1].id.as_str()], ["a", "b"]);
            let mut waiting: Progress = next();
            waiting.telemetry = json!({"cache_wait_domain":"gpu","cache_debt_target_mib":0});
            let reply = match outcome {
                "rejected" => Err("invalid row".to_owned()),
                "input_boundary" => Ok(serde_json::from_value(json!({
                    "phase": "input", "input_boundary": {"update": "ready"}
                }))
                .unwrap()),
                _ => {
                    let mut finished: Progress = next();
                    finished.output = Some(json!(true));
                    Ok(finished)
                }
            };
            let mut rows = vec![reply, Ok(waiting)];
            if !reply_first {
                rows.reverse();
            }
            let replies = d.finish_batch(&batch, rows, 1.);
            assert_eq!(replies.len(), 1);
            assert_eq!(replies[0].0, if reply_first { "a" } else { "b" });
            let first = step(&mut d, "c");
            let following = d.coalesce(first);
            if outcome == "input_boundary" {
                assert!(matches!(following, Action::Step { .. }));
                continue;
            }
            let Action::Batch {
                jobs, resume: true, ..
            } = following
            else {
                panic!("the surviving session must be eligible after its peer releases capacity");
            };
            assert_eq!(jobs[1].id, if reply_first { "b" } else { "a" });
        }
    }
}

#[test]
fn package_batch_keys_and_legacy_readiness_have_independent_groups() {
    for first_is_named in [true, false] {
        let mut cat = catalog();
        cat.plans[0].decode_batch = 4;
        cat.plans[0].resident_mib.insert("gpu".into(), 20);
        let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
        for id in ["a", "b", "c"] {
            d.add(job(id, "large", 0)).unwrap();
        }
        for (id, named) in [
            ("a", first_is_named),
            ("b", !first_is_named),
            ("c", first_is_named),
        ] {
            let open = step(&mut d, id);
            let row = json!({"phase":"iterate", "batch_key":named.then_some("legacy_decode"),
                             "telemetry":{"decode_batch_ready":true}});
            d.complete(&open, serde_json::from_value(row).unwrap(), 1.);
        }
        let action = step(&mut d, "a");
        let Action::Batch {
            jobs, resume: true, ..
        } = d.coalesce(action)
        else {
            panic!("expected compatible peers");
        };
        assert_eq!(
            jobs.iter().map(|job| job.id.as_str()).collect::<Vec<_>>(),
            ["a", "c"]
        );
    }
}

#[test]
fn dispatch_reuses_the_submitted_input_for_open_and_resumed_batch() {
    let mut cat = catalog();
    cat.plans[0].resident_mib.insert("gpu".into(), 20);
    cat.plans[0].step_batch.insert("test".into(), 2);
    let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
    let mut buffers = std::collections::BTreeMap::new();
    for id in ["left", "right"] {
        let mut request = job(id, "large", 0);
        request.input = json!([9, 2, 7]);
        buffers.insert(id, request.input.as_array().unwrap().as_ptr());
        d.add(request).unwrap();
    }
    for id in ["left", "right"] {
        let action = step(&mut d, id);
        let Action::Step {
            start: Some(job), ..
        } = &action
        else {
            panic!("expected a new session");
        };
        assert_eq!(job.input.as_array().unwrap().as_ptr(), buffers[id]);
        d.complete(
            &action,
            serde_json::from_value(json!({"phase":"image","batch_key":"next"})).unwrap(),
            1.,
        );
    }
    let action = step(&mut d, "left");
    let Action::Batch {
        jobs, resume: true, ..
    } = d.coalesce(action)
    else {
        panic!("expected a resumed batch");
    };
    assert_eq!(jobs.len(), 2);
    for job in jobs {
        assert_eq!(
            job.input.as_array().unwrap().as_ptr(),
            buffers[job.id.as_str()]
        );
    }
}

#[test]
fn completed_request_transfers_the_output_buffer_to_the_caller() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    d.add(job("image", "large", 0)).unwrap();
    let action = step(&mut d, "image");
    let mut progress: Progress =
        serde_json::from_value(json!({"phase":"render","output":[2,5,8]})).unwrap();
    let buffer = progress
        .output
        .as_mut()
        .unwrap()
        .as_array()
        .unwrap()
        .as_ptr();
    let (_, reply) = d.complete(&action, progress, 1.).unwrap();
    assert_eq!(reply["ok"].as_array().unwrap().as_ptr(), buffer);
    assert_eq!(reply["trace"][0]["phase"], "render");
}

#[test]
fn terminal_batch_reserves_each_session_and_the_chosen_width() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.batch.insert("test".into(), 4);
    p.work_mib = [("gpu".into(), 40), ("cpu".into(), 12)].into();
    p.batch_work_mib = (1..=4)
        .map(|n| [("gpu".into(), n * 10), ("cpu".into(), n * 3)].into())
        .collect();
    // A single row fits but the old full-width reservation exceeds capacity.
    cat.devices.insert("gpu".into(), 112);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    for id in ["a", "b", "c", "d"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    let next = step(&mut d, "a");
    let two = d.coalesce(next);
    assert!(matches!(&two, Action::Batch{jobs,..} if jobs.len() == 2));
    let results = d.finish_batch(
        &two,
        (0..2)
            .map(|_| Ok(serde_json::from_value(json!({"phase":"done","output":1})).unwrap()))
            .collect(),
        3.,
    );
    assert_eq!(results.len(), 2);
    assert_eq!(
        results[1].1["trace"][0]["reserved_work_mib"],
        json!({"gpu":20,"cpu":6})
    );
    // The CPU sample limits the same GPU plan to a single row on the next turn.
    d.observe_headroom(std::time::Instant::now(), [("cpu".into(), 5)].into());
    let next = step(&mut d, "c");
    assert!(matches!(d.coalesce(next), Action::Step { .. }));
}

#[test]
fn continuous_batch_uses_free_memory_across_all_declared_domains() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.resident_mib.insert("gpu".into(), 20);
    p.step_batch.insert("test".into(), 4);
    p.work_mib = [("gpu".into(), 40), ("cpu".into(), 16)].into();
    p.batch_work_mib = (1..=4)
        .map(|n| [("gpu".into(), n * 10), ("cpu".into(), n * 4)].into())
        .collect();
    let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
    let ready = || serde_json::from_value(json!({"phase":"custom","batch_key":"advance"})).unwrap();
    for id in ["a", "b", "c", "d"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    for id in ["a", "b", "c", "d"] {
        let a = step(&mut d, id);
        d.complete(&a, ready(), 1.);
    }
    for (headroom, id, width) in [(9, "a", 2), (16, "c", 4)] {
        d.observe_headroom(std::time::Instant::now(), [("cpu".into(), headroom)].into());
        let next = step(&mut d, id);
        let batch = d.coalesce(next);
        assert!(matches!(&batch,Action::Batch{jobs,resume:true,..} if jobs.len()==width));
        d.finish_batch(&batch, (0..width).map(|_| Ok(ready())).collect(), 5.);
    }
}

#[test]
fn a_small_phase_can_run_alone_until_the_full_next_batch_fits() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.work_mib = [("gpu".into(), 10), ("cpu".into(), 8)].into();
    p.batch_work_mib = vec![[("gpu".into(), 6), ("cpu".into(), 4)].into()];
    p.phase_work_mib.insert(
        "short".into(),
        [("gpu".into(), 2), ("cpu".into(), 1)].into(),
    );
    p.step_batch.insert("test".into(), 2);
    let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
    let ready = || {
        serde_json::from_value(json!({"phase":"loop","next_phase":"short","batch_key":"t"}))
            .unwrap()
    };
    for id in ["a", "b"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    for id in ["a", "b"] {
        let action = step(&mut d, id);
        d.complete(&action, ready(), 1.);
    }
    d.observe_headroom(
        std::time::Instant::now(),
        [("gpu".into(), 1), ("cpu".into(), 1)].into(),
    );
    assert!(d.next_action().is_none());
    d.observe_headroom(
        std::time::Instant::now(),
        [("gpu".into(), 2), ("cpu".into(), 1)].into(),
    );
    let first = step(&mut d, "a");
    let alone = d.coalesce(first);
    assert!(matches!(alone, Action::Step { .. }));
    d.complete(&alone, ready(), 1.);
    d.observe_headroom(
        std::time::Instant::now(),
        [("gpu".into(), 10), ("cpu".into(), 8)].into(),
    );
    let second = step(&mut d, "b");
    let together = d.coalesce(second);
    assert!(matches!(&together, Action::Batch{jobs,..} if jobs.len()==2));
    let output = || Ok(serde_json::from_value(json!({"phase":"loop","output":true})).unwrap());
    let results = d.finish_batch(&together, vec![output(), output()], 1.);
    let trace = &results.iter().find(|(id, _)| id == "a").unwrap().1["trace"];
    assert_eq!(trace[1]["reserved_work_mib"], json!({"gpu":2,"cpu":1}));
    assert_eq!(trace[2]["reserved_work_mib"], json!({"gpu":10,"cpu":8}));
}

#[test]
fn a_batch_charges_its_full_plan_bound_and_delivers_distinct_next_row_bounds() {
    let mut c = catalog();
    let plan = &mut c.plans[0];
    plan.step_batch.insert("test".into(), 2);
    let mut d = Dispatcher::new(c, Box::new(RoundRobin)).unwrap();
    let row = |amount| {
        serde_json::from_value(json!({"phase":"loop", "batch_key":"k",
            "telemetry":{"next_work_mib":{"gpu":amount}}}))
        .unwrap()
    };
    for id in ["a", "b"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    for id in ["a", "b"] {
        let a = step(&mut d, id);
        d.complete(&a, row(1), 1.);
    }
    let sample = |d: &mut Dispatcher, amount| {
        d.observe_headroom(std::time::Instant::now(), [("gpu".into(), amount)].into())
    };
    sample(&mut d, 1);
    let a = step(&mut d, "a");
    let alone = d.coalesce(a);
    assert!(matches!(alone, Action::Step { .. }));
    d.complete(&alone, row(1), 1.);
    sample(&mut d, 5);
    let b = step(&mut d, "b");
    let batch = d.coalesce(b);
    assert!(matches!(&batch, Action::Batch{jobs,..} if jobs.len()==2 && jobs[0].id == "b"));
    d.finish_batch(&batch, vec![Ok(row(2)), Ok(row(4))], 1.);
    sample(&mut d, 2);
    let b = step(&mut d, "b");
    done(&mut d, &b, true);
    assert!(d.next_action().is_none());
    sample(&mut d, 4);
    let a = step(&mut d, "a");
    done(&mut d, &a, true);
}

#[test]
fn batch_workspace_bounds_cover_each_domain_and_grow_monotonically() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.work_mib = [("gpu".into(), 5), ("cpu".into(), 2)].into();
    for invalid in [
        json!([{"gpu":1}]),
        json!([{"gpu":5,"cpu":2},{"gpu":4,"cpu":2}]),
        json!([{"cpu":1,"gpu":6}]),
    ] {
        p.batch_work_mib = serde_json::from_value(invalid).unwrap();
        assert!(!p.valid_batch_workspace());
    }
}

#[test]
fn observed_cost_selects_width_once_per_dispatch_and_ages_the_queue_once() {
    let mut cat = catalog();
    cat.batch_slice_ms = std::num::NonZeroU64::new(35);
    cat.plans[0].resident_mib.insert("gpu".into(), 20);
    cat.plans[0].step_batch.insert("test".into(), 4);
    cat.plans[0].step_ms = 30;
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let ready = || {
        serde_json::from_value(
            json!({"phase":"anything","batch_key":"project","work":{"unit":"frames","count":1}}),
        )
        .unwrap()
    };
    for id in ["a", "b", "c", "d"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    for id in ["a", "b", "c", "d"] {
        let a = step(&mut d, id);
        d.complete(&a, ready(), 1000.);
    }
    // Opening and projecting use different profiles. Start with the plan's 30 ms hint.
    let next = step(&mut d, "a");
    let single = d.coalesce(next);
    assert!(matches!(&single, Action::Step { .. }));
    d.complete(&single, ready(), 10.);
    // At 10 ms per row the next three fit. Measure the actual trip just once.
    let next = step(&mut d, "b");
    let three = d.coalesce(next);
    assert!(matches!(&three,Action::Batch{jobs,..} if jobs.len()==3));
    d.finish_batch(&three, (0..3).map(|_| Ok(ready())).collect(), 21.);
    let next = step(&mut d, "a");
    let four = d.coalesce(next);
    assert!(matches!(&four,Action::Batch{jobs,..} if jobs.len()==4));
    let replies = d.finish_batch(
        &four,
        (0..4)
            .map(|_| Ok(serde_json::from_value(json!({"phase":"end","output":1})).unwrap()))
            .collect(),
        30.,
    );
    for (_, row) in replies {
        let t = row["trace"].as_array().unwrap().last().unwrap();
        assert_eq!(t["estimated_step_ms"], 28.);
        assert_eq!(t["batch_window_ms"], 35.);
        assert_eq!(t["turn"], 7);
    }
}

#[test]
fn earliest_member_deadline_and_cold_load_limit_terminal_batch() {
    for (deadline, expected_batch) in [(6000, false), (20000, true)] {
        let mut cat = catalog();
        let p = &mut cat.plans[0];
        p.batch.insert("test".into(), 2);
        p.step_ms = 2000;
        p.load_ms = 3000;
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("lead", "large", 0)).unwrap();
        let mut peer = job("peer", "large", 0);
        peer.deadline_ms = Some(deadline);
        d.add(peer).unwrap();
        let next = step(&mut d, if expected_batch { "lead" } else { "peer" });
        assert_eq!(
            matches!(d.coalesce(next), Action::Batch { .. }),
            expected_batch
        );
    }
}

#[test]
fn cold_batch_holds_startup_peak_until_first_ack() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.load_work_mib = [("gpu".into(), 10), ("cpu".into(), 60)].into();
    p.batch.insert("test".into(), 2);
    p.batch_work_mib = vec![[("gpu".into(), 2)].into()];
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("one", "large", 0)).unwrap();
    d.add(job("two", "large", 0)).unwrap();
    let next = step(&mut d, "one");
    let batch = d.coalesce(next);
    assert!(matches!(&batch, Action::Batch { cold: true, .. }));
    d.add(job("peer", "small", 0)).unwrap();
    assert!(d.next_action().is_none()); // Its CPU plan competes with host-side loading.
    let report = || Ok(serde_json::from_value(json!({"phase":"done","output":1})).unwrap());
    let replies = d.finish_batch(&batch, vec![report(), report()], 20.);
    assert_eq!(
        replies[0].1["trace"][0]["reserved_work_mib"],
        json!({"cpu":60,"gpu":10})
    );
    let peer = step(&mut d, "peer");
    d.add(job("warm", "large", 0)).unwrap();
    let next = step(&mut d, "warm");
    let (_, row) = d.complete(&next, report().unwrap(), 1.).unwrap();
    assert_eq!(row["trace"][0]["reserved_work_mib"], json!({"gpu":2}));
    done(&mut d, &peer, true);
}

#[test]
fn optional_prewarm_is_serial_holds_domain_grants_and_survives_one_failure() {
    let mut cat = catalog();
    cat.prewarm = vec!["large".into(), "other".into(), "small".into()];
    cat.plans[0].load_work_mib.insert("cpu".into(), 60);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let warm = d.next_action().unwrap();
    assert!(matches!(warm, Action::Prewarm { plan: 0 }));
    d.add(job("healthy", "small", 0)).unwrap();
    assert!(d.next_action().is_none());
    assert_eq!(d.instances()["instances"]["large"]["state"], "starting");
    assert!(d.lost(0, "operator unavailable", 3.).is_empty());
    let peer = step(&mut d, "healthy");
    done(&mut d, &peer, true);
    let warm = d.next_action().unwrap();
    assert!(matches!(warm, Action::Prewarm { plan: 1 }));
    d.ready(1, json!({"kernels":3}));
    assert!(d.next_action().is_none());
    assert!(d.idle());
    let rows = &d.instances()["instances"];
    assert_eq!(rows["large"]["lifecycle"]["prewarm"]["status"], "failed");
    assert_eq!(
        rows["other"]["lifecycle"]["prewarm"]["report"]["kernels"],
        3
    );
    assert_eq!(
        rows["small"]["lifecycle"]["prewarm"]["status"],
        "already_loaded"
    );
}

#[test]
fn busy_gpu_start_does_not_block_npu_or_reorder_waiting_gpu_starts() {
    let mut cat = catalog();
    cat.devices.insert("gpu".into(), 250);
    cat.devices.insert("npu".into(), 100);
    for (id, device) in [("npu-model", "npu"), ("last-gpu", "gpu")] {
        cat.plans
            .push(serde_json::from_value(plan(id, device, 20)).unwrap());
    }
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("active", "large", 0)).unwrap();
    let gpu = step(&mut d, "active");
    for id in ["other", "npu-model", "last-gpu"] {
        d.start_model(id).unwrap();
    }
    assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 3 })));
    d.ready(3, json!({}));
    assert!(d.next_action().is_none());
    done(&mut d, &gpu, true);
    for index in [1, 4] {
        assert!(matches!(d.next_action(), Some(Action::Prewarm { plan }) if plan == index));
        d.ready(index, json!({}));
    }
}

#[test]
fn peer_start_waits_for_shared_workspace_and_rechecks_physical_memory() {
    for (limit, sampled_after, expected) in [
        (70, 100, "ready"),
        (100, 54, "skipped_capacity"),
        (54, 100, "skipped_capacity"),
    ] {
        let mut cat = catalog();
        cat.devices.insert("cpu".into(), limit);
        cat.plans[0].work_mib.insert("cpu".into(), 30);
        cat.live_probe = true;
        cat.memory_probes = Some(
            serde_json::from_value(json!({
                "host":{"domains":["cpu"], "command":{"program":"sample"}}
            }))
            .unwrap(),
        );
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.begin_memory_probes().unwrap();
        let sample = |d: &mut Dispatcher, n| {
            d.observe_provider(
                "host",
                std::time::Instant::now(),
                Ok([("cpu".into(), n)].into()),
            );
        };
        sample(&mut d, 70);
        d.add(job("held", "large", 0)).unwrap();
        let active = step(&mut d, "held");
        d.start_model("small").unwrap();
        sample(&mut d, 70);
        assert!(d.next_action().is_none());
        let row = &d.instances()["instances"]["small"];
        if limit < 55 {
            assert_eq!(row["lifecycle"]["prewarm"]["status"], expected);
            done(&mut d, &active, true);
            continue;
        }
        assert_eq!(row["state"], "pending");
        assert_eq!(row["lifecycle"]["prewarm"]["status"], "waiting_workspace");
        assert_eq!(d.resources()["domains"]["cpu"]["reserved_mib"], 30);
        d.take_memory_refreshes();
        assert!(d.next_action().is_none());
        assert!(d.take_memory_refreshes().is_empty());
        done(&mut d, &active, true);
        assert!(d.next_action().is_none());
        assert!(d.take_memory_refreshes().contains_key("cpu"));
        assert_eq!(
            d.instances()["instances"]["small"]["lifecycle"]["prewarm"]["status"],
            "waiting_sample"
        );
        sample(&mut d, sampled_after);
        if expected == "ready" {
            assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 2 })));
            d.ready(2, json!({}));
        } else {
            assert!(d.next_action().is_none());
        }
        assert_eq!(
            d.instances()["instances"]["small"]["lifecycle"]["prewarm"]["status"],
            expected
        );
    }
}

#[test]
fn independent_start_waits_for_unload_receipt_and_post_release_sample() {
    for observe_while_unloading in [true, false] {
        let mut cat = catalog();
        cat.devices.insert("cpu".into(), 70);
        cat.plans[0].resident_mib.insert("cpu".into(), 40);
        cat.live_probe = true;
        cat.memory_probes = Some(
            serde_json::from_value(json!({
                "host":{"domains":["cpu"], "command":{"program":"sample"}}
            }))
            .unwrap(),
        );
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.begin_memory_probes().unwrap();
        let sample = |d: &mut Dispatcher, free| {
            d.observe_provider(
                "host",
                std::time::Instant::now(),
                Ok([("cpu".into(), free)].into()),
            );
        };
        sample(&mut d, 70);
        d.add(job("initial", "large", 0)).unwrap();
        let initial = step(&mut d, "initial");
        done(&mut d, &initial, true);
        d.add(job("replacement", "other", 0)).unwrap();
        let unload = d.next_action().unwrap();
        assert!(matches!(unload, Action::Unload { plan: 0 }));
        d.start_model("small").unwrap();
        sample(&mut d, 30);
        if observe_while_unloading {
            assert!(d.next_action().is_none());
            assert_eq!(
                d.instances()["instances"]["small"]["lifecycle"]["prewarm"]["status"],
                "waiting_release"
            );
            assert_eq!(d.resources()["domains"]["cpu"]["reserved_mib"], 40);
        }
        done(&mut d, &unload, false);
        let replacement = step(&mut d, "replacement");
        assert!(d.next_action().is_none());
        assert_eq!(
            d.instances()["instances"]["small"]["lifecycle"]["prewarm"]["status"],
            "waiting_sample"
        );
        sample(&mut d, 70);
        assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 2 })));
        d.ready(2, json!({}));
        done(&mut d, &replacement, true);
        assert!(d.idle());
    }
}

#[test]
fn pending_start_only_receives_confirmed_trim_capacity() {
    for (needed, confirmed, before, after) in [
        (35, 30, "waiting_release", "ready"),
        (35, 10, "waiting_release", "skipped_capacity"),
        (50, 30, "skipped_capacity", "skipped_capacity"),
    ] {
        let mut cat = catalog();
        cat.plans[1].resident_mib.insert("gpu".into(), 35);
        cat.plans[2].resident_mib.insert("gpu".into(), needed);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("generating", "large", 0)).unwrap();
        let first = step(&mut d, "generating");
        let report = |phase, telemetry: Value| {
            serde_json::from_value(json!({
                "phase":phase, "telemetry":telemetry
            }))
            .unwrap()
        };
        d.complete(
            &first,
            report("prefill", json!({"reclaimable_mib":{"gpu":40}})),
            1.,
        );
        d.add(job("short", "other", 8)).unwrap();
        let trim = d.next_action().unwrap();
        assert!(matches!(
            trim,
            Action::TrimMemory {
                plan: 0,
                mib: 30,
                ..
            }
        ));
        d.start_model("small").unwrap();
        assert!(d.next_action().is_none());
        assert_eq!(
            d.instances()["instances"]["small"]["lifecycle"]["prewarm"]["status"],
            before
        );
        assert!(d.cancel("short").unwrap());
        d.complete(
            &trim,
            report("trim_memory", json!({"released_mib":confirmed})),
            1.,
        );
        let last = step(&mut d, "generating");
        done(&mut d, &last, true);
        if after == "ready" {
            assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 2 })));
            d.ready(2, json!({}));
        } else {
            assert!(d.next_action().is_none());
        }
        assert_eq!(
            d.instances()["instances"]["small"]["lifecycle"]["prewarm"]["status"],
            after
        );
    }
}

// A long policy interval makes the scheduling assertions independent of
// test-machine load. The interactive timeout is exercised on its own.
struct LongGap;
impl dispatch::policy::Policy for LongGap {
    fn prewarm_gap(&self) -> std::time::Duration {
        std::time::Duration::from_secs(60)
    }
    fn rank(&self, _: &Request, _: u64) -> i64 {
        0
    }
    fn plan_cost(&self, _: &contracts::Plan, _: bool, _: Option<f64>) -> u64 {
        1
    }
}

fn after_request(policy: Box<dyn dispatch::policy::Policy>, peers: &[&str]) -> Dispatcher {
    let mut cat = catalog();
    cat.devices.insert("gpu".into(), 250);
    cat.prewarm = peers.iter().map(|id| id.to_string()).collect();
    let mut d = Dispatcher::new(cat, policy).unwrap();
    d.add(job("active", "large", 0)).unwrap();
    let gpu = step(&mut d, "active");
    done(&mut d, &gpu, true);
    d
}

#[test]
fn optional_prewarm_leaves_the_queue_available_for_followups() {
    let mut d = after_request(Box::new(LongGap), &["other", "small"]);
    assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 2 })));
    d.ready(2, json!({}));
    assert!(d.next_action().is_none());
    assert!(!d.idle());
    assert!(d.next_prewarm_in().is_some());
    d.add(job("follow", "large", 0)).unwrap();
    let next = step(&mut d, "follow");
    done(&mut d, &next, true);
    assert!(d.next_action().is_none());
    d.start_model("other").unwrap();
    assert_eq!(d.next_prewarm_in(), None);
    assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 1 })));
}

#[test]
fn demand_can_start_the_delayed_peer_immediately() {
    let mut d = after_request(Box::new(LongGap), &["other"]);
    assert!(d.next_action().is_none());
    d.add(job("need", "other", 0)).unwrap();
    let action = step(&mut d, "need");
    assert_eq!(action.plan(), 1);
    done(&mut d, &action, true);
    assert!(d.next_action().is_none());
    assert!(d.idle());
}

#[test]
fn interactive_prewarm_resumes_after_silence_and_round_robin_does_not_wait() {
    let mut d = after_request(Box::new(Interactive), &["other"]);
    std::thread::sleep(d.next_prewarm_in().unwrap_or_default());
    assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 1 })));
    assert!(d.next_prewarm_in().is_none());
    let mut rr = after_request(Box::new(RoundRobin), &["other"]);
    assert!(rr.next_prewarm_in().is_none());
    assert!(matches!(
        rr.next_action(),
        Some(Action::Prewarm { plan: 1 })
    ));
}

#[test]
fn cold_foreground_load_does_not_block_unrelated_prewarm() {
    let mut cat = catalog();
    cat.prewarm = vec!["large".into(), "small".into()];
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("active", "large", 0)).unwrap();
    let gpu = step(&mut d, "active");
    assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 2 })));
    d.ready(2, json!({}));
    done(&mut d, &gpu, true);
    assert!(d.next_action().is_none());
    assert_eq!(
        d.instances()["instances"]["large"]["lifecycle"]["prewarm"]["status"],
        "already_loaded"
    );
}

#[test]
fn repeated_instance_loss_throttles_only_affected_routes() {
    let mut cat = catalog();
    cat.plans[1].model = "large".into();
    cat.restart.backoff_ms = vec![0]; // One immediate retry before entering cooldown.
    cat.restart.cooldown_ms = 30_000;
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let mut pinned = job("bad", "large", 0);
    pinned.plan = Some("large".into());
    for _ in 0..2 {
        d.add(pinned.clone()).unwrap();
        step(&mut d, "bad");
        assert_eq!(d.instances()["instances"]["large"]["bound_sessions"], 1);
        assert_eq!(d.lost(0, "instance exited", 2.), ["bad"]);
        assert_eq!(d.instances()["instances"]["large"]["bound_sessions"], 0);
        assert_eq!(
            d.instances()["instances"]["large"]["acknowledged_sessions"],
            0
        );
    }
    assert!(d
        .add(pinned.clone())
        .unwrap_err()
        .to_string()
        .contains("backoff"));
    assert_eq!(
        d.instances()["instances"]["large"]["recovery"]["consecutive_failures"],
        2
    );
    // The same logical model can immediately run on its other compatible plan.
    d.add(job("recover", "large", 0)).unwrap();
    assert_eq!(step(&mut d, "recover").plan(), 1);
}

#[test]
fn queued_sessions_can_reroute_after_worker_loss() {
    let mut cat = catalog();
    cat.plans[1].model = "large".into();
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let mut fixed = job("fixed", "large", 0);
    fixed.plan = Some("large".into());
    d.add(fixed.clone()).unwrap();
    let first = step(&mut d, "fixed");
    fixed.id = "queued-pinned".into();
    d.add(fixed).unwrap();
    d.add(job("flexible", "large", 0)).unwrap();
    assert_eq!(d.lost(first.plan(), "bad", 1.), ["fixed"]);
    let denied = d.take_unroutable();
    assert_eq!(denied.len(), 1);
    assert_eq!(denied[0].0, "queued-pinned");
    assert_eq!(step(&mut d, "flexible").plan(), 1);
}

#[test]
fn incremental_input_has_its_own_cost_and_end_boundary() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    d.add(job("stream", "large", 0)).unwrap();
    let open = step(&mut d, "stream");
    let wait = || serde_json::from_value(json!({"phase":"observe","input_boundary":{}})).unwrap();
    d.complete(&open, wait(), 5.);
    for (seq, end) in [(0, false), (1, false), (2, true)] {
        d.append_input(
            "stream",
            contracts::InputChunk {
                sequence: seq,
                end,
                data: Value::Null,
            },
        )
        .unwrap();
        let action = d.next_action().unwrap();
        assert!(matches!(action, Action::Input { .. }));
        if end {
            let result = serde_json::from_value(json!({"phase":"finish","output":1})).unwrap();
            let (_, reply) = d.complete(&action, result, 17.).unwrap();
            let trace = reply["trace"].as_array().unwrap();
            assert_eq!(trace[1]["estimated_step_ms"], Value::Null);
            assert_eq!(trace[2]["estimated_step_ms"], 9.);
            assert_eq!(trace[3]["estimated_step_ms"], Value::Null);
        } else {
            d.complete(&action, wait(), 9.);
        }
    }
}

#[test]
fn inactive_hardware_plans_do_not_prevent_gpu_startup() {
    let mut cat = catalog();
    let mut npu = plan("muxrt-npu", "npu:elsewhere", 20);
    npu["load_work_mib"] = json!({"npu:elsewhere":40});
    cat.plans.push(serde_json::from_value(npu).unwrap());
    cat.prewarm = vec!["muxrt-npu".into(), "large".into()];
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 0 })));
    assert_eq!(
        d.instances()["instances"]["muxrt-npu"]["lifecycle"]["prewarm"]["status"],
        "incompatible"
    );
    assert!(d.add(job("needs-npu", "muxrt-npu", 0)).is_err());
    d.ready(0, Value::Null);
    d.add(job("gpu", "large", 0)).unwrap();
    step(&mut d, "gpu");
}

fn consolidation_case(capacity: u64, destination_group: &str, pin_first: bool) -> Dispatcher {
    consolidation_with_bounds(
        capacity,
        destination_group,
        pin_first,
        [Value::Null, Value::Null],
    )
}

fn consolidation_with_bounds(
    capacity: u64,
    destination_group: &str,
    pin_first: bool,
    bounds: [Value; 2],
) -> Dispatcher {
    let source = plan("text-a", "gpu", 30);
    let mut dest = plan("text-b", "gpu", 30);
    dest["model"] = json!("text-a");
    dest["step_ms"] = json!(600);
    let fg = plan("voice", "gpu", 35);
    let cat:Catalog = serde_json::from_value(json!({"version":1,"devices":{"gpu":capacity,"cpu:0":100},
        "plugins":{"p":{"program":"unused"}},"plans":[source,dest,fg],"prewarm":["text-a","text-b"]})).unwrap();
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    for (idx, group) in ["v1", destination_group].iter().enumerate() {
        assert!(matches!(d.next_action(),Some(Action::Prewarm{plan}) if plan==idx));
        d.loaded(idx, 1., json!({"snapshot_group":group}));
        d.ready(idx, Value::Null);
    }
    for (id, pin, bound) in [
        ("movable1", pin_first.then_some("text-a"), &bounds[0]),
        ("movable2", None, &bounds[1]),
        ("fixed", Some("text-b"), &Value::Null),
    ] {
        let mut request = job(id, "text-a", 0);
        request.plan = pin.map(str::to_owned);
        d.add(request).unwrap();
        // Park at a plugin-defined boundary so all three sessions remain live.
        let a = step(&mut d, id);
        assert_eq!(a.plan(), usize::from(id == "fixed"));
        d.complete(
            &a,
            serde_json::from_value(json!({"phase":"listen","tokens":0,
            "input_boundary":{"update":null},"telemetry":{"checkpoint_staging_bytes":bound}}))
            .unwrap(),
            1.,
        );
    }
    d.add(job("priority", "voice", 8)).unwrap();
    d
}

#[test]
fn every_transfer_must_fit_its_own_current_checkpoint_bound() {
    for (reported, expected) in [
        (json!(1_048_577), Some(2)),
        (json!(8 << 20), None),
        (json!(-1), Some(5)),
    ] {
        let mut d = consolidation_with_bounds(100, "v1", false, [json!(16), reported]);
        d.observe_headroom(std::time::Instant::now(), [("cpu:0".into(), 5)].into());
        match expected {
            None => assert!(d.next_action().is_none()),
            Some(mib) => {
                let Some(Action::Consolidate(first)) = d.next_action() else {
                    panic!("first transfer")
                };
                assert_eq!(first.staging_mib, 1);
                d.finish_relocation(&first.id, true, 1.);
                let Some(Action::Consolidate(second)) = d.next_action() else {
                    panic!("second transfer")
                };
                assert_eq!(second.staging_mib, mib);
            }
        }
    }
}

#[test]
fn drain_live_replica_at_safe_points_before_admitting_foreground_work() {
    let mut d = consolidation_case(100, "v1", false);
    for expected in ["movable1", "movable2"] {
        let Some(Action::Consolidate(m)) = d.next_action() else {
            panic!("missing pressure transfer")
        };
        assert_eq!(
            (m.id.as_str(), m.waiting.as_str(), m.source, m.target),
            (expected, "priority", 0, 1)
        );
        // Both domains stay charged and the source cannot be unloaded mid-copy.
        assert!(d.next_action().is_none());
        d.finish_relocation(&m.id, true, 1.);
    }
    let unload = d.next_action().unwrap();
    assert!(matches!(unload, Action::Unload { plan: 0 }));
    assert!(d.next_action().is_none());
    done(&mut d, &unload, false);
    let foreground = step(&mut d, "priority");
    done(&mut d, &foreground, true);
    for id in ["movable1", "movable2", "fixed"] {
        assert!(!d.cancel(id).unwrap());
        let a = d.next_action().unwrap();
        assert!(matches!(&a,Action::Cancel{plan:1,id:actual} if actual==id));
        done(&mut d, &a, false);
    }
    assert!(d.idle());
}

#[test]
fn pressure_transfer_requires_compatible_sessions_and_transient_capacity() {
    for mut d in [
        consolidation_case(89, "v1", false),
        consolidation_case(100, "v2", false),
        consolidation_case(100, "v1", true),
    ] {
        assert!(d.next_action().is_none());
    }
    let mut d = consolidation_case(100, "v1", false);
    d.observe_headroom(std::time::Instant::now(), [("cpu:0".to_owned(), 4)].into());
    assert!(d.next_action().is_none());
    d.observe_headroom(std::time::Instant::now(), [("cpu:0".to_owned(), 20)].into());
    let Some(Action::Consolidate(m)) = d.next_action() else {
        panic!("expected transfer")
    };
    d.finish_relocation(&m.id, false, 1.);
    assert!(d.next_action().is_none());
    // A refused transfer preserves the original owner and its continuation.
    assert!(!d.cancel(&m.id).unwrap());
    assert!(matches!(
        d.next_action(),
        Some(Action::Cancel { plan: 0, .. })
    ));
}

#[test]
fn resource_snapshot_follows_ownership_through_transfer_and_unload_ack() {
    let mut d = consolidation_case(100, "v1", false);
    let before = d.resources();
    assert_eq!(before["domains"]["gpu"]["reserved_mib"], 75);
    assert!(before["domains"]["gpu"]["observed_free_mib"].is_null());
    for id in ["movable1", "movable2"] {
        let Some(Action::Consolidate(m)) = d.next_action() else {
            panic!("expected transfer")
        };
        let snapshot = d.resources();
        let owners = snapshot["owners"].as_array().unwrap();
        let transfer = owners.iter().find(|r| r["kind"] == "transfer").unwrap();
        assert_eq!(transfer["request"], id);
        assert_eq!(transfer["reserved_mib"], json!({"gpu":15,"cpu:0":5}));
        assert!(owners
            .iter()
            .any(|r| r["request"] == id && r["kind"] == "session" && r["plan"] == "text-a"));
        assert_eq!(snapshot["domains"]["gpu"]["reserved_mib"], 90);
        assert_eq!(snapshot["domains"]["gpu"]["grantable_mib"], 10);
        d.finish_relocation(&m.id, true, 1.);
        assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 75);
    }
    let unload = d.next_action().unwrap();
    assert!(matches!(unload, Action::Unload { plan: 0 }));
    assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 75);
    done(&mut d, &unload, false);
    d.observe_headroom(std::time::Instant::now(), [("gpu".into(), 12)].into());
    let last = d.resources();
    assert_eq!(
        last["domains"]["gpu"],
        json!({"limit_mib":100,"reserved_mib":45,"unreserved_mib":55,
        "observed_free_mib":12,"grantable_mib":12})
    );
    assert!(last["probe_age_ms"].is_number());
}

fn host_park_case(host_mib: u64) -> Dispatcher {
    let mut c = catalog();
    c.devices.insert("cpu:0".into(), host_mib);
    c.restart.backoff_ms = vec![0];
    c.plans[0].lazy_session_domains = vec!["gpu".into()];
    let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
    d.add(job("active", "large", 0)).unwrap();
    let a = step(&mut d, "active");
    d.loaded(a.plan(), 1., json!({"host_checkpoint":"directory-v1"}));
    d.complete(
        &a,
        serde_json::from_value(json!({"phase":"encode",
        "telemetry":{"session_allocated_bytes":{"gpu":1048576}}}))
        .unwrap(),
        1.,
    );

    d.add(job("foreground", "other", 8)).unwrap();
    d
}

fn test_image() -> host_state::HostCheckpoint {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("layers")).unwrap();
    std::fs::write(dir.path().join("layers/state"), [1, 2, 3, 4]).unwrap();
    assert!(host_state::HostCheckpoint::capture(dir.path(), 3).is_err());
    host_state::HostCheckpoint::capture(dir.path(), 4).unwrap()
}

#[test]
fn park_grants_follow_session_bounds_and_capture_order() {
    let mut c = catalog();
    c.devices.insert("cpu:0".into(), 10);
    let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
    for (id, size) in [("a", 3 << 20), ("b", 512), ("c", 8)] {
        d.add(job(id, "large", 0)).unwrap();
        let a = step(&mut d, id);
        if id == "a" {
            d.loaded(a.plan(), 1., json!({"host_checkpoint":"directory-v1"}));
        }
        let boundary = json!({"phase":"pause","input_boundary":{"update":null},
                              "telemetry":{"checkpoint_staging_bytes":size}});
        d.complete(&a, serde_json::from_value(boundary).unwrap(), 1.);
    }
    d.add(job("foreground", "other", 8)).unwrap();
    d.observe_headroom(std::time::Instant::now(), [("cpu:0".into(), 5)].into());
    assert!(d.next_action().is_none());
    d.observe_headroom(std::time::Instant::now(), [("cpu:0".into(), 6)].into());
    let Some(Action::Park(p)) = d.next_action() else {
        panic!("expected parking")
    };
    assert_eq!(
        p.session_budgets()
            .map(|(id, n)| (id.as_str(), n))
            .collect::<Vec<_>>(),
        vec![("a", 3), ("b", 1), ("c", 1)]
    );
}

#[test]
fn missing_bound_at_a_later_safe_point_restores_the_plan_fallback() {
    let mut c = catalog();
    c.devices.insert("cpu:0".into(), 5);
    let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
    d.add(job("active", "large", 0)).unwrap();
    let a = step(&mut d, "active");
    d.loaded(a.plan(), 1., json!({"host_checkpoint":"directory-v1"}));
    d.complete(
        &a,
        serde_json::from_value(
            json!({"phase":"first","telemetry":{"checkpoint_staging_bytes":16}}),
        )
        .unwrap(),
        1.,
    );
    let a = step(&mut d, "active");
    d.complete(
        &a,
        serde_json::from_value(json!({"phase":"second","input_boundary":{"update":null}})).unwrap(),
        1.,
    );
    d.add(job("foreground", "other", 8)).unwrap();
    assert!(d.next_action().is_none());
}

#[test]
fn host_pressure_and_failed_export_preserve_the_original_worker() {
    let mut d = host_park_case(9);
    assert!(matches!(
        d.next_action(),
        Some(Action::Step {
            plan: 0,
            start: None,
            ..
        })
    ));
    let mut d = host_park_case(15);
    let Some(Action::Park(p)) = d.next_action() else {
        panic!("expected park")
    };
    assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 90);
    d.park_rejected(&p, "export refused");
    assert!(matches!(
        d.next_action(),
        Some(Action::Step {
            plan: 0,
            start: None,
            ..
        })
    ));
}

#[test]
fn host_image_survives_a_failed_reload_and_is_freed_on_restore_or_cancel() {
    for cancel in [false, true] {
        let mut d = host_park_case(15);
        let Some(Action::Park(p)) = d.next_action() else {
            panic!("expected park")
        };
        if cancel {
            assert!(!d.cancel("active").unwrap());
        }
        d.parked(&p, vec![test_image()], 1.);
        assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 0);
        assert_eq!(d.resources()["domains"]["cpu:0"]["reserved_mib"], 1);
        if cancel {
            assert_eq!(d.drop_cancelled_checkpoints(), ["active"]);
        } else {
            let fg = step(&mut d, "foreground");
            done(&mut d, &fg, true);
            let eviction = d.next_action().unwrap();
            assert!(matches!(eviction, Action::Unload { plan: 1 }));
            done(&mut d, &eviction, false);
            assert!(matches!(d.next_action(), Some(Action::Restore(_))));
            assert!(d.lost(0, "restore transport interrupted", 1.).is_empty());
            assert!(d.take_unroutable().is_empty());
            assert_eq!(d.resources()["domains"]["cpu:0"]["reserved_mib"], 1);
            let Some(Action::Restore(r)) = d.next_action() else {
                panic!("expected retry")
            };
            let dir = tempfile::tempdir().unwrap();
            r.checkpoint.materialize(dir.path()).unwrap();
            assert_eq!(
                std::fs::read(dir.path().join("layers/state")).unwrap(),
                [1, 2, 3, 4]
            );
            d.restored(&r, 1.);
            let resources = d.resources();
            let owner = resources["owners"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["kind"] == "session")
                .unwrap();
            assert_eq!(owner["session_allocated_bytes"]["gpu"], 0);
            assert_eq!(owner["sampled_session_bytes"]["gpu"], 0);
            assert!(matches!(
                d.next_action(),
                Some(Action::Step { start: None, .. })
            ));
        }
        assert_eq!(d.resources()["domains"]["cpu:0"]["reserved_mib"], 0);
    }
}

#[test]
fn a_rejected_restore_releases_the_staging_operation_on_the_resident() {
    let mut d = host_park_case(10);
    let Some(Action::Park(p)) = d.next_action() else {
        panic!("expected park")
    };
    d.parked(&p, vec![test_image()], 1.);
    let foreground = step(&mut d, "foreground");
    done(&mut d, &foreground, true);
    let evict = d.next_action().unwrap();
    assert!(matches!(evict, Action::Unload { plan: 1 }));
    done(&mut d, &evict, false);
    let restore = d.next_action().unwrap();
    assert!(matches!(restore, Action::Restore(_)));
    assert!(d.resources()["owners"]
        .as_array()
        .unwrap()
        .iter()
        .any(|o| o["peak_host_staging_ops"] == 1));
    assert!(d
        .rejected(&restore, "model declined state".into(), 1.)
        .is_some());
    assert!(d.resources()["owners"]
        .as_array()
        .unwrap()
        .iter()
        .all(|o| o["kind"] == "resident" && o.get("peak_host_staging_ops").is_none()));
    assert!(d.idle());
}

#[test]
fn independent_plugin_queues_share_one_physical_host_budget() {
    let mut gpu = plan("generation", "gpu-queue", 1);
    let mut npu = plan("encoder", "npu-queue", 1);
    for p in [&mut gpu, &mut npu] {
        p["resident_mib"] = json!({"host":40});
        p["session_mib"] = json!({"host":5});
        p["work_mib"] = json!({"host":10});
    }
    gpu["resident_mib"]["vram"] = json!(50);
    for (limit, both) in [(109, false), (110, true)] {
        let c:Catalog=serde_json::from_value(json!({"version":1,"devices":{"host":limit,"vram":100},
            "compute_devices":{"gpu-queue":{"provider":"gpu","ready":true,"memory_domains":["host","vram"]},
            "npu-queue":{"provider":"npu","ready":true,"memory_domains":["host"]}},
            "plans":[gpu,npu],"plugins":{"p":{"program":"unused"}}})).unwrap();
        let mut invalid = c.plans[1].clone();
        invalid.work_mib.insert("vram".into(), 5);
        assert!(!invalid.compatible(&c));
        let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
        d.add(job("a", "generation", 0)).unwrap();
        let a = step(&mut d, "a");
        d.add(job("b", "encoder", 1)).unwrap();
        assert_eq!(d.next_action().is_some(), both);
        let snap = d.resources();
        assert_eq!(
            snap["domains"]["host"]["reserved_mib"],
            if both { 110 } else { 55 }
        );
        assert!(snap["domains"].get("npu-queue").is_none());
        if !both {
            done(&mut d, &a, true);
            step(&mut d, "b");
        }
    }
}

#[test]
fn observed_reload_changes_routing_and_idle_retirement_after_cold_starts() {
    let mut c = catalog();
    let mut replica = c.plans[0].clone();
    replica.id = "replica".into();
    replica.resident_mib.insert("gpu".into(), 25);
    replica.load_ms = 100;
    c.plans[0].resident_mib = replica.resident_mib.clone();
    c.plans[0].load_ms = 1;
    c.plans.push(replica);
    let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
    for (id, plan, observed) in [("a", "large", 350.), ("b", "replica", 12.)] {
        let mut req = job(id, "large", 0);
        req.plan = Some(plan.into());
        d.add(req).unwrap();
        let a = step(&mut d, id);
        d.loaded(a.plan(), observed, json!({}));
        done(&mut d, &a, true);
    }
    d.add(job("pressure", "other", 1)).unwrap();
    let first = d.next_action().unwrap();
    assert!(matches!(first, Action::Unload { plan: 3 }));
    done(&mut d, &first, false);
    let second = d.next_action().unwrap();
    assert!(matches!(second, Action::Unload { plan: 0 }));
    done(&mut d, &second, false);
    let pressure = step(&mut d, "pressure");
    done(&mut d, &pressure, true);
    d.add(job("routed", "large", 0)).unwrap();
    let unload = d.next_action().unwrap();
    assert!(matches!(unload, Action::Unload { plan: 1 }));
    done(&mut d, &unload, false);
    assert_eq!(step(&mut d, "routed").plan(), 3);
}

#[test]
fn wait_for_a_measured_short_tail_or_park_when_the_estimate_is_missing_or_too_slow() {
    for (remaining, deadline, drain) in [
        (Some(2), None, true),
        (Some(20), None, false),
        (Some(0), None, false),
        (None, None, false),
        (Some(2), Some(1000), false),
    ] {
        let mut c = catalog();
        c.devices.insert("cpu:0".into(), 15);
        let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
        let progress = |steps| {
            serde_json::from_value::<Progress>(json!({
                "phase":"integration","next_phase":"integration","remaining_steps":steps,"tokens":1
            }))
            .unwrap()
        };
        d.add(job("tail", "large", 0)).unwrap();
        let cold = step(&mut d, "tail");
        d.loaded(0, 100., json!({"host_checkpoint":"directory-v1"}));
        d.complete(&cold, progress(Some(25)), 120.);
        let warm = step(&mut d, "tail");
        d.complete(&warm, progress(remaining), 10.);
        let mut foreground = job("waiting", "other", 10);
        foreground.deadline_ms = deadline;
        d.add(foreground).unwrap();
        let action = d.next_action().unwrap();
        if drain {
            assert!(matches!(
                action,
                Action::Step {
                    plan: 0,
                    start: None,
                    ..
                }
            ));
            let decision = d.instances()["instances"]["large"]["lifecycle"]["last_drain"].clone();
            assert_eq!(decision["estimate_ms"], 20.);
            assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 90);
            done(&mut d, &action, true);
            let unload = d.next_action().unwrap();
            assert!(matches!(unload, Action::Unload { plan: 0 }));
            assert!(d.next_action().is_none());
            done(&mut d, &unload, false);
            step(&mut d, "waiting");
        } else {
            assert!(matches!(action, Action::Park(_)));
        }
    }
}

#[test]
fn oversized_cold_alternative_cannot_retire_a_healthy_idle_worker() {
    let mut c = catalog();
    c.plans[1].model = "portable".into();
    c.plans[1].resident_mib.insert("gpu".into(), 100);
    let mut portable = c.plans[2].clone();
    portable.id = "portable-cpu".into();
    portable.model = "portable".into();
    c.plans.push(portable);
    let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
    d.add(job("healthy", "large", 0)).unwrap();
    let gpu = step(&mut d, "healthy");
    done(&mut d, &gpu, true);
    d.add(job("occupying", "small", 0)).unwrap();
    let busy = step(&mut d, "occupying");
    d.add(job("target", "portable", 5)).unwrap();
    assert!(d.next_action().is_none());
    assert_eq!(d.instances()["instances"]["large"]["state"], "ready");
    done(&mut d, &busy, true);
    // Only the feasible CPU candidate can trigger retirement for this job.
    let release = d.next_action().unwrap();
    assert!(matches!(release, Action::Unload { plan: 2 }));
    done(&mut d, &release, false);
    assert_eq!(step(&mut d, "target").plan(), 3);
}

#[test]
fn independent_samples_preserve_each_domains_inflight_grants() {
    use std::time::Instant;

    let mut cat = catalog();
    cat.plans[0].resident_mib.insert("cpu".into(), 30);
    cat.memory_probes = Some(
        serde_json::from_value(json!({
            "host": {"domains":["cpu"],"command":{"program":"unused"}},
            "card": {"domains":["gpu"],"command":{"program":"unused"}}
        }))
        .unwrap(),
    );
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.begin_memory_probes().unwrap();
    d.add(job("first", "large", 0)).unwrap();
    assert!(d.next_action().is_none());
    let sampled = Instant::now();
    d.observe_provider("host", sampled, Ok([("cpu".into(), 75)].into()));
    assert!(d.next_action().is_none());
    d.observe_provider("card", sampled, Ok([("gpu".into(), 100)].into()));
    let first = step(&mut d, "first");
    done(&mut d, &first, true);
    d.add(job("next", "small", 0)).unwrap();
    // The GPU sample must neither report CPU headroom nor advance its observation clock.
    d.observe_provider(
        "card",
        Instant::now(),
        Ok([("gpu".into(), 20), ("cpu".into(), 100)].into()),
    );
    assert!(d.next_action().is_none());
    assert_eq!(d.resources()["domains"]["cpu"]["grantable_mib"], 45);
    d.observe_provider("host", Instant::now(), Ok([("cpu".into(), 65)].into()));
    d.observe_provider("host", sampled, Err("late failure".into()));
    assert_eq!(d.resources()["domains"]["cpu"]["grantable_mib"], 65);
    step(&mut d, "next");
}

#[test]
fn lazy_pool_only_credits_backing_after_a_settled_sample() {
    use std::time::Instant;
    let mib = 1 << 20;
    let mut cat = catalog();
    cat.plans[0].resident_mib.insert("gpu".into(), 30);
    cat.plans[1].resident_mib.insert("gpu".into(), 10);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let sample = |d: &mut Dispatcher, time| d.observe_headroom(time, [("gpu".into(), 38)].into());
    let free = |d: &Dispatcher| {
        d.resources()["domains"]["gpu"]["grantable_mib"]
            .as_u64()
            .unwrap()
    };
    let report = |n| json!({"resident_pool_bytes":{"gpu":{"quota": 24*mib,"allocated":n}}});
    d.add(job("owner", "large", 0)).unwrap();
    let open = step(&mut d, "owner");
    d.loaded(0, 1., report(0));
    done(&mut d, &open, false);
    sample(&mut d, Instant::now());
    assert_eq!(free(&d), 14);
    let advance = step(&mut d, "owner");
    let overlapped = Instant::now();
    let result = |n| {
        serde_json::from_value(json!({"phase":"update","tokens":1,"telemetry":report(n)})).unwrap()
    };
    d.complete(&advance, result(8 * mib - 1), 1.);
    sample(&mut d, overlapped);
    assert_eq!(free(&d), 14);
    sample(&mut d, Instant::now());
    assert_eq!(free(&d), 21);
    let advance = step(&mut d, "owner");
    d.complete(&advance, result(mib), 1.);
    assert_eq!(free(&d), 15);
    d.add(job("peer", "other", 8)).unwrap();
    let a = d.next_action().unwrap();
    assert!(matches!(&a, Action::Step { id, .. } if id == "owner"));
    d.complete(&a, result(9 * mib), 1.);
    sample(&mut d, Instant::now());
    step(&mut d, "peer");
}

#[test]
fn timed_admission_resamples_backing_settled_after_both_submission_and_probe() {
    use std::time::Instant;
    for pool in [true, false] {
        let mut cat = catalog();
        cat.plans[0].resident_mib.insert("gpu".into(), 30);
        cat.plans[1].resident_mib.insert("gpu".into(), 10);
        if !pool {
            cat.plans[0].lazy_session_domains.push("gpu".into());
            cat.plans[0].session_mib.insert("gpu".into(), 24);
        }
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let set_sample = |d: &mut Dispatcher| {
            d.observe_headroom(Instant::now(), [("gpu".to_owned(), 38)].into());
        };
        let backing = |bytes| {
            if pool {
                json!({"resident_pool_bytes":{"gpu":{"quota":24 << 20,"allocated":bytes}}})
            } else {
                json!({"session_allocated_bytes":{"gpu":bytes}})
            }
        };
        let result = |bytes, waiting| {
            serde_json::from_value(json!({
                "phase":"work", "telemetry":backing(bytes),
                "input_boundary": if waiting {json!({"update":true})} else {Value::Null}
            }))
            .unwrap()
        };
        d.add(job("owner", "large", 0)).unwrap();
        let open = step(&mut d, "owner");
        d.loaded(0, 1., backing(0));
        d.complete(&open, result(0, false), 1.);
        set_sample(&mut d);
        let active = step(&mut d, "owner");
        let mut peer = job("timed", "other", 8);
        peer.deadline_ms = Some(5000);
        d.add(peer).unwrap();
        set_sample(&mut d);
        assert!(d.next_action().is_none());
        assert!(d.take_memory_refreshes().is_empty());
        d.complete(&active, result(24 << 20, true), 1.);
        assert!(d.next_action().is_none());
        assert!(
            d.take_memory_refreshes().contains_key("gpu"),
            "missing refresh after the worker settled (pool={pool})"
        );
        assert_eq!(d.resources()["domains"]["gpu"]["grantable_mib"], 14);
        set_sample(&mut d);
        step(&mut d, "timed");
        assert!(d.take_memory_refreshes().is_empty());
    }
}

#[test]
fn overlapping_pool_sample_requires_the_same_backing_on_both_sides() {
    use std::time::Instant;
    let bytes = 24 << 20;
    let pool = |generation, allocated| json!({"quota":bytes, "allocated":allocated, "allocation_generation":generation});
    let progress = |row: Value, wait| {
        serde_json::from_value(json!({
            "phase":"work", "telemetry":{"resident_pool_bytes":{"gpu":row,"cpu":pool(Some(1),bytes)}},
            "input_boundary": if wait {json!({"update":1})} else {Value::Null}
        }))
        .unwrap()
    };
    for receipt_first in [false, true] {
        for (initial, end, reading, credited, admits) in [
            (
                pool(Some(1), bytes),
                pool(Some(1), bytes),
                Some(38),
                bytes,
                true,
            ),
            (
                pool(Some(1), bytes),
                pool(Some(1), bytes),
                Some(18),
                bytes,
                false,
            ),
            (pool(Some(1), bytes), pool(Some(1), bytes), None, 0, false),
            (pool(None, bytes), pool(Some(1), bytes), Some(38), 0, false),
            (
                pool(Some(1), bytes),
                pool(Some(2), bytes),
                Some(38),
                0,
                false,
            ),
            (pool(Some(1), bytes), pool(None, bytes), Some(38), 0, false),
            (
                pool(Some(1), bytes),
                pool(Some(1), bytes / 2),
                Some(38),
                0,
                false,
            ),
            (
                pool(Some(1), bytes),
                pool(Some(1), bytes + 1),
                Some(38),
                0,
                false,
            ),
        ] {
            let mut cat = catalog();
            cat.plans[0].resident_mib.insert("gpu".into(), 30);
            cat.plans[0].resident_mib.insert("cpu".into(), 30);
            cat.plans[1].resident_mib.insert("gpu".into(), 10);
            cat.memory_probes = Some(
                serde_json::from_value(json!({
                    "card":{"domains":["gpu"],"command":{"program":"unused"}}
                }))
                .unwrap(),
            );
            let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
            d.begin_memory_probes().unwrap();
            d.observe_provider("card", Instant::now(), Ok([("gpu".to_owned(), 100)].into()));
            d.add(job("owner", "large", 0)).unwrap();
            let open = step(&mut d, "owner");
            d.loaded(0, 1., json!({}));
            d.complete(&open, progress(initial, false), 1.);
            d.observe_provider("card", Instant::now(), Ok([("gpu".to_owned(), 100)].into()));
            let active = step(&mut d, "owner");
            let mut peer = job("timed", "other", 8);
            peer.deadline_ms = Some(5000);
            d.add(peer).unwrap();
            let start = Instant::now();
            let observe = |d: &mut Dispatcher| {
                d.observe_provider(
                    "card",
                    start,
                    reading
                        .map(|v| [("gpu".to_owned(), v)].into())
                        .ok_or("no reading".into()),
                )
            };
            let credit = |d: &Dispatcher| {
                let r = d.resources();
                let donor = r["owners"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|row| row["kind"] == "resident")
                    .unwrap();
                assert_eq!(donor["resident_pool_bytes"]["cpu"]["sampled_allocated"], 0);
                donor["resident_pool_bytes"]["gpu"]["sampled_allocated"]
                    .as_u64()
                    .unwrap()
            };
            if !receipt_first {
                observe(&mut d);
                assert_eq!(credit(&d), 0);
                assert!(d.next_action().is_none());
            }
            d.complete(&active, progress(end, true), 1.);
            if receipt_first {
                observe(&mut d);
            }
            assert_eq!(credit(&d), credited);
            if admits {
                step(&mut d, "timed");
            } else {
                assert!(d.next_action().is_none());
            }
        }
    }
}

#[test]
fn pool_revocation_waits_for_consistent_ack_and_can_make_partial_progress() {
    let mib = 1 << 20;
    let pool = |quota, allocated| json!({"gpu":{"quota":quota*mib,"allocated":allocated*mib,"revocable_mib":20}});
    let progress = |telemetry: Value| {
        serde_json::from_value(json!({"phase":"revoke_pool","tokens":0,"telemetry":telemetry}))
            .unwrap()
    };
    for response in [
        json!({"revoked_mib":3, "resident_pool_bytes":pool(21,4)}),
        json!({"revoked_mib":8, "resident_pool_bytes":pool(17,4)}),
        json!({"revoked_mib":8, "resident_pool_bytes":pool(16,3)}),
        json!({"revoked_mib":9, "resident_pool_bytes":pool(15,4)}),
        json!({"error":"pool is pinned"}),
    ] {
        let mut cat = catalog();
        cat.plans[0].resident_mib.insert("gpu".into(), 40);
        cat.plans[1].resident_mib.insert("gpu".into(), 10);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("owner", "large", 0)).unwrap();
        let first = step(&mut d, "owner");
        d.loaded(0, 1., json!({"resident_pool_bytes": pool(24,4)}));
        done(&mut d, &first, true);
        d.observe_headroom(std::time::Instant::now(), [("gpu".into(), 32)].into());
        d.add(job("waiting", "other", 2)).unwrap();
        let offer = d.next_action().unwrap();
        assert!(matches!(
            offer,
            Action::RevokePool {
                plan: 0,
                mib: 8,
                ..
            }
        ));
        let snapshot = d.resources();
        assert_eq!(snapshot["domains"]["gpu"]["grantable_mib"], 12);
        assert_eq!(snapshot["domains"]["gpu"]["reserved_mib"], 40);
        assert!(d.next_action().is_none());
        let partial = response["revoked_mib"] == 3;
        d.complete(&offer, progress(response), 1.);
        let snapshot = d.resources();
        assert_eq!(snapshot["domains"]["gpu"]["observed_free_mib"], 32);
        if partial {
            assert_eq!(snapshot["domains"]["gpu"]["grantable_mib"], 15);
            assert_eq!(snapshot["domains"]["gpu"]["reserved_mib"], 37);
            let rest = d.next_action().unwrap();
            assert!(matches!(
                rest,
                Action::RevokePool {
                    plan: 0,
                    mib: 5,
                    ..
                }
            ));
            d.complete(
                &rest,
                progress(json!({"revoked_mib":5,"resident_pool_bytes":pool(16,4)})),
                1.,
            );
            step(&mut d, "waiting");
        } else {
            assert_eq!(snapshot["domains"]["gpu"]["grantable_mib"], 12);
            assert_eq!(snapshot["domains"]["gpu"]["reserved_mib"], 40);
            assert!(matches!(d.next_action(), Some(Action::Unload { plan: 0 })));
        }
    }
}

#[test]
fn explicit_start_borrows_unused_pool_quota_only_if_all_domains_can_fit() {
    for (manual, host_need, expected) in [
        (true, 15, "ready"),
        (false, 15, "skipped_capacity"),
        (true, 101, "skipped_capacity"),
    ] {
        let mut cat = catalog();
        cat.plans[2].resident_mib.insert("gpu".into(), 30);
        cat.plans[2].resident_mib.insert("cpu".into(), host_need);
        cat.prewarm = vec!["small".into()];
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let pool = |quota: u64| json!({"gpu":{"quota":quota<<20,"allocated":4<<20,"revocable_mib":quota-4}});
        d.add(job("owner", "large", 0)).unwrap();
        let first = step(&mut d, "owner");
        d.loaded(0, 1., json!({"resident_pool_bytes":pool(24)}));
        done(&mut d, &first, true);
        if manual {
            d.start_model("small").unwrap();
        }
        if expected == "ready" {
            let recall = d.next_action().unwrap();
            assert!(matches!(
                recall,
                Action::RevokePool {
                    plan: 0,
                    mib: 10,
                    ..
                }
            ));
            d.start_model("small").unwrap();
            assert!(d.next_action().is_none());
            assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 80);
            let report=serde_json::from_value(json!({"phase":"revoke_pool","telemetry":{"revoked_mib":10,"resident_pool_bytes":pool(14)}})).unwrap();
            d.complete(&recall, report, 1.);
            assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 2 })));
            d.ready(2, json!({}));
        } else {
            assert!(d.next_action().is_none());
            assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 80);
        }
        assert_eq!(
            d.instances()["instances"]["small"]["lifecycle"]["prewarm"]["status"],
            expected
        );
    }
}

#[test]
fn explicit_start_waits_for_busy_lender_and_rechecks_its_offer_at_the_boundary() {
    for (offer, needed, manual, before, after) in [
        (20, 15, true, "waiting_safe_point", "ready"),
        (4, 15, true, "waiting_safe_point", "skipped_capacity"),
        (20, 40, true, "skipped_capacity", "skipped_capacity"),
        (20, 15, false, "skipped_capacity", "skipped_capacity"),
    ] {
        let mut cat = catalog();
        cat.plans[0].resident_mib.insert("cpu".into(), 90);
        cat.plans[0].work_mib.insert("cpu".into(), 6);
        cat.plans[2].resident_mib.insert("cpu".into(), needed);
        cat.prewarm = vec!["small".into()];
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let pool = |offer| json!({"cpu":{"quota":24<<20,"allocated":4<<20,"revocable_mib":offer}});
        d.add(job("ongoing", "large", 0)).unwrap();
        let active = step(&mut d, "ongoing");
        d.loaded(0, 1., json!({"resident_pool_bytes":pool(20)}));
        if manual {
            d.start_model("small").unwrap();
        }
        assert!(d.next_action().is_none());
        assert_eq!(
            d.instances()["instances"]["small"]["lifecycle"]["prewarm"]["status"],
            before
        );
        assert_eq!(d.resources()["domains"]["cpu"]["reserved_mib"], 96);
        let receipt = serde_json::from_value(json!({"phase":"forward","output":true,
            "telemetry":{"resident_pool_bytes":pool(offer)}}))
        .unwrap();
        d.complete(&active, receipt, 1.);
        if after == "ready" {
            let loan = d.next_action().unwrap();
            assert!(matches!(
                loan,
                Action::RevokePool {
                    plan: 0,
                    mib: 10,
                    ..
                }
            ));
            let receipt = serde_json::from_value(json!({"phase":"revoke_pool","telemetry":{
                "revoked_mib":10,"resident_pool_bytes":{"cpu":{"quota":14<<20,"allocated":4<<20}}
            }}))
            .unwrap();
            d.complete(&loan, receipt, 1.);
            assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 2 })));
            d.ready(2, json!({}));
        } else {
            assert!(d.next_action().is_none());
        }
        assert_eq!(
            d.instances()["instances"]["small"]["lifecycle"]["prewarm"]["status"],
            after
        );
    }
}

#[test]
fn waiting_start_can_use_one_ordinary_step_boundary_without_cutting_a_timed_turn() {
    for (priority, deadline, yields) in
        [(0, None, true), (0, Some(60_000), false), (3, None, false)]
    {
        let mut cat = catalog();
        cat.plans[0].resident_mib.insert("cpu".into(), 90);
        cat.plans[2].resident_mib.insert("cpu".into(), 15);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let mut long = job("long", "large", priority);
        long.deadline_ms = deadline;
        d.add(long).unwrap();
        let active = step(&mut d, "long");
        let pool = |quota| json!({"cpu":{"quota":(quota as u64)<<20,"allocated":4<<20,"revocable_mib":quota-4}});
        d.loaded(0, 1., json!({"resident_pool_bytes":pool(24)}));
        d.start_model("small").unwrap();
        assert!(d.next_action().is_none());
        done(&mut d, &active, false);
        if !yields {
            let continued = step(&mut d, "long");
            done(&mut d, &continued, true);
        }
        let recall = d.next_action().unwrap();
        assert!(matches!(
            recall,
            Action::RevokePool {
                plan: 0,
                mib: 10,
                ..
            }
        ));
        let receipt = serde_json::from_value(json!({"phase":"revoke_pool","telemetry":{
            "revoked_mib":10,"resident_pool_bytes":pool(14)}}))
        .unwrap();
        d.complete(&recall, receipt, 1.);
        let active = yields.then(|| step(&mut d, "long"));
        assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 2 })));
        d.ready(2, json!({}));
        if let Some(active) = active {
            done(&mut d, &active, true);
        }
        assert!(d.idle());
    }
}

#[test]
fn manual_start_settles_one_loan_at_a_time_across_donors() {
    let mut cat = catalog();
    cat.plans[0].resident_mib.insert("gpu".into(), 40);
    cat.plans[1].resident_mib.insert("gpu".into(), 40);
    cat.plans[2].resident_mib.insert("gpu".into(), 32);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let pool = |quota: u64| json!({"gpu":{"quota":quota<<20,"allocated":0,"revocable_mib":quota}});
    for (i, model) in ["large", "other"].into_iter().enumerate() {
        d.add(job(model, model, 0)).unwrap();
        let open = step(&mut d, model);
        d.loaded(i, 1., json!({"resident_pool_bytes":pool(8)}));
        done(&mut d, &open, true);
    }
    d.start_model("small").unwrap();
    for expected in [8, 4] {
        let recall = d.next_action().unwrap();
        assert!(matches!(recall,Action::RevokePool{mib,..} if mib==expected));
        assert!(d.next_action().is_none());
        assert_eq!(
            d.instances()["instances"]["small"]["lifecycle"]["prewarm"]["status"],
            "waiting_quota"
        );
        let report=serde_json::from_value(json!({"phase":"revoke_pool","telemetry":{"revoked_mib":expected,"resident_pool_bytes":pool(8-expected)}})).unwrap();
        d.complete(&recall, report, 1.);
    }
    assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 2 })));
    d.ready(2, json!({}));
    assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 100);
}

#[test]
fn independent_start_can_wait_for_unused_quota_without_counting_it_as_physical_memory() {
    for (physical, receipt, expected) in [
        (20, 8, "ready"),
        (20, 3, "skipped_capacity"),
        (20, 0, "skipped_capacity"),
        (19, 8, "skipped_capacity"),
    ] {
        let mut cat = catalog();
        cat.live_probe = true;
        cat.memory_probes = Some(
            serde_json::from_value(json!({
                "card":{"domains":["gpu"],"command":{"program":"unused"}}
            }))
            .unwrap(),
        );
        cat.plans[0].resident_mib.insert("gpu".into(), 40);
        cat.plans[1].resident_mib.insert("gpu".into(), 10);
        cat.plans[2].resident_mib.insert("gpu".into(), 20);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.begin_memory_probes().unwrap();
        let sample = |d: &mut Dispatcher, free| {
            d.observe_provider(
                "card",
                std::time::Instant::now(),
                Ok([("gpu".into(), free)].into()),
            )
        };
        let pool =
            |quota| json!({"gpu":{"quota":(quota as u64)<<20,"allocated":0,"revocable_mib":quota}});
        sample(&mut d, 100);
        d.add(job("owner", "large", 0)).unwrap();
        let open = step(&mut d, "owner");
        d.loaded(0, 1., json!({"resident_pool_bytes":pool(8)}));
        done(&mut d, &open, true);
        sample(&mut d, 20);
        d.add(job("waiting", "other", 0)).unwrap();
        let recall = d.next_action().unwrap();
        assert!(matches!(
            recall,
            Action::RevokePool {
                plan: 0,
                mib: 8,
                ..
            }
        ));
        assert!(d.cancel("waiting").unwrap());
        d.start_model("small").unwrap();
        sample(&mut d, physical);
        assert!(d.next_action().is_none());
        assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 40);
        let status = &d.instances()["instances"]["small"]["lifecycle"]["prewarm"]["status"];
        assert_eq!(
            status,
            if physical == 19 {
                "skipped_capacity"
            } else {
                "waiting_quota"
            }
        );
        let progress = serde_json::from_value(json!({"phase":"revoke_pool","telemetry":{
            "revoked_mib":receipt,"resident_pool_bytes":pool(8-receipt)
        }}))
        .unwrap();
        d.complete(&recall, progress, 1.);
        assert_eq!(
            d.resources()["domains"]["gpu"]["reserved_mib"],
            40 - receipt
        );
        assert!(d.next_action().is_none());
        sample(&mut d, physical);
        if receipt == 3 {
            // The donor still offers five MiB. The explicit start can request the remainder;
            // a refusal must leave the first receipt as the only credit.
            let rest = d.next_action().unwrap();
            assert!(matches!(
                rest,
                Action::RevokePool {
                    plan: 0,
                    mib: 5,
                    ..
                }
            ));
            let refusal = serde_json::from_value(
                json!({"phase":"revoke_pool","telemetry":{"revoked_mib":0}}),
            )
            .unwrap();
            d.complete(&rest, refusal, 1.);
            assert!(d.next_action().is_none());
            sample(&mut d, physical);
        }
        if expected == "ready" {
            assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 2 })));
            d.ready(2, json!({}));
        } else {
            assert!(d.next_action().is_none());
        }
        assert_eq!(
            d.instances()["instances"]["small"]["lifecycle"]["prewarm"]["status"],
            expected
        );
    }
}

#[test]
fn capped_instance_keeps_its_slots_until_session_release_or_cancel_ack() {
    let mut cat = catalog();
    cat.plans[0].max_sessions = std::num::NonZeroUsize::new(2);
    cat.plans[0].batch.insert("test".into(), 4);
    cat.plans[0].resident_mib.insert("gpu".into(), 30);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("stream", "large", 0)).unwrap();
    let open = step(&mut d, "stream");
    d.complete(
        &open,
        serde_json::from_value(json!({"phase":"hold","input_boundary":{"update":null}})).unwrap(),
        1.,
    );
    for id in ["a", "b", "c"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    assert_eq!(d.instances()["instances"]["large"]["bound_sessions"], 1);
    let a = step(&mut d, "a");
    assert!(matches!(d.coalesce(a.clone()), Action::Step { .. }));
    d.complete(
        &a,
        serde_json::from_value(json!({"phase":"hold","input_boundary":{"update":null}})).unwrap(),
        1.,
    );
    assert!(d.next_action().is_none());
    assert!(!d.cancel("stream").unwrap());
    let stop = d.next_action().unwrap();
    assert!(matches!(stop, Action::Cancel { .. }));
    assert!(d.next_action().is_none());
    assert_eq!(d.instances()["instances"]["large"]["bound_sessions"], 2);
    assert_eq!(
        d.instances()["instances"]["large"]["acknowledged_sessions"],
        2
    );
    done(&mut d, &stop, false);
    assert_eq!(d.instances()["instances"]["large"]["bound_sessions"], 1);
    let b = step(&mut d, "b");
    done(&mut d, &b, true);
    step(&mut d, "c");
}

#[test]
fn migration_respects_destination_session_limit_and_whole_group_capacity() {
    let mut d = consolidation_case(100, "v1", false);
    d.catalog.plans[1].max_sessions = std::num::NonZeroUsize::new(1);
    let err = d.reserve_relocation("movable1", "text-b", 1).unwrap_err();
    assert!(err.to_string().contains("session limit"));
    d.catalog.plans[1].max_sessions = std::num::NonZeroUsize::new(2);
    assert!(d.next_action().is_none()); // One spare slot cannot consolidate both sessions.
    assert_eq!(
        d.reserve_relocation("movable1", "text-b", 1).unwrap(),
        Some((0, 1))
    );
    d.finish_relocation("movable1", true, 1.);
    assert!(d.reserve_relocation("movable2", "text-b", 1).is_err());
}

#[test]
fn observed_shortage_waits_for_the_same_domain_to_sample_a_physical_release() {
    use std::time::Instant;
    let mut cat = catalog();
    for p in &mut cat.plans[..2] {
        p.resident_mib.insert("gpu".into(), 20);
    }
    let peer = serde_json::from_value(plan("incoming", "gpu", 30)).unwrap();
    cat.plans.push(peer);
    cat.memory_probes = Some(
        serde_json::from_value(json!({
            "host":{"domains":["cpu"],"command":{"program":"unused"}},
            "card":{"domains":["gpu"],"command":{"program":"unused"}}
        }))
        .unwrap(),
    );
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    for (id, model) in [("a", "large"), ("b", "other")] {
        d.add(job(id, model, 0)).unwrap();
        let a = step(&mut d, id);
        done(&mut d, &a, true);
    }
    d.begin_memory_probes().unwrap();
    d.observe_provider("card", Instant::now(), Ok([("gpu".into(), 10)].into()));
    d.add(job("waiting", "incoming", 4)).unwrap();
    let release = d.next_action().unwrap();
    assert!(matches!(release, Action::Unload { .. }));
    let early = Instant::now();
    done(&mut d, &release, false);
    assert!(d.next_action().is_none());
    d.observe_provider("card", early, Ok([("gpu".into(), 10)].into()));
    d.observe_provider("host", Instant::now(), Ok([("cpu".into(), 100)].into()));
    assert_eq!(
        d.resources()["domains"]["gpu"]["release_awaiting_sample"],
        true
    );
    d.add(job("separate", "small", 0)).unwrap();
    let independent = step(&mut d, "separate");
    done(&mut d, &independent, true);
    assert!(d.next_action().is_none());
    d.observe_provider("card", Instant::now(), Ok([("gpu".into(), 40)].into()));
    step(&mut d, "waiting");
}

#[test]
fn observed_drop_can_preserve_a_warm_instance_until_recovery() {
    for (reload_ms, deadline, compatible) in [
        (2000., None, true),
        (0., None, false),
        (2000., Some(200), false),
    ] {
        let mut cat = catalog();
        cat.plans[0].resident_mib.insert("gpu".into(), 12);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("warm", "large", 0)).unwrap();
        let a = step(&mut d, "warm");
        d.loaded(0, reload_ms, json!({}));
        done(&mut d, &a, true);
        let sample = |d: &mut Dispatcher, n| {
            d.observe_headroom(std::time::Instant::now(), [("gpu".into(), n)].into());
        };
        sample(&mut d, 88);
        sample(&mut d, 72);
        let mut other = job("peer", "other", 1);
        other.deadline_ms = deadline;
        d.add(other).unwrap();
        if compatible {
            assert!(d.next_action().is_none());
            sample(&mut d, 88);
            step(&mut d, "peer");
        } else {
            assert!(matches!(d.next_action(), Some(Action::Unload { plan: 0 })));
        }
    }
}

#[test]
fn keep_idle_peer_when_active_sessions_prevent_admission_even_after_eviction() {
    let mut cat = catalog();
    cat.plans[0].resident_mib.insert("gpu".into(), 50);
    cat.plans[1].resident_mib.insert("gpu".into(), 20);
    cat.plans[2].compute = vec!["gpu".into()];
    cat.plans[2].resident_mib = [("gpu".into(), 55)].into();
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("active", "large", 0)).unwrap();
    let a = step(&mut d, "active");
    done(&mut d, &a, false);
    d.add(job("peer", "other", 8)).unwrap();
    let b = step(&mut d, "peer");
    done(&mut d, &b, true);
    d.add(job("blocked", "small", 12)).unwrap();
    let a = step(&mut d, "active");
    done(&mut d, &a, true);
    assert!(matches!(d.next_action(), Some(Action::Unload { .. })));
}

#[test]
fn advance_a_full_runnable_width_before_opening_another_peer() {
    let mut cat = catalog();
    cat.plans[0].step_batch.insert("test".into(), 2);
    // This alternative implements the same task, but cannot fit even once.
    // Its lack of a runnable group must not force another open on the GPU.
    cat.plans[2].model = cat.plans[0].model.clone();
    cat.plans[2].resident_mib.insert("cpu".into(), 101);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    for id in ["one", "two", "three"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    let a = step(&mut d, "one");
    done(&mut d, &a, false);
    let b = step(&mut d, "two");
    done(&mut d, &b, false);
    let mut urgent = job("urgent", "large", 8);
    urgent.deadline_ms = Some(1000);
    d.add(urgent).unwrap();
    let urgent = step(&mut d, "urgent");
    done(&mut d, &urgent, true);
    let a = step(&mut d, "one");
    done(&mut d, &a, true);
    step(&mut d, "three");
}

#[test]
fn initial_input_filters_admission_and_open_batches_on_each_candidate() {
    let cat = catalog();
    let mut fixed = cat.plans[2].clone();
    fixed.model = "shared".into();
    fixed
        .input_equals
        .insert("/sensor~1a/~0scale".into(), json!([1, 3]));
    fixed.input_equals.insert("/optional".into(), Value::Null);
    fixed.batch.insert("test".into(), 3);
    let mut flexible = cat.plans[0].clone();
    flexible.model = fixed.model.clone();
    let mut first = job("fixed", "shared", 0);
    first.plan = Some(fixed.id.clone());
    first.input = json!({"sensor/a":{"~scale":[1,3]}, "optional":null});
    let mut waiting = first.clone();
    waiting.id = "flexible".into();
    waiting.plan = None;
    waiting.input.as_object_mut().unwrap().remove("optional");
    let mut d = Dispatcher::new(
        Catalog {
            plans: vec![fixed, flexible],
            ..cat
        },
        Box::new(Interactive),
    )
    .unwrap();
    d.add(first.clone()).unwrap();
    d.add(waiting).unwrap();
    let a = step(&mut d, "fixed");
    assert!(matches!(d.coalesce(a), Action::Step { plan: 0, .. }));
    assert!(matches!(
        step(&mut d, "flexible"),
        Action::Step { plan: 1, .. }
    ));
    first.id = "unsupported".into();
    first.input["sensor/a"]["~scale"] = json!([2, 3]);
    let err = d.add(first).unwrap_err().to_string();
    assert!(err.contains("/sensor~1a/~0scale mismatch"), "{err}");
}

#[test]
fn warm_retention_compares_recoverable_headroom_after_session_promises() {
    use std::time::Instant;
    for (prior, low, should_wait) in [(80, 44, true), (50, 26, false)] {
        let mut cat = catalog();
        cat.plans[0].resident_mib.insert("gpu".into(), 20);
        cat.plans[0].session_mib.insert("gpu".into(), 24);
        cat.plans[0].lazy_session_domains = vec!["gpu".into()];
        cat.plans[1].resident_mib.insert("gpu".into(), 20);
        cat.plans
            .push(serde_json::from_value(plan("incoming", "gpu", 20)).unwrap());
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("idle", "other", 0)).unwrap();
        let warm = step(&mut d, "idle");
        d.loaded(1, 10000., Value::Null);
        done(&mut d, &warm, true);
        d.add(job("stream", "large", 0)).unwrap();
        let open = step(&mut d, "stream");
        d.complete(
            &open,
            serde_json::from_value(json!({"phase":"hold","input_boundary":{"update":1},
                    "telemetry":{"session_allocated_bytes":{"gpu":0}}}))
            .unwrap(),
            1.,
        );
        let sample = |d: &mut Dispatcher, free| {
            d.observe_headroom(Instant::now(), [("gpu".into(), free)].into())
        };
        sample(&mut d, prior);
        sample(&mut d, low);
        assert_eq!(d.resources()["domains"]["gpu"]["grantable_mib"], low - 24);
        d.add(job("new", "incoming", 0)).unwrap();
        if should_wait {
            let action = d.next_action();
            assert!(action.is_none(), "unexpected eviction: {action:?}");
            sample(&mut d, prior);
            step(&mut d, "new");
        } else {
            assert!(matches!(d.next_action(), Some(Action::Unload { plan: 1 })));
        }
    }
}

#[test]
fn private_session_reservations_follow_only_sampled_backing() {
    use std::time::Instant;
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.resident_mib.clear();
    p.session_mib.insert("gpu".into(), 40);
    p.lazy_session_domains = vec!["gpu".into()];
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("growing", "large", 1)).unwrap();
    let step_with_bytes = |d: &mut Dispatcher, bytes: Value| {
        let action = step(d, "growing");
        let progress = serde_json::from_value(json!({"phase":"step",
            "telemetry":{"session_allocated_bytes":{"gpu":bytes}}}))
        .unwrap();
        d.complete(&action, progress, 1.);
    };
    let sample = |d: &mut Dispatcher, started| {
        d.observe_headroom(started, [("gpu".into(), 55)].into());
    };
    let free = |d: &Dispatcher| {
        d.resources()["domains"]["gpu"]["grantable_mib"]
            .as_u64()
            .unwrap()
    };
    let mib = 1u64 << 20;
    step_with_bytes(&mut d, json!(0));
    sample(&mut d, Instant::now());
    assert_eq!(free(&d), 15);
    let before_growth = Instant::now();
    step_with_bytes(&mut d, json!(12 * mib + 100));
    sample(&mut d, before_growth);
    assert_eq!(free(&d), 15);
    sample(&mut d, Instant::now());
    assert_eq!(free(&d), 27);
    step_with_bytes(&mut d, json!(2 * mib));
    assert_eq!(free(&d), 17);
    for invalid in [json!(100 * mib), Value::Null] {
        step_with_bytes(&mut d, invalid);
        sample(&mut d, Instant::now());
        assert_eq!(free(&d), 15);
    }
    assert!(!d.cancel("growing").unwrap());
    let action = d.next_action().unwrap();
    assert!(matches!(action, Action::Cancel { .. }));
    assert_eq!(free(&d), 15);
    done(&mut d, &action, false);
    assert_eq!(free(&d), 55);
}

#[test]
fn batch_sampling_and_transfer_keep_private_backing_with_the_right_session() {
    use std::time::Instant;
    let mut source = plan("src", "gpu", 10);
    source["lazy_session_domains"] = json!(["gpu"]);
    source["step_batch"] = json!({"test":2});
    let mut dest = source.clone();
    dest["id"] = json!("dst");
    dest["step_ms"] = json!(500);
    let cat = serde_json::from_value(json!({"version":1,"devices":{"gpu":150,"cpu:0":20},
        "plugins":{"p":{"program":"unused"}},"plans":[source,dest],"prewarm":["src","dst"]}))
    .unwrap();
    let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
    for i in 0..2 {
        assert!(matches!(d.next_action(), Some(Action::Prewarm { plan }) if plan == i));
        d.loaded(i, 1., json!({"snapshot_group":"shared"}));
        d.ready(i, Value::Null);
    }
    let mib: u64 = 1 << 20;
    let row = |size: u64| {
        serde_json::from_value(json!({"phase":"compute","batch_key":"same",
        "telemetry":{"session_allocated_bytes":{"gpu":size*mib}}}))
        .unwrap()
    };
    for id in ["a", "b", "c"] {
        d.add(job(id, "src", 1)).unwrap();
    }
    for (i, id) in ["a", "b", "c"].iter().enumerate() {
        let a = step(&mut d, id);
        assert_eq!(a.plan(), 0);
        d.complete(&a, row((i + 1) as u64), 1.);
    }
    let sample =
        |d: &mut Dispatcher| d.observe_headroom(Instant::now(), [("gpu".into(), 100)].into());
    let owner = |d: &Dispatcher, id: &str| {
        d.resources()["owners"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["request"] == id && r["kind"] == "session")
            .unwrap()
            .clone()
    };
    sample(&mut d);
    let a = step(&mut d, "a");
    let batch = d.coalesce(a);
    assert!(matches!(&batch, Action::Batch {jobs, ..} if jobs.len()==2));
    sample(&mut d);
    for id in ["a", "b"] {
        assert_eq!(owner(&d, id)["sampled_session_bytes"]["gpu"], 0);
    }
    assert_eq!(owner(&d, "c")["sampled_session_bytes"]["gpu"], 3 * mib);
    d.finish_batch(&batch, vec![Ok(row(4)), Ok(row(2))], 1.);
    sample(&mut d);
    assert_eq!(owner(&d, "a")["sampled_session_bytes"]["gpu"], 4 * mib);
    assert_eq!(d.reserve_relocation("a", "dst", 1).unwrap(), Some((0, 1)));
    d.finish_relocation_with_reports(
        "a",
        true,
        1.,
        &json!({"shared_session_bytes":{"gpu":2*mib}}),
        &json!({"session_allocated_bytes":{"gpu":mib},"shared_session_bytes":{"gpu":0}}),
    );
    let status = d.resources();
    let residents = status["owners"].as_array().unwrap();
    for (plan, shared) in [("src", 2 * mib), ("dst", 0)] {
        let resident = residents
            .iter()
            .find(|r| r["kind"] == "resident" && r["plan"] == plan)
            .unwrap();
        assert_eq!(resident["shared_session_bytes"]["gpu"], shared);
    }
    let moved = owner(&d, "a");
    assert_eq!(moved["plan"], "dst");
    assert_eq!(moved["session_allocated_bytes"]["gpu"], mib);
    assert_eq!(moved["sampled_session_bytes"]["gpu"], 0);
    sample(&mut d);
    assert_eq!(owner(&d, "a")["sampled_session_bytes"]["gpu"], mib);
    assert_eq!(owner(&d, "b")["sampled_session_bytes"]["gpu"], 2 * mib);
}

#[test]
fn failed_domain_probe_revokes_its_sampled_private_and_pool_storage_credit() {
    use std::time::Instant;
    let mut cat = catalog();
    cat.plans[0].lazy_session_domains = vec!["gpu".into()];
    cat.memory_probes = Some(
        serde_json::from_value(json!({
            "card":{"domains":["gpu"],"command":{"program":"unused"}}
        }))
        .unwrap(),
    );
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.begin_memory_probes().unwrap();
    let sample = |d: &mut Dispatcher| {
        d.observe_provider("card", Instant::now(), Ok([("gpu".into(), 100)].into()))
    };
    sample(&mut d);
    d.add(job("listen", "large", 1)).unwrap();
    let a = step(&mut d, "listen");
    d.complete(
        &a,
        serde_json::from_value(json!({"phase":"listen",
        "input_boundary":{"update":null},"telemetry":{"session_allocated_bytes":{"gpu":2097152},
        "resident_pool_bytes":{"gpu":{"quota":4194304,"allocated":3145728}}}}))
        .unwrap(),
        1.,
    );
    let credit = |d: &Dispatcher| {
        let resources = d.resources();
        let owners = resources["owners"].as_array().unwrap();
        let session = owners.iter().find(|o| o["request"] == "listen").unwrap();
        let instance = owners.iter().find(|o| o["kind"] == "resident").unwrap();
        (
            session["sampled_session_bytes"]["gpu"].as_u64().unwrap(),
            instance["resident_pool_bytes"]["gpu"]["sampled_allocated"]
                .as_u64()
                .unwrap(),
        )
    };
    sample(&mut d);
    assert_eq!(credit(&d), (2097152, 3145728));
    d.observe_provider("card", Instant::now(), Err("unavailable".into()));
    assert_eq!(credit(&d), (0, 0));
    assert_eq!(d.resources()["domains"]["gpu"]["grantable_mib"], 0);
    sample(&mut d);
    assert_eq!(credit(&d), (2097152, 3145728));
}

#[test]
fn deadline_waits_only_for_an_available_warm_slot_within_its_budget() {
    for (deadline, slots, wait, overrun) in [
        (Some(500), 2, true, false),
        (Some(500), 2, true, true),
        (Some(60), 2, false, false),
        (Some(500), 1, false, false),
        (Some(3000), 2, false, false),
        (None, 2, false, false),
    ] {
        let mut cat = catalog();
        cat.plans[0].resident_mib.insert("gpu".into(), 30);
        cat.plans[0].step_ms = 100;
        cat.plans[0].max_sessions = std::num::NonZeroUsize::new(slots);
        cat.plans[2].model = "large".into();
        cat.plans[2].step_ms = 20;
        cat.plans[2].load_ms = 1500;
        cat.devices.insert("third".into(), 100);
        cat.plans
            .push(serde_json::from_value(plan("independent", "third", 20)).unwrap());
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let mut pin = job("create", "large", 0);
        pin.plan = Some("large".into());
        d.add(pin.clone()).unwrap();
        let create = step(&mut d, "create");
        done(&mut d, &create, true);
        pin.id = "busy".into();
        d.add(pin).unwrap();
        let busy = step(&mut d, "busy");
        let mut timed = job("timed", "large", 0);
        timed.deadline_ms = deadline;
        d.add(timed).unwrap();
        if wait {
            assert!(d.next_action().is_none());
            d.add(job("peer", "independent", 0)).unwrap();
            let peer = step(&mut d, "peer");
            done(&mut d, &peer, true);
            if overrun {
                std::thread::sleep(std::time::Duration::from_millis(110));
            } else {
                done(&mut d, &busy, true);
            }
        }
        let chosen = step(&mut d, "timed");
        let warm = wait && !overrun;
        assert!(
            matches!(&chosen, Action::Step { plan, cold, .. } if (*plan == 0) == warm && *cold != warm)
        );
        let reply = d
            .complete(
                &chosen,
                serde_json::from_value(json!({"phase":"done","output":true})).unwrap(),
                1.,
            )
            .unwrap();
        assert_eq!(reply.1["trace"][0]["route_wait"].is_object(), wait);
    }
}

#[test]
fn a_published_yield_is_traced_only_on_its_own_dispatch() {
    let mut core = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    core.add(job("stream", "large", 0)).unwrap();
    let first = step(&mut core, "stream");
    let signal = std::time::Instant::now();
    core.observe_turn_yield(first.plan(), signal);
    done(&mut core, &first, false);
    let next = step(&mut core, "stream");
    let result = core
        .complete(
            &next,
            serde_json::from_value(json!({"phase":"done","output":true})).unwrap(),
            1.,
        )
        .unwrap()
        .1;
    let trace = result["trace"].as_array().unwrap();
    assert_eq!(trace.len(), 2);
    let stamp = trace[0]["yield_requested_us"].as_u64().unwrap();
    assert!(
        (trace[0]["dispatch_us"].as_u64().unwrap()..=trace[0]["finish_us"].as_u64().unwrap())
            .contains(&stamp)
    );
    assert!(trace[1].get("yield_requested_us").is_none());
}

#[test]
fn a_batchable_singleton_still_yields_to_an_unbatchable_deadline() {
    let mut cat = catalog();
    let plan = &mut cat.plans[0];
    plan.tasks.push("urgent".into());
    plan.batch.insert("test".into(), 4);
    plan.step_ms = 5;
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("encoding", "large", 0)).unwrap();
    let first = step(&mut d, "encoding");

    // The other task has a deadline on the same device but cannot join this batch.
    let mut timed = job("decision", "large", 8);
    timed.task = "urgent".into();
    timed.deadline_ms = Some(5_000);
    d.add(timed).unwrap();
    let single = d.coalesce(first);
    assert!(matches!(&single, Action::Step { .. }));
    assert!(d.step_budget(&single).unwrap().has_competitor());
    done(&mut d, &single, false);
    let next = step(&mut d, "decision");
    done(&mut d, &next, true);
    let resumed = step(&mut d, "encoding");
    done(&mut d, &resumed, true);
}

#[test]
fn deadline_orders_by_latest_start_and_limits_a_loan_to_one_short_batch() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.tasks.push("timed".into());
    p.step_ms = 100;
    p.load_ms = 0;
    p.batch.insert("test".into(), 4);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    for id in ["old", "peer"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    let mut timed = job("due", "large", 0);
    timed.task = "timed".into();
    timed.deadline_ms = Some(260);
    d.add(timed).unwrap();
    let first = step(&mut d, "old");
    assert!(matches!(d.coalesce(first), Action::Step { .. }));
}

#[test]
fn ordinary_route_compares_parallel_and_serial_safe_points_for_pinned_deadlines() {
    for (alternate_ms, pinned, priority, warm_alt, free_mib, wanted) in [
        (130, true, 0, true, 100, 2),
        (130, true, 0, true, 0, 0),
        (200, true, 0, true, 100, 0), // equal group finish: retain policy order
        (300, true, 0, true, 100, 0),
        (130, false, 0, true, 100, 0),
        (130, true, -1, true, 100, 0),
        (130, true, 0, false, 100, 0),
    ] {
        let mut c = catalog();
        c.plans[2].model = "large".into();
        c.plans[0].step_ms = 100;
        c.plans[2].step_ms = alternate_ms;
        for p in &mut c.plans {
            p.tasks.push("warm".into());
            p.load_ms = 1;
        }
        let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
        for plan in ["large", "small"]
            .into_iter()
            .take(if warm_alt { 2 } else { 1 })
        {
            let mut j = job("warm", "large", 0);
            j.task = "warm".into();
            j.plan = Some(plan.into());
            d.add(j).unwrap();
            let a = step(&mut d, "warm");
            done(&mut d, &a, true);
        }
        d.observe_headroom(std::time::Instant::now(), [("cpu".into(), free_mib)].into());
        d.add(job("older", "large", 0)).unwrap();
        let mut timed = job("due", "large", priority);
        timed.deadline_ms = Some(2000);
        timed.plan = pinned.then(|| "large".into());
        d.add(timed).unwrap();
        let first = step(&mut d, "older");
        assert!(
            matches!(first, Action::Step { plan, .. } if plan == wanted),
            "{first:?}"
        );
        if wanted == 2 {
            let second = step(&mut d, "due");
            assert!(matches!(second, Action::Step { plan: 0, .. }));
        }
    }
}

#[test]
fn tickets_can_borrow_only_the_time_left_after_serial_deadlines_on_their_queue() {
    // Two 100 ms jobs due near 250 ms leave less than one 100 ms ordinary turn.
    for (batched, alternative, ordinary_model, second_due, expected) in [
        (false, false, "large", 250, "due1"),
        (false, false, "large", 550, "old"),
        (true, false, "large", 250, "old"),
        (false, true, "large", 250, "old"),
        (false, false, "small", 250, "old"),
    ] {
        let mut cat = catalog();
        for p in &mut cat.plans {
            p.load_ms = 0;
            p.step_ms = 100;
        }
        cat.plans[0].tasks.push("due".into());
        if batched {
            cat.plans[0].batch.insert("due".into(), 2);
        }
        if alternative {
            let mut cpu = cat.plans[2].clone();
            cpu.id = "alternate".into();
            cpu.model = "large".into();
            cpu.tasks = vec!["due".into()];
            cat.plans.push(cpu);
        }
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("old", ordinary_model, 0)).unwrap();
        for (id, due) in [("due1", 245), ("due2", second_due)] {
            let mut j = job(id, "large", 0);
            j.task = "due".into();
            j.deadline_ms = Some(due);
            d.add(j).unwrap();
        }
        step(&mut d, expected);
    }
}

#[test]
fn queue_snapshot_reports_the_tightest_deadline_prefix_and_its_signed_margin() {
    let mut c = catalog();
    c.plans[0].step_ms = 1000;
    let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
    for (id, due) in [("a", 1500), ("b", 1800), ("c", 6000)] {
        let mut j = job(id, "large", 0);
        j.deadline_ms = Some(due);
        d.add(j).unwrap();
    }
    let snapshot = d.resources();
    let queues = snapshot["serial_deadline_queues"].as_array().unwrap();
    assert_eq!(queues.len(), 1);
    assert_eq!(queues[0]["queue"], "gpu");
    assert_eq!(queues[0]["cutoff_request"], "b");
    assert_eq!(queues[0]["turns_due"], 2);
    assert_eq!(queues[0]["estimated_work_ms"], 2000.);
    assert!(queues[0]["slack_ms"].as_f64().unwrap() <= -200.);
    assert_eq!(snapshot["domains"]["gpu"]["reserved_mib"], 0);
}

#[test]
fn serial_competitors_limit_both_step_budget_and_batch_expansion() {
    let mut c = catalog();
    let p = &mut c.plans[0];
    p.tasks.push("due".into());
    p.load_ms = 0;
    p.step_ms = 100;
    p.batch.insert("test".into(), 2);
    let mut d = Dispatcher::new(c, Box::new(Interactive)).unwrap();
    for id in ["first", "batch-peer"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    for id in ["due1", "due2"] {
        let mut j = job(id, "large", 0);
        j.task = "due".into();
        j.deadline_ms = Some(350);
        d.add(j).unwrap();
    }
    let first = step(&mut d, "first");
    let slack = d.step_budget(&first).unwrap().remaining_ms();
    assert!(slack > 90. && slack <= 150., "{slack}");
    assert!(matches!(d.coalesce(first), Action::Step { .. }));
}

#[test]
fn earliest_latest_start_can_precede_an_earlier_deadline() {
    let mut cat = catalog();
    cat.plans[0].load_ms = 0;
    cat.plans[0].step_ms = 10;
    cat.plans[1].load_ms = 0;
    cat.plans[1].step_ms = 500;
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let mut earlier = job("earlier", "large", 0);
    earlier.deadline_ms = Some(200);
    d.add(earlier).unwrap();
    let mut longer = job("longer", "other", 0);
    longer.deadline_ms = Some(520);
    d.add(longer).unwrap();
    step(&mut d, "longer");
}

#[test]
fn a_declared_tail_reserves_later_steps_before_expanding_a_batch() {
    for (remaining, allow_batch) in [(1, true), (2, false)] {
        let mut cat = catalog();
        let p = &mut cat.plans[0];
        p.step_ms = 100;
        p.step_batch.insert("test".into(), 2);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        for id in ["first", "second"] {
            let mut j = job(id, "large", 0);
            j.deadline_ms = Some(if id == "first" { 1500 } else { 255 });
            d.add(j).unwrap();
            let opening = step(&mut d, id);
            let progress = serde_json::from_value(
                json!({"phase":"advance","batch_key":"compatible","remaining_steps":remaining}),
            )
            .unwrap();
            d.complete(&opening, progress, 1.);
        }
        let action = d.next_action().unwrap();
        let combined = d.coalesce(action);
        assert_eq!(matches!(combined, Action::Batch { .. }), allow_batch);
        if allow_batch {
            let budget = d.step_budget(&combined).unwrap();
            assert!(budget.remaining_ms() <= 255.);
        }
    }
}

#[test]
fn named_resident_loans_share_neither_cache_debt_nor_deadline_slack() {
    for (observed, setup_ms, name, granted) in [
        (16, Some(2), "features", false),
        (17, Some(2), "features", true),
        (17, Some(20000), "features", false),
        (17, None, "features", false),
        (17, Some(2), "unknown", false),
    ] {
        let mut cat = catalog();
        cat.plans[1].resident_mib.insert("gpu".into(), 35);
        cat.plans[0].step_ms = 5;
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let mut j = job("active", "large", 0);
        j.deadline_ms = Some(10000);
        d.add(j).unwrap();
        let report = |telemetry: Value| {
            serde_json::from_value(json!({"phase":"work","tokens":1,"telemetry":telemetry}))
                .unwrap()
        };
        let first = step(&mut d, "active");
        d.complete(&first, report(json!({"reclaimable_mib":{"gpu":40}})), 1.);
        d.add(job("incoming", "other", 8)).unwrap();
        let trim = d.next_action().unwrap();
        assert!(matches!(trim, Action::TrimMemory { plan: 0, .. }));
        d.complete(
            &trim,
            report(json!({"released_mib":30,"page_released_mib":10,
            "released_objects_mib":{"features":6,"excess":50}})),
            1.,
        );
        assert!(d.cancel("incoming").unwrap());
        let a = step(&mut d, "active");
        d.complete(&a,report(json!({"optional_resident_object":{"domain":"gpu","object":name,"setup_ms":setup_ms}})),1.);
        let sample = |d: &mut Dispatcher, n| {
            d.observe_headroom(std::time::Instant::now(), [("gpu".into(), n)].into())
        };
        sample(&mut d, observed);
        let a = d.next_action().unwrap();
        assert_eq!(
            matches!(&a,Action::RenewAndStep{object,mib:6,..} if object=="features"),
            granted
        );
        if granted {
            d.complete(
                &a,
                report(json!({"cache_wait_domain":"gpu","cache_debt_target_mib":0})),
                1.,
            );
            sample(&mut d, 30);
            assert_eq!(d.resources()["domains"]["gpu"]["grantable_mib"], 24);
            assert!(matches!(
                d.next_action(),
                Some(Action::GrowAndStep { mib: 10, .. })
            ));
        }
    }
}

#[test]
fn deadline_snapshot_distinguishes_warm_batch_members_and_unknown_cold_stages() {
    let mut cat = catalog();
    cat.plans[0].resident_mib.insert("gpu".into(), 10);
    cat.plans[0].batch.insert("test".into(), 2);
    cat.plans[0].step_ms = 25;
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let mut warm = job("warm", "large", 0);
    warm.deadline_ms = Some(10000);
    d.add(warm).unwrap();
    assert_eq!(d.resources()["deadlines"][0]["status"], "unknown");
    let cold = step(&mut d, "warm");
    assert_eq!(d.resources()["deadlines"][0]["status"], "unknown");
    done(&mut d, &cold, true);

    for id in ["a", "b", "c"] {
        let mut j = job(id, "large", 0);
        j.deadline_ms = Some(10000);
        d.add(j).unwrap();
    }
    let a = step(&mut d, "a");
    let batch = d.coalesce(a);
    assert!(matches!(&batch, Action::Batch { jobs, .. } if jobs.len() == 2));
    let rows = d.resources()["deadlines"].as_array().unwrap().clone();
    for r in &rows[..2] {
        assert_eq!(r["state"], "in_flight");
        assert_eq!(r["status"], "within_estimate");
        assert_eq!(
            r["estimated_next_point_ms"],
            rows[0]["estimated_next_point_ms"]
        );
    }
    assert_eq!(rows[2]["state"], "queued");
    assert!(
        rows[2]["estimated_next_point_ms"].as_f64().unwrap()
            > rows[0]["estimated_next_point_ms"].as_f64().unwrap()
    );
}

#[test]
fn deadline_snapshot_includes_plugin_declared_tail() {
    let mut cat = catalog();
    cat.plans[0].step_ms = 400;
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let mut j = job("iterative", "large", 0);
    j.deadline_ms = Some(1000);
    d.add(j).unwrap();
    let first = step(&mut d, "iterative");
    let p = serde_json::from_value(json!({"phase":"one", "remaining_steps":4, "next_phase":"two"}))
        .unwrap();
    assert!(d.complete(&first, p, 1.).is_none());
    let row = &d.resources()["deadlines"][0];
    assert_eq!(row["state"], "bound");
    assert_eq!(row["estimated_next_point_ms"], 400.);
    assert_eq!(row["estimated_horizon_ms"], 1600.);
    assert_eq!(row["status"], "at_risk");
}

#[test]
fn late_input_boundary_and_late_retry_wait_for_cancellation_reply() {
    for rejected in [false, true] {
        let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
        let mut j = job("stream", "large", 0);
        j.deadline_ms = Some(40);
        d.add(j).unwrap();
        let open = step(&mut d, "stream");
        let boundary = || {
            serde_json::from_value(json!({"phase":"update","input_boundary":{"update":1}})).unwrap()
        };
        if rejected {
            assert!(d.complete(&open, boundary(), 1.).unwrap().1["await_input"] == true);
            d.append_input(
                "stream",
                serde_json::from_value(json!({"sequence":0,"data":null})).unwrap(),
            )
            .unwrap();
            let input = d.next_action().unwrap();
            std::thread::sleep(d.next_deadline_in().unwrap());
            assert!(!d.retry_rejected_input(&input, 2.));
        } else {
            std::thread::sleep(d.next_deadline_in().unwrap());
            assert!(d.complete(&open, boundary(), 3.).is_none());
        }
        assert!(d.next_deadline_in().is_none());
        let cancel = d.next_action().unwrap();
        assert!(matches!(&cancel, Action::Cancel { .. }));
        let result = d
            .complete(
                &cancel,
                serde_json::from_value(json!({"phase":"cancel"})).unwrap(),
                1.,
            )
            .unwrap()
            .1;
        assert_eq!(result["error_kind"], "deadline");
        assert_eq!(result["work_ms"], 4.);
        assert!(d.idle());
    }
}

#[test]
fn placement_cost_protects_deadline_slack_and_preserves_policy_choice() {
    use dispatch::policy::{PlacementCost, Policy};
    let mut fg = job("urgent", "voice", 8);
    let mut cost = PlacementCost {
        move_release_ms: 800.,
        unload_ms: 60.,
        park_release_ms: 100.,
        park_resume_ms: 1000.,
        release_budget_ms: None,
    };
    assert!(!Interactive.prefer_host_checkpoint(&fg, &cost));
    fg.deadline_ms = Some(2000);
    cost.release_budget_ms = Some(900.);
    assert!(!Interactive.prefer_host_checkpoint(&fg, &cost));
    cost.release_budget_ms = Some(500.);
    assert!(Interactive.prefer_host_checkpoint(&fg, &cost));
    assert!(!RoundRobin.prefer_host_checkpoint(&fg, &cost));
    cost.park_release_ms = 1000.;
    assert!(!Interactive.prefer_host_checkpoint(&fg, &cost));
}

#[test]
fn replica_choice_requires_directional_samples_for_every_phase_in_the_group() {
    fn hold(d: &mut Dispatcher, model: &str, id: &str, phase: &str, pin: Option<&str>) {
        let mut request = job(id, model, 0);
        request.plan = pin.map(str::to_owned);
        d.add(request).unwrap();
        let action = step(d, id);
        assert_eq!(d.catalog.plans[action.plan()].id, pin.unwrap_or(model));
        let boundary = json!({"phase":"listen", "next_phase":phase, "input_boundary":{}});
        d.complete(&action, serde_json::from_value(boundary).unwrap(), 1.);
    }
    fn sample(d: &mut Dispatcher, phase: &str, target: &str, ms: f64) {
        hold(d, "source", "sample", phase, None);
        assert!(d.reserve_relocation("sample", target, 5).unwrap().is_some());
        d.finish_relocation("sample", true, ms);
        assert!(!d.cancel("sample").unwrap());
        let cancel = d.next_action().unwrap();
        assert!(matches!(cancel, Action::Cancel { .. }));
        done(d, &cancel, false);
    }
    fn start_peer(d: &mut Dispatcher) {
        hold(d, "aux", "peer", "copy", None);
        assert!(d
            .reserve_relocation("peer", "aux-target", 5)
            .unwrap()
            .is_some());
    }
    for (second_remote_sample, limited_slots, train_overlap, busy_at_choice, expected) in [
        (false, false, false, false, "local"),
        (true, false, false, false, "remote"),
        (true, true, false, false, "local"),
        (true, false, true, false, "remote"),
        (true, false, true, true, "local"),
        (true, false, false, true, "local"),
    ] {
        let source = plan("source", "gpu", 30);
        let mut local = plan("local", "gpu", 30);
        local["model"] = json!("source");
        local["step_ms"] = json!(30);
        let mut remote = plan("remote", "npu", 30);
        remote["model"] = json!("source");
        remote["step_ms"] = json!(60);
        let aux = plan("aux", "aux-device", 20);
        let mut aux_target = plan("aux-target", "aux-device", 20);
        aux_target["model"] = json!("aux");
        aux_target["step_ms"] = json!(500);
        let fg = plan("voice", "gpu", 35);
        let cat = serde_json::from_value(json!({"version":1,"devices":{"gpu":105,"npu":100,"cpu:0":100,"aux-device":100},
            "plugins":{"p":{"program":"unused"}},"plans":[source,local,remote,aux,aux_target,fg],"prewarm":["source","local","remote","aux","aux-target"]})).unwrap();
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        for i in 0..5 {
            assert!(matches!(d.next_action(),Some(Action::Prewarm{plan}) if plan==i));
            d.loaded(i, 1., json!({"snapshot_group":"same"}));
            d.ready(i, Value::Null);
        }
        for (target, phase, ms) in [
            ("local", "alpha", 1.),
            ("local", "beta", 90.),
            ("remote", "alpha", 10.),
            ("remote", "beta", 12.),
        ] {
            if !second_remote_sample && target == "remote" && phase == "beta" {
                continue;
            }
            sample(&mut d, phase, target, ms);
        }
        if train_overlap || busy_at_choice {
            start_peer(&mut d);
        }
        if train_overlap {
            for (target, phase, ms) in [
                ("local", "alpha", 3.),
                ("local", "beta", 5.),
                ("remote", "alpha", 220.),
                ("remote", "beta", 230.),
            ] {
                sample(&mut d, phase, target, ms);
            }
            if !busy_at_choice {
                d.finish_relocation("peer", true, 500.);
            }
        }
        hold(&mut d, "source", "a", "alpha", None);
        hold(&mut d, "source", "b", "beta", None);
        hold(&mut d, "source", "pinned-local", "alpha", Some("local"));
        hold(&mut d, "source", "pinned-remote", "alpha", Some("remote"));
        if limited_slots {
            d.catalog.plans[2].max_sessions = std::num::NonZeroUsize::new(2);
        }
        d.add(job("priority", "voice", 8)).unwrap();
        let Some(Action::Consolidate(m)) = d.next_action() else {
            panic!("expected migration")
        };
        assert_eq!(d.catalog.plans[m.target].id, expected);
        let instances = d.instances();
        let report = &instances["instances"]["source"]["lifecycle"]["last_replica_choice"];
        if limited_slots {
            assert!(report.is_null()); // Only the local replica has room for both rows.
            continue;
        }
        assert_eq!(report["sessions"], 2);
        let (local_ms, remote_ms) = if busy_at_choice {
            (train_overlap.then_some(8.), train_overlap.then_some(450.))
        } else {
            (Some(91.), second_remote_sample.then_some(22.))
        };
        assert_eq!(
            report["staging_load"],
            if busy_at_choice {
                "overlapping"
            } else {
                "solo"
            }
        );
        assert_eq!(report["group_transfer_ms"]["local"].as_f64(), local_ms);
        assert_eq!(report["group_transfer_ms"]["remote"].as_f64(), remote_ms);
    }
}

#[test]
fn a_failed_batch_row_invalidates_pool_credit_regardless_of_its_position() {
    for failed_first in [false, true] {
        let mut cat = catalog();
        cat.plans[0].batch.insert("test".into(), 2);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        for id in ["a", "b"] {
            d.add(job(id, "large", 0)).unwrap();
        }
        let first = step(&mut d, "a");
        let batch = d.coalesce(first);
        let success = Ok(serde_json::from_value(json!({"phase":"done","output":42,"telemetry":{
            "resident_pool_bytes":{"gpu":{"quota":4194304,"allocated":1048576,"revocable_mib":3}}
        }})).unwrap());
        let failure = Err("bad row".to_string());
        let rows = if failed_first {
            vec![failure, success]
        } else {
            vec![success, failure]
        };
        assert_eq!(d.finish_batch(&batch, rows, 1.).len(), 2);
        let resources = d.resources();
        let owner = &resources["owners"][0]["resident_pool_bytes"]["gpu"];
        assert_eq!(owner["allocated"], 0);
        assert!(owner.get("revocable_mib").is_none());
    }
}

#[test]
fn a_post_batch_sample_can_restore_credit_even_if_every_row_failed() {
    let mut cat = catalog();
    cat.plans[0].batch.insert("test".into(), 2);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    for id in ["a", "b"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    let first = step(&mut d, "a");
    let batch = d.coalesce(first);
    let report = json!({"resident_pool_bytes":{"gpu":{"quota":4194304,"allocated":1048576,"revocable_mib":3}}});
    let replies = d.finish_batch_with_report(
        &batch,
        vec![Err("a".into()), Err("b".into())],
        1.,
        Some(&report),
    );
    assert_eq!(replies.len(), 2);
    let resources = d.resources();
    let owners = resources["owners"].as_array().unwrap();
    assert_eq!(owners.len(), 1);
    let pool = &owners[0]["resident_pool_bytes"]["gpu"];
    assert_eq!(pool["allocated"], 1048576);
    assert_eq!(pool["revocable_mib"], 3);
    assert_eq!(pool["sampled_allocated"], 0);
}

fn remote_plan(id: &str) -> Value {
    let mut p = plan(id, "gpu", 70);
    p["model"] = json!("cold");
    p["release"] = json!({"weights":{"source":"unused","sha256":"unused"}});
    p
}

#[test]
fn installation_overlaps_an_occupied_queue_and_dispatch_rechecks_capacity() {
    let mut cat = catalog();
    cat.plans[1] = serde_json::from_value(remote_plan("cold")).unwrap();
    // Both profiles wait for the active GPU. Local readiness on one profile
    // must not suppress preparing the other profile while the queue is busy.
    let mut local = cat.plans[1].clone();
    local.id = "local-cold".into();
    local.release.clear();
    cat.plans.push(local);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("active", "large", 0)).unwrap();
    let active = step(&mut d, "active");
    d.add(job("waiting", "cold", 0)).unwrap();
    assert!(matches!(d.next_action(), Some(Action::Prepare { plan: 1 })));
    assert!(d.next_action().is_none());
    assert!(d.finish_preparation(1, None, 20.).is_empty());
    assert!(d.next_action().is_none());
    done(&mut d, &active, true);
    assert!(matches!(d.next_action(), Some(Action::Unload { plan: 0 })));
}

#[test]
fn failed_releases_try_each_compatible_route_once_with_zero_backoff() {
    let mut cat = catalog();
    cat.plans = ["first", "second"]
        .iter()
        .map(|id| serde_json::from_value(remote_plan(id)).unwrap())
        .collect();
    cat.restart.backoff_ms = vec![0];
    cat.restart.cooldown_ms = 0;
    let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
    d.add(job("auto", "cold", 0)).unwrap();
    let first = match d.next_action().unwrap() {
        Action::Prepare { plan } => plan,
        _ => panic!("expected installation"),
    };
    let mut pinned = job("fixed", "cold", 0);
    pinned.plan = Some(d.catalog.plans[first].id.clone());
    d.add(pinned).unwrap();
    assert_eq!(
        d.finish_preparation(first, Some("missing file"), 2.),
        ["fixed"]
    );
    let second = match d.next_action().unwrap() {
        Action::Prepare { plan } => plan,
        _ => panic!("expected alternate"),
    };
    assert_ne!(first, second);
    assert_eq!(
        d.finish_preparation(second, Some("digest mismatch"), 2.),
        ["auto"]
    );
    assert!(d.idle());
    d.add(job("fresh", "cold", 0)).unwrap();
    assert!(matches!(d.next_action(), Some(Action::Prepare { .. })));
}

#[test]
fn prewarm_prepares_once_and_records_installation_failure_without_a_resident() {
    let mut cat = catalog();
    cat.plans[0] = serde_json::from_value(remote_plan("warm")).unwrap();
    cat.prewarm = vec!["warm".into()];
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    assert!(matches!(d.next_action(), Some(Action::Prepare { plan: 0 })));
    d.add(job("also", "cold", 0)).unwrap();
    assert!(d.next_action().is_none());
    assert_eq!(d.finish_preparation(0, Some("bad artifact"), 5.), ["also"]);
    let report = d.instances();
    assert_eq!(
        report["instances"]["warm"]["lifecycle"]["prewarm"]["error"],
        "bad artifact"
    );
    assert!(report["instances"]["warm"]["load_report"].is_null());
    assert!(d.idle());
}

#[test]
fn pending_release_can_be_bypassed_by_a_resident_compatible_route() {
    let mut cat = catalog();
    let mut remote = remote_plan("remote");
    remote["step_ms"] = json!(1);
    let mut local = plan("local", "gpu", 10);
    local["model"] = json!("cold");
    local["step_ms"] = json!(40);
    cat.plans = serde_json::from_value(json!([remote, local])).unwrap();
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let mut first = job("first", "cold", 0);
    first.plan = Some("local".into());
    d.add(first).unwrap();
    let active = step(&mut d, "first");
    done(&mut d, &active, true);
    let mut fixed = job("fixed", "cold", 1);
    fixed.plan = Some("remote".into());
    d.add(fixed).unwrap();
    assert!(matches!(d.next_action(), Some(Action::Prepare { plan: 0 })));
    d.add(job("automatic", "cold", 0)).unwrap();
    assert!(matches!(
        step(&mut d, "automatic"),
        Action::Step {
            plan: 1,
            cold: false,
            ..
        }
    ));
    assert!(d.next_action().is_none());
}

#[test]
fn queue_recovers_while_an_old_command_is_still_running() {
    let mut cat = catalog();
    cat.compute_devices = serde_json::from_value(json!({
        "gpu":{"ready":true,"memory_domains":["gpu"],"provider":"accelerator"},
        "cpu":{"ready":true,"memory_domains":["cpu"],"provider":"host"}
    }))
    .unwrap();
    cat.compute_probes = serde_json::from_value(json!({
        "accelerator":{"queues":["gpu"],"command":{"program":"unused"}}
    }))
    .unwrap();
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let cold = job("probe", "other", 0);
    assert!(d.needs_release_observation(1, &cold));
    assert!(!d.needs_release_observation(0, &cold));
    d.add(job("old", "large", 0)).unwrap();
    let old = step(&mut d, "old");
    assert!(!d.needs_release_observation(0, &job("warm", "large", 0)));
    d.add(job("next", "large", 0)).unwrap();
    let sample = |ready| Ok(serde_json::from_value(json!({"gpu":{"ready":ready}})).unwrap());
    let lost = d.observe_queues("accelerator", sample(false));
    assert_eq!(lost.len(), 1);
    assert_eq!(
        (lost[0].queue.as_str(), lost[0].state),
        ("gpu", "unavailable")
    );
    assert!(d.observe_queues("accelerator", sample(false)).is_empty());
    assert!(d.needs_release_observation(1, &cold));
    assert!(d.begin_device_retirements().is_empty());
    assert!(d.add(job("too-soon", "large", 0)).is_err());
    d.add(job("peer", "small", 0)).unwrap();
    let peer = step(&mut d, "peer");
    done(&mut d, &peer, true);

    d.lost(peer.plan(), "unrelated host worker exited", 1.);
    assert!(d.take_unroutable_after_loss(peer.plan()).is_empty());
    let back = d.observe_queues("accelerator", sample(true));
    assert_eq!((back[0].state, back[0].reason.as_deref()), ("ready", None));
    assert!(d.needs_release_observation(1, &cold));
    done(&mut d, &old, false);
    assert!(d.next_action().is_none());
    let retired = d.begin_device_retirements();
    assert_eq!(retired.len(), 1);
    let (plan, reason) = &retired[0];
    assert_eq!(*plan, old.plan());
    assert!(d.begin_device_retirements().is_empty());
    assert_eq!(d.lost(*plan, reason, 1.), ["old"]);
    assert!(d.instances()["instances"]["large"]["recovery"].is_null());
    assert!(d.needs_release_observation(0, &job("reloaded", "large", 0)));
    step(&mut d, "next");
}

#[test]
fn single_step_time_budget_reserves_time_for_a_waiting_peer_on_the_same_queue() {
    let mut cat = catalog();
    cat.plans[1].step_ms = 10;
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("current", "large", 0)).unwrap();
    let first = step(&mut d, "current");
    assert!(d.step_budget(&first).is_none());
    done(&mut d, &first, false);

    let mut independent = job("elsewhere", "small", 5);
    independent.deadline_ms = Some(20);
    d.add(independent).unwrap();
    let other = step(&mut d, "elsewhere");
    let current = step(&mut d, "current");
    assert!(d.step_budget(&current).is_none());
    done(&mut d, &other, true);
    done(&mut d, &current, false);

    // This peer needs the GPU memory held by the current session. Its own
    // estimated work must be subtracted before granting another turn.
    let mut urgent = job("queued", "other", 5);
    urgent.deadline_ms = Some(200);
    d.add(urgent).unwrap();
    let current = step(&mut d, "current");
    let left = d.step_budget(&current).unwrap().remaining_ms();
    assert!(left > 0. && left <= 190., "{left}");
    d.catalog.step_slice_ms = std::num::NonZeroU64::new(4);
    assert_eq!(d.step_budget(&current).unwrap().remaining_ms(), 4.);
}

#[test]
fn physical_donors_compare_reload_cost_and_can_cover_multiple_domains_together() {
    for (label, second_rate, second_mib, host_need, expected) in [
        (
            "cheaper later provider",
            Some(0.5),
            10,
            0,
            vec![(1, "gpu", 10)],
        ),
        (
            "missing cost keeps recency",
            None,
            10,
            0,
            vec![(0, "gpu", 10)],
        ),
        (
            "two domains, two providers",
            Some(0.5),
            6,
            5,
            vec![(0, "cpu", 5), (1, "gpu", 6), (0, "gpu", 5)],
        ),
        ("insufficient aggregate", Some(0.5), 3, 5, vec![]),
    ] {
        let provider = |id, queue| {
            json!({"id":id,"model":id,"tasks":["test"],"plugin":"p",
            "compute":[queue],"resident_mib":{"gpu":30,"cpu":30},"work_mib":{},"session_mib":{}})
        };
        let cat = serde_json::from_value(
            json!({"version":1,"devices":{"gpu":100,"cpu":100,"front":100},
            "plugins":{"p":{"program":"unused"}},"plans":[provider("a","gpu"),provider("b","cpu"),
            {"id":"target","model":"target","tasks":["test"],"plugin":"p","compute":["front"],
             "resident_mib":{"gpu":50,"cpu":40+host_need},"work_mib":{},"session_mib":{}}]}),
        )
        .unwrap();
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        for (n, name) in ["a", "b"].iter().enumerate() {
            d.add(job(name, name, 0)).unwrap();
            let initial = step(&mut d, name);
            let amount = if n == 0 {
                if host_need > 0 {
                    5
                } else {
                    10
                }
            } else {
                second_mib
            };
            let cost = if n == 0 { Some(2.) } else { second_rate };
            let host = if n == 0 { host_need } else { 0 };
            let report = serde_json::from_value(json!({"phase":"done","tokens":0,"output":true,
                "telemetry":{"reclaimable_mib":{"gpu":amount,"cpu":host},
                             "reclaim_reload_ms_per_mib":{"gpu":cost}}}))
            .unwrap();
            d.complete(&initial, report, 1.);
        }
        d.add(job("front", "target", 8)).unwrap();
        if expected.is_empty() {
            assert!(
                matches!(d.next_action(), Some(Action::Unload { .. })),
                "{label}"
            );
            continue;
        }
        d.observe_headroom(
            std::time::Instant::now(),
            [("cpu".into(), 40), ("gpu".into(), 40)].into(),
        );
        for (id, expected_domain, amount) in expected {
            let action = d.next_action().unwrap();
            assert!(
                matches!(&action, Action::TrimMemory{plan,domain,mib,..}
                if (*plan,domain.as_str(),*mib)==(id,expected_domain,amount)),
                "{label}: {action:?}"
            );
            // The foreground has its own compute queue and must still wait for this receipt.
            assert!(d.next_action().is_none(), "{label}");
            // A fragmented GPU return can be smaller than the requested amount.
            let confirmed = if host_need > 0 && id == 1 {
                amount - 1
            } else {
                amount
            };
            d.complete(
                &action,
                serde_json::from_value(json!({"phase":"trim","tokens":0,
                "telemetry":{"released_mib":confirmed}}))
                .unwrap(),
                1.,
            );
        }
        assert!(
            d.next_action().is_none(),
            "dispatch used an old physical sample: {label}"
        );
        d.observe_headroom(
            std::time::Instant::now(),
            [("cpu".into(), 40 + host_need), ("gpu".into(), 50)].into(),
        );
        step(&mut d, "front");
    }
}

#[test]
fn reclaim_preserves_deadline_sensitive_work_when_another_donor_can_lend() {
    // 4 MiB of pressure. The timed worker alone could lend all four,
    // and a second worker can lend two. Reclaim only the unavoidable remainder from the timed worker.
    for (waiting_input, horizon, holder_ms, requester_ms, rate, first_lender) in [
        (true, 1, Some(30000), None, Some(1.), 0),
        (false, 3, Some(8000), None, Some(1000.), 0),
        (false, 1, Some(30000), None, Some(1.), 1),
        (false, 1, Some(30000), None, None, 0),
        (true, 1, Some(30000), Some(3000), Some(1.), 1),
        (true, 1, None, None, Some(1.), 1),
    ] {
        let mut cat = catalog();
        cat.plans.truncate(2);
        cat.plans[0].resident_mib.insert("gpu".into(), 30);
        cat.plans[1].resident_mib.insert("gpu".into(), 30);
        cat.plans[1].step_ms = 10;
        cat.plans
            .push(serde_json::from_value(plan("front", "gpu", 29)).unwrap());
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("idle", "large", 0)).unwrap();
        let idle = step(&mut d, "idle");
        let signal = |amount, rate: Option<f64>| json!({"reclaimable_mib":{"gpu":amount},"reclaim_reload_ms_per_mib":{"gpu":rate}});
        d.complete(
            &idle,
            serde_json::from_value(
                json!({"phase":"ready","tokens":0,"output":true,"telemetry":signal(2,Some(2000.))}),
            )
            .unwrap(),
            1.,
        );
        let mut session = job("held", "other", 0);
        session.deadline_ms = holder_ms;
        d.add(session).unwrap();
        let held = step(&mut d, "held");
        let mut report = json!({"phase":"encode","tokens":0,"next_phase":"predict","remaining_steps":horizon,"telemetry":signal(10,rate)});
        if waiting_input {
            report["input_boundary"] = json!({"update":true});
        }
        d.complete(&held, serde_json::from_value(report).unwrap(), 1.);
        let mut front = job("foreground", "front", 8);
        front.deadline_ms = requester_ms;
        d.add(front).unwrap();
        let initial = d.next_action().unwrap();
        let expected = if first_lender == 0 { 2 } else { 4 };
        assert!(
            matches!(initial,Action::TrimMemory{plan,mib,..} if plan==first_lender && mib==expected),
            "{waiting_input}, {horizon}, {holder_ms:?}, {requester_ms:?}, {rate:?}: {initial:?}"
        );
        let receipt = |mib| {
            serde_json::from_value(
                json!({"phase":"trim","tokens":0,"telemetry":{"released_mib":mib}}),
            )
            .unwrap()
        };
        d.complete(&initial, receipt(expected), 1.);
        if first_lender == 0 {
            let rest = d.next_action().unwrap();
            assert!(
                matches!(
                    rest,
                    Action::TrimMemory {
                        plan: 1,
                        mib: 2,
                        ..
                    }
                ),
                "{rest:?}"
            );
            d.complete(&rest, receipt(2), 1.);
        }
        step(&mut d, "foreground");
    }
}

#[test]
fn late_stream_input_observes_release_of_bound_and_parked_sessions() {
    for location in ["resident", "checkpoint", "worker_exit", "new_id"] {
        let mut config = catalog();
        config.devices.insert("cpu:0".into(), 20);
        let mut d = Dispatcher::new(config, Box::new(Interactive)).unwrap();
        let mut mic = job("mic", "large", 0);
        mic.deadline_ms = Some(150);
        d.add(mic).unwrap();
        let open = step(&mut d, "mic");
        d.loaded(open.plan(), 1., json!({"host_checkpoint":"directory-v1"}));
        let boundary =
            serde_json::from_value(json!({"phase":"listen","input_boundary":{}})).unwrap();
        assert!(d.complete(&open, boundary, 1.).unwrap().1["await_input"] == true);
        if location == "checkpoint" {
            d.add(job("foreground", "other", 8)).unwrap();
            let Some(Action::Park(park)) = d.next_action() else {
                panic!("expected park")
            };
            d.parked(&park, vec![test_image()], 1.);
        }
        std::thread::sleep(std::time::Duration::from_millis(155));
        let chunk = || contracts::InputChunk {
            sequence: 0,
            end: true,
            data: json!(1),
        };
        let late = |d: &mut Dispatcher| {
            d.append_input("mic", chunk())
                .unwrap_err()
                .downcast::<dispatch::queue::StreamDeadline>()
                .unwrap()
                .response
        };
        let state = if location == "checkpoint" {
            "checkpoint"
        } else {
            "await_input"
        };
        let pending = late(&mut d);
        assert_eq!(pending["release_state"], state);
        assert_eq!(pending["release_pending"], true);
        assert_eq!(pending["plan"], "large");
        if location == "checkpoint" {
            assert_eq!(d.resources()["domains"]["cpu:0"]["reserved_mib"], 1);
            assert_eq!(d.expire_replies()[0].1["release_state"], state);
            assert_eq!(d.resources()["domains"]["cpu:0"]["reserved_mib"], 0);
        } else {
            assert!(d.expire_replies().is_empty());
            let cancel = d.next_action().unwrap();
            assert!(matches!(&cancel, Action::Cancel { id, .. } if id=="mic"));
            assert_eq!(late(&mut d)["release_pending"], true);
            assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 85);
            if location == "worker_exit" {
                assert_eq!(d.lost(cancel.plan(), "worker stopped", 2.), ["mic"]);
            } else {
                done(&mut d, &cancel, false);
            }
        }
        if location == "new_id" {
            d.add(job("mic", "small", 0)).unwrap();
            assert!(d
                .append_input("mic", chunk())
                .unwrap_err()
                .to_string()
                .contains("not waiting"));
        } else {
            let released = late(&mut d);
            assert_eq!(released["release_pending"], false);
            assert_eq!(released["error_kind"], "deadline");
            assert!(released.get("trace").is_none());
            assert!(d
                .append_input("mic", chunk())
                .unwrap_err()
                .to_string()
                .contains("unknown session"));
        }
    }
}

#[test]
fn deadline_forecast_excludes_a_cold_replica_whose_startup_peak_cannot_fit() {
    for prewarmed in [false, true] {
        let mut cat = catalog();
        cat.plans[0].load_ms = 100;
        cat.plans[0].step_ms = 2000;
        cat.plans[1].model = "large".into();
        cat.plans[1].load_ms = 1;
        cat.plans[1].step_ms = 1;
        cat.plans[1].load_work_mib.insert("gpu".into(), 30);
        cat.prewarm = vec!["other".into()];
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        if prewarmed {
            assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 1 })));
            d.loaded(1, 1., json!({}));
            d.ready(1, Value::Null);
        }
        let mut request = job("timed", "large", 0);
        request.deadline_ms = Some(1000);
        d.add(request).unwrap();

        let snapshot = d.resources();
        let forecast = &snapshot["deadlines"][0];
        let (plan, status, warnings, index) = if prewarmed {
            ("other", "within_estimate", 0, 1)
        } else {
            ("large", "at_risk", 1, 0)
        };
        assert_eq!(forecast["plan"], plan);
        assert_eq!(forecast["status"], status);
        assert_eq!(d.take_deadline_risks().len(), warnings);
        assert_eq!(step(&mut d, "timed").plan(), index);
    }
}

#[test]
fn array_length_bounds_are_scoped_to_the_task_and_follow_json_pointers() {
    let mut cat = catalog();
    let fixed = &mut cat.plans[0];
    fixed.tasks.push("stream".into());
    fixed.input_max_items.insert(
        "test".into(),
        [("/a~1b/~0rows".to_string(), contracts::ArrayLimit::Max(2))].into(),
    );
    let p = fixed.clone();
    let mut request = job("row", "large", 0);
    for (input, ok) in [
        (json!({"a/b":{"~rows":[]}}), true),
        (json!({"a/b":{"~rows":[1,2]}}), true),
        (json!({"a/b":{"~rows":[1,2,3]}}), false),
        (json!({"a/b":{"~rows":"ab"}}), false),
        (json!({}), false),
    ] {
        request.input = input;
        assert_eq!(p.accepts(&request), ok);
        assert_eq!(p.input_error(&request).is_none(), ok);
    }
    request.task = "stream".into();
    assert!(p.accepts(&request));
    assert!(p.compatible(&cat));
}

#[test]
fn incompatible_open_excludes_only_that_request_and_preserves_its_selectors() {
    let mut cat = catalog();
    cat.plans[1].model = "large".into();
    cat.plans[1].options = json!({"revision":"r"});
    cat.plans[0].options = json!({"revision":"r"});
    cat.plans[2].model = "large".into();
    cat.plans[2].options = json!({"revision":"older"});
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let mut request = job("two-attempts", "large", 0);
    request.revision = Some("r".into());
    d.add(request).unwrap();
    let first = step(&mut d, "two-attempts");
    let first_plan = first.plan();
    assert!(d.open_declined(&first, "small".into(), 3.).is_none());
    let mut next = d.next_action().unwrap();
    if matches!(next, Action::Unload { .. }) {
        done(&mut d, &next, true);
        next = step(&mut d, "two-attempts");
    }
    assert!(matches!(next, Action::Step { start: Some(_), .. }));
    assert_ne!(next.plan(), first_plan);
    assert!(next.plan() < 2);
    let (_, answer) = d
        .open_declined(&next, "still too small".into(), 5.)
        .unwrap();
    assert_eq!(answer["error_kind"], "plan_input_mismatch");
    assert_eq!(answer["trace"].as_array().unwrap().len(), 2);
    assert_eq!(answer["work_ms"], 8.);
    assert!(d.idle());

    let mut pinned = job("another", "large", 0);
    pinned.plan = Some(["large", "other"][next.plan()].into());
    d.add(pinned).unwrap();
    let action = step(&mut d, "another");
    assert_eq!(action.plan(), next.plan());
    let (_, answer) = d.open_declined(&action, "too big".into(), 1.).unwrap();
    assert_eq!(answer["error"], "too big");
    assert_eq!(answer["trace"].as_array().unwrap().len(), 1);
}

#[test]
fn cancellation_or_expiry_during_open_takes_precedence_over_rerouting() {
    for expire in [false, true] {
        let mut cat = catalog();
        cat.plans[1].model = "large".into();
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let mut request = job("stopped", "large", 1);
        if expire {
            request.deadline_ms = Some(20);
        }
        d.add(request).unwrap();
        let a = step(&mut d, "stopped");
        if expire {
            std::thread::sleep(std::time::Duration::from_millis(25));
        } else {
            assert!(!d.cancel("stopped").unwrap());
        }
        let (_, answer) = d.open_declined(&a, "too big".into(), 5.).unwrap();
        assert_eq!(
            answer["error_kind"],
            if expire { "deadline" } else { "cancelled" }
        );
        assert!(d.idle());
    }
}

#[test]
fn a_running_session_cannot_move_to_a_profile_that_declined_its_input() {
    let mut cat = catalog();
    cat.plans[2].model = "large".into();
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("active", "large", 0)).unwrap();
    let a = step(&mut d, "active");
    let refused_id = if a.plan() == 0 { "large" } else { "small" };
    assert!(d
        .open_declined(&a, "input representation too large".into(), 1.)
        .is_none());
    let other = step(&mut d, "active");
    done(&mut d, &other, false);
    let error = d.reserve_relocation("active", refused_id, 0).unwrap_err();
    assert!(error
        .to_string()
        .contains("destination conflicts with request constraints"));
    let resume = step(&mut d, "active");
    assert_eq!(resume.plan(), other.plan());
    done(&mut d, &resume, true);
}

#[test]
fn a_temporarily_full_instance_runs_the_holder_before_retrying_the_open() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    d.add(job("holder", "large", 0)).unwrap();
    let a = step(&mut d, "holder");
    done(&mut d, &a, false);
    d.add(job("waiting", "large", 8)).unwrap();
    let b = step(&mut d, "waiting");
    assert!(d
        .open_busy(&b, "holder".into(), "full".into(), 1.)
        .is_none());
    let a = step(&mut d, "holder");
    assert!(d.next_action().is_none());
    done(&mut d, &a, true);
    let b = step(&mut d, "waiting");
    assert!(matches!(b, Action::Step { start: Some(_), .. }));
    done(&mut d, &b, true);
    assert!(d.idle());
}

#[test]
fn a_waiter_can_use_a_second_instance_or_cancel_while_a_peer_still_holds_the_first() {
    for pin in [false, true] {
        let mut cat = catalog();
        cat.plans[2].model = "large".into();
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let mut holder = job("holder", "large", 0);
        holder.plan = Some("large".into());
        d.add(holder).unwrap();
        let a = step(&mut d, "holder");
        done(&mut d, &a, false);
        let mut request = job("new", "large", 8);
        if pin {
            request.plan = Some("large".into());
        }
        d.add(request).unwrap();
        let first = step(&mut d, "new");
        assert_eq!(first.plan(), 0);
        assert!(d
            .open_busy(&first, "holder".into(), "occupied".into(), 1.)
            .is_none());
        if pin {
            assert!(d.cancel("new").unwrap());
        } else {
            let next = step(&mut d, "new");
            assert_eq!(next.plan(), 2);
            done(&mut d, &next, true);
        }
        let a = step(&mut d, "holder");
        done(&mut d, &a, true);
        assert!(d.idle());
    }
}

#[test]
fn deferred_restore_keeps_its_host_image_until_the_peer_releases() {
    let mut d = host_park_case(15);
    let Some(Action::Park(p)) = d.next_action() else {
        panic!("expected park")
    };
    d.parked(&p, vec![test_image()], 1.);
    let foreground = step(&mut d, "foreground");
    done(&mut d, &foreground, true);
    let evict = d.next_action().unwrap();
    assert!(matches!(evict, Action::Unload { plan: 1 }));
    done(&mut d, &evict, false);
    d.add(job("holder", "large", 8)).unwrap();
    let holder = step(&mut d, "holder");
    d.complete(
        &holder,
        serde_json::from_value(json!({"phase":"await","input_boundary":{"update":1}})).unwrap(),
        1.,
    );
    let restore = d.next_action().unwrap();
    assert!(matches!(restore, Action::Restore(_)));
    assert!(d
        .open_busy(&restore, "holder".into(), "occupied".into(), 1.)
        .is_none());
    assert_eq!(d.resources()["domains"]["cpu:0"]["reserved_mib"], 1);
    assert!(d.next_action().is_none());
    assert!(!d.cancel("holder").unwrap());
    let cancel = d.next_action().unwrap();
    assert!(matches!(cancel, Action::Cancel { .. }));
    done(&mut d, &cancel, false);
    let Some(Action::Restore(retry)) = d.next_action() else {
        panic!("expected restore to resume")
    };
    assert_eq!(retry.checkpoint.bytes(), 4);
    d.restored(&retry, 1.);
    let continuation = step(&mut d, "active");
    done(&mut d, &continuation, true);
    assert!(d.idle());
    assert_eq!(d.resources()["domains"]["cpu:0"]["reserved_mib"], 0);
}

#[test]
fn an_unavailable_alternate_release_preserves_a_request_waiting_for_a_live_peer() {
    let mut cat = catalog();
    let mut fallback = remote_plan("download");
    fallback["model"] = json!("large");
    cat.plans[1] = serde_json::from_value(fallback).unwrap();
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let mut holder = job("holder", "large", 0);
    holder.plan = Some("large".into());
    d.add(holder).unwrap();
    let start = step(&mut d, "holder");
    d.complete(
        &start,
        serde_json::from_value(json!({"phase":"await","input_boundary":{"update":1}})).unwrap(),
        1.,
    );
    d.add(job("new", "large", 8)).unwrap();
    let first = step(&mut d, "new");
    assert!(d
        .open_busy(&first, "holder".into(), "occupied".into(), 1.)
        .is_none());
    assert!(matches!(d.next_action(), Some(Action::Prepare { plan: 1 })));
    assert!(d
        .finish_preparation(1, Some("missing weights"), 2.)
        .is_empty());
    assert!(d.next_action().is_none());
    assert!(!d.cancel("holder").unwrap());
    let cancel = d.next_action().unwrap();
    done(&mut d, &cancel, false);
    let resumed = step(&mut d, "new");
    assert_eq!(resumed.plan(), 0);
    done(&mut d, &resumed, true);
    assert!(d.idle());
}

fn stream_at_first_boundary(host_mib: u64, deadline: Option<u64>) -> Dispatcher {
    let mut cat = catalog();
    cat.devices.insert("cpu:0".into(), host_mib);
    cat.restart.backoff_ms = vec![0];
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let mut request = job("protected", "large", 0);
    request.stream_checkpoint_bytes = 4096.try_into().ok();
    request.deadline_ms = deadline;
    d.add(request).unwrap();
    let a = step(&mut d, "protected");
    d.loaded(
        a.plan(),
        1.,
        json!({"verified_input_snapshot":true,
        "snapshot_protocol":"test-v1","snapshot_group":"weights"}),
    );
    let hold =
        serde_json::from_value(json!({"phase":"ready","input_boundary":{"update":1}})).unwrap();
    assert!(d.complete(&a, hold, 1.).is_none());
    assert!(d.next_action().is_none());
    d
}

#[test]
fn service_checkpoint_capacity_and_cancellation_release_capture_workspace() {
    use dispatch::queue::BoundaryWork;
    let mut small = stream_at_first_boundary(2, None);
    let Some(BoundaryWork::Reply(_, reply)) = small.next_boundary_work() else {
        panic!("capacity refusal")
    };
    assert_eq!(
        reply["checkpoint"],
        json!({"saved":false,"reason":"capacity"})
    );
    assert_eq!(reply["next_sequence"], 0);
    for deadline in [None, Some(150)] {
        let mut d = stream_at_first_boundary(3, deadline);
        let Some(BoundaryWork::Capture(capture)) = d.next_boundary_work() else {
            panic!("expected capture")
        };
        assert_eq!(d.resources()["domains"]["cpu:0"]["reserved_mib"], 3);
        if let Some(ms) = deadline {
            std::thread::sleep(std::time::Duration::from_millis(ms + 1));
        } else {
            assert!(!d.cancel("protected").unwrap());
        }
        assert!(d
            .finish_boundary_capture(capture, Err("cancelled export".into()))
            .is_none());
        assert_eq!(d.resources()["domains"]["cpu:0"]["reserved_mib"], 0);
        let cancel = d.next_action().unwrap();
        assert!(matches!(cancel, Action::Cancel { .. }));
        done(&mut d, &cancel, false);
        assert!(d.idle());
    }
}

#[test]
fn service_checkpoint_replays_a_private_step_once_and_releases_failed_restore() {
    use dispatch::queue::{BoundaryWork, SavedBoundary};
    let mut d = stream_at_first_boundary(3, None);
    let Some(BoundaryWork::Capture(capture)) = d.next_boundary_work() else {
        panic!("capture")
    };
    let receipt = d
        .finish_boundary_capture(
            capture,
            Ok(SavedBoundary {
                image: test_image(),
                partial: std::sync::Arc::from(&b"1"[..]),
            }),
        )
        .unwrap();
    assert_eq!(receipt.1["checkpoint"]["saved"], true);
    d.append_input(
        "protected",
        contracts::InputChunk {
            sequence: 0,
            end: true,
            data: json!([7]),
        },
    )
    .unwrap();
    let append = d.next_action().unwrap();
    assert!(matches!(append, Action::Input { .. }));
    done(&mut d, &append, false);
    d.keep_stream_input(append);
    let private = step(&mut d, "protected");
    assert!(d
        .lost_replies(private.plan(), "worker lost during private step", 1.)
        .is_empty());
    let Some(Action::Restore(restore)) = d.next_action() else {
        panic!("expected cold restore")
    };
    d.restored(&restore, 1.);
    let replay = d.next_action().unwrap();
    assert!(
        matches!(&replay, Action::Input { chunk, .. } if chunk.sequence == 0 && chunk.end && chunk.data == json!([7]))
    );
    let plan = replay.plan();
    d.keep_stream_input(replay);
    let failed = d.lost_replies(plan, "replay worker lost", 1.);
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].1["unconfirmed_input_sequence"], 0);
    assert_eq!(d.resources()["domains"]["cpu:0"]["reserved_mib"], 0);
    assert!(d.idle());
}

#[test]
fn terminal_tiers_require_disjoint_exact_dimensions_and_bounded_bootstrap() {
    let device = "cuda:GPU-test";
    let mut raw = plan("model", device, 10);
    raw["batch"] = json!({"test":4});
    let tier = json!({"task":"test","id":"three","width":1,"floor_mib":4,"lengths":{"/text":3}});
    raw["execution_tiers"] = json!([tier]);
    let parse = |raw: &Value| serde_json::from_value::<contracts::Plan>(raw.clone()).unwrap();
    let p = parse(&raw);
    assert!(p.valid_execution_tiers());
    let mut request = job("one", "model", 0);
    request.input = json!({"text":"中"});
    assert_eq!(
        p.execution_tier(1, std::iter::once(&request)).unwrap().id,
        "three"
    );
    request.input = json!({"text":"no"});
    assert!(p.execution_tier(1, std::iter::once(&request)).is_none());
    for patch in [
        json!({"id":"other","lengths":{"/unrelated":2}}),
        json!({"width":0}),
        json!({"floor_mib":6}),
    ] {
        let mut other = tier.clone();
        other
            .as_object_mut()
            .unwrap()
            .extend(patch.as_object().unwrap().clone());
        raw["execution_tiers"] = if other["id"] == "other" {
            json!([tier, other])
        } else {
            json!([other])
        };
        assert!(!parse(&raw).valid_execution_tiers());
    }
}

#[test]
fn terminal_tier_floor_uses_physical_gpu_workspace_for_an_aliased_queue() {
    let domain = "cuda:GPU-test";
    let queue = "graphics-slot";
    let mut cat = catalog();
    cat.devices.insert(domain.into(), 100);
    cat.compute_devices.insert(
        queue.into(),
        serde_json::from_value(json!({
            "provider": "cuda", "ready": true, "memory_domains": [domain, "cpu:0"]
        }))
        .unwrap(),
    );
    let mut raw = plan("model", domain, 10);
    raw["compute"] = json!([queue]);
    raw["work_mib"] = json!({domain: 5, "cpu:0": 80});
    raw["execution_tiers"] =
        json!([{"task":"test","id":"shape","width":1,"floor_mib":5,"lengths":{}}]);
    let validate = |raw: &Value| {
        serde_json::from_value::<contracts::Plan>(raw.clone())
            .unwrap()
            .validate_resources(&cat)
    };
    validate(&raw).unwrap();
    raw["execution_tiers"][0]["floor_mib"] = json!(6);
    assert!(validate(&raw).is_err());
}

#[test]
fn a_failed_tier_probe_keeps_the_declared_workspace_until_reload() {
    let device = "cuda:GPU-test";
    let mut raw = plan("model", device, 10);
    raw["execution_tiers"] =
        json!([{"task":"test","id":"small","width":1,"lengths":{},"floor_mib":1}]);
    let mut cat = catalog();
    cat.devices.insert(device.into(), 100);
    cat.plans = vec![serde_json::from_value(raw).unwrap()];
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("first", "model", 0)).unwrap();
    let a = step(&mut d, "first");
    assert_eq!(d.pending_tier(&a).as_deref(), Some("small"));
    d.observe_tier(0, "small", Err("counter unavailable".into()));
    done(&mut d, &a, true);
    d.add(job("again", "model", 0)).unwrap();
    let a = step(&mut d, "again");
    assert!(d.pending_tier(&a).is_none());
    assert_eq!(
        d.catalog.plans[0].opening_workspace(&job("x", "model", 0))[device],
        5
    );
    d.lost(0, "crash", 1.);
    assert!(d.catalog.plans[0].execution_tiers[0].probe_error.is_none());
}

#[test]
fn measured_open_shape_governs_deadline_forecasts_and_queue_loans() {
    let device = "cuda:GPU-test";
    let mut raw = plan("model", device, 10);
    raw["step_ms"] = json!(20);
    raw["execution_tiers"] = json!([
        {"task":"test","id":"long","width":1,"lengths":{"/x":2},"floor_mib":1}
    ]);
    for deadline in [200, 800] {
        let mut cat = catalog();
        cat.devices.insert(device.into(), 100);
        cat.plans = vec![serde_json::from_value(raw.clone()).unwrap()];
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("warm", "model", 0)).unwrap();
        let a = step(&mut d, "warm");
        done(&mut d, &a, true);
        d.observe_tier(
            0,
            "long",
            Ok(contracts::TierObservation {
                workspace: [(device.to_owned(), 1)].into(),
                before_mib: 10,
                after_mib: 10,
                peak_mib: 11,
                tensor_growth_mib: 1,
                elapsed_ms: 500.,
                warm_ms: Some(300.),
            }),
        );
        for id in ["older", "due"] {
            let mut j = job(id, "model", 0);
            j.input = json!({"x": if id == "older" { vec![1, 2] } else { vec![1] }});
            j.deadline_ms = (id == "due").then_some(deadline);
            d.add(j).unwrap();
        }
        let a = step(&mut d, if deadline == 200 { "due" } else { "older" });
        done(&mut d, &a, true);
        let mut j = job("report", "model", 1);
        j.input = json!({"x":[1,2]});
        j.deadline_ms = Some(5000);
        d.add(j).unwrap();
        let rows = d.resources()["deadlines"].as_array().unwrap().clone();
        let row = rows.iter().find(|r| r["request"] == "report").unwrap();
        assert_eq!(row["estimated_next_point_ms"], 300.);
    }
}

#[test]
fn measured_wider_forward_must_fit_both_time_and_memory() {
    let device = "cuda:GPU-test";
    for (wide_ms, capacity, expected) in [(8., 100, 4), (28., 100, 1), (8., 34, 1)] {
        let mut raw = plan("model", device, 10);
        raw["batch"] = json!({"test":4});
        raw["step_ms"] = json!(12);
        raw["execution_tiers"] =
            json!([{"task":"test","id":"four","width":4,"lengths":{},"floor_mib":1}]);
        let mut cat = catalog();
        cat.batch_slice_ms = std::num::NonZeroU64::new(20);
        cat.devices.insert(device.into(), capacity);
        cat.plans = vec![serde_json::from_value(raw).unwrap()];
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        for id in ["one", "two", "three", "four"] {
            d.add(job(id, "model", 0)).unwrap();
        }
        let action = step(&mut d, "one");
        d.observe_tier(
            0,
            "four",
            Ok(contracts::TierObservation {
                workspace: [(device.to_string(), 5)].into(),
                peak_mib: 15,
                before_mib: 10,
                after_mib: 10,
                tensor_growth_mib: 5,
                elapsed_ms: 30.,
                warm_ms: Some(wide_ms),
            }),
        );
        match d.coalesce(action) {
            Action::Batch { jobs, .. } => {
                assert_eq!(expected, 4);
                assert_eq!(
                    jobs.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
                    ["one", "two", "three", "four"]
                );
            }
            a @ Action::Step { .. } => {
                assert_eq!(expected, 1);
                let row: Progress =
                    serde_json::from_value(json!({"phase":"forward","tokens":1,"output":true}))
                        .unwrap();
                let (_, reply) = d.complete(&a, row, 2.).unwrap();
                let decision = &reply["trace"][0]["execution_tier"];
                if wide_ms > 20. {
                    assert_eq!(decision["blocked_by_time"]["width"], 4);
                } else {
                    assert_eq!(decision["blocked_by_memory"]["width"], 4);
                }
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn explicit_start_refreshes_resident_and_loading_domains_before_any_cold_dispatch() {
    use std::time::Instant;
    let mut raw = plan("model", "compute-only", 0);
    raw["resident_mib"] = json!({"shared":20});
    raw["load_work_mib"] = json!({"staging":10});
    raw["session_mib"] = json!({});
    raw["work_mib"] = json!({"shared":4});
    let mut cat = catalog();
    cat.live_probe = true;
    cat.devices = ["compute-only", "shared", "staging", "unrelated"]
        .into_iter()
        .map(|d| (d.to_string(), 100))
        .collect();
    cat.plans = vec![serde_json::from_value(raw).unwrap()];
    cat.memory_probes = Some(
        serde_json::from_value(json!({
            "a":{"domains":["shared"],"command":{"program":"unused"}},
            "b":{"domains":["staging"],"command":{"program":"unused"}},
            "c":{"domains":["unrelated"],"command":{"program":"unused"}}
        }))
        .unwrap(),
    );
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.begin_memory_probes().unwrap();
    let sample = |d: &mut Dispatcher, p: &str, domain: &str, n, t| {
        d.observe_provider(p, t, Ok([(domain.to_string(), n)].into()))
    };
    let old = Instant::now();
    sample(&mut d, "a", "shared", 90, old);
    sample(&mut d, "b", "staging", 90, old);
    d.start_model("model").unwrap();
    assert_eq!(
        d.take_memory_refreshes()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["shared", "staging"]
    );
    d.start_model("model").unwrap();
    assert!(d.take_memory_refreshes().is_empty());
    d.add(job("competing-first-request", "model", 0)).unwrap();
    sample(&mut d, "b", "staging", 90, old);
    sample(&mut d, "a", "shared", 90, Instant::now());
    assert!(d.next_action().is_none());
    sample(&mut d, "b", "staging", 9, Instant::now());
    assert!(d.next_action().is_none());
    let receipt = &d.instances()["instances"]["model"]["lifecycle"]["prewarm"];
    assert_eq!(receipt["status"], "skipped_capacity");
    assert_eq!(receipt["domains"], json!(["staging"]));
    sample(&mut d, "b", "staging", 10, Instant::now());
    assert!(matches!(
        d.next_action(),
        Some(Action::Step { cold: true, .. })
    ));
}

#[test]
fn absent_builtin_host_sample_cannot_admit_a_shared_memory_worker() {
    let mut cat = catalog();
    cat.live_probe = true;
    cat.devices.insert("cpu:0".into(), 100);
    cat.plans = vec![serde_json::from_value(plan("host", "cpu:0", 20)).unwrap()];
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.start_model("host").unwrap();
    assert!(d.take_memory_refreshes().contains_key("cpu:0"));
    d.observe_headroom(std::time::Instant::now(), Default::default());
    assert!(d.next_action().is_none());
    assert_eq!(
        d.instances()["instances"]["host"]["lifecycle"]["prewarm"]["status"],
        "skipped_capacity"
    );
    d.add(job("work", "host", 0)).unwrap();
    assert!(d.next_action().is_none());
    d.observe_headroom(std::time::Instant::now(), [("cpu:0".into(), 30)].into());
    assert!(matches!(
        d.next_action(),
        Some(Action::Step { cold: true, .. })
    ));
}

#[test]
fn retained_width_reserves_capacity_before_launch_and_needs_a_receipt_to_release_it() {
    for prepared in [false, true] {
        let mut config = catalog();
        config.devices.insert("gpu".into(), 10);
        let mut model = plan("model", "gpu", 2);
        model["batch"] = json!({"test":2});
        model["batch_resident_mib"] = json!({"2":{"gpu":5}});
        model["session_mib"] = json!({});
        model["work_mib"] = json!({"gpu":2});
        let mut other = plan("peer", "cpu", 1);
        other["work_mib"] = json!({"gpu":2});
        other["session_mib"] = json!({});
        config.plans = serde_json::from_value(json!([model, other])).unwrap();
        let mut d = Dispatcher::new(config, Box::new(Interactive)).unwrap();
        for name in ["a", "b"] {
            d.add(job(name, "model", 0)).unwrap();
        }
        let first = step(&mut d, "a");
        let batch = d.coalesce(first);
        assert!(matches!(&batch,Action::Batch{resident_grant,..} if resident_grant["gpu"]==5));
        assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 9);
        d.add(job("peer", "peer", 0)).unwrap();
        assert!(d.next_action().is_none());
        let rows = (0..2)
            .map(|_| {
                if prepared {
                    Ok(
                        serde_json::from_value(json!({"phase":"forward","output":1,"tokens":1}))
                            .unwrap(),
                    )
                } else {
                    Err("prepare failed".into())
                }
            })
            .collect();
        d.finish_batch_with_report(
            &batch,
            rows,
            2.,
            Some(&json!({"batch_resident_ready":prepared})),
        );
        let reserved = if prepared { 7 } else { 2 };
        assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], reserved);
        let peer = step(&mut d, "peer");
        done(&mut d, &peer, true);
        for name in ["c", "d"] {
            d.add(job(name, "model", 0)).unwrap();
        }
        let first = step(&mut d, "c");
        assert!(
            matches!(d.coalesce(first),Action::Batch{resident_grant,..} if resident_grant.is_empty()==prepared)
        );
    }
}

#[test]
fn launch_on_a_second_queue_includes_pending_shared_host_allocations() {
    let mut config = catalog();
    config.devices = [("cpu:0".to_owned(), 100)].into();
    for queue in ["first", "second"] {
        config.compute_devices.insert(
            queue.into(),
            serde_json::from_value(
                json!({"ready":true,"memory_domains":["cpu:0"],"provider":"test"}),
            )
            .unwrap(),
        );
    }
    config.plans = ["first", "second"]
        .map(|queue| {
            let mut p = plan(queue, queue, 0);
            p["resident_mib"] = json!({"cpu:0":16});
            p["work_mib"] = json!({"cpu:0":3});
            p["session_mib"] = json!({"cpu:0":1});
            serde_json::from_value(p).unwrap()
        })
        .into();
    let mut d = Dispatcher::new(config, Box::new(Interactive)).unwrap();
    d.add(job("a", "first", 0)).unwrap();
    let first = step(&mut d, "a");
    assert_eq!(d.launch_need(first.plan())["cpu:0"], 20);
    d.add(job("b", "second", 0)).unwrap();
    let second = step(&mut d, "b");
    assert_eq!(d.launch_need(second.plan())["cpu:0"], 40);
    done(&mut d, &first, true);
    assert_eq!(d.launch_need(second.plan())["cpu:0"], 20);
}

#[test]
fn calibrated_pool_protects_only_remaining_backing_plus_its_non_pool_margin() {
    use std::time::Instant;
    let mib = 1 << 20;
    let mut cat = catalog();
    cat.devices.insert("gpu".into(), 160);
    let p = &mut cat.plans[0];
    p.profiled_headroom_mib.insert("gpu".into(), 32);
    p.profiled_pool_pending_mib.insert("gpu".into(), 24);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let sample = |d: &mut Dispatcher, started| {
        d.observe_headroom(started, [("gpu".into(), 52)].into());
        d.resources()["domains"]["gpu"]["grantable_mib"]
            .as_u64()
            .unwrap()
    };
    let pool = |n| json!({"resident_pool_bytes":{"gpu":{"quota":24*mib,"allocated":n*mib}}});
    d.add(job("owner", "large", 0)).unwrap();
    let open = step(&mut d, "owner");
    d.loaded(0, 1., pool(0));
    done(&mut d, &open, false);
    let dispatch = step(&mut d, "owner");
    let overlapped = Instant::now();
    let update =
        serde_json::from_value(json!({"phase":"update","tokens":1,"telemetry":pool(12)})).unwrap();
    d.complete(&dispatch, update, 1.);
    assert_eq!(sample(&mut d, overlapped), 20);
    assert_eq!(sample(&mut d, Instant::now()), 32);
}

#[test]
fn partial_donors_displace_a_full_donor_only_when_their_cost_and_capacity_justify_it() {
    for (rates, timed, round_robin, actual_first, sequence) in [
        (
            [Some(8.), Some(1.), Some(2.)],
            false,
            false,
            2,
            vec![(1, 2), (2, 2)],
        ),
        (
            [Some(8.), Some(1.), Some(2.)],
            false,
            false,
            1,
            vec![(1, 2), (0, 3)],
        ),
        ([Some(8.), Some(1.), None], false, false, 4, vec![(0, 4)]),
        ([None, Some(1.), Some(2.)], false, false, 4, vec![(0, 4)]),
        (
            [Some(8.), Some(1.), Some(8.)],
            false,
            false,
            4,
            vec![(0, 4)],
        ),
        ([Some(8.), Some(1.), Some(2.)], true, false, 4, vec![(0, 4)]),
        ([Some(8.), Some(1.), Some(2.)], false, true, 4, vec![(0, 4)]),
    ] {
        let names = ["whole", "left", "right", "front"];
        let plans: Vec<_> = names
            .iter()
            .map(|n| {
                json!({
                    "id":n, "model":n, "tasks":["test"], "plugin":"p", "compute":["gpu"],
                    "resident_mib":{"gpu":20}, "work_mib":{}, "session_mib":{}
                })
            })
            .collect();
        let cat = serde_json::from_value(json!({"version":1, "devices":{"gpu":76},
            "plugins":{"p":{"program":"unused"}}, "plans":plans}))
        .unwrap();
        let policy: Box<dyn dispatch::policy::Policy> = if round_robin {
            Box::new(RoundRobin)
        } else {
            Box::new(Interactive)
        };
        let mut d = Dispatcher::new(cat, policy).unwrap();
        for (i, rate) in rates.iter().enumerate() {
            let name = names[i];
            d.add(job(name, name, 0)).unwrap();
            let a = step(&mut d, name);
            let capacity = [4, 2, 2][i];
            let report = json!({"phase":"done","output":true,"tokens":0,
                "telemetry":{"reclaimable_mib":{"gpu":capacity},"reclaim_reload_ms_per_mib":{"gpu":rate}}});
            d.complete(&a, serde_json::from_value(report).unwrap(), 1.);
        }
        let mut request = job("front", "front", 0);
        request.deadline_ms = timed.then_some(30000);
        d.add(request).unwrap();
        for (i, (owner, amount)) in sequence.iter().enumerate() {
            let a = d.next_action().unwrap();
            assert!(
                matches!(a, Action::TrimMemory{plan,mib,..} if (plan,mib)==(*owner,*amount)),
                "{a:?}"
            );
            assert!(d.next_action().is_none());
            let confirmed = if i == 0 { actual_first } else { *amount };
            let report = json!({"phase":"trim","telemetry":{"released_mib":confirmed}});
            d.complete(&a, serde_json::from_value(report).unwrap(), 1.);
        }
        step(&mut d, "front");
    }
}

#[test]
fn oversized_first_forward_rechecks_once_with_ordinary_reserved_capacity() {
    let device = "cuda:GPU-test";
    for (queue, after_warm, expected_work) in [
        (device, 20, 3),
        (device, 35, 12),
        ("graphics-slot", 20, 3),
        ("graphics-slot", 35, 12),
    ] {
        let mut raw = plan("external", device, 30);
        raw["execution_tiers"] =
            json!([{"task":"test","id":"shape","width":1,"lengths":{},"floor_mib":2}]);
        let mut cat = catalog();
        cat.devices.insert(device.into(), 100);
        if queue != device {
            raw["compute"] = json!([queue]);
            cat.compute_devices.insert(
                queue.into(),
                serde_json::from_value(json!({
                    "provider": "cuda", "ready": true, "memory_domains": [device]
                }))
                .unwrap(),
            );
        }
        cat.plans = vec![serde_json::from_value(raw).unwrap()];
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let sample = |size, before, after| contracts::TierObservation {
            workspace: [(device.into(), size)].into(),
            before_mib: before,
            after_mib: after,
            peak_mib: before + size,
            tensor_growth_mib: size,
            elapsed_ms: 1.,
            warm_ms: None,
        };
        for (id, timed, probe, reserved) in [
            ("first", false, true, 5),
            ("timed", true, false, 12),
            ("warm", false, true, 12),
            ("steady", false, false, expected_work),
        ] {
            let mut j = job(id, "external", 0);
            j.deadline_ms = timed.then_some(5000);
            d.add(j).unwrap();
            let action = step(&mut d, id);
            assert_eq!(d.pending_tier(&action).is_some(), probe, "{id}");
            let state = d.resources();
            let workspace = state["owners"]
                .as_array()
                .unwrap()
                .iter()
                .find(|o| o["kind"] == "workspace")
                .unwrap();
            assert_eq!(workspace["reserved_mib"][device], reserved, "{id}");
            match id {
                "first" => d.observe_tier(0, "shape", Ok(sample(12, 8, 19))),
                "warm" => d.observe_tier(0, "shape", Ok(sample(3, after_warm, after_warm))),
                _ => {}
            }
            done(&mut d, &action, true);
        }
    }
}

#[test]
fn fixed_instances_charge_peak_once_and_hold_it_when_idle() {
    let mut cfg = catalog();
    for plan in &mut cfg.plans[..2] {
        plan.fixed_memory = Some(contracts::FixedMemory {
            outside_pool_mib: 0,
        });
        plan.max_sessions = std::num::NonZeroUsize::new(2);
    }
    let peak = cfg.plans[0].fixed_peak();
    assert_eq!(peak["gpu"], 95);
    cfg.max_pending_requests = std::num::NonZeroUsize::new(1);
    let mut d = Dispatcher::new(cfg, Box::new(Interactive)).unwrap();
    d.add(job("one", "large", 0)).unwrap();
    assert!(d
        .add(job("overload", "large", 0))
        .unwrap_err()
        .to_string()
        .contains("queue full"));
    let run = step(&mut d, "one");
    let used = |d: &Dispatcher| d.resources()["domains"]["gpu"]["reserved_mib"].clone();
    assert_eq!(used(&d), 95);
    done(&mut d, &run, true);
    assert_eq!(used(&d), 95);
    d.add(job("cold", "other", 0)).unwrap();
    let denied = d.fixed_capacity_denials();
    assert_eq!(denied[0].1["shortfall_mib"], 80);
    assert!(d.next_action().is_none());
    d.add(job("again", "large", 0)).unwrap();
    let a = step(&mut d, "again");
    assert!(d.stop_model("large").is_err());
    done(&mut d, &a, true);
    assert_eq!(used(&d), 95);
    assert_eq!(d.stop_model("large").unwrap()["state"], "stopping");
    let unload = d.next_action().unwrap();
    assert!(matches!(unload, Action::Unload { .. }));
    assert_eq!(used(&d), 95);
    done(&mut d, &unload, true);
    assert_eq!(used(&d), 0);
}

#[test]
fn rejected_release_cannot_hide_a_fixed_capacity_denial() {
    let mut cat = catalog();
    let mut fallback = plan("fallback", "gpu", 70);
    fallback["model"] = json!("cold");
    cat.plans = [plan("holder", "gpu", 60), remote_plan("broken"), fallback]
        .into_iter()
        .map(|p| serde_json::from_value(p).unwrap())
        .collect();
    for i in [0, 2] {
        cat.plans[i].fixed_memory = Some(contracts::FixedMemory {
            outside_pool_mib: 0,
        });
        cat.plans[i].max_sessions = std::num::NonZeroUsize::new(1);
    }
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("warm", "holder", 0)).unwrap();
    let action = step(&mut d, "warm");
    done(&mut d, &action, true);

    let mut pinned = job("install", "cold", 0);
    pinned.plan = Some("broken".into());
    d.add(pinned).unwrap();
    assert!(matches!(d.next_action(), Some(Action::Prepare { plan: 1 })));
    d.add(job("auto", "cold", 0)).unwrap();
    assert!(d.fixed_capacity_denials().is_empty());
    assert_eq!(
        d.finish_preparation(1, Some("missing file"), 1.),
        ["install"]
    );

    let denied = d.fixed_capacity_denials();
    assert_eq!(denied.len(), 1);
    assert_eq!(denied[0].0, "auto");
    assert_eq!(denied[0].1["plan"], "fallback");
    assert_eq!(denied[0].1["available_mib"], 30);
    assert_eq!(denied[0].1["needed_mib"], 80);
    assert!(d.idle());
    d.add(job("again", "holder", 0)).unwrap();
    let action = step(&mut d, "again");
    done(&mut d, &action, true);
}

#[test]
fn fixed_graphs_and_cache_are_resident_while_load_and_forward_have_distinct_peaks() {
    let p: contracts::Plan = serde_json::from_value(json!({
        "id":"two-graphs","model":"example","tasks":["test"],"compute":["device"],"plugin":"p",
        "resident_mib":{"host":32},"session_mib":{"host":3},"work_mib":{"host":8},
        "load_work_mib":{"host":30},"batch":{"test":2},"batch_resident_mib":{"2":{"host":7}},
        "cache_growth_mib":{"host":5},"max_sessions":4,"fixed_memory":{"outside_pool_mib":0}
    }))
    .unwrap();
    assert_eq!(p.fixed_peak()["host"], 74);
    let accounting = p.for_accounting();
    assert_eq!(accounting.resident_mib["host"], 74);
    assert!(accounting.session_mib.is_empty());
    assert_eq!(accounting.for_worker().session_mib["host"], 3);
}

#[test]
fn missed_input_target_never_expires_the_stream_or_carries_into_the_next_append() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    d.add(job("stream", "large", 0)).unwrap();
    let wait = || serde_json::from_value(json!({"phase":"listen","input_boundary":{}})).unwrap();
    let chunk = |sequence| serde_json::from_value(json!({"sequence":sequence,"data":{}})).unwrap();
    let open = step(&mut d, "stream");
    d.complete(&open, wait(), 1.);
    d.append_input_with_target("stream", chunk(0), std::num::NonZeroU64::new(1))
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(3));
    assert!(d.expire_replies().is_empty());
    assert!(d.next_deadline_in().is_none());
    let input = d.next_action().unwrap();
    assert!(matches!(input, Action::Input { .. }));
    assert!(d.retry_rejected_input(&input, 1.));
    d.append_input_with_target("stream", chunk(0), std::num::NonZeroU64::new(2))
        .unwrap();
    let retry = d.next_action().unwrap();
    assert_eq!(
        d.complete(&retry, wait(), 1.).unwrap().1["next_sequence"],
        1
    );
    d.append_input("stream", chunk(1)).unwrap();
    let last = d.next_action().unwrap();
    let finished = serde_json::from_value(json!({"phase":"final","output":42})).unwrap();
    let (_, reply) = d.complete(&last, finished, 1.).unwrap();
    assert_eq!(reply["ok"], 42);
    let trace = reply["trace"].as_array().unwrap();
    assert_eq!(trace[1]["response_target_ms"], 2);
    assert_eq!(trace[2]["input_sequence"], 1);
    assert!(trace[2].get("response_target_ms").is_none());
}

#[test]
fn short_turns_share_a_slice_and_a_waiting_peer_still_gets_the_device() {
    let mut cat = catalog();
    cat.plans[0].max_sessions = std::num::NonZeroUsize::new(2);
    cat.step_slice_ms = std::num::NonZeroU64::new(6);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("stream", "large", 0)).unwrap();
    let open = step(&mut d, "stream");
    let wait = serde_json::from_value(json!({"phase":"listen","input_boundary":{}})).unwrap();
    d.complete(&open, wait, 1.);
    d.add(job("peer", "large", 0)).unwrap();
    let chunk = serde_json::from_value(json!({"sequence":0,"data":{}})).unwrap();
    d.append_input_with_target("stream", chunk, std::num::NonZeroU64::new(120))
        .unwrap();
    let first = d.next_action().unwrap();
    assert!(matches!(first, Action::Input { .. }));
    done(&mut d, &first, false);
    for _ in 1..6 {
        let turn = step(&mut d, "stream");
        done(&mut d, &turn, false);
    }
    let peer = step(&mut d, "peer");
    // Aging earns a turn even while the stream is runnable. With an unknown
    // response tail, the peer should stop at its first cooperative boundary.
    assert_eq!(d.step_budget(&peer).unwrap().remaining_ms(), 0.);
    done(&mut d, &peer, true);
    let next = step(&mut d, "stream");
    done(&mut d, &next, true);
    assert!(d.idle());
}

#[test]
fn deadlines_on_another_queue_preserve_stream_response_ordering() {
    for queue_another in [false, true] {
        let mut cat = catalog();
        cat.plans[0].max_sessions = std::num::NonZeroUsize::new(2);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        for id in ["background-stream", "audio"] {
            d.add(job(id, "large", 0)).unwrap();
            let open = step(&mut d, id);
            let wait =
                serde_json::from_value(json!({"phase":"listen","input_boundary":{}})).unwrap();
            d.complete(&open, wait, 1.);
        }
        let mut hard = job("running", "small", 0);
        hard.deadline_ms = Some(60000);
        d.add(hard).unwrap();
        let running = step(&mut d, "running");

        if queue_another {
            let mut queued = job("queued", "small", 0);
            queued.deadline_ms = Some(60000);
            d.add(queued).unwrap();
        }
        let chunk = || serde_json::from_value(json!({"sequence":0,"data":{}})).unwrap();
        d.append_input("background-stream", chunk()).unwrap();
        d.append_input_with_target("audio", chunk(), std::num::NonZeroU64::new(1))
            .unwrap();
        for expected in ["audio", "background-stream"] {
            let next = d.next_action().unwrap();
            assert!(
                matches!(&next, Action::Input { id, .. } if id == expected),
                "expected {expected}, got {next:?}"
            );
            done(&mut d, &next, true);
        }
        assert!(d.next_action().is_none());
        done(&mut d, &running, true);
        if queue_another {
            let queued = step(&mut d, "queued");
            done(&mut d, &queued, true);
        }
        assert!(d.idle());
    }
}

#[test]
fn a_soft_input_target_preserves_an_urgent_hard_deadline_in_the_same_cohort() {
    let mut cat = catalog();
    cat.plans[1].resident_mib.insert("gpu".into(), 1);
    cat.plans[1].step_ms = 10000;
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("stream", "large", 0)).unwrap();
    let open = step(&mut d, "stream");
    let wait = serde_json::from_value(json!({"phase":"listen","input_boundary":{}})).unwrap();
    d.complete(&open, wait, 1.);
    let chunk = serde_json::from_value(json!({"sequence":0,"data":{}})).unwrap();
    d.append_input_with_target("stream", chunk, std::num::NonZeroU64::new(1))
        .unwrap();
    let mut hard = job("hard", "other", 0);
    hard.deadline_ms = Some(5000);
    d.add(hard).unwrap();
    let first = step(&mut d, "hard");
    assert!(!d.should_yield_to(first.plan(), "stream"));
    // The same ordering applies to a worker negotiating the dispatch budget.
    assert!(d.step_budget(&first).is_none());
    done(&mut d, &first, true);
    assert!(matches!(d.next_action(), Some(Action::Input { .. })));
}

#[test]
fn an_independent_replica_needs_a_seat_and_opening_memory_to_keep_the_running_turn() {
    for (cpu_slots, cpu_memory, can_open) in [(1, 100, false), (2, 60, false), (2, 100, true)] {
        let mut cat = catalog();
        cat.devices.insert("cpu".into(), cpu_memory);
        cat.step_slice_ms = std::num::NonZeroU64::new(80);
        cat.plans[2].model = "large".into();
        cat.plans[2].max_sessions = std::num::NonZeroUsize::new(cpu_slots);
        cat.plans[2].step_ms = 4;
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let mut stream = job("held-stream", "large", 0);
        stream.devices = vec!["cpu".into()];
        d.add(stream).unwrap();
        let open = step(&mut d, "held-stream");
        let boundary =
            serde_json::from_value(json!({"phase":"listen","input_boundary":{}})).unwrap();
        d.complete(&open, boundary, 1.);

        let mut background = job("background", "large", 0);
        background.devices = vec!["gpu".into()];
        d.add(background).unwrap();
        let active = step(&mut d, "background");
        let mut interactive = job("interactive", "large", 4);
        interactive.deadline_ms = Some(60);
        d.add(interactive).unwrap();
        let budget = |d: &Dispatcher| d.step_budget(&active).unwrap().remaining_ms();
        assert_eq!(budget(&d) == 80., can_open);
        if can_open {
            let mut peer = job("another", "large", 4);
            peer.devices = vec!["cpu".into()];
            d.add(peer).unwrap();
            assert!(
                budget(&d) <= 60.,
                "two requests cannot both count the free seat"
            );
            assert!(d.cancel("another").unwrap());
            assert_eq!(budget(&d), 80.);
        }
        assert_eq!(d.should_yield_to(active.plan(), "interactive"), !can_open);
        if !can_open {
            assert!(d.next_action().is_none());
            done(&mut d, &active, false);
        }
        let foreground = step(&mut d, "interactive");
        assert_eq!(foreground.plan(), if can_open { 2 } else { 0 });
    }
}

#[test]
fn a_deadline_does_not_shorten_a_turn_on_a_replica_without_a_session_slot() {
    for gpu_slots in [1, 2] {
        let mut cat = catalog();
        cat.step_slice_ms = std::num::NonZeroU64::new(80);
        cat.plans[0].max_sessions = std::num::NonZeroUsize::new(gpu_slots);
        cat.plans[0].step_ms = 50;
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("active", "large", 0)).unwrap();
        let turn = step(&mut d, "active");
        let mut urgent = job("urgent", "large", 4);
        urgent.deadline_ms = Some(30);
        d.add(urgent).unwrap();
        let limit = d.step_budget(&turn).unwrap().remaining_ms();
        assert_eq!(limit, if gpu_slots == 1 { 80. } else { 0. });
        done(&mut d, &turn, true);
        let next = step(&mut d, "urgent");
        done(&mut d, &next, true);
    }
}

#[test]
fn tentative_routes_signal_shared_owners_until_one_route_finishes_loading() {
    let mut plans: Vec<_> = ["a", "b", "c"].iter().map(|id| plan(id, id, 8)).collect();
    for (id, queues) in [("left", ["a", "b"]), ("right", ["b", "c"])] {
        let mut replica = plan(id, queues[0], 8);
        replica["model"] = json!("urgent");
        replica["compute"] = json!(queues);
        plans.push(replica);
    }
    let catalog = serde_json::from_value(json!({"version":1, "devices":{"a":128,"b":128,"c":128},
        "plugins":{"p":{"program":"unused"}}, "plans":plans}))
    .unwrap();
    let mut d = Dispatcher::new(catalog, Box::new(Interactive)).unwrap();
    for id in ["a", "b", "c"] {
        d.add(job(id, id, 0)).unwrap();
        step(&mut d, id);
    }
    d.add(job("next", "urgent", 4)).unwrap();
    assert_eq!(d.yield_targets_with_load_receipts("next", |_| true), [1]);
    d.loaded(2, 1., Value::Null);
    assert_eq!(d.yield_targets_with_load_receipts("next", |_| true), [1]);
    d.loaded(1, 1., Value::Null);
    assert_eq!(d.yield_targets_with_load_receipts("next", |_| true), [1, 2]);
}

#[test]
fn two_busy_replicas_yield_only_the_preferred_interruptible_route() {
    for (gpu_priority, cpu_priority, expected) in [
        (0, 0, Some(2)),
        (0, 8, Some(0)),
        (8, 0, Some(2)),
        (8, 8, None),
    ] {
        let mut cat = catalog();
        cat.plans[0].step_ms = 10;
        cat.plans[2].model = "large".into();
        cat.plans[2].step_ms = 4;
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        for (id, device, priority) in [
            ("gpu-work", "gpu", gpu_priority),
            ("cpu-work", "cpu", cpu_priority),
        ] {
            let mut work = job(id, "large", priority);
            work.devices = vec![device.into()];
            d.add(work).unwrap();
            step(&mut d, id);
        }
        d.add(job("urgent", "large", 4)).unwrap();
        assert_eq!(
            d.yield_targets("urgent", |i| i == 0),
            if gpu_priority < 4 {
                vec![0]
            } else {
                Vec::new()
            }
        );
        let waiting_for_load = d.yield_targets_with_load_receipts("urgent", |_| true);
        if gpu_priority < 4 && cpu_priority < 4 {
            assert!(waiting_for_load.is_empty());
        } else {
            assert_eq!(waiting_for_load, expected.into_iter().collect::<Vec<_>>());
        }
        for index in [0, 2] {
            assert_eq!(
                d.should_yield_to(index, "urgent"),
                expected == Some(index),
                "gpu={gpu_priority} cpu={cpu_priority} plan={index}"
            );
        }
    }
}

#[test]
fn a_handoff_must_outrank_each_row_of_the_running_batch() {
    let mut cat = catalog();
    cat.plans[0].step_ms = 1;
    cat.plans[0].batch.insert("test".into(), 2);
    cat.plans[1].resident_mib.insert("gpu".into(), 1);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("first", "large", 0)).unwrap();
    let first = step(&mut d, "first");
    let owner = first.plan();
    let mut foreground = job("foreground", "other", 0);
    foreground.deadline_ms = Some(120_000);

    let mut second = job("second", "large", 0);
    second.deadline_ms = Some(60_000);
    d.add(second).unwrap();
    assert!(matches!(d.coalesce(first), Action::Batch { .. }));
    d.add(foreground).unwrap();
    assert!(!d.should_yield_to(owner, "foreground"));
    d.add(job("interactive", "other", 1)).unwrap();
    assert!(d.should_yield_to(owner, "interactive"));
}

#[test]
fn an_unprepared_independent_release_cannot_suppress_a_ready_route_yield() {
    let mut cat = catalog();
    cat.plans[2].model = "large".into();
    cat.plans[2].release = serde_json::from_value(remote_plan("cold")["release"].clone()).unwrap();
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let mut background = job("background", "large", 0);
    background.devices = vec!["gpu".into()];
    d.add(background).unwrap();
    let active = step(&mut d, "background");
    d.add(job("foreground", "large", 4)).unwrap();
    assert!(d.should_yield_to(active.plan(), "foreground"));
    assert!(matches!(d.next_action(), Some(Action::Prepare { plan: 2 })));
    assert!(d.should_yield_to(active.plan(), "foreground"));
    assert!(d.finish_preparation(2, None, 20.).is_empty());
    assert!(!d.should_yield_to(active.plan(), "foreground"));
    assert_eq!(step(&mut d, "foreground").plan(), 2);
}

#[test]
fn a_preparation_receipt_makes_a_waiting_request_eligible_to_interrupt() {
    let mut cat = catalog();
    cat.plans[1] = serde_json::from_value(remote_plan("cold")).unwrap();
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("background", "large", 0)).unwrap();
    let active = step(&mut d, "background");
    d.add(job("foreground", "cold", 4)).unwrap();
    assert!(matches!(d.next_action(), Some(Action::Prepare { plan: 1 })));
    assert!(!d.should_yield_to(active.plan(), "foreground"));
    assert!(d.finish_preparation(1, None, 20.).is_empty());
    let waiting: Vec<_> = d.waiting_for_prepared_plan(1).collect();
    assert_eq!(waiting, ["foreground"]);
    assert!(d.should_yield_to(active.plan(), waiting[0]));
    assert!(d.next_action().is_none());
}

#[test]
fn a_cold_replica_needs_room_in_the_fixed_ledger_to_shorten_a_worker_turn() {
    for (domain, shortfall) in [("gpu", 0), ("gpu", 1), ("shared-host", 1)] {
        let mut cat = catalog();
        cat.step_slice_ms = std::num::NonZeroU64::new(80);
        for p in &mut cat.plans[..2] {
            p.resident_mib.insert("shared-host".into(), 8);
            p.fixed_memory = Some(contracts::FixedMemory {
                outside_pool_mib: 0,
            });
            p.max_sessions = std::num::NonZeroUsize::new(1);
        }
        for name in ["gpu", "shared-host"] {
            let peak = cat.plans[0].fixed_peak()[name] + cat.plans[1].fixed_peak()[name];
            cat.devices.insert(
                name.into(),
                peak - if name == domain { shortfall } else { 0 },
            );
        }
        cat.plans[2].model = "other".into();
        // Either eligible foreground forward needs more than its remaining deadline.
        for p in &mut cat.plans[1..] {
            p.step_ms = 1000;
        }
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("background", "large", 0)).unwrap();
        let active = step(&mut d, "background");
        let mut occupied = job("cpu-work", "other", 8);
        occupied.plan = Some(d.catalog.plans[2].id.clone());
        d.add(occupied).unwrap();
        let cpu = step(&mut d, "cpu-work");
        let mut urgent = job("urgent", "other", 4);
        urgent.deadline_ms = Some(500);
        d.add(urgent).unwrap();
        assert!(d.fixed_capacity_denials().is_empty());
        assert_eq!(
            d.step_budget(&active).unwrap().remaining_ms(),
            if shortfall == 0 { 0. } else { 80. }
        );
        assert!(d.next_action().is_none());
        done(&mut d, &cpu, true);
        let foreground = step(&mut d, "urgent");
        assert_eq!(foreground.plan(), 2);
        done(&mut d, &foreground, true);
        done(&mut d, &active, true);
    }
}

#[test]
fn a_fast_unstartable_replica_cannot_supply_the_foreground_cost_estimate() {
    let mut cat = catalog();
    cat.step_slice_ms = std::num::NonZeroU64::new(80);
    cat.plans[2] = cat.plans[1].clone();
    cat.plans[2].id = "smaller".into();
    cat.plans[2].resident_mib.insert("gpu".into(), 69);
    cat.plans[1].step_ms = 1;
    cat.plans[2].step_ms = 1000;
    for p in &mut cat.plans {
        p.fixed_memory = Some(contracts::FixedMemory {
            outside_pool_mib: 0,
        });
        p.max_sessions = std::num::NonZeroUsize::new(1);
    }
    let capacity = cat.plans[0].fixed_peak()["gpu"] + cat.plans[2].fixed_peak()["gpu"];
    cat.devices.insert("gpu".into(), capacity);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("background", "large", 0)).unwrap();
    let active = step(&mut d, "background");
    let mut urgent = job("urgent", "other", 4);
    urgent.deadline_ms = Some(500);
    d.add(urgent).unwrap();
    assert_eq!(d.step_budget(&active).unwrap().remaining_ms(), 0.);
    done(&mut d, &active, false);
    let next = step(&mut d, "urgent");
    assert_eq!(next.plan(), 2);
    done(&mut d, &next, true);
}

#[test]
fn a_free_queue_can_suppress_a_yield_only_if_its_fixed_grant_fits_now() {
    for warm in [false, true] {
        let mut cat = catalog();
        cat.plans[2].model = "large".into();
        cat.plans[2].fixed_memory = Some(contracts::FixedMemory {
            outside_pool_mib: 0,
        });
        cat.plans[2].max_sessions = std::num::NonZeroUsize::new(1);
        let peak = cat.plans[2].fixed_peak()["cpu"];
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        if warm {
            let mut prior = job("warm", "large", 0);
            prior.devices = vec!["cpu".into()];
            d.add(prior).unwrap();
            let first = step(&mut d, "warm");
            done(&mut d, &first, true);
        }
        let mut background = job("background", "large", 0);
        background.devices = vec!["gpu".into()];
        d.add(background).unwrap();
        let active = step(&mut d, "background");
        d.observe_headroom(std::time::Instant::now(), [("cpu".into(), peak - 1)].into());
        d.add(job("foreground", "large", 4)).unwrap();
        assert_eq!(d.should_yield_to(active.plan(), "foreground"), !warm);
        if !warm {
            assert!(d.next_action().is_none());
            d.observe_headroom(std::time::Instant::now(), [("cpu".into(), peak)].into());
            assert!(!d.should_yield_to(active.plan(), "foreground"));
        }
        assert_eq!(step(&mut d, "foreground").plan(), 2);
    }
}

#[test]
fn an_idle_elastic_replica_needs_room_for_the_next_request_to_suppress_a_yield() {
    for warm in [false, true] {
        let mut cat = catalog();
        let replica = &mut cat.plans[2];
        replica.model = "large".into();
        replica.load_work_mib.insert("cpu".into(), 18);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        if warm {
            let mut prior = job("warm", "large", 0);
            prior.devices = vec!["cpu".into()];
            d.add(prior).unwrap();
            let first = step(&mut d, "warm");
            done(&mut d, &first, true);
        }
        let mut background = job("background", "large", 0);
        background.devices = vec!["gpu".into()];
        d.add(background).unwrap();
        let active = step(&mut d, "background");
        d.add(job("foreground", "large", 4)).unwrap();
        // Cold needs 50 resident + 18 startup + 5 session. Warm needs 5 work + 5 session.
        let need = if warm { 10 } else { 73 };
        d.observe_headroom(std::time::Instant::now(), [("cpu".into(), need - 1)].into());
        assert!(d.should_yield_to(active.plan(), "foreground"));
        assert!(d.next_action().is_none());
        d.observe_headroom(std::time::Instant::now(), [("cpu".into(), need)].into());
        assert!(!d.should_yield_to(active.plan(), "foreground"));
        assert_eq!(step(&mut d, "foreground").plan(), 2);
    }
}

#[test]
fn cold_replica_requires_room_outside_lifetime_grants_to_suppress_yield() {
    for (capacity, stop_holder) in [(109, false), (109, true), (110, false)] {
        let mut cat = catalog();
        cat.devices.insert("cpu".into(), capacity);
        cat.plans[2].model = "large".into();
        // CPU and NPU have independent compute queues but consume the same physical RAM.
        for (queue, domain) in [("gpu", "gpu"), ("cpu", "cpu"), ("npu", "cpu")] {
            cat.compute_devices.insert(
                queue.into(),
                serde_json::from_value(json!({
                    "ready":true, "memory_domains":[domain], "provider":"test"
                }))
                .unwrap(),
            );
        }
        let mut holder = plan("holder", "cpu", 40);
        holder["compute"] = json!(["npu"]);
        cat.plans.push(serde_json::from_value(holder).unwrap());
        for p in &mut cat.plans[2..] {
            p.fixed_memory = Some(contracts::FixedMemory {
                outside_pool_mib: 0,
            });
            p.max_sessions = std::num::NonZeroUsize::new(1);
        }
        assert_eq!(cat.plans[3].fixed_peak()["cpu"], 50);
        assert_eq!(cat.plans[2].fixed_peak()["cpu"], 60);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("warm", "holder", 0)).unwrap();
        let warm = step(&mut d, "warm");
        done(&mut d, &warm, true);

        let mut background = job("background", "large", 0);
        background.devices = vec!["gpu".into()];
        d.add(background).unwrap();
        let active = step(&mut d, "background");
        d.add(job("foreground", "large", 4)).unwrap();
        assert!(d.fixed_capacity_denials().is_empty());
        let blocked = capacity < 110;
        assert_eq!(d.should_yield_to(active.plan(), "foreground"), blocked);
        if stop_holder {
            d.stop_model("holder").unwrap();
            let unload = d.next_action().unwrap();
            assert!(matches!(unload, Action::Unload { plan: 3 }));
            assert!(d.should_yield_to(active.plan(), "foreground"));
            done(&mut d, &unload, true);
            assert!(!d.should_yield_to(active.plan(), "foreground"));
        } else if blocked {
            assert!(d.next_action().is_none());
            done(&mut d, &active, false);
        }
        let expected_route = if blocked && !stop_holder { 0 } else { 2 };
        assert_eq!(step(&mut d, "foreground").plan(), expected_route);
    }
}

#[test]
fn cancelling_a_running_turn_notifies_its_owner_once_without_releasing_the_session() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    d.add(job("active", "large", 0)).unwrap();
    let active = step(&mut d, "active");
    d.add(job("queued", "large", 0)).unwrap();
    let mut notices = Vec::new();
    assert!(d.cancel_with_yield("queued", |i| notices.push(i)).unwrap());
    assert!(notices.is_empty());
    for _ in 0..2 {
        assert!(!d.cancel_with_yield("active", |i| notices.push(i)).unwrap());
    }
    assert_eq!(notices, [active.plan()]);
    assert!(d.next_action().is_none());
    done(&mut d, &active, false);
    let cleanup = d.next_action().unwrap();
    assert!(matches!(&cleanup, Action::Cancel { id, .. } if id == "active"));
    done(&mut d, &cleanup, true);
    assert!(d.idle());
}

#[test]
fn a_pinned_request_still_checks_the_current_plan_and_its_task() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    d.catalog.plans.swap(0, 2);
    let mut request = job("one", "large", 0);
    request.plan = Some("large".into());
    request.task = "unsupported".into();
    assert!(d.add(request.clone()).is_err());
    d.catalog.plans[2].id = "replacement".into();
    request.task = "test".into();
    assert!(d.add(request.clone()).is_err());
    request.plan = Some("replacement".into());
    assert_eq!(d.plan_position("replacement"), Some(2));
    d.add(request).unwrap();
    let action = d.next_action().unwrap();
    assert_eq!(action.plan(), 2);
}

#[test]
fn yielding_a_fixed_owner_cannot_supply_missing_headroom_for_a_cold_plan() {
    for (queue, domain) in [("gpu", "gpu"), ("npu", "cpu")] {
        let mut cat = catalog();
        cat.devices.insert(domain.into(), 200);
        cat.compute_devices.insert(
            queue.into(),
            serde_json::from_value(
                json!({"ready":true, "memory_domains":[domain], "provider":"test"}),
            )
            .unwrap(),
        );
        cat.plans = [("large", 80), ("other", 70)]
            .map(|(id, mib)| {
                let mut p = plan(id, domain, mib);
                p["compute"] = json!([queue]);
                p["max_sessions"] = json!(1);
                p["fixed_memory"] = json!({"outside_pool_mib":0});
                serde_json::from_value(p).unwrap()
            })
            .into();
        let peak = cat.plans[1].fixed_peak()[domain];
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("warm", "large", 0)).unwrap();
        let warm = step(&mut d, "warm");
        done(&mut d, &warm, true);
        d.add(job("background", "large", 0)).unwrap();
        let active = step(&mut d, "background");
        d.observe_headroom(
            std::time::Instant::now(),
            [(domain.into(), peak - 1)].into(),
        );
        d.add(job("foreground", "other", 5)).unwrap();
        assert!(!d.should_yield_to(active.plan(), "foreground"));
        d.observe_headroom(std::time::Instant::now(), [(domain.into(), peak)].into());
        assert!(d.should_yield_to(active.plan(), "foreground"));
        done(&mut d, &active, false);
        assert_eq!(step(&mut d, "foreground").plan(), 1);
    }
}

#[test]
fn an_elastic_owner_can_still_return_workspace_at_a_cold_fixed_handoff() {
    let mut cat = catalog();
    cat.devices.insert("gpu".into(), 200);
    cat.plans[1].fixed_memory = Some(contracts::FixedMemory {
        outside_pool_mib: 0,
    });
    cat.plans[1].max_sessions = std::num::NonZeroUsize::new(1);
    let peak = cat.plans[1].fixed_peak()["gpu"];
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("background", "large", 0)).unwrap();
    let active = step(&mut d, "background");
    d.observe_headroom(std::time::Instant::now(), [("gpu".into(), peak - 1)].into());
    d.add(job("foreground", "other", 5)).unwrap();
    assert!(d.should_yield_to(active.plan(), "foreground"));
}

#[test]
fn traced_requests_locate_acceptance_on_the_dispatch_clock() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    for traced in [true, false] {
        let mut request = job("one", "small", 0);
        request.trace = traced;
        d.add(request).unwrap();
        let action = step(&mut d, "one");
        let progress = serde_json::from_value(json!({"phase":"forward","output":true})).unwrap();
        let (_, reply) = d.complete(&action, progress, 1.).unwrap();
        if traced {
            let accepted = reply["request_accepted_us"].as_u64().unwrap();
            assert!(accepted <= reply["trace"][0]["dispatch_us"].as_u64().unwrap());
        } else {
            assert!(reply.get("request_accepted_us").is_none());
        }
    }
}

#[path = "admission/measured_order.rs"]
mod measured_order;
#[path = "admission/slot_cost.rs"]
mod slot_cost;

#[test]
fn expiry_wake_follows_live_deadlines_across_removal_and_id_reuse() {
    use std::time::Duration;
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    let timed = |id, ms| {
        let mut request = job(id, "large", 0);
        request.deadline_ms = Some(ms);
        request
    };
    d.add(timed("first", 30_000)).unwrap();
    d.add(timed("next", 60_000)).unwrap();
    assert!(d.cancel("first").unwrap());
    d.add(timed("first", 120_000)).unwrap();
    let wait = d.next_deadline_in().unwrap();
    assert!(wait > Duration::from_secs(50) && wait <= Duration::from_secs(60));
    assert!(d.expire_replies().is_empty());
    assert!(d.next_deadline_in().unwrap() <= wait);
    d.add(timed("due", 0)).unwrap();
    let expired = d.expire_replies();
    assert_eq!(expired.len(), 1);
    assert_eq!(expired[0].0, "due");
    assert!(d.cancel("next").unwrap() && d.cancel("first").unwrap());
    d.add(job("first", "small", 0)).unwrap();
    assert_eq!(d.next_deadline_in(), None);
    assert!(d.expire_replies().is_empty());
    assert_eq!(d.next_deadline_in(), None);
}

#[test]
fn cancelling_the_inflight_wake_owner_keeps_the_next_request_timer() {
    use std::time::Duration;
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    let mut first = job("running", "large", 0);
    first.deadline_ms = Some(60_000);
    d.add(first).unwrap();
    let _running = step(&mut d, "running");
    let mut next = job("queued", "other", 0);
    next.deadline_ms = Some(120_000);
    d.add(next).unwrap();
    assert!(!d.cancel("running").unwrap());
    assert!(d.expire_replies().is_empty());
    let left = d.next_deadline_in().unwrap();
    assert!(left > Duration::from_secs(110) && left <= Duration::from_secs(120));
    assert!(d.cancel("queued").unwrap());
    assert!(d.next_deadline_in().is_none());
}

#[test]
fn prewarm_rechecks_a_sample_taken_during_peer_activation() {
    for (free, admitted) in [(40, true), (35, false)] {
        let mut cat = catalog();
        cat.plans[0].resident_mib.insert("gpu".into(), 60);
        cat.plans[1].resident_mib.insert("gpu".into(), 31);
        cat.live_probe = true;
        cat.prewarm = vec!["large".into(), "other".into()];
        cat.memory_probes = Some(
            serde_json::from_value(json!({
                "driver":{"domains":["gpu"], "command":{"program":"sample"}}
            }))
            .unwrap(),
        );
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.begin_memory_probes().unwrap();
        let sample = |d: &mut Dispatcher, n| {
            d.observe_provider(
                "driver",
                std::time::Instant::now(),
                Ok([("gpu".into(), n)].into()),
            );
        };
        sample(&mut d, 100);
        assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 0 })));
        // Driver already sees the 60 MiB allocation before the worker acknowledges it.
        sample(&mut d, 40);
        d.ready(0, json!({}));
        d.take_memory_refreshes();
        assert!(d.next_action().is_none());
        assert!(d.take_memory_refreshes().contains_key("gpu"));
        assert!(d.next_action().is_none());
        assert!(d.take_memory_refreshes().is_empty());
        sample(&mut d, free);
        assert_eq!(
            matches!(d.next_action(), Some(Action::Prewarm { plan: 1 })),
            admitted
        );
        if !admitted {
            assert_eq!(
                d.instances()["instances"]["other"]["lifecycle"]["prewarm"]["status"],
                "skipped_capacity"
            );
        }
    }
}

#[test]
fn opt_in_retirement_waits_for_session_and_unload_receipt() {
    let mut cat = catalog();
    cat.evict_idle_fixed = true;
    for p in &mut cat.plans[..2] {
        p.max_sessions = std::num::NonZeroUsize::new(1);
        p.fixed_memory = Some(contracts::FixedMemory {
            outside_pool_mib: 0,
        });
    }
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("running", "large", 0)).unwrap();
    let active = step(&mut d, "running");
    d.add(job("cold", "other", 4)).unwrap();
    assert!(d.fixed_capacity_denials().is_empty());
    assert!(d.next_action().is_none());
    done(&mut d, &active, false);
    let resume = step(&mut d, "running");
    assert!(matches!(resume, Action::Step { cold: false, .. }));
    done(&mut d, &resume, true);
    let unload = d.next_action().unwrap();
    assert!(matches!(unload, Action::Unload { plan: 0 }));
    assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 90);
    assert!(d.fixed_capacity_denials().is_empty());
    assert!(d.next_action().is_none());
    done(&mut d, &unload, true);
    assert_eq!(d.resources()["domains"]["gpu"]["reserved_mib"], 0);
    let cold = step(&mut d, "cold");
    assert!(matches!(cold, Action::Step { cold: true, .. }));
    done(&mut d, &cold, true);
}

#[test]
fn one_sufficient_fixed_retirement_preserves_the_smaller_idle_peer() {
    let mut cat = catalog();
    cat.evict_idle_fixed = true;
    cat.plans = [
        plan("small", "gpu", 10),
        plan("large", "gpu", 65),
        plan("cold", "gpu", 65),
    ]
    .into_iter()
    .map(|p| serde_json::from_value(p).unwrap())
    .collect();
    for p in &mut cat.plans {
        p.max_sessions = std::num::NonZeroUsize::new(1);
        p.fixed_memory = Some(contracts::FixedMemory {
            outside_pool_mib: 0,
        });
    }
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    for name in ["small", "large"] {
        d.add(job(name, name, 0)).unwrap();
        let action = step(&mut d, name);
        done(&mut d, &action, true);
    }
    d.add(job("third", "cold", 0)).unwrap();
    let retire = d.next_action().unwrap();
    assert!(matches!(retire, Action::Unload { plan: 1 }));
    done(&mut d, &retire, true);
    let run = step(&mut d, "third");
    done(&mut d, &run, true);
    assert_eq!(d.instances()["instances"]["small"]["state"], "ready");
}

#[test]
fn complementary_fixed_retirements_keep_the_balanced_peer_warm() {
    // 40 + 40 is the largest individual contribution. Retiring it
    // leaves two gaps that no single remaining owner can fill.
    let mut cat = catalog();
    cat.evict_idle_fixed = true;
    cat.devices = [("gpu".into(), 110), ("cpu".into(), 110)].into();
    cat.plans = [
        ("balanced", 40, 40),
        ("device", 60, 10),
        ("host", 10, 60),
        ("incoming", 70, 70),
    ]
    .into_iter()
    .map(|(name, gpu, cpu)| {
        serde_json::from_value(json!({
            "id": name, "model": name, "tasks":["test"], "plugin":"p",
            "compute":["gpu"], "resident_mib":{"gpu":gpu,"cpu":cpu},
            "work_mib":{}, "session_mib":{}, "max_sessions":1,
            "fixed_memory":{"outside_pool_mib":0}
        }))
        .unwrap()
    })
    .collect();
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    for name in ["balanced", "device", "host"] {
        d.add(job(name, name, 0)).unwrap();
        let start = step(&mut d, name);
        done(&mut d, &start, true);
    }
    d.add(job("cold", "incoming", 1)).unwrap();
    for (plan, gpu, cpu) in [(1, 110, 110), (2, 50, 100)] {
        let retire = d.next_action().unwrap();
        assert!(
            matches!(retire, Action::Unload { plan: i } if i == plan),
            "{retire:?}"
        );
        let domains = &d.resources()["domains"];
        assert_eq!(domains["gpu"]["reserved_mib"], gpu);
        assert_eq!(domains["cpu"]["reserved_mib"], cpu);
        assert!(d.next_action().is_none());
        done(&mut d, &retire, true);
    }
    let incoming = step(&mut d, "cold");
    done(&mut d, &incoming, true);
    d.add(job("again", "balanced", 0)).unwrap();
    let again = step(&mut d, "again");
    assert!(matches!(again, Action::Step { cold: false, .. }));
    done(&mut d, &again, true);
}

#[test]
fn multi_donor_retirement_keeps_a_small_peer_when_two_large_donors_suffice() {
    let mut cat = catalog();
    cat.evict_idle_fixed = true;
    cat.live_probe = true;
    cat.memory_probes = Some(
        serde_json::from_value(json!({
            "driver":{"domains":["gpu"],"command":{"program":"sample"}}
        }))
        .unwrap(),
    );
    cat.plans = [
        plan("small", "gpu", 5),
        plan("large", "gpu", 40),
        plan("mid", "gpu", 20),
        plan("cold", "gpu", 70),
    ]
    .into_iter()
    .map(|p| serde_json::from_value(p).unwrap())
    .collect();
    for p in &mut cat.plans {
        p.max_sessions = std::num::NonZeroUsize::new(1);
        p.fixed_memory = Some(contracts::FixedMemory {
            outside_pool_mib: 0,
        });
    }
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.begin_memory_probes().unwrap();
    let sample = |d: &mut Dispatcher, n| {
        d.observe_provider(
            "driver",
            std::time::Instant::now(),
            Ok([("gpu".into(), n)].into()),
        );
    };
    sample(&mut d, 100);
    for name in ["small", "large", "mid"] {
        d.add(job(name, name, 0)).unwrap();
        let action = step(&mut d, name);
        done(&mut d, &action, true);
    }
    sample(&mut d, 5);
    d.add(job("fourth", "cold", 0)).unwrap();
    for (expected, free) in [(1, 55), (2, 85)] {
        let retire = d.next_action().unwrap();
        assert!(matches!(retire, Action::Unload { plan } if plan == expected));
        done(&mut d, &retire, true);
        // Even when a logical deficit remains, re-evaluate its physical size
        // after the previous retirement reaches a driver sample.
        d.take_memory_refreshes();
        assert!(d.next_action().is_none());
        assert!(d.take_memory_refreshes().contains_key("gpu"));
        sample(&mut d, free);
    }
    let run = step(&mut d, "fourth");
    done(&mut d, &run, true);
    assert_eq!(d.instances()["instances"]["small"]["state"], "ready");
}

#[test]
fn retirement_covers_physical_shortfall_including_unbacked_fixed_grants() {
    let mut cat = catalog();
    cat.evict_idle_fixed = true;
    cat.live_probe = true;
    cat.memory_probes = Some(
        serde_json::from_value(json!({
            "driver":{"domains":["gpu"],"command":{"program":"sample"}}
        }))
        .unwrap(),
    );
    cat.plans = [
        plan("small", "gpu", 5),
        plan("large", "gpu", 50),
        plan("cold", "gpu", 25),
    ]
    .into_iter()
    .map(|p| serde_json::from_value(p).unwrap())
    .collect();
    for p in &mut cat.plans {
        p.max_sessions = std::num::NonZeroUsize::new(1);
        p.fixed_memory = Some(contracts::FixedMemory {
            outside_pool_mib: 0,
        });
    }
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.begin_memory_probes().unwrap();
    let sample = |d: &mut Dispatcher, n| {
        d.observe_provider(
            "driver",
            std::time::Instant::now(),
            Ok([("gpu".into(), n)].into()),
        );
    };
    sample(&mut d, 100);
    for (i, name) in ["small", "large"].into_iter().enumerate() {
        d.add(job(name, name, 0)).unwrap();
        let run = step(&mut d, name);
        d.loaded(i, 1., json!({"fixed_memory":{"unbacked_mib":{"gpu":4}}}));
        done(&mut d, &run, true);
    }
    // Logical shortage is 10 MiB. With 24 free and 8 outstanding, the
    // 35 MiB request needs 19 MiB. Evicting the 15 MiB peer cannot suffice.
    sample(&mut d, 24);
    d.add(job("fresh", "cold", 1)).unwrap();
    let unload = d.next_action().unwrap();
    assert!(matches!(unload, Action::Unload { plan: 1 }));
    done(&mut d, &unload, true);
    sample(&mut d, 80);
    let run = step(&mut d, "fresh");
    done(&mut d, &run, true);
    assert_eq!(d.instances()["instances"]["small"]["state"], "ready");
}

#[test]
fn initial_steps_respect_session_slots_then_require_matching_offers() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.open_batch.insert("test".into());
    p.step_batch.insert("test".into(), 4);
    p.max_sessions = std::num::NonZeroUsize::new(2);
    let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
    for id in ["a", "b", "c"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    let first = step(&mut d, "a");
    let open = d.coalesce(first);
    assert!(matches!(&open, Action::Batch{resume:false, jobs,..} if jobs.len()==2));
    let next = |key| Ok(serde_json::from_value(json!({"phase":"start","batch_key":key})).unwrap());
    assert!(d
        .finish_batch(&open, vec![next("x"), next("y")], 3.)
        .is_empty());
    let next = d.next_action().unwrap();
    assert!(matches!(d.coalesce(next), Action::Step { start: None, .. }));
}

#[test]
fn opening_sessions_share_one_slice_but_terminal_batches_have_none() {
    for cooperative in [false, true] {
        let mut cat = catalog();
        cat.step_slice_ms = std::num::NonZeroU64::new(7);
        let p = &mut cat.plans[0];
        if cooperative {
            p.open_batch.insert("test".into());
            p.step_batch.insert("test".into(), 2);
        } else {
            p.batch.insert("test".into(), 2);
        }
        let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
        for id in ["a", "b"] {
            d.add(job(id, "large", 0)).unwrap();
        }
        let first = step(&mut d, "a");
        let batch = d.coalesce(first);
        assert!(matches!(&batch, Action::Batch { resume: false, .. }));
        assert_eq!(
            d.step_budget(&batch).map(|b| b.remaining_ms()),
            cooperative.then_some(7.)
        );
    }
}

#[test]
fn initial_steps_require_a_distinct_step_contract() {
    let mut cat = catalog();
    cat.plans[0].open_batch.insert("test".into());
    assert!(cat.plans[0].validate_stage_placement(&cat).is_err());
    cat.plans[0].step_batch.insert("test".into(), 2);
    cat.plans[0].batch.insert("test".into(), 2);
    assert!(cat.plans[0].validate_stage_placement(&cat).is_err());
}

#[test]
fn mixed_workload_does_not_price_the_next_uniform_batch() {
    let mut cat = catalog();
    cat.batch_slice_ms = std::num::NonZeroU64::new(35);
    cat.plans[0].step_batch.insert("test".into(), 2);
    cat.plans[0].step_ms = 5;
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let ready = |phase: &str, units: u64| -> Progress {
        serde_json::from_value(
            json!({"phase":"advance","batch_key":"shared","next_phase":phase,
            "telemetry":{"next_batch_work":{"units":units,"limit":1024}}}),
        )
        .unwrap()
    };
    for id in ["a", "b"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    for (id, phase, units) in [("a", "decode", 1), ("b", "prefill", 256)] {
        let action = step(&mut d, id);
        d.complete(&action, ready(phase, units), 1.);
    }
    let action = d.next_action().unwrap();
    let mixed = d.coalesce(action);
    assert!(matches!(&mixed,Action::Batch{jobs,..} if jobs.len()==2));
    d.finish_batch(
        &mixed,
        vec![Ok(ready("decode", 1)), Ok(ready("decode", 1))],
        60.,
    );
    let action = d.next_action().unwrap();
    let uniform = d.coalesce(action);
    assert!(matches!(&uniform,Action::Batch{jobs,..} if jobs.len()==2));
    d.finish_batch(
        &uniform,
        vec![Ok(ready("prefill", 256)), Ok(ready("decode", 1))],
        4.,
    );
    // The same mixed workload in the opposite order still exceeds the slice.
    let action = d.next_action().unwrap();
    assert!(matches!(d.coalesce(action), Action::Step { .. }));
}

#[test]
fn output_updates_keep_the_slot_and_stop_at_cancellation_or_completion() {
    let update = || -> Progress {
        serde_json::from_value(json!({"phase":"render","delta":{"tile":7}})).unwrap()
    };
    for cancel in [false, true] {
        let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
        d.add(job("a", "large", 0)).unwrap();
        let first = step(&mut d, "a");
        let (id, frame) = d.complete(&first, update(), 1.).unwrap();
        assert_eq!(id, "a");
        assert_eq!(frame, json!({"delta":{"tile":7}}));
        assert!(!d.idle());
        let second = step(&mut d, "a");
        if cancel {
            assert!(!d.cancel("a").unwrap());
            assert!(d.complete(&second, update(), 1.).is_none());
            let stop = d.next_action().unwrap();
            assert!(matches!(stop, Action::Cancel { .. }));
            let (_, reply) = d.complete(&stop, update(), 1.).unwrap();
            assert_eq!(reply["error_kind"], "cancelled");
            assert!(reply.get("delta").is_none());
        } else {
            let mut last = update();
            last.output = Some(json!("done"));
            let (_, reply) = d.complete(&second, last, 1.).unwrap();
            assert_eq!(reply["ok"], "done");
            assert!(reply.get("delta").is_none());
        }
        assert!(d.idle());
    }
}

#[test]
fn opening_width_does_not_limit_compatible_resumes() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.resident_mib.insert("gpu".into(), 65);
    p.open_batch.insert("test".into());
    p.step_batch.insert("test".into(), 4);
    p.max_sessions = std::num::NonZeroUsize::new(4);
    assert_eq!(p.initial_batch_limit("test"), 4);
    p.open_batch_limit.insert("test".into(), 2);
    let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
    for id in ["a", "b", "c", "d"] {
        d.add(job(id, "large", 0)).unwrap();
    }
    for id in ["a", "c"] {
        let first = step(&mut d, id);
        let open = d.coalesce(first);
        assert!(matches!(&open, Action::Batch{resume:false, jobs,..} if jobs.len()==2));
        let next = || {
            Ok(serde_json::from_value(json!({"phase":"start","batch_key":"x","delta":1})).unwrap())
        };
        let rows = d.finish_batch(&open, vec![next(), next()], 3.);
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|(_, v)| v["delta"] == 1));
    }
    let resume = d.next_action().unwrap();
    assert!(matches!(d.coalesce(resume), Action::Batch{resume:true,jobs,..} if jobs.len()==4));
}

#[test]
fn opening_width_is_bounded_by_the_declared_step_contract() {
    let mut cat = catalog();
    cat.plans[0].step_batch.insert("test".into(), 4);
    cat.plans[0].open_batch_limit.insert("test".into(), 2);
    assert!(cat.plans[0].validate_stage_placement(&cat).is_err());
    cat.plans[0].open_batch.insert("test".into());
    for width in [0, 1, 2, 4, 5] {
        cat.plans[0].open_batch_limit.insert("test".into(), width);
        assert_eq!(
            cat.plans[0].validate_stage_placement(&cat).is_ok(),
            (1..=4).contains(&width)
        );
    }
}

#[test]
fn opening_expansion_checks_the_entire_ordered_group() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.resident_mib.insert("gpu".into(), 65);
    p.open_batch.insert("test".into());
    p.step_batch.insert("test".into(), 4);
    p.max_sessions = std::num::NonZeroUsize::new(4);
    p.open_batch_limit.insert("test".into(), 2);
    p.open_batch_expand.insert(
        "test".into(),
        contracts::OpeningRange {
            pointer: "/data/ids".into(),
            min_items: 2,
            max_items: 3,
        },
    );
    for (lengths, expected) in [
        ([2, 3, 2, 3], 4),
        ([1, 3, 2, 3], 2),
        ([2, 4, 2, 3], 2),
        ([2, 3, 4, 2], 2),
        ([2, 3, 2, 0], 2),
    ] {
        let mut d = Dispatcher::new(cat.clone(), Box::new(RoundRobin)).unwrap();
        for (id, n) in ["a", "b", "c", "d"].into_iter().zip(lengths) {
            let mut r = job(id, "large", 0);
            if n > 0 {
                r.input = json!({"data":{"ids":vec![1;n]}});
            }
            d.add(r).unwrap();
        }
        let first = step(&mut d, "a");
        assert!(
            matches!(d.coalesce(first), Action::Batch{resume:false,jobs,..} if jobs.len()==expected)
        );
    }
    for (path, lo, hi) in [("missing-slash", 1, 2), ("/x", 3, 2)] {
        let rule = cat.plans[0].open_batch_expand.get_mut("test").unwrap();
        rule.pointer = path.into();
        rule.min_items = lo;
        rule.max_items = hi;
        assert!(cat.plans[0].validate_stage_placement(&cat).is_err());
    }
}

#[test]
fn opening_work_limits_ticket_prefix_for_terminal_and_step_batches() {
    for terminal in [false, true] {
        for (padded, lengths, expected) in [
            (false, [2, 4, 1, 1], 2),
            (true, [2, 4, 1, 1], 1), // cannot skip row two
            (true, [2, 1, 2, 1], 3),
            (true, [2, 1, 0, 1], 2),
            (false, [9, 1, 1, 1], 1),
            (false, [0, 1, 1, 1], 1),
            (false, [1, 1, 1, 1], 4),
        ] {
            let mut cat = catalog();
            let p = &mut cat.plans[0];
            p.resident_mib.insert("gpu".into(), 65);
            p.max_sessions = std::num::NonZeroUsize::new(4);
            if terminal {
                p.batch.insert("test".into(), 4);
            } else {
                p.open_batch.insert("test".into());
                p.step_batch.insert("test".into(), 4);
                p.open_batch_limit.insert("test".into(), 2);
                p.open_batch_expand.insert(
                    "test".into(),
                    contracts::OpeningRange {
                        pointer: "/data".into(),
                        min_items: 1,
                        max_items: 4,
                    },
                );
            }
            p.open_batch_work = serde_json::from_value(json!({
                "test":{"pointer":"/data","limit":6,"padded":padded}
            }))
            .unwrap();
            let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
            for (id, n) in ["a", "b", "c", "d"].into_iter().zip(lengths) {
                let mut r = job(id, "large", 0);
                if n != 0 {
                    r.input = json!({"data":vec![1;n]});
                }
                d.add(r).unwrap();
            }
            let first = step(&mut d, "a");
            match d.coalesce(first) {
                Action::Step { .. } => assert_eq!(expected, 1),
                Action::Batch {
                    resume: false,
                    jobs,
                    ..
                } => assert_eq!(jobs.len(), expected),
                _ => panic!("unexpected opening"),
            }
        }
    }
}

#[test]
fn opening_work_requires_a_batchable_task_and_valid_selector() {
    let mut cat = catalog();
    cat.plans[0].open_batch_work = serde_json::from_value(json!({
        "test":{"pointer":"/items","limit":8,"padded":true}
    }))
    .unwrap();
    assert!(cat.plans[0].validate_stage_placement(&cat).is_err());
    cat.plans[0].batch.insert("test".into(), 2);
    assert!(cat.plans[0].validate_stage_placement(&cat).is_ok());
    cat.plans[0].open_batch_work.get_mut("test").unwrap().pack = true;
    assert!(cat.plans[0].validate_stage_placement(&cat).is_err());
    cat.plans[0].open_batch_work.get_mut("test").unwrap().pack = false;
    cat.plans[0]
        .open_batch_work
        .get_mut("test")
        .unwrap()
        .pointer = "invalid".into();
    assert!(cat.plans[0].validate_stage_placement(&cat).is_err());
    for value in [
        json!({"pointer":"","limit":0,"padded":true}),
        json!({"pointer":"","limit":8}),
        json!({"pointer":"","limit":8,"padded":true,"typo":1}),
    ] {
        assert!(serde_json::from_value::<contracts::OpeningWork>(value).is_err());
    }
}

#[test]
fn opening_length_changes_the_selected_warm_plan_without_a_model_hint() {
    let mut cat = catalog();
    cat.plans = ["a", "b"]
        .into_iter()
        .enumerate()
        .map(|(i, id)| {
            let mut raw = plan(id, "gpu", 10);
            raw["model"] = json!("shared");
            raw["step_ms"] = json!(30 + i);
            raw["batch"] = json!({"test":2});
            raw["open_batch_work"] =
                json!({"test":{"pointer":"/frames","limit":1024,"padded":false}});
            serde_json::from_value(raw).unwrap()
        })
        .collect();
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    let submit = |d: &mut Dispatcher, id: &str, n: usize, pin: Option<&str>| {
        let mut r = job(id, "shared", 0);
        r.input = json!({"frames":vec![0;n]});
        r.plan = pin.map(str::to_owned);
        d.add(r).unwrap();
        step(d, id)
    };
    for (plan, short, long) in [("a", 2., 24.), ("b", 6., 9.)] {
        let cold = submit(&mut d, &format!("{plan}-load"), 8, Some(plan));
        done(&mut d, &cold, true);
        for (n, cost) in [(8, short), (128, long)] {
            let a = submit(&mut d, &format!("{plan}-{n}"), n, Some(plan));
            d.complete(
                &a,
                serde_json::from_value(json!({"phase":"done","output":1})).unwrap(),
                cost,
            );
        }
    }
    for (n, expected, cost) in [(10, 0, 2.), (130, 1, 9.), (32, 0, 30.)] {
        let a = submit(&mut d, &format!("select-{n}"), n, None);
        assert_eq!(a.plan(), expected);
        let a = d.coalesce(a);
        let (_, reply) = d
            .complete(
                &a,
                serde_json::from_value(json!({"phase":"done","output":1})).unwrap(),
                cost,
            )
            .unwrap();
        assert_eq!(reply["trace"][0]["estimated_step_ms"], cost);
    }
}

#[test]
fn opening_timing_limits_only_matching_shapes_and_respects_padding() {
    for padded in [true, false] {
        let mut cat = catalog();
        let p = &mut cat.plans[0];
        p.batch.insert("test".into(), 2);
        p.step_ms = 2;
        p.open_batch_work =
            serde_json::from_value(json!({"test":{"pointer":"","limit":64,"padded":padded}}))
                .unwrap();
        cat.batch_slice_ms = std::num::NonZeroU64::new(20);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("load", "large", 0)).unwrap();
        let cold = step(&mut d, "load");
        done(&mut d, &cold, true);
        let mut pair = |index, lengths: [usize; 2]| {
            for (j, n) in lengths.into_iter().enumerate() {
                let mut r = job(&format!("row-{index}-{j}"), "large", 0);
                r.input = json!(vec![0; n]);
                d.add(r).unwrap();
            }
            let a = d.next_action().unwrap();
            let a = d.coalesce(a);
            if let Action::Batch { jobs, .. } = &a {
                assert_eq!(jobs.len(), 2);
                let results = (0..2)
                    .map(
                        |_| Ok(serde_json::from_value(json!({"phase":"done","output":1})).unwrap()),
                    )
                    .collect();
                d.finish_batch(&a, results, 35.);
                2
            } else {
                done(&mut d, &a, true);
                let second = d.next_action().unwrap();
                done(&mut d, &second, true);
                1
            }
        };
        assert_eq!(pair(0, [2, 16]), 2);
        assert_eq!(pair(1, [16, 2]), 1);
        assert_eq!(pair(2, [3, 3]), 2);
        assert_eq!(pair(3, [16, 16]), if padded { 1 } else { 2 });
    }
}

#[test]
fn resumed_time_rejection_leaves_room_for_later_peers() {
    for padded in [false, true] {
        let mut cat = catalog();
        cat.batch_slice_ms = std::num::NonZeroU64::new(35);
        let p = &mut cat.plans[0];
        p.resident_mib.insert("gpu".into(), 20);
        p.step_batch.insert("test".into(), 4);
        p.step_ms = 5;
        p.max_sessions = std::num::NonZeroUsize::new(4);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let ready = |units: u64| -> Progress {
            let key = if padded { "padded_limit" } else { "limit" };
            let cap = if padded { 16 } else { 9 };
            serde_json::from_value(json!({
                "phase":"advance","batch_key":"shared",
                "next_phase":if units == 1 { "decode" } else { "prefill" },
                "telemetry":{"next_batch_work":{"units":units,(key):cap}}
            }))
            .unwrap()
        };
        for id in ["a", "b", "c", "d"] {
            d.add(job(id, "large", 0)).unwrap();
        }
        for (id, units) in [("a", 1), ("b", 8), ("c", 1), ("d", 8)] {
            let open = step(&mut d, id);
            d.complete(&open, ready(units), 1.);
        }
        let first = step(&mut d, "a");
        let mixed = d.coalesce(first);
        assert!(matches!(&mixed, Action::Batch{jobs,..} if jobs[1].id=="b"));
        d.finish_batch(&mixed, vec![Ok(ready(1)), Ok(ready(8))], 60.);
        // C+D exceeds the slice. A fits both the work limit and the slice.
        let first = step(&mut d, "c");
        let short = d.coalesce(first);
        assert!(matches!(&short, Action::Batch{jobs,..} if jobs.len()==2 && jobs[1].id=="a"));
        d.finish_batch(&short, vec![Ok(ready(1)), Ok(ready(1))], 4.);
        // The skipped row retains its place and may lead the next batch.
        let first = step(&mut d, "d");
        let next = d.coalesce(first);
        if padded {
            assert!(matches!(next, Action::Batch{jobs,..} if jobs[1].id=="b"));
        } else {
            // Packed cost 8+8 exceeds 9. The short peers still exceed the mixed slice.
            assert!(matches!(next, Action::Step { .. }));
        }
    }
}

#[test]
fn resumed_forecast_prices_only_the_mixed_rows_inside_the_workspace_grant() {
    for timed in [false, true] {
        let mut cat = catalog();
        let p = &mut cat.plans[0];
        p.resident_mib.insert("gpu".into(), 64);
        p.step_batch.insert("test".into(), 4);
        p.max_sessions = std::num::NonZeroUsize::new(4);
        p.step_ms = 3;
        p.work_mib.insert("gpu".into(), 20);
        p.batch_work_mib =
            serde_json::from_value(json!([{"gpu":5},{"gpu":12},{"gpu":12}])).unwrap();
        if timed {
            cat.batch_slice_ms = std::num::NonZeroU64::new(100);
        }
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let ready = |units| -> Progress {
            serde_json::from_value(
                json!({"phase":"loop","next_phase":"advance","batch_key":"shared",
                "telemetry":{"next_batch_work":{"units":units,"limit":128}}}),
            )
            .unwrap()
        };
        for id in ["a", "b", "c", "d"] {
            d.add(job(id, "large", 0)).unwrap();
        }
        for (id, n) in [("a", 1), ("b", 2), ("c", 8), ("d", 8)] {
            let a = step(&mut d, id);
            d.complete(&a, ready(n), 1.);
        }
        // Four live sessions leave 16 MiB. Only three rows can run at once.
        let first = step(&mut d, "a");
        let batch = d.coalesce(first);
        assert!(matches!(&batch,Action::Batch{jobs,..} if jobs.len()==3));
        d.finish_batch(&batch, vec![Ok(ready(1)), Ok(ready(2)), Ok(ready(8))], 7.);
        let next = step(&mut d, "d");
        let batch = d.coalesce(next);
        assert!(matches!(&batch,Action::Batch{jobs,..} if jobs.len()==3));
        let rows = d.finish_batch(
            &batch,
            (0..3)
                .map(|_| Ok(serde_json::from_value(json!({"phase":"done","output":true})).unwrap()))
                .collect(),
            8.,
        );
        assert_eq!(rows.len(), 3);
        for (_, row) in rows {
            let trace = row["trace"].as_array().unwrap().last().unwrap();
            assert_eq!(trace["estimated_step_ms"], 7.);
            assert_eq!(trace["reserved_work_mib"], json!({"gpu":12}));
        }
    }
}

#[test]
fn admission_skips_ineffective_pool_loans_before_retirement() {
    // The owner holds 40 MiB including 20 MiB of unallocated quota.
    // The new plan needs its resident charge plus 10 MiB for the first step.
    for (gpu, cpu, free) in [(71, 0, None), (60, 95, None), (10, 0, Some(19))] {
        let mut cat = catalog();
        cat.plans[0].resident_mib.insert("gpu".into(), 40);
        cat.plans[0].resident_mib.insert("cpu".into(), 10);
        cat.plans[1].resident_mib.insert("gpu".into(), gpu);
        cat.plans[1].resident_mib.insert("cpu".into(), cpu);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("owner", "large", 0)).unwrap();
        let first = step(&mut d, "owner");
        d.loaded(
            0,
            1.,
            json!({"resident_pool_bytes":{
                "gpu":{"quota":24<<20,"allocated":4<<20,"revocable_mib":20}
            }}),
        );
        done(&mut d, &first, true);
        if let Some(free) = free {
            d.observe_headroom(std::time::Instant::now(), [("gpu".into(), free)].into());
        }
        d.add(job("waiting", "other", 2)).unwrap();
        assert!(
            matches!(d.next_action(), Some(Action::Unload { plan: 0 })),
            "unhelpful loan for gpu={gpu}, cpu={cpu}, free={free:?}"
        );
    }
}

#[test]
fn active_loan_can_bridge_a_shortfall_after_idle_retirement() {
    let mut cat = catalog();
    cat.plans[0].resident_mib.insert("gpu".into(), 40);
    cat.plans[1].resident_mib.insert("gpu".into(), 55);
    cat.plans[2].resident_mib.insert("gpu".into(), 25);
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.add(job("idle", "small", 0)).unwrap();
    let idle = step(&mut d, "idle");
    done(&mut d, &idle, true);
    d.add(job("active", "large", 0)).unwrap();
    let active = step(&mut d, "active");
    let pool =
        |quota: u64| json!({"gpu":{"quota":quota<<20,"allocated":4<<20,"revocable_mib":quota-4}});
    d.loaded(0, 1., json!({"resident_pool_bytes":pool(24)}));
    done(&mut d, &active, false);
    d.add(job("front", "other", 5)).unwrap();
    // Active resident + session = 45, idle = 25, new request = 65.
    let recall = d.next_action().unwrap();
    assert!(
        matches!(
            recall,
            Action::RevokePool {
                plan: 0,
                mib: 10,
                ..
            }
        ),
        "{recall:?}"
    );
    let report = serde_json::from_value(json!({"phase":"revoke_pool","telemetry":{
        "revoked_mib":10,"resident_pool_bytes":pool(14)}}))
    .unwrap();
    d.complete(&recall, report, 1.);
    let unload = d.next_action().unwrap();
    assert!(matches!(unload, Action::Unload { plan: 2 }), "{unload:?}");
    done(&mut d, &unload, false);
    let front = step(&mut d, "front");
    done(&mut d, &front, true);
    let resumed = step(&mut d, "active");
    done(&mut d, &resumed, true);
    assert!(d.idle());
}

#[test]
fn cache_restoration_counts_only_unprotected_reclaimable_storage() {
    // The held resident needs another 4 MiB. With the 10 MiB idle
    // resident, the new footprint (80 + 5 + 5 + 4 + 10) is 2 MiB over.
    for (cache, trim) in [(0, true), (2, true), (3, false), (4, false)] {
        let mut cat = catalog();
        cat.devices.insert("gpu".into(), 102);
        cat.plans[1].resident_mib.insert("gpu".into(), 10);
        cat.plans[0].cache_growth_mib.insert("gpu".into(), 10);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("idle", "other", 0)).unwrap();
        let idle = step(&mut d, "idle");
        done(&mut d, &idle, true);
        d.add(job("held", "large", 1)).unwrap();
        let first = step(&mut d, "held");
        let waiting = serde_json::from_value(json!({
            "phase":"cache_wait", "tokens":0, "telemetry":{
                "cache_wait_domain":"gpu", "cache_debt_target_mib":6,
                "reclaimable_mib":{"gpu":4},
                "resident_pool_bytes":{"gpu":{"quota":8<<20,"allocated":8<<20,
                                               "cache_reclaimable_mib":cache}}
            }
        }))
        .unwrap();
        d.complete(&first, waiting, 1.);
        let action = d.next_action().unwrap();
        if trim {
            assert!(
                matches!(
                    action,
                    Action::TrimMemory {
                        plan: 0,
                        mib: 2,
                        keep_page_quota: true,
                        ..
                    }
                ),
                "{action:?}"
            );
        } else {
            assert!(matches!(action, Action::Unload { plan: 1 }), "{action:?}");
        }
    }
}

#[test]
fn pinned_cold_grant_cannot_strand_a_live_restore() {
    for (retire, pin, expect_trim) in [(false, 12, false), (true, 12, true)] {
        let mut cat = catalog();
        cat.evict_idle_fixed = retire;
        cat.plans[1].resident_mib.insert("gpu".into(), pin);
        cat.plans[1].max_sessions = std::num::NonZeroUsize::new(1);
        cat.plans[1].fixed_memory = Some(contracts::FixedMemory {
            outside_pool_mib: 0,
        });
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        d.add(job("active", "large", 0)).unwrap();
        let first = step(&mut d, "active");
        let report = serde_json::from_value(json!({"phase":"step","tokens":1,"telemetry":{
            "resident_pool_bytes":{"gpu":{"quota":16<<20,"allocated":16<<20,
                "cache_reclaimable_mib":16,"restore_before_step":true}},
            "reclaimable_mib":{"gpu":16}
        }}))
        .unwrap();
        d.complete(&first, report, 1.);
        d.add(job("pin", "other", 8)).unwrap();
        if expect_trim {
            assert!(matches!(
                d.next_action(),
                Some(Action::TrimMemory {
                    plan: 0,
                    mib: 7,
                    ..
                })
            ));
        } else {
            let resumed = step(&mut d, "active");
            done(&mut d, &resumed, true);
            let unload = d.next_action().unwrap();
            assert!(matches!(unload, Action::Unload { plan: 0 }));
            done(&mut d, &unload, false);
            let pinned = step(&mut d, "pin");
            done(&mut d, &pinned, true);
            assert!(d.idle());
        }
    }
}

#[test]
fn mapped_peer_can_only_delay_live_cache_exchange_until_rank_changes() {
    // Two live sessions occupy 90 MiB. A turn needs 5 MiB and restoration
    // needs another 10. Give the mapped owner only the remaining tied turns.
    for (capacity, mandatory, enabled, deadline, turns) in [
        (100, true, true, false, 3),
        (100, true, true, true, 0),
        (100, false, true, false, 0),
        (105, true, true, false, 0),
        (100, true, false, false, 0),
    ] {
        let mut c = catalog();
        c.devices.insert("gpu".into(), capacity);
        for p in &mut c.plans[..2] {
            p.resident_mib.insert("gpu".into(), 40);
        }
        c.plans[0].cache_growth_mib.insert("gpu".into(), 10);
        let mut d = Dispatcher::new(
            c,
            if enabled {
                Box::new(ResidentInteractive)
            } else {
                Box::new(Interactive)
            },
        )
        .unwrap();
        d.add(job("waiting", "large", 0)).unwrap();
        let initial = step(&mut d, "waiting");
        d.add(job("mapped", "other", 0)).unwrap();
        let waiting = serde_json::from_value(json!({
            "phase":"cache_wait","tokens":0,"telemetry":{
                "cache_wait_domain":"gpu","cache_debt_target_mib":0,
                "resident_pool_bytes":{"gpu":{"quota":8<<20,"allocated":8<<20,
                                               "restore_before_step":true}}
            }
        }))
        .unwrap();
        d.complete(&initial, waiting, 1.);
        for _ in 0..=turns {
            let peer = step(&mut d, "mapped");
            let progress = serde_json::from_value(json!({
                "phase":"step","tokens":1,"telemetry":{
                    "reclaimable_mib":{"gpu":16},
                    "resident_pool_bytes":{"gpu":{"quota":16<<20,"allocated":16<<20,
                        "cache_reclaimable_mib":16,"restore_before_step":mandatory}}
                }
            }))
            .unwrap();
            d.complete(&peer, progress, 1.);
        }
        if deadline {
            let mut timed = job("timed", "small", -1);
            timed.deadline_ms = Some(10_000);
            d.add(timed).unwrap();
        }
        let action = d.next_action().unwrap();
        if capacity == 105 {
            assert!(
                matches!(
                    action,
                    Action::GrowAndStep {
                        plan: 0,
                        mib: 10,
                        ..
                    }
                ),
                "{action:?}"
            );
        } else {
            assert!(
                matches!(
                    action,
                    Action::TrimMemory {
                        plan: 1,
                        mib: 5,
                        ..
                    }
                ),
                "{action:?}"
            );
        }
    }
}

fn during_preparation(state: contracts::ReleaseAvailability) -> Dispatcher {
    let mut cat = catalog();
    cat.devices.insert("gpu".into(), 250);
    cat.plans[0] = serde_json::from_value(remote_plan("large")).unwrap();
    cat.prewarm = vec!["other".into(), "small".into()];
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    d.observe_release(0, state);
    d.add(job("need", "cold", 0)).unwrap();
    assert!(matches!(d.next_action(), Some(Action::Prepare { plan: 0 })));
    d
}

#[test]
fn local_demand_only_defers_automatic_starts_on_its_queue() {
    use contracts::ReleaseAvailability::*;
    for state in [Local, Installed] {
        let mut d = during_preparation(state);
        assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 2 })));
        d.ready(2, json!({}));
        assert!(d.next_action().is_none());
        assert!(d.finish_preparation(0, None, 20.).is_empty());
        assert_eq!(step(&mut d, "need").plan(), 0);
    }
    let mut d = during_preparation(Download);
    assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 1 })));
    let mut d = during_preparation(Local);
    d.start_model("other").unwrap();
    assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 1 })));
}

#[test]
fn cancelling_local_demand_releases_the_queue_before_installation_finishes() {
    let mut d = during_preparation(contracts::ReleaseAvailability::Local);
    assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 2 })));
    d.ready(2, json!({}));
    assert!(d.next_action().is_none());
    d.cancel("need").unwrap();
    assert!(matches!(d.next_action(), Some(Action::Prewarm { plan: 1 })));
}

#[test]
fn sparse_array_profiles_are_disjoint_and_do_not_interpolate() {
    let cat = catalog();
    let mut base = cat.plans[0].clone();
    let mut fast = base.clone();
    fast.id = "fast".into();
    base.input_max_items =
        serde_json::from_value(json!({"test":{"/rows":{"except":[2,4]}}})).unwrap();
    fast.input_max_items =
        serde_json::from_value(json!({"test":{"/rows":{"only":[2,4]}}})).unwrap();
    for n in 0..=5 {
        let mut request = job("shape", &base.model, 0);
        request.input = json!({"rows":vec![0;n]});
        let expected = if n == 2 || n == 4 { 1 } else { 0 };
        let mut scheduler = Dispatcher::new(
            Catalog {
                plans: vec![base.clone(), fast.clone()],
                ..catalog()
            },
            Box::new(Interactive),
        )
        .unwrap();
        scheduler.add(request).unwrap();
        assert_eq!(step(&mut scheduler, "shape").plan(), expected);
    }
    for input in [json!({}), json!({"rows":1})] {
        let mut request = job("wrong", &base.model, 0);
        request.input = input;
        assert!(!base.accepts(&request) && !fast.accepts(&request));
    }
    for values in [json!([]), json!([3, 2]), json!([2, 2])] {
        fast.input_max_items =
            serde_json::from_value(json!({"test":{"/rows":{"only":values}}})).unwrap();
        assert!(!fast.compatible(&cat));
    }
    for invalid in [
        json!({"only":[1],"except":[2]}),
        json!({"only":[true]}),
        json!({"except":[-1]}),
    ] {
        assert!(serde_json::from_value::<contracts::ArrayLimit>(invalid).is_err());
    }
}

#[test]
fn preview_can_fill_work_holes_without_granting_or_reordering_live_tickets() {
    for (padded, lengths, resident, expected) in [
        (false, [2, 5, 1, 3], 65, vec!["a", "c", "d"]),
        (true, [2, 4, 1, 2], 65, vec!["a", "c", "d"]),
        (true, [2, 4, 1, 2], 85, vec!["a", "c"]),
        (false, [2, 0, 1, 2], 65, vec!["a"]),
        (false, [7, 1, 1, 2], 65, vec!["a"]),
    ] {
        let mut cat = catalog();
        let p = &mut cat.plans[0];
        p.resident_mib.insert("gpu".into(), resident);
        p.max_sessions = std::num::NonZeroUsize::new(4);
        p.open_batch.insert("test".into());
        p.step_batch.insert("test".into(), 4);
        p.open_batch_work = serde_json::from_value(json!({
            "test":{"pointer":"/data","limit":6,"padded":padded}
        }))
        .unwrap();
        let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
        for (id, n) in ["a", "b", "c", "d"].into_iter().zip(lengths) {
            let mut r = job(id, "large", 0);
            r.input = json!({"data":vec![1;n]});
            d.add(r).unwrap();
        }
        let first = step(&mut d, "a");
        for _ in 0..2 {
            assert_eq!(d.preview_opening(&first).unwrap(), expected);
        }
        let live = d.coalesce(first);
        assert!(matches!(&live, Action::Step { .. }));
        done(&mut d, &live, true);
        assert!(d.preview_opening(&live).is_none());
        step(&mut d, "b");
    }
}

#[test]
fn preview_respects_time_priority_and_cancelled_peers() {
    for (slice, expected) in [(15, vec!["a"]), (25, vec!["a", "e"])] {
        let mut cat = catalog();
        let p = &mut cat.plans[0];
        p.resident_mib.insert("gpu".into(), 65);
        p.max_sessions = std::num::NonZeroUsize::new(4);
        p.batch.insert("test".into(), 4);
        p.step_ms = 10;
        p.open_batch_work = serde_json::from_value(json!({
            "test":{"pointer":"/data","limit":6,"padded":false}
        }))
        .unwrap();
        cat.batch_slice_ms = std::num::NonZeroU64::new(slice);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        for (id, n) in [("a", 2), ("b", 5), ("c", 1), ("d", 1), ("e", 1)] {
            let mut r = job(id, "large", if id == "c" { -1 } else { 0 });
            r.input = json!({"data":vec![1;n]});
            d.add(r).unwrap();
        }
        d.cancel("d").unwrap();
        let first = step(&mut d, "a");
        assert_eq!(d.preview_opening(&first).unwrap(), expected);
        assert!(matches!(d.coalesce(first), Action::Step { .. }));
    }
}

#[cfg(feature = "opening-replay")]
#[test]
fn replay_opening_commits_only_selected_rows_and_keeps_skipped_ticket() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.resident_mib.insert("gpu".into(), 65);
    p.max_sessions = std::num::NonZeroUsize::new(4);
    p.batch.insert("test".into(), 4);
    p.open_batch_work = serde_json::from_value(json!({
        "test":{"pointer":"/data","limit":256,"padded":false}
    }))
    .unwrap();
    let mut d = Dispatcher::new(cat, Box::new(RoundRobin)).unwrap();
    for (id, n) in [("a", 128), ("b", 192), ("c", 64), ("d", 64), ("e", 32)] {
        let mut r = job(id, "large", 0);
        r.input = json!({"data":vec![1;n]});
        d.add(r).unwrap();
    }
    let first = step(&mut d, "a");
    let preview = d.preview_opening(&first).unwrap();
    let batch = d.replay_opening(first);
    let Action::Batch { jobs, .. } = &batch else {
        panic!("expected a replay batch")
    };
    let admitted: Vec<_> = jobs.iter().map(|job| job.id.as_str()).collect();
    assert_eq!(admitted, preview);
    assert_eq!(admitted, ["a", "c", "d"]);
    let rows = jobs
        .iter()
        .map(|_| Ok(serde_json::from_value(json!({"phase":"done","output":1})).unwrap()))
        .collect();
    assert_eq!(d.finish_batch(&batch, rows, 1.).len(), 3);
    let next = step(&mut d, "b");
    assert_eq!(d.preview_opening(&next).unwrap(), ["b", "e"]);
}

#[test]
fn absent_route_is_distinct_from_an_oversized_deployment() {
    let mut d = Dispatcher::new(catalog(), Box::new(Interactive)).unwrap();
    let missing = d.add(job("one", "graph", 0)).unwrap_err();
    assert!(missing.to_string().contains("is not deployed"));
    d.catalog.devices.insert("gpu".into(), 10);
    let full = d.add(job("two", "large", 0)).unwrap_err();
    assert!(full.to_string().contains("physical device capacity"));
}

#[test]
fn bounded_pack_preserves_the_leader_and_keeps_the_skipped_ticket() {
    let mut cat = catalog();
    let p = &mut cat.plans[0];
    p.resident_mib.insert("gpu".into(), 65);
    p.max_sessions = std::num::NonZeroUsize::new(4);
    p.open_batch.insert("test".into());
    p.step_batch.insert("test".into(), 4);
    p.open_batch_work = serde_json::from_value(json!({
        "test":{"pointer":"/data","limit":256,"padded":false,"pack":true}
    }))
    .unwrap();
    let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
    for (id, n) in [("a", 128), ("b", 192), ("c", 64), ("d", 64), ("e", 32)] {
        let mut r = job(id, "large", 0);
        r.input = json!({"data":vec![1;n]});
        d.add(r).unwrap();
    }
    let first = step(&mut d, "a");
    let batch = d.coalesce(first);
    let Action::Batch { jobs, .. } = &batch else {
        panic!("expected packed opening")
    };
    assert_eq!(
        jobs.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
        ["a", "c"]
    );
    let replies = jobs
        .iter()
        .map(|_| Ok(serde_json::from_value(json!({"phase":"done","output":1})).unwrap()))
        .collect();
    assert_eq!(d.finish_batch(&batch, replies, 1.).len(), 2);
    let next = step(&mut d, "b");
    let Action::Batch { jobs, .. } = d.coalesce(next) else {
        panic!("expected next prefix")
    };
    assert_eq!(
        jobs.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
        ["b", "d"]
    );
}

#[test]
fn packed_rounds_do_not_commit_partial_bypasses_or_cross_deadlines() {
    for (resident, slice, timed) in [(65, Some(25), false), (81, None, false), (65, None, true)] {
        let mut cat = catalog();
        cat.batch_slice_ms = slice.and_then(std::num::NonZeroU64::new);
        let p = &mut cat.plans[0];
        p.resident_mib.insert("gpu".into(), resident);
        p.max_sessions = std::num::NonZeroUsize::new(4);
        p.batch.insert("test".into(), 4);
        p.step_ms = 10;
        p.open_batch_work = serde_json::from_value(json!({
            "test":{"pointer":"/data","limit":256,"padded":false,"pack":true}
        }))
        .unwrap();
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        for (id, n) in [("a", 32), ("b", 256), ("c", 96), ("d", 128)] {
            let mut r = job(id, "large", 0);
            r.input = json!({"data":vec![1;n]});
            d.add(r).unwrap();
        }
        let first = step(&mut d, "a");
        if timed {
            // Replace a waiting row by a deadline-bearing request.
            d.cancel("d").unwrap();
            let mut r = job("timed", "large", 0);
            r.input = json!({"data":vec![1;128]});
            r.deadline_ms = Some(1000);
            d.add(r).unwrap();
        }
        assert!(
            matches!(d.coalesce(first), Action::Step { .. }),
            "resident={resident} slice={slice:?} timed={timed}"
        );
    }
}

#[test]
fn adaptive_mixing_splits_only_with_consistent_live_evidence() {
    for (enabled, samples, mixed_ms, split) in [
        (true, 3, 12., true),
        (false, 3, 12., false),
        (true, 2, 12., false),
        (true, 3, 7., false),
        (true, 3, 6., false),
    ] {
        let mut cat = catalog();
        cat.adaptive_mixed_batches = enabled;
        cat.plans[0].step_batch.insert("test".into(), 2);
        let mut d = Dispatcher::new(cat, Box::new(Interactive)).unwrap();
        let row = |id: &str| -> Progress {
            let (phase, units) = if id == "a" {
                ("decode", 1)
            } else {
                ("prefill", 128)
            };
            serde_json::from_value(
                json!({"phase":"advance","batch_key":"shared","next_phase":phase,
                "telemetry":{"next_batch_work":{"units":units,"limit":256}}}),
            )
            .unwrap()
        };
        for id in ["a", "b"] {
            d.add(job(id, "large", 0)).unwrap();
        }
        for _ in 0..4 {
            for id in ["a", "b"] {
                let a = step(&mut d, id);
                d.complete(&a, row(id), if id == "a" { 2. } else { 5. });
            }
        }
        for _ in 0..samples {
            let action = d.next_action().unwrap();
            let batch = d.coalesce(action);
            let Action::Batch { jobs, .. } = &batch else {
                panic!("split before calibration")
            };
            let progress = jobs.iter().map(|j| Ok(row(&j.id))).collect();
            d.finish_batch(&batch, progress, mixed_ms);
        }
        let first = d.next_action().unwrap();
        let action = d.coalesce(first);
        assert_eq!(
            matches!(action, Action::Step { .. }),
            split,
            "{enabled} {samples} {mixed_ms}"
        );
        if split {
            let Action::Step { id, .. } = &action else {
                unreachable!()
            };
            let waiting = if id == "a" { "b" } else { "a" };
            d.complete(&action, row(id), 1.);
            step(&mut d, waiting);
        }
    }
}
