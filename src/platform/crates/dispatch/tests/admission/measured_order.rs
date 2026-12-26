use super::{catalog, done, job, plan, step};
use dispatch::policy::{Interactive, MeasuredInteractive, Policy};
use dispatch::queue::Dispatcher;
use serde_json::json;

fn observe(d: &mut Dispatcher, model: &str, ms: f64) {
    d.add(job("sample", model, 0)).unwrap();
    let action = step(d, "sample");
    let output = serde_json::from_value(json!({"phase":"done","tokens":1,"output":true})).unwrap();
    d.complete(&action, output, ms);
}

fn ready(policy: Box<dyn Policy>, measure_fast: bool) -> Dispatcher {
    let mut c = catalog();
    c.plans = [("slow", "gpu"), ("fast", "gpu"), ("other", "cpu")]
        .map(|(id, device)| serde_json::from_value(plan(id, device, 1)).unwrap())
        .into();
    let mut d = Dispatcher::new(c, policy).unwrap();
    for model in ["slow", "fast", "other"] {
        observe(&mut d, model, 40.); // Cold turns do not populate warm timings.
    }
    observe(&mut d, "slow", 12.);
    observe(&mut d, "other", 1.);
    if measure_fast {
        observe(&mut d, "fast", 2.);
    }
    d
}

fn queue_pair(d: &mut Dispatcher, second: &str) {
    d.add(job("first", "slow", 0)).unwrap();
    d.add(job("second", second, 0)).unwrap();
}

#[test]
fn measured_opens_share_one_arrival_cohort() {
    let mut d = ready(Box::new(MeasuredInteractive), true);
    queue_pair(&mut d, "fast");
    let first = step(&mut d, "second");
    done(&mut d, &first, true);
    d.add(job("new", "fast", 0)).unwrap();
    step(&mut d, "first"); // Later arrivals cannot repeatedly pass this job.
}

#[test]
fn incomparable_opens_and_fifo_policy_preserve_ticket_order() {
    for (policy, samples, second) in [
        (Box::new(Interactive) as Box<dyn Policy>, true, "fast"),
        (Box::new(MeasuredInteractive), false, "fast"),
        (Box::new(MeasuredInteractive), true, "other"),
    ] {
        let mut d = ready(policy, samples);
        queue_pair(&mut d, second);
        step(&mut d, "first");
    }
    let mut d = ready(Box::new(MeasuredInteractive), true);
    d.catalog.plans[2].model = "fast".into();
    queue_pair(&mut d, "fast");
    step(&mut d, "first"); // An independent CPU replica is available.

    let mut d = ready(Box::new(MeasuredInteractive), false);
    observe(&mut d, "fast", 12.);
    queue_pair(&mut d, "fast");
    step(&mut d, "first");
}

#[test]
fn measured_turns_preserve_deadlines_and_higher_priorities() {
    for policy in [
        Box::new(Interactive) as Box<dyn Policy>,
        Box::new(MeasuredInteractive),
    ] {
        let mut d = ready(policy, true);
        let mut timed = job("first", "slow", 0);
        timed.deadline_ms = Some(100);
        d.add(timed).unwrap();
        d.add(job("second", "fast", 0)).unwrap();
        step(&mut d, "first");
    }
    let mut d = ready(Box::new(MeasuredInteractive), true);
    d.add(job("fast", "fast", 0)).unwrap();
    d.add(job("urgent", "slow", 1)).unwrap();
    step(&mut d, "urgent");
}

#[test]
fn independent_queue_keeps_its_ticket_while_two_gpu_opens_exchange_order() {
    let mut d = ready(Box::new(MeasuredInteractive), true);
    // The CPU plan is cold, so it has no usable measured opening cost.
    d.catalog
        .plans
        .push(serde_json::from_value(plan("new-cpu", "cpu", 1)).unwrap());
    d.add(job("first", "slow", 0)).unwrap();
    d.add(job("cpu", "new-cpu", 0)).unwrap();
    d.add(job("second", "fast", 0)).unwrap();
    let quick = step(&mut d, "second");
    let independent = step(&mut d, "cpu");
    assert!(d.next_action().is_none());
    done(&mut d, &quick, true);
    step(&mut d, "first");
    done(&mut d, &independent, true);
}

#[test]
fn calibrated_openings_only_break_matching_interactive_ties() {
    use dispatch::policy::RoundRobin;
    for (policy, priority, length, expected) in [
        (Box::new(Interactive) as Box<dyn Policy>, 0, 2, "second"),
        (Box::new(Interactive), 0, 4, "first"),
        (Box::new(Interactive), 1, 2, "first"),
        (Box::new(RoundRobin), 0, 2, "first"),
        (Box::new(MeasuredInteractive), 0, 2, "second"),
    ] {
        let mut d = ready(policy, true);
        // The slower warm model needs most of its first-output budget.
        let p = &mut d.catalog.plans[0];
        p.open_batch_expand = serde_json::from_value(json!({
            "test":{"pointer":"/items","min_items":2,"max_items":3}
        }))
        .unwrap();
        p.opening_slack_us.insert("test".into(), 0);
        d.add(job("first", "fast", priority)).unwrap();
        let mut other = job("second", "slow", 0);
        other.input = json!({"items":vec![0;length]});
        d.add(other).unwrap();
        step(&mut d, expected);
    }
}

#[test]
fn calibrated_slack_requires_an_opening_range() {
    let mut c = catalog();
    c.plans[0].opening_slack_us.insert("test".into(), 0);
    assert!(c.plans[0].validate_stage_placement(&c).is_err());
}

#[test]
fn warm_target_can_take_one_boundary_then_the_owner_resumes() {
    for (priority, items, deadline, slack, should_yield) in [
        (0, 2, None, 0, true),
        // The measured 12 ms turn fits in 15 ms, but leaves too little
        // time for delivery. With 30 ms of slack the opening can wait.
        (0, 2, None, 15_000, true),
        (0, 2, None, 30_000, false),
        (0, 2, None, 10_000_000, false),
        (1, 2, None, 0, false),
        (0, 1, None, 0, false),
        (0, 2, Some(60_000), 0, false),
    ] {
        let mut d = ready(Box::new(Interactive), true);
        let p = &mut d.catalog.plans[1];
        p.open_batch_expand = serde_json::from_value(json!({
            "test":{"pointer":"/items","min_items":2,"max_items":3}
        }))
        .unwrap();
        p.opening_slack_us.insert("test".into(), slack);
        let mut owner = job("owner", "slow", priority);
        owner.deadline_ms = deadline;
        d.add(owner).unwrap();
        let turn = step(&mut d, "owner");
        let mut waiting = job("opening", "fast", 0);
        waiting.input = json!({"items":vec![1;items]});
        d.add(waiting).unwrap();
        assert!(d.yield_targets("opening", |_| false).is_empty());
        assert_eq!(
            d.yield_targets("opening", |_| true),
            if should_yield { vec![0] } else { vec![] }
        );
        done(&mut d, &turn, false);
        // At a normal boundary the ticket rotation already admits the
        // waiting peer. Only a matching target can request an earlier stop.
        if priority == 0 && deadline.is_none() {
            let short = step(&mut d, "opening");
            done(&mut d, &short, true);
            let mut late = job("later", "fast", 0);
            late.input = json!({"items":[1,2]});
            d.add(late).unwrap();
        }
        step(&mut d, "owner");
    }
}

#[test]
fn yielded_partial_work_does_not_shorten_the_next_open_forecast() {
    let mut d = ready(Box::new(Interactive), true);
    d.add(job("partial", "slow", 0)).unwrap();
    let turn = step(&mut d, "partial");
    d.observe_turn_yield(turn.plan(), std::time::Instant::now());
    let partial = serde_json::from_value(json!({
        "phase":"work", "tokens":0, "next_phase":"resume"
    }))
    .unwrap();
    assert!(d.complete(&turn, partial, 1.).is_none());
    let resume = step(&mut d, "partial");
    done(&mut d, &resume, true);
    d.add(job("next", "slow", 0)).unwrap();
    let next = step(&mut d, "next");
    let output = serde_json::from_value(json!({"phase":"done","output":true})).unwrap();
    let (_, reply) = d.complete(&next, output, 12.).unwrap();
    assert_eq!(reply["trace"][0]["estimated_step_ms"], 12.);
}

#[test]
fn opening_protection_ends_at_first_result_even_when_the_session_continues() {
    for (receipt, served) in [
        (
            json!({"phase":"partial","work":{"unit":"rows","count":1}}),
            false,
        ),
        (json!({"phase":"partial","tokens":1}), true),
        (json!({"phase":"partial","delta":{"value":1}}), true),
        (json!({"phase":"listen","input_boundary":{}}), true),
    ] {
        let mut d = ready(Box::new(Interactive), true);
        for p in &mut d.catalog.plans[..2] {
            p.open_batch_expand = serde_json::from_value(json!({
                "test":{"pointer":"/items","min_items":2,"max_items":3}
            }))
            .unwrap();
            p.opening_slack_us.insert("test".into(), 0);
        }
        let request = |id: &str, model: &str| {
            let mut r = job(id, model, 0);
            r.input = json!({"items":[1,2]});
            r
        };
        d.add(request("owner", "slow")).unwrap();
        let first = step(&mut d, "owner");
        let boundary = receipt.get("input_boundary").is_some();
        let update = boundary || receipt.get("delta").is_some();
        assert_eq!(
            d.complete(&first, serde_json::from_value(receipt).unwrap(), 1.)
                .is_some(),
            update
        );
        if boundary {
            d.append_input(
                "owner",
                contracts::InputChunk {
                    sequence: 0,
                    end: false,
                    data: json!([1]),
                },
            )
            .unwrap();
            let input = d.next_action().unwrap();
            assert!(matches!(input, dispatch::queue::Action::Input { .. }));
            let progress = serde_json::from_value(json!({"phase":"partial"})).unwrap();
            assert!(d.complete(&input, progress, 1.).is_none());
        }
        for i in 0..8 {
            let turn = step(&mut d, "owner");
            let id = format!("peer-{i}");
            d.add(request(&id, "fast")).unwrap();
            assert_eq!(
                d.yield_targets(&id, |_| true),
                if served { vec![0] } else { vec![] }
            );
            let partial =
                serde_json::from_value(json!({"phase":"partial","next_phase":"more"})).unwrap();
            assert!(d.complete(&turn, partial, 1.).is_none());
            let peer = step(&mut d, &id);
            done(&mut d, &peer, true);
        }
        let last = step(&mut d, "owner");
        done(&mut d, &last, true);
        assert!(d.next_action().is_none());
    }
}

#[test]
fn handoff_margin_is_specific_to_interactive_policies() {
    for slack in [0, 1, 2, 3, 3325, u64::MAX] {
        let expected = slack - slack / 3;
        assert_eq!(Interactive.handoff_wait_us(slack), expected);
        assert_eq!(MeasuredInteractive.handoff_wait_us(slack), expected);
        assert_eq!(dispatch::policy::RoundRobin.handoff_wait_us(slack), slack);
    }
}

#[test]
fn a_queued_target_can_shorten_a_resumed_turn_without_reordering_tickets() {
    for (slack, priority, deadline, independent, expected) in [
        (Some(0), 0, None, false, true),
        (Some(0), 1, None, false, false),
        (Some(0), 0, Some(60_000), false, false),
        (None, 0, None, false, false),
        (Some(0), 0, None, true, false),
    ] {
        let mut d = ready(Box::new(Interactive), true);
        let p = &mut d.catalog.plans[1];
        p.open_batch_expand = serde_json::from_value(json!({
            "test":{"pointer":"/items","min_items":2,"max_items":3}
        }))
        .unwrap();
        if let Some(slack) = slack {
            p.opening_slack_us.insert("test".into(), slack);
        }
        if independent {
            d.catalog.plans[2].model = "fast".into();
        }
        let mut owner = job("owner", "slow", priority);
        owner.deadline_ms = deadline;
        d.add(owner).unwrap();
        let turn = step(&mut d, "owner");
        done(&mut d, &turn, false);
        let mut peer = job("peer", "fast", 0);
        peer.input = json!({"items":[1,2]});
        d.add(peer).unwrap();
        assert!(!d.queued_open_needs_yield(0));
        let resume = step(&mut d, "owner");
        assert_eq!(d.queued_open_needs_yield(resume.plan()), expected);
        assert!(!d.queued_open_needs_yield(2));
        done(&mut d, &resume, true);
        let next = step(&mut d, "peer");
        done(&mut d, &next, true);
        assert!(d.next_action().is_none());
    }
}

#[test]
fn calibrated_handoffs_protect_a_row_that_already_waited_multiple_turns() {
    for ahead in [1, 2, 3] {
        let mut d = ready(Box::new(Interactive), true);
        let p = &mut d.catalog.plans[1];
        p.open_batch_expand = serde_json::from_value(json!({
            "test":{"pointer":"/items","min_items":2,"max_items":3}
        }))
        .unwrap();
        p.opening_slack_us.insert("test".into(), 0);
        d.add(job("owner", "slow", 0)).unwrap();
        let first = step(&mut d, "owner");
        for id in 0..ahead {
            d.add(job(&id.to_string(), "fast", 0)).unwrap();
        }
        done(&mut d, &first, false);
        let mut waiting = job("opening", "fast", 0);
        waiting.input = json!({"items":[1,2]});
        d.add(waiting).unwrap();
        for id in 0..ahead {
            let peer = step(&mut d, &id.to_string());
            done(&mut d, &peer, true);
        }
        let next = step(&mut d, "owner");
        assert_eq!(d.queued_open_needs_yield(next.plan()), ahead == 1);
        let mut arrival = job("arrival", "fast", 0);
        arrival.input = json!({"items":[1,2]});
        d.add(arrival).unwrap();
        let expected = if ahead == 1 {
            vec![next.plan()]
        } else {
            vec![]
        };
        assert_eq!(d.yield_targets("arrival", |_| true), expected);
        assert_eq!(
            d.yield_targets_with_load_receipts("arrival", |_| true),
            expected
        );
        // Age guards only a best-effort opening. Urgent work still signals.
        let mut deadline = job("deadline", "fast", 0);
        deadline.deadline_ms = Some(60_000);
        deadline.input = json!({"items":[1,2]});
        d.add(deadline).unwrap();
        d.add(job("urgent", "fast", 1)).unwrap();
        for id in ["deadline", "urgent"] {
            assert_eq!(d.yield_targets(id, |_| true), vec![next.plan()]);
            d.cancel(id).unwrap();
        }
        done(&mut d, &next, true);
        for id in ["opening", "arrival"] {
            let last = step(&mut d, id);
            done(&mut d, &last, true);
        }
        assert!(d.next_action().is_none());
    }
}

#[test]
fn one_aged_row_protects_the_coalesced_turn_from_an_arriving_peer() {
    for ahead in [1, 2] {
        let mut d = ready(Box::new(MeasuredInteractive), true);
        d.catalog.plans[0].batch.insert("test".into(), 2);
        let p = &mut d.catalog.plans[1];
        p.open_batch_expand = serde_json::from_value(json!({
            "test":{"pointer":"/items","min_items":2,"max_items":3}
        }))
        .unwrap();
        p.opening_slack_us.insert("test".into(), 0);
        for i in 0..ahead {
            d.add(job(&i.to_string(), "fast", 0)).unwrap();
        }
        d.add(job("older", "slow", 0)).unwrap();
        for i in 0..ahead {
            let peer = step(&mut d, &i.to_string());
            done(&mut d, &peer, true);
        }
        let owner = step(&mut d, "older");
        d.add(job("newer", "slow", 0)).unwrap();
        let turn = d.coalesce(owner);
        assert!(matches!(turn, dispatch::queue::Action::Batch { .. }));
        let mut peer = job("arrival", "fast", 0);
        peer.input = json!({"items":[1,2]});
        d.add(peer).unwrap();
        assert_eq!(d.should_yield_to(turn.plan(), "arrival"), ahead == 1);
        d.add(job("urgent", "fast", 1)).unwrap();
        assert!(d.should_yield_to(turn.plan(), "urgent"));
    }
}

#[test]
fn a_worker_stall_does_not_reverse_priority_but_a_new_regime_does() {
    for (stalls, expected) in [(1, "second"), (3, "first")] {
        let mut d = ready(Box::new(MeasuredInteractive), true);
        for _ in 0..4 {
            observe(&mut d, "fast", 2.);
        }
        for _ in 0..stalls {
            observe(&mut d, "fast", 100.);
        }
        queue_pair(&mut d, "fast");
        step(&mut d, expected);
    }
}

#[test]
fn single_openings_use_declared_array_lengths_without_enabling_batches() {
    let mut c = catalog();
    let plan = &mut c.plans[0];
    plan.opening_timing_input
        .insert("test".into(), "/data/rows".into());
    let mut d = Dispatcher::new(c, Box::new(MeasuredInteractive)).unwrap();
    let mut measure = |n: usize, ms: f64| {
        let mut request = job("row", "large", 0);
        request.input = json!({"data":{"rows":vec![0; n]}});
        d.add(request).unwrap();
        let action = step(&mut d, "row");
        let output = serde_json::from_value(json!({"phase":"done","output":true})).unwrap();
        let (_, reply) = d.complete(&action, output, ms).unwrap();
        reply["trace"][0]["estimated_step_ms"].clone()
    };
    assert!(measure(8, 90.).is_null()); // Cold load.
    assert!(measure(8, 2.).is_null());
    assert!(measure(32, 12.).is_null());
    assert_eq!(measure(10, 3.), 2.);
    assert_eq!(measure(63, 10.), 12.);
    assert!(measure(0, 1.).is_null());
    assert!(measure(64, 15.).is_null());
}

#[test]
fn invalid_timing_selectors_are_rejected_before_dispatch() {
    for (task, path, batch) in [
        ("test", "missing-slash", 1),
        ("other", "/a", 1),
        ("test", "/a", 2),
    ] {
        let mut c = catalog();
        c.plans[0]
            .opening_timing_input
            .insert(task.into(), path.into());
        if batch > 1 {
            c.plans[0].batch.insert("test".into(), batch);
        }
        assert!(Dispatcher::new(c, Box::new(Interactive)).is_err());
    }
}

fn routes(policy: Box<dyn Policy>, samples: usize) -> Dispatcher {
    let mut c = catalog();
    c.plans = ["quick-open", "quick-finish"]
        .map(|id| {
            let mut p = plan(id, "gpu", 1);
            p["model"] = json!("same");
            p["opening_timing_input"] = json!({"test":"/rows"});
            p["service_timing_budget"] = json!({"test":"/limit"});
            serde_json::from_value(p).unwrap()
        })
        .into();
    let mut d = Dispatcher::new(c, policy).unwrap();
    for _ in 0..=samples {
        // first request is cold
        for (id, open, tail) in [("quick-open", 1., 20.), ("quick-finish", 4., 2.)] {
            let mut r = service_job();
            r.plan = Some(id.into());
            d.add(r).unwrap();
            for (duration, final_turn) in [(open, false), (tail, true)] {
                let a = step(&mut d, "test");
                let mut report = json!({"phase":"compute","tokens":1});
                if final_turn {
                    report["output"] = json!(true);
                }
                d.complete(&a, serde_json::from_value(report).unwrap(), duration);
            }
        }
    }
    d
}

fn service_job() -> contracts::Request {
    let mut r = job("test", "same", 0);
    r.input = json!({"rows":[1,2],"limit":2});
    r
}

#[test]
fn service_ranking_needs_matching_complete_profiles_and_unconstrained_opens() {
    for (samples, limit, rows, deadline, expected) in [
        (2, 2, 2, None, 0),
        (3, 2, 2, None, 1),
        (3, 3, 2, None, 0),
        (3, 2, 3, None, 0),
        (3, 2, 2, Some(10000), 0),
    ] {
        let mut d = routes(Box::new(Interactive), samples);
        let mut r = service_job();
        r.input = json!({"rows":vec![0;rows],"limit":limit});
        r.deadline_ms = deadline;
        d.add(r).unwrap();
        assert_eq!(
            step(&mut d, "test").plan(),
            expected,
            "{samples} {limit} {rows} {deadline:?}"
        );
    }
}

#[test]
fn service_ranking_respects_pins_policy_and_missing_candidates() {
    for (pin, round_robin, incomplete) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let policy: Box<dyn Policy> = if round_robin {
            Box::new(super::RoundRobin)
        } else {
            Box::new(Interactive)
        };
        let mut d = routes(policy, 3);
        let mut r = service_job();
        if pin {
            r.plan = Some("quick-open".into());
        }
        if incomplete {
            d.catalog.plans[1].service_timing_budget.clear();
        }
        d.add(r).unwrap();
        assert_eq!(step(&mut d, "test").plan(), 0);
    }
}
