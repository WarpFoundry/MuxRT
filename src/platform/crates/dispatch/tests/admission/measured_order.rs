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
