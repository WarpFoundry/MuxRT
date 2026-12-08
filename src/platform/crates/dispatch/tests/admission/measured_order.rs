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
