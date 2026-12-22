//! Compare live ticket prefixes and read-only alternatives on the same reserved leader.
use contracts::{Catalog, Request};
use dispatch::{
    policy::RoundRobin,
    queue::{Action, Dispatcher},
};
use serde_json::json;

// After the observed first turn, simulate only the residual opening work.
// No new arrivals, decode, memory pressure or clocks enter this counterfactual.
fn drain(
    lengths: &[usize],
    first: &[usize],
    padded: bool,
    limit: usize,
    fill: bool,
) -> (usize, usize) {
    let charge =
        |sum: usize, longest: usize, width: usize| if padded { longest * width } else { sum };
    let mut work = charge(
        first.iter().map(|&i| lengths[i]).sum(),
        first.iter().map(|&i| lengths[i]).max().unwrap(),
        first.len(),
    );
    let mut waiting: Vec<_> = (0..lengths.len()).filter(|i| !first.contains(i)).collect();
    let mut turns = 1;
    while !waiting.is_empty() {
        let (mut sum, mut longest, mut width) = (0, 0, 0);
        let mut blocked = false;
        waiting.retain(|&i| {
            let n = lengths[i];
            if blocked || charge(sum + n, longest.max(n), width + 1) > limit {
                blocked = !fill;
                return true;
            }
            sum += n;
            longest = longest.max(n);
            width += 1;
            false
        });
        assert!(width > 0);
        work += charge(sum, longest, width);
        turns += 1;
    }
    (turns, work)
}

fn main() {
    for padded in [false, true] {
        for limit in [256, 512, 768] {
            let mut fewer = 0;
            let mut more = 0;
            let mut more_work = 0;
            let mut wider = 0;
            let mut recovered = 0;
            let mut live_rows = 0;
            let mut extra_rows = 0;
            let mut extra_units = 0;
            for code in 0..4096usize {
                let mut core = Dispatcher::new(
                    serde_json::from_value::<Catalog>(json!({
                        "version":1,"plugins":{"worker":{"program":"unused"}},"devices":{"gpu":9},
                        "plans":[{"id":"p","model":"unit","plugin":"worker","compute":["gpu"],
                            "tasks":["advance"],"max_sessions":4,"step_batch":{"advance":4},
                            "open_batch":["advance"],"work_mib":{"gpu":4},"resident_mib":{"gpu":1},
                            "open_batch_work":{"advance":{"pointer":"/data","limit":limit,"padded":padded}},
                            "session_mib":{"gpu":1},"step_ms":1}]
                    })).unwrap(),
                    Box::new(RoundRobin),
                ).unwrap();
                let lengths = [0, 1, 2, 3].map(|i: usize| ((code >> (i * 3)) % 8 + 1) * 32);
                for (i, n) in lengths.iter().enumerate() {
                    // Map order deliberately differs from ticket order.
                    let job: Request = serde_json::from_value(json!({
                        "id":(3-i).to_string(),"model":"unit","task":"advance",
                        "input":{"data":vec![0;*n]}
                    }))
                    .unwrap();
                    core.add(job).unwrap();
                }
                let action = core.next_action().unwrap();
                let preview = core.preview_opening(&action).unwrap();
                let live = match core.coalesce(action) {
                    Action::Step { id, .. } => vec![id],
                    Action::Batch { jobs, .. } => jobs.iter().map(|job| job.id.clone()).collect(),
                    _ => panic!("unexpected dispatch"),
                };
                assert!(preview.starts_with(&live));
                let indices: Vec<_> = preview
                    .iter()
                    .map(|id| 3 - id.parse::<usize>().unwrap())
                    .collect();
                assert_eq!(indices[0], 0);
                assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
                let work = |rows: &[usize]| -> usize {
                    if padded {
                        rows.iter().map(|&i| lengths[i]).max().unwrap() * rows.len()
                    } else {
                        rows.iter().map(|&i| lengths[i]).sum()
                    }
                };
                assert!(work(&indices) <= limit);
                let prefix: Vec<_> = (0..4).collect();
                assert_eq!(
                    live.len(),
                    (1..=4).take_while(|&n| work(&prefix[..n]) <= limit).count()
                );
                assert_eq!(indices[..live.len()], prefix[..live.len()]);
                wider += usize::from(preview.len() > live.len());
                recovered += usize::from(live.len() == 1 && preview.len() > 1);
                let base = drain(&lengths, &prefix[..live.len()], padded, limit, false);
                let alt = drain(&lengths, &indices, padded, limit, true);
                fewer += usize::from(alt.0 < base.0);
                more += usize::from(alt.0 > base.0);
                more_work += usize::from(alt.1 > base.1);
                live_rows += live.len();
                extra_rows += preview.len() - live.len();
                extra_units += indices[live.len()..]
                    .iter()
                    .map(|&i| lengths[i])
                    .sum::<usize>();
            }
            println!(
                "{}",
                json!({"padded":padded,"limit":limit,"cases":4096,"wider":wider,
                "fewer_turns":fewer,"more_turns":more,"more_work":more_work,
                "single_to_batch":recovered,"live_rows":live_rows,"extra_rows":extra_rows,"extra_units":extra_units})
            );
        }
    }
}
