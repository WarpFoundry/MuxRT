//! Measure lookups in a single model's bounded stage and batch-width history.
// Cargo sets cfg(test) for standalone benches; the included unit tests run in the library.
#[allow(dead_code, unused_imports)]
#[path = "../../../src/platform/crates/dispatch/src/timing.rs"]
mod timing;

use serde_json::json;
use std::{hint::black_box, time::Instant};
use timing::{Point, Stage, Timings};

fn measure(mut f: impl FnMut()) -> f64 {
    for _ in 0..1000 {
        f();
    }
    let start = Instant::now();
    for _ in 0..100_000 {
        f();
    }
    start.elapsed().as_nanos() as f64 / 100_000.
}

fn main() {
    for count in [1, 32, 256] {
        let stage = |i| Stage {
            task: "compute".into(),
            point: Point::Phase(Some(format!("phase-{i}"))),
        };
        let mut history = Timings::default();
        for i in 0..count {
            history.observe(stage(i), 2, 5.);
        }
        let first = stage(0);
        let last = stage(count - 1);
        for (case, key, width, expected) in [
            ("recent", &last, 2, Some(5.)),
            ("oldest", &first, 2, Some(5.)),
            ("extrapolated", &last, 4, Some(10.)),
            ("missing", &stage(count), 2, None),
        ] {
            let ns = measure(|| {
                assert_eq!(
                    black_box(&history).estimate(black_box(key), width),
                    expected
                )
            });
            println!("{}", json!({"stages":count,"case":case,"ns":ns}));
        }
        let ns = measure(|| history.observe(black_box(last.clone()), 2, 5.));
        println!("{}", json!({"stages":count,"case":"update_recent","ns":ns}));
    }
}
