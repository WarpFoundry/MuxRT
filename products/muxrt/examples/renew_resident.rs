//! Return a named resident object's loan from an offline host at a safe point.
use anyhow::{ensure, Context, Result};
use muxrt::{Catalog, Executor, Request};
use serde_json::json;
use std::{env, fs, io, path::Path};

fn main() -> Result<()> {
    muxrt::install_builtin_devices()?;
    let args = env::args().collect::<Vec<_>>();
    ensure!(
        args.len() == 4,
        "renew_resident CATALOG PLAN DOMAIN < REQUEST.json"
    );
    let path = Path::new(&args[1]).canonicalize()?;
    let catalog: Catalog = serde_json::from_slice(&fs::read(&path)?)?;
    let mut exec = Executor::load(&catalog, &args[2], path.parent().context("catalog root")?)?;
    let domain = &args[3];
    let job: Request = serde_json::from_reader(io::stdin().lock())?;
    let mut step = exec.start(job.clone())?;
    let expected = loop {
        if let Some(output) = step.output {
            break output;
        }
        step = exec.step(&job.id)?;
    };

    let first = exec.start(job.clone())?;
    ensure!(first.output.is_none(), "example needs a multi-step request");
    let trim = exec.trim_memory(domain, 1)?;
    let objects = trim["released_objects_mib"]
        .as_object()
        .context("worker did not release named memory")?;
    let (object, amount) = objects.iter().next().context("no named loan")?;
    let mib = amount.as_u64().context("invalid loan")?;
    let ordinary = exec.step(&job.id)?;
    ensure!(ordinary.output.is_none(), "request ended before the grant");
    ensure!(
        exec.renew_resident(domain, object, mib + 1).is_err(),
        "oversized grant accepted"
    );
    // The host can reserve the exact amount that it had previously lent out.
    exec.renew_resident(domain, object, mib)?;
    ensure!(
        exec.renew_resident(domain, object, mib).is_err(),
        "duplicate grant accepted"
    );
    loop {
        let resumed = exec.step(&job.id)?;
        if let Some(output) = resumed.output {
            ensure!(output == expected, "output differs after the grant");
            println!(
                "{}",
                json!({"object":object,"granted_mib":mib,"initial":first.telemetry,"trim":trim,"ordinary":ordinary.telemetry,
                "resumed":resumed.telemetry,"output_equal":true,"overgrant_and_duplicate_rejected":true})
            );
            return Ok(());
        }
    }
}
