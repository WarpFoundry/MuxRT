//! Run the same request uninterrupted and after transfer between two execution plans.
use anyhow::{ensure, Context, Result};
use muxrt::{Catalog, Executor, Request};
use serde_json::json;
use std::{env, fs, path::Path};
fn run(exec: &mut Executor, job: Request) -> Result<serde_json::Value> {
    let id = job.id.clone();
    let mut p = exec.start(job)?;
    loop {
        if let Some(output) = p.output {
            return Ok(output);
        }
        p = exec.step(&id)?;
    }
}
fn main() -> Result<()> {
    muxrt::install_builtin_devices()?;
    let args = env::args().collect::<Vec<_>>();
    ensure!(
        args.len() == 5 || (args.len() == 6 && matches!(args[5].as_str(), "--check-staging" | "--check-input-refusal" | "--check-snapshot-refusal")),
        "relocate CATALOG SOURCE_PLAN DEST_PLAN REQUEST_JSON [--check-staging|--check-input-refusal|--check-snapshot-refusal]"
    );
    let path = Path::new(&args[1]).canonicalize()?;
    let cat: Catalog = serde_json::from_slice(&fs::read(&path)?)?;
    let dir = path.parent().context("missing catalog directory")?;
    let mut source = Executor::load(&cat, &args[2], dir)?;
    let mut target = Executor::load(&cat, &args[3], dir)?;
    let job: Request = serde_json::from_slice(&fs::read(&args[4])?)?;
    let reference = run(&mut source, job.clone())?;
    let id = job.id.clone();
    ensure!(
        source.start(job)?.output.is_none(),
        "test needs more than one work item"
    );
    let mut staging_refusal = None;
    let expected_refusal = match args.get(5).map(String::as_str) {
        Some("--check-input-refusal") => Some(("input_refusal", "destination input constraint")),
        Some("--check-snapshot-refusal") => Some((
            "snapshot_refusal",
            "incompatible snapshot protocol or group",
        )),
        _ => None,
    };
    if let Some((field, expected)) = expected_refusal {
        let refusal = source.relocate(&id, &mut target).unwrap_err().to_string();
        ensure!(refusal.contains(expected), "unexpected refusal: {refusal}");
        loop {
            if let Some(output) = source.step(&id)?.output {
                ensure!(output == reference, "source changed after refused transfer");
                println!("{}", json!({"equal":true, (field):refusal}));
                return Ok(());
            }
        }
    }
    let cost = if args.len() == 6 {
        let refusal = source
            .relocate_with_staging_limit(&id, &mut target, Some(0))
            .unwrap_err();
        ensure!(
            refusal.to_string().contains("allowance 0"),
            "unexpected refusal: {refusal}"
        );
        staging_refusal = Some(refusal.to_string());
        // Retry the same committed source state, then check its continuation against the reference.
        source.relocate_with_staging_limit(&id, &mut target, Some(128 * 1048576))?
    } else {
        source.relocate(&id, &mut target)?
    };
    let output = loop {
        if let Some(output) = target.step(&id)?.output {
            break output;
        }
    };
    ensure!(
        output == reference,
        "resumed output differs from uninterrupted request"
    );
    println!(
        "{}",
        json!({"equal":true,"output":output,"transfer":cost,"staging_refusal":staging_refusal})
    );
    Ok(())
}
