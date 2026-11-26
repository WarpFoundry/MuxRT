//! Run the same request uninterrupted and after transfer between two execution plans.
use anyhow::{ensure, Context, Result};
use edge::{Catalog, Executor, Request};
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
    let args = env::args().collect::<Vec<_>>();
    ensure!(
        args.len() == 5,
        "relocate CATALOG SOURCE_PLAN DEST_PLAN REQUEST_JSON"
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
    let cost = source.relocate(&id, &mut target)?;
    let output = loop {
        if let Some(output) = target.step(&id)?.output {
            break output;
        }
    };
    ensure!(
        output == reference,
        "resumed output differs from uninterrupted request"
    );
    println!("{}", json!({"equal":true,"output":output,"transfer":cost}));
    Ok(())
}
