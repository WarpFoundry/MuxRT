//! Feed caller-provided chunks whenever a plugin requests input. JSONL starts with a Request.
use anyhow::{ensure, Context, Result};
use edge::{Catalog, Executor};
use std::{
    env, fs,
    io::{self, BufRead},
    path::Path,
};

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    ensure!(
        args.len() == 3,
        "stream_input CATALOG PLAN < request-and-chunks.jsonl"
    );
    let path = Path::new(&args[1]).canonicalize()?;
    let cat: Catalog = serde_json::from_slice(&fs::read(&path)?)?;
    let mut exec = Executor::load(&cat, &args[2], path.parent().context("missing directory")?)?;
    let mut lines = io::stdin().lock().lines();
    let job: edge::Request = serde_json::from_str(&lines.next().context("missing request")??)?;
    let id = job.id.clone();
    let mut step = exec.start(job)?;
    loop {
        if let Some(output) = step.output {
            println!("{}", serde_json::json!({"ok":output}));
            break;
        }
        step = if let Some(boundary) = step.input_boundary {
            println!("{}", serde_json::json!({"partial":boundary.update}));
            let chunk =
                serde_json::from_str(&lines.next().context("stream ended before final input")??)?;
            exec.append_input(&id, chunk)?
        } else {
            exec.step(&id)?
        };
    }
    Ok(())
}
