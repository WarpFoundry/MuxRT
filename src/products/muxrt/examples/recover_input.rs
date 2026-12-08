//! Read a Request and its InputChunks as JSON lines. Keep one bounded host checkpoint at each input boundary.
use anyhow::{ensure, Context, Result};
use muxrt::{Catalog, Executor, InputChunk, Request};
use serde_json::json;
use std::{
    env, fs,
    io::{self, BufRead},
    path::Path,
};

fn main() -> Result<()> {
    muxrt::install_builtin_devices()?;
    let args: Vec<_> = env::args().collect();
    ensure!(
        args.len() == 5,
        "recover_input CATALOG SOURCE STANDBY CHECKPOINT_BYTES"
    );
    let path = Path::new(&args[1]).canonicalize()?;
    let catalog: Catalog = serde_json::from_slice(&fs::read(&path)?)?;
    let root = path.parent().context("missing catalog directory")?;
    let limit = args[4].parse()?;
    let mut exec = Executor::load(&catalog, &args[2], root)?;
    let mut lines = io::stdin().lock().lines();
    let request: Request = serde_json::from_str(&lines.next().context("missing request")??)?;
    let id = request.id.clone();
    let mut progress = exec.start(request)?;
    let mut next_sequence = 0;
    loop {
        if let Some(output) = progress.output {
            println!("{}", json!({"ok":output}));
            return Ok(());
        }
        if let Some(boundary) = progress.input_boundary {
            let bytes = exec.save_input_boundary(&id, next_sequence, &boundary.update, limit)?;
            println!(
                "{}",
                json!({"partial":boundary.update,"next_sequence":next_sequence,"checkpoint_bytes":bytes})
            );
            let chunk: InputChunk =
                serde_json::from_str(&lines.next().context("expected input chunk")??)?;
            ensure!(chunk.sequence == next_sequence, "unexpected input sequence");
            progress = match exec.append_input(&id, chunk.clone()) {
                Ok(progress) => progress,
                Err(error) => {
                    let mut standby = Executor::load(&catalog, &args[3], root)?;
                    let receipt = exec
                        .recover_input_boundary(&id, &mut standby, next_sequence, &boundary.update)
                        .with_context(|| format!("failed to recover after {error:#}"))?;
                    println!(
                        "{}",
                        json!({"recovered_at":next_sequence,"restore":receipt})
                    );
                    exec = standby;
                    exec.append_input(&id, chunk)?
                }
            };
            next_sequence += 1;
        } else {
            progress = exec.step(&id)?;
        }
    }
}
