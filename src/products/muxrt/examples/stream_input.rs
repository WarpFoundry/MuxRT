//! Feed caller-provided chunks whenever a plugin requests input. JSONL starts with a Request.
use anyhow::{ensure, Context, Result};
use muxrt::{load_catalog, Executor};
use std::{
    env,
    io::{self, BufRead},
    path::Path,
};

fn main() -> Result<()> {
    muxrt::with_cpu_placement(run)
}

fn run() -> Result<()> {
    muxrt::install_builtin_devices()?;
    let args = env::args().collect::<Vec<_>>();
    let reuse = args.len() == 4 && args[3] == "--reuse";
    ensure!(
        args.len() == 3 || reuse,
        "stream_input CATALOG PLAN [--reuse] < requests-and-chunks.jsonl"
    );
    let path = Path::new(&args[1]).canonicalize()?;
    let cat = load_catalog(&path)?;
    let mut exec = Executor::load(&cat, &args[2], path.parent().context("missing directory")?)?;
    let mut lines = io::stdin().lock().lines();
    let mut line = lines.next().context("missing request")??;
    loop {
        let job: muxrt::Request = serde_json::from_str(&line)?;
        let trace = reuse && job.trace;
        let id = job.id.clone();
        let mut steps = Vec::new();
        let mut step = exec.start(job)?;
        loop {
            if trace {
                steps.push(serde_json::json!({"phase":step.phase,"resources":step.telemetry}));
            }
            if let Some(output) = step.output {
                let mut reply = serde_json::json!({"ok":output});
                if trace {
                    reply["trace"] = steps.into();
                }
                println!("{reply}");
                break;
            }
            step = if let Some(boundary) = step.input_boundary {
                println!("{}", serde_json::json!({"partial":boundary.update}));
                let chunk = serde_json::from_str(
                    &lines.next().context("stream ended before final input")??,
                )?;
                exec.append_input(&id, chunk)?
            } else {
                exec.step(&id)?
            };
        }
        if !reuse {
            break;
        }
        let Some(next) = lines.next() else { break };
        line = next?;
    }
    Ok(())
}
