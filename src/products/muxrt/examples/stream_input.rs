//! Feed caller-provided chunks whenever a plugin requests input. JSONL starts with a Request.
use anyhow::{ensure, Context, Result};
use muxrt::{load_catalog, Executor};
use std::{env, io, path::Path};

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
    muxrt::stream_jsonl(&mut exec, io::stdin().lock(), io::stdout().lock(), reuse)
}
