//! Launch the optional offline builder. Serving never resolves this directory.
use anyhow::{ensure, Context, Result};
use std::{env, os::unix::process::CommandExt, process::Command};

const USAGE: &str =
    "muxrt import --graph SOURCE NEW_DIRECTORY [--plan FILE] [--batch-size N] [--max-sessions N]";

fn usage() {
    println!("{USAGE}");
    #[cfg(feature = "checkpoint-providers")]
    println!("muxrt import CHECKPOINT NEW_DIRECTORY --graph SOURCE [--plan FILE] [--batch-size N] [--max-sessions N]");
}

pub(super) fn builder(entry: &str) -> Result<Command> {
    let root = env::current_exe()?
        .parent()
        .context("missing installation directory")?
        .join("../libexec/muxrt-graph");
    let builder = root.join(entry);
    ensure!(
        builder.join("__main__.py").is_file() && root.join("worker").is_file(),
        "install the matching muxrt-graph-builder archive alongside bin/muxrt"
    );
    let mut command = Command::new("python3");
    command.args(["-I", "-B"]).arg(builder);
    Ok(command)
}

pub(super) fn dispatch() -> Result<bool> {
    let mut args = env::args_os().skip(1);
    let Some(command) = args.next() else {
        return Ok(false);
    };
    if command == "--help" || command == "-h" {
        usage();
    } else if command == "import" {
        if let Some(mode) = args.next() {
            if mode == "--graph" {
                return Err(builder("")?.args(args).exec())
                    .context("cannot start python3 for offline graph import");
            }
            #[cfg(not(feature = "checkpoint-providers"))]
            ensure!(mode == "--help", "expected {USAGE}");
            #[cfg(feature = "checkpoint-providers")]
            if mode != "--help" {
                let local: Vec<_> = env::args().skip(2).collect();
                if !local[0].starts_with('@') {
                    super::checkpoint::import_local(&local)?;
                    return Ok(true);
                }
            }
            if mode == "--help" && args.next().is_none() {
                usage();
                // The full product also lists checkpoint import options.
                return Ok(!cfg!(feature = "native-chat"));
            }
        }
    }
    Ok(false)
}
