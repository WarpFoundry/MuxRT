mod service;

use anyhow::{bail, ensure, Context, Result};
use dispatch::policy::{Interactive, Policy, RoundRobin};
use std::{
    env,
    path::{Path, PathBuf},
    thread,
    time::Duration,
};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    ensure!(
        args.len() >= 3,
        "edge run CATALOG | edge serve CATALOG SOCKET"
    );
    if args[1] == "stop" {
        let client = edge::Client(PathBuf::from(&args[2]));
        println!(
            "{}",
            client.stop_model(args.get(3).context("edge stop SOCKET PLAN")?)?
        );
        return Ok(());
    }
    if args[1] == "start" {
        let client = edge::Client(PathBuf::from(&args[2]));
        let plan = args.get(3).context("edge start SOCKET PLAN")?;
        client.start_model(plan)?;
        loop {
            let state = client.instances()?["instances"][plan].clone();
            match state["state"].as_str() {
                Some("ready" | "busy") => {
                    println!("{state}");
                    return Ok(());
                }
                Some("unloaded" | "backoff") => bail!("model start did not complete: {state}"),
                _ => thread::sleep(Duration::from_millis(50)),
            }
        }
    }
    let policy: Box<dyn Policy> = match env::var("EDGE_POLICY").as_deref() {
        Ok("round-robin") => Box::new(RoundRobin),
        Ok("interactive") | Err(_) => Box::new(Interactive),
        Ok(v) => bail!("unknown policy {v}"),
    };
    let socket = match args[1].as_str() {
        "run" => None,
        "serve" => Some(Path::new(args.get(3).context("missing Unix socket path")?)),
        _ => bail!("expected run or serve"),
    };
    service::run(Path::new(&args[2]), socket, policy)
}
