//! The command-line front end. Products choose the binary name and install devices first.
use anyhow::{bail, ensure, Context, Result};
use std::{
    env,
    path::{Path, PathBuf},
    thread,
    time::Duration,
};

/// Run the CLI as `name`. Device providers must already be installed.
pub fn run(name: &str) -> Result<()> {
    let args: Vec<_> = env::args().collect();
    let usage = format!("{name} resolve DEPLOYMENT | {name} tune DEPLOYMENT BATCH.json | {name} prepare DEPLOYMENT [PLAN ...] | {name} run CATALOG | {name} stream CATALOG [PLAN] [--reuse] [--turns N] | {name} serve CATALOG SOCKET | {name} start SOCKET PLAN | {name} stop SOCKET PLAN");
    match args.get(1).map(String::as_str) {
        Some("--version" | "-V") => {
            let version = option_env!("MUXRT_RELEASE_VERSION").unwrap_or(env!("CARGO_PKG_VERSION"));
            println!("MuxRT {version}");
            return Ok(());
        }
        Some("--help" | "-h") => {
            println!("{usage}");
            return Ok(());
        }
        _ => (),
    }
    if args.get(1).is_some_and(|arg| arg == "stream") {
        return stream(name, &args[2..]);
    }
    if args.get(1).is_some_and(|arg| arg == "materialize-worker") {
        #[derive(serde::Deserialize)]
        struct Input {
            worker: contracts::Plugin,
            plan: crate::Plan,
            root: PathBuf,
        }
        let input: Input = serde_json::from_reader(std::io::stdin().lock())?;
        let (worker, plan) = crate::prepare_worker(&input.worker, &input.plan, &input.root)?;
        println!(
            "{}",
            serde_json::json!({"worker": worker, "options": plan.options})
        );
        return Ok(());
    }
    if args.get(1).is_some_and(|arg| arg == "resolve-cloud") {
        let request: serde_json::Value = serde_json::from_reader(std::io::stdin().lock())?;
        let catalog = crate::resolve_cloud(
            request["deployment"].clone(),
            request["inventory"].clone(),
            Path::new(
                request["root"]
                    .as_str()
                    .context("missing deployment root")?,
            ),
            &request["extension"],
        )?;
        println!("{catalog}");
        return Ok(());
    }
    ensure!(args.len() >= 3, "{usage}");
    if args[1] == "tune" {
        ensure!(args.len() == 4, "{name} tune DEPLOYMENT BATCH.json");
        let report = crate::deployment::tune(Path::new(&args[2]), Path::new(&args[3]))?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    if args[1] == "prepare" {
        let path = Path::new(&args[2]).canonicalize()?;
        let catalog = crate::load_catalog(&path)?;
        let root = path.parent().context("catalog parent")?;
        let receipt = crate::prepare_catalog_releases(&catalog, root, &args[3..])?;
        println!("{}", serde_json::to_string_pretty(&receipt)?);
        return Ok(());
    }
    if args[1] == "resolve" {
        println!(
            "{}",
            serde_json::to_string_pretty(&crate::load_catalog(Path::new(&args[2]))?)?
        );
        return Ok(());
    }
    if args[1] == "stop" {
        let client = crate::Client(PathBuf::from(&args[2]));
        println!(
            "{}",
            client.stop_model(
                args.get(3)
                    .with_context(|| format!("{name} stop SOCKET PLAN"))?
            )?
        );
        return Ok(());
    }
    if args[1] == "start" {
        let client = crate::Client(PathBuf::from(&args[2]));
        let plan = args
            .get(3)
            .with_context(|| format!("{name} start SOCKET PLAN"))?;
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
    let scheduler = env::var_os("MUXRT_POLICY")
        .or_else(|| env::var_os("EDGE_POLICY"))
        .map(|value| {
            let name = value.to_str().context("scheduler name is not UTF-8")?;
            serde_json::from_value(serde_json::Value::String(name.to_owned()))
                .with_context(|| format!("unknown policy {name}"))
        })
        .transpose()?;
    let socket = match args[1].as_str() {
        "run" => None,
        "serve" => Some(Path::new(args.get(3).context("missing Unix socket path")?)),
        _ => bail!("expected run or serve"),
    };
    crate::service::run(Path::new(&args[2]), socket, scheduler)
}

fn stream(name: &str, args: &[String]) -> Result<()> {
    let usage =
        format!("{name} stream CATALOG [PLAN] [--reuse] [--turns N] < requests-and-chunks.jsonl");
    if args.len() == 1 && matches!(args[0].as_str(), "-h" | "--help") {
        println!("{usage}");
        return Ok(());
    }
    let (args, limit) = match args {
        [rest @ .., flag, value] if flag == "--turns" => {
            let n = value.parse::<u64>().context("invalid --turns")?;
            ensure!((1..=16).contains(&n), "expected --turns 1..16");
            (rest, Some(n))
        }
        _ => (args, None),
    };
    let reuse = args.last().is_some_and(|s| s == "--reuse");
    let params = &args[..args.len() - usize::from(reuse)];
    ensure!(
        (1..=2).contains(&params.len()) && !params.iter().any(|s| s.starts_with("--")),
        "{usage}"
    );
    let path = Path::new(&params[0]).canonicalize()?;
    let catalog = crate::load_catalog(&path)?;
    crate::with_stream_placement(&catalog, || {
        let limit = limit.unwrap_or_else(|| catalog.direct_stream.map_or(1, |s| s.turns));
        let plan = match (params.get(1), catalog.plans.as_slice()) {
            (Some(id), _) => id,
            (None, [only]) => &only.id,
            (None, []) => bail!("catalog contains no plans"),
            (None, _) => bail!("multiple plans available, specify PLAN from {name} resolve"),
        };
        let mut exec =
            crate::Executor::load(&catalog, plan, path.parent().context("catalog parent")?)?;
        crate::stream::stream_with_turns(
            &mut exec,
            std::io::stdin().lock(),
            std::io::stdout().lock(),
            reuse,
            limit,
        )
    })
}
