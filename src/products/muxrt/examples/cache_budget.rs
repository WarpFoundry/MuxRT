//! Replay a host-controlled KV release and grant on a single admitted direct executor.
use anyhow::{ensure, Context, Result};
use muxrt::{Catalog, Executor, Request};
use serde_json::json;
use std::{env, fs, path::Path};

fn main() -> Result<()> {
    muxrt::install_builtin_devices()?;
    let args = env::args().collect::<Vec<_>>();
    ensure!(args.len() == 2, "cache_budget SINGLE_PAGED_QWEN_CATALOG");
    let path = Path::new(&args[1]).canonicalize()?;
    let catalog: Catalog = serde_json::from_slice(&fs::read(&path)?)?;
    let plan = catalog.plans.first().context("missing plan")?;
    let domain = plan.compute.first().context("missing GPU")?.clone();
    let pool = plan.options["kv_pool_mib"]
        .as_u64()
        .context("missing KV pool")?;
    ensure!(
        pool == 8 && plan.cache_growth_mib.is_empty() && plan.context >= 640,
        "requires an 8 MiB pool and 640-token context"
    );
    let request: Request =
        serde_json::from_value(json!({"id":"sample","model":plan.model,"task":"next-token",
        "input":{"input_ids":(40..650).collect::<Vec<u32>>(),"select_ids":[17,18,19]}}))?;
    let plan_id = plan.id.clone();
    let mut exec = Executor::load(&catalog, &plan_id, path.parent().context("invalid path")?)?;
    let unused = exec.revoke_pool(&domain, pool + 1)?;
    ensure!(
        unused == pool && exec.revoke_pool(&domain, 1)? == 0,
        "unexpected unused quota"
    );
    exec.grant_cache(&domain, unused)?;
    let mut step = exec.start(request.clone())?;
    let reference = loop {
        if let Some(output) = step.output {
            break output;
        }
        step = exec.step(&request.id)?;
    };
    let mut step = exec.start(request.clone())?;
    let report = exec.trim_memory(&domain, 3)?;
    ensure!(
        report["page_released_mib"] == 3,
        "expected released pages: {report}"
    );
    ensure!(
        exec.grant_cache(&domain, 4).is_err(),
        "accepted grant beyond ceiling"
    );
    let mut grants = Vec::new();
    let output = loop {
        if let Some(output) = step.output {
            break output;
        }
        if step.phase == "cache_wait" {
            let mib = step.telemetry["requested_cache_mib"]
                .as_u64()
                .context("missing cache request")?;
            let pending = exec.step(&request.id)?;
            ensure!(
                pending.phase == "cache_wait"
                    && pending.tokens == 0
                    && pending.telemetry == step.telemetry,
                "session changed before grant"
            );
            exec.grant_cache(&domain, mib)?;
            grants.push(mib);
        }
        step = exec.step(&request.id)?;
    };
    ensure!(
        !grants.is_empty() && output == reference,
        "restored result differs"
    );
    println!(
        "{}",
        json!({"revoked_unused_mib":unused,"trim":report,"granted_mib":grants,"equal":true,"output":output})
    );
    Ok(())
}
