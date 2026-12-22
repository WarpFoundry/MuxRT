//! Compare direct and shared greedy generation for a single imported deployment.
use anyhow::{ensure, Context, Result};
use muxrt::{load_catalog, Client, Executor, Request};
use serde_json::{json, Value};
use std::{
    env, fs,
    path::PathBuf,
    process::{Child, Command},
    thread,
    time::{Duration, Instant},
};

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn main() -> Result<()> {
    let [host, deploy, inputs]: [PathBuf; 3] = env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected HOST DEPLOYMENT PROMPTS_JSON"))?;
    let prompts: Vec<Vec<u32>> = serde_json::from_slice(&fs::read(inputs)?)?;
    ensure!(
        !prompts.is_empty() && prompts.iter().all(|p| !p.is_empty()),
        "empty input"
    );
    muxrt::install_builtin_devices()?;
    let path = deploy.canonicalize()?;
    let catalog = load_catalog(&path)?;
    ensure!(catalog.plans.len() == 1, "expected one deployment plan");
    let plan = &catalog.plans[0];
    let jobs = prompts.iter().enumerate().map(|(i,prompt)| {
        serde_json::from_value::<Request>(json!({"model":plan.model,"id":i.to_string(),"task":"generate",
            "input":{"input_ids":prompt,"temperature":0,"top_k":1,"max_new_tokens":8,"return_logprobs":true}}))
    }).collect::<Result<Vec<_>,_>>()?;
    let answers = muxrt::with_stream_placement(&catalog, || {
        let mut exec = Executor::load(
            &catalog,
            &plan.id,
            path.parent().context("deployment directory")?,
        )?;
        let mut outputs = Vec::new();
        for job in &jobs {
            let result = exec.complete(job.clone())?;
            ensure!(
                result["token_ids"]
                    .as_array()
                    .is_some_and(|v| v.len() == 8 && v.iter().all(Value::is_u64))
                    && result["token_logprobs"]
                        .as_array()
                        .is_some_and(|v| v.len() == 8
                            && v.iter().all(|x| x.as_f64().is_some_and(|n| n <= 0.0))),
                "invalid greedy response {result}"
            );
            outputs.push(result);
        }
        Ok(outputs)
    })?;
    let temp = tempfile::tempdir()?;
    let client = Client(temp.path().join("verify.sock"));
    let mut server = Server(
        Command::new(host)
            .arg("serve")
            .arg(path)
            .arg(&client.0)
            .spawn()?,
    );
    let start = Instant::now();
    while client.instances().is_err() {
        ensure!(server.0.try_wait()?.is_none(), "server exited");
        ensure!(
            start.elapsed() < Duration::from_secs(60),
            "server startup timed out"
        );
        thread::sleep(Duration::from_millis(25));
    }
    for (job, expected) in jobs.iter().zip(&answers).rev() {
        let result = client.submit(job)?;
        ensure!(
            result["id"] == job.id && result["ok"] == *expected,
            "different service output for {}: {result}",
            job.id
        );
    }
    println!(
        "{}",
        json!({"orders":["direct","service_reverse"],"answers":answers})
    );
    Ok(())
}
