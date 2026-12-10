//! Program selection at worker launch.
//!
//! A plan whose target declared a `program_source` asks the program cache of its compute
//! domain's family for a native program. Any reason the program cannot serve the plan (no
//! installed family, no builder for the format, a rejected build, a manifest that does not
//! match) keeps the generic worker; the reason goes into the load evidence, never into an error.
use super::{configure_fixed_pool_in, family_of, Providers};
use anyhow::{bail, Context, Result};
use contracts::{Plan, Plugin};
use device_api::{
    choose_program, installed,
    program::{BuildBudget, SourceGraph},
    CacheOutcome, ProgramCache, ProgramChoice,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The worker command for `plan` and the load evidence of the choice.
pub(crate) fn select_program(
    generic: Plugin,
    plan: &Plan,
    source: &Value,
    root: &Path,
    pool: Option<&str>,
) -> (Plugin, Value) {
    let cache = crate::settings::cache_dir(root).join("programs");
    select_in(installed(), &cache, generic, plan, source, pool)
}

struct Declared {
    graph: SourceGraph,
    buckets: Vec<u32>,
    budget: BuildBudget,
}

fn declared(source: &Value) -> Result<Declared> {
    let text = |key: &str| {
        source[key]
            .as_str()
            .filter(|s| !s.is_empty())
            .with_context(|| format!("program_source.{key} must be a nonempty string"))
    };
    let positive = |key: &str| {
        source["budget"][key]
            .as_u64()
            .filter(|n| *n > 0)
            .with_context(|| format!("program_source.budget.{key} must be a positive integer"))
    };
    let buckets = source["buckets"]
        .as_array()
        .filter(|b| !b.is_empty())
        .context("program_source.buckets must be a nonempty list")?
        .iter()
        .map(|b| {
            b.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|n| *n > 0)
                .context("program_source.buckets must hold positive uint32")
        })
        .collect::<Result<Vec<u32>>>()?;
    Ok(Declared {
        graph: SourceGraph {
            format: text("format")?.to_owned(),
            path: PathBuf::from(text("graph")?),
            digest: text("digest")?.to_owned(),
        },
        buckets,
        budget: BuildBudget {
            seconds: positive("seconds")?,
            memory_mib: positive("memory_mib")?,
        },
    })
}

fn select_in(
    providers: &Providers,
    cache_root: &Path,
    generic: Plugin,
    plan: &Plan,
    source: &Value,
    pool: Option<&str>,
) -> (Plugin, Value) {
    let mut cache = Value::Null;
    let chosen = (|| -> Result<(Plugin, PathBuf)> {
        let domain = plan
            .compute
            .first()
            .context("a program source needs a compute queue")?;
        let provider = family_of(providers, domain)
            .with_context(|| format!("no device plugin is installed for {domain}"))?;
        let Declared {
            graph,
            buckets,
            budget,
        } = declared(source)?;
        let state_spec = serde_json::to_value(
            plan.state_spec
                .as_ref()
                .context("a program source needs the plan state_spec")?,
        )?;
        let receipt = ProgramCache::new(cache_root).resolve(
            provider,
            domain,
            graph,
            state_spec.clone(),
            buckets.clone(),
            budget,
            &mut |_| {},
        )?;
        cache = receipt.to_json();
        if let CacheOutcome::Rejected { reason } = &receipt.outcome {
            bail!("program build was rejected: {reason}");
        }
        let dir = receipt
            .dir
            .context("the program cache returned no directory")?;
        let worker_plan = serde_json::to_value(plan)?;
        match choose_program(provider, domain, &dir, &state_spec, &buckets, &worker_plan) {
            ProgramChoice::Program { mut plugin, .. } => {
                if let Some(domain) = pool.filter(|_| plan.fixed_memory.is_some()) {
                    configure_fixed_pool_in(providers, &mut plugin, domain)?;
                }
                Ok((plugin, dir))
            }
            ProgramChoice::Fallback { reason } => bail!(reason),
        }
    })();
    match chosen {
        Ok((plugin, dir)) => (
            plugin,
            json!({"choice": "program", "program": dir, "cache": cache}),
        ),
        Err(e) => (
            generic,
            json!({"choice": "fallback", "reason": format!("{e:#}"), "cache": cache}),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use device_api::{program::sha256, reference, DeviceProvider};
    use std::fs;

    fn plan(compute: &str) -> Plan {
        serde_json::from_value(json!({
            "id": "p", "model": "m", "tasks": [], "plugin": "w", "compute": [compute],
            "resident_mib": {}, "session_mib": {}, "work_mib": {}, "options": {},
            "state_spec": {"groups": [{"kind": "paged_kv", "layers": 8, "page_tokens": 16,
                "bytes_per_token": 4096, "dtype": "bf16", "format": "kv-hnd"}]},
        }))
        .unwrap()
    }

    fn generic() -> Plugin {
        serde_json::from_value(json!({"program": "generic-worker"})).unwrap()
    }

    struct Fixture {
        dir: tempfile::TempDir,
        providers: Vec<Box<dyn DeviceProvider>>,
        source: Value,
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let graph = dir.path().join("graph.bin");
        fs::write(&graph, b"reference graph").unwrap();
        let source = json!({
            "format": reference::SOURCE_FORMAT, "graph": graph,
            "digest": sha256(b"reference graph"), "buckets": [1, 8],
            "budget": {"seconds": 60, "memory_mib": 64},
        });
        Fixture {
            dir,
            providers: vec![Box::new(reference::Reference::new("/bin/program-worker"))],
            source,
        }
    }

    fn select(f: &Fixture, plan: &Plan, source: &Value) -> (Plugin, Value) {
        let cache = f.dir.path().join("programs");
        select_in(&f.providers, &cache, generic(), plan, source, None)
    }

    #[test]
    fn a_declared_source_is_built_once_and_then_reused() {
        let f = fixture();
        let plan = plan(reference::DOMAIN);
        let (first, evidence) = select(&f, &plan, &f.source);
        assert_eq!(evidence["choice"], "program", "{evidence}");
        assert_eq!(evidence["cache"]["outcome"], "rebuilt");
        assert_eq!(first.program, PathBuf::from("/bin/program-worker"));
        let plan_arg = first.args.iter().position(|a| a == "--plan").unwrap() + 1;
        let bound: Value = serde_json::from_str(&first.args[plan_arg]).unwrap();
        assert_eq!(bound["id"], "p");
        let (second, evidence) = select(&f, &plan, &f.source);
        assert_eq!(evidence["cache"]["outcome"], "hit", "{evidence}");
        assert_eq!(second.args, first.args);
    }

    #[test]
    fn every_unservable_source_keeps_the_generic_worker() {
        let f = fixture();
        let fallback = |plan: &Plan, source: &Value| {
            let (plugin, evidence) = select(&f, plan, source);
            assert_eq!(plugin.program, PathBuf::from("generic-worker"));
            assert_eq!(evidence["choice"], "fallback", "{evidence}");
            evidence["reason"].as_str().unwrap().to_owned()
        };
        let ok = plan(reference::DOMAIN);
        assert!(fallback(&plan("cpu:0"), &f.source).contains("no device plugin"));
        let mut unknown = f.source.clone();
        unknown["format"] = json!("onnx");
        assert!(!fallback(&ok, &unknown).is_empty());
        let mut tampered = f.source.clone();
        tampered["digest"] = json!(sha256(b"another graph"));
        assert!(fallback(&ok, &tampered).contains("rejected"));
        let mut bare = ok.clone();
        bare.state_spec = None;
        assert!(fallback(&bare, &f.source).contains("state_spec"));
        let mut zero = f.source.clone();
        zero["buckets"] = json!([0]);
        assert!(fallback(&ok, &zero).contains("buckets"));
    }
}
