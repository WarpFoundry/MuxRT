//! Program selection at worker launch.
//!
//! A plan whose target declared a `program_source` asks the program cache of its compute
//! domain's family for a native program. A verified cached program that covers the declared
//! buckets and fits the plan replaces the generic worker. On a miss the generic worker serves
//! while a [`BackgroundBuild`] fills the cache inside the declared budget; the next launch of
//! the plan picks the program up. Any reason the program cannot serve the plan (no installed
//! family, no builder for the format, a manifest that does not match) keeps the generic worker;
//! the reason goes into the load evidence, never into an error.
use super::{configure_fixed_pool_in, family_of, Providers};
use anyhow::{bail, Context, Result};
use contracts::{Plan, Plugin};
use device_api::{
    choose_program, installed,
    program::{BuildBudget, SourceGraph},
    BackgroundBuild, BackgroundRequest, BuildGrant, CacheOutcome, ProgramCache, ProgramChoice,
};
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

/// The worker command chosen for a plan, the load evidence of the choice, and the background
/// build started on a cache miss.
pub(crate) struct Selection {
    pub plugin: Plugin,
    pub expected: Option<device_api::ProgramManifest>,
    pub evidence: Value,
    pub build: Option<BackgroundBuild>,
}

pub(crate) fn select_program(
    generic: Plugin,
    plan: &Plan,
    source: &Value,
    root: &Path,
    pool: Option<&str>,
) -> Selection {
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

#[allow(clippy::large_enum_variant)] // A local return value, consumed immediately.
enum Chosen {
    Program(Plugin, PathBuf, device_api::ProgramManifest),
    Building(BackgroundBuild, String),
}

fn select_in(
    providers: &'static Providers,
    cache_root: &Path,
    generic: Plugin,
    plan: &Plan,
    source: &Value,
    pool: Option<&str>,
) -> Selection {
    let mut cache = Value::Null;
    let chosen = (|| -> Result<Chosen> {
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
        let programs = ProgramCache::new(cache_root);
        let receipt = programs.lookup(provider, domain, &graph, &state_spec, &buckets)?;
        cache = receipt.to_json();
        if let CacheOutcome::Rejected { reason } = receipt.outcome {
            let build = BackgroundBuild::start(
                provider,
                programs,
                BackgroundRequest {
                    domain: domain.clone(),
                    source: graph,
                    state_spec,
                    buckets,
                },
                BuildGrant::new(Duration::from_secs(budget.seconds), budget.memory_mib),
            );
            return Ok(Chosen::Building(build, reason));
        }
        let dir = receipt
            .dir
            .context("the program cache returned no directory")?;
        let worker_plan = serde_json::to_value(plan)?;
        match choose_program(provider, domain, &dir, &state_spec, &buckets, &worker_plan) {
            ProgramChoice::Program {
                mut plugin,
                manifest,
            } => {
                if let Some(domain) = pool.filter(|_| plan.fixed_memory.is_some()) {
                    configure_fixed_pool_in(providers, &mut plugin, domain)?;
                }
                Ok(Chosen::Program(plugin, dir, manifest))
            }
            ProgramChoice::Fallback { reason } => bail!(reason),
        }
    })();
    match chosen {
        Ok(Chosen::Program(plugin, dir, manifest)) => Selection {
            plugin,
            expected: Some(manifest),
            evidence: json!({"choice": "program", "program": dir, "cache": cache}),
            build: None,
        },
        Ok(Chosen::Building(build, reason)) => Selection {
            plugin: generic,
            expected: None,
            evidence: json!({
                "choice": "fallback",
                "reason": format!("{reason}; building in the background"),
                "cache": cache,
                "background": build.to_json(),
            }),
            build: Some(build),
        },
        Err(e) => Selection {
            plugin: generic,
            expected: None,
            evidence: json!({"choice": "fallback", "reason": format!("{e:#}"), "cache": cache}),
            build: None,
        },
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
        providers: &'static Providers,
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
        let providers: Vec<Box<dyn DeviceProvider>> =
            vec![Box::new(reference::Reference::new("/bin/program-worker"))];
        Fixture {
            dir,
            providers: Box::leak(providers.into_boxed_slice()),
            source,
        }
    }

    fn select(f: &Fixture, plan: &Plan, source: &Value) -> Selection {
        let cache = f.dir.path().join("programs");
        select_in(f.providers, &cache, generic(), plan, source, None)
    }

    fn reason(s: &Selection) -> String {
        assert!(s.expected.is_none());
        assert_eq!(s.plugin.program, PathBuf::from("generic-worker"));
        assert_eq!(s.evidence["choice"], "fallback", "{}", s.evidence);
        s.evidence["reason"].as_str().unwrap().to_owned()
    }

    #[test]
    fn a_miss_builds_in_the_background_and_the_next_launch_uses_the_program() {
        let f = fixture();
        let plan = plan(reference::DOMAIN);
        let mut first = select(&f, &plan, &f.source);
        assert!(reason(&first).starts_with("not cached; building in the background"));
        assert_eq!(first.evidence["cache"]["outcome"], "rejected");
        assert_eq!(first.evidence["background"]["grant"]["seconds"], 60.0);
        let build = first.build.as_mut().unwrap();
        build.wait();
        let report = build.to_json();
        assert_eq!(report["done"], true, "{report}");
        for b in report["buckets"].as_array().unwrap() {
            assert_eq!(b["state"], "ready", "{report}");
        }
        let second = select(&f, &plan, &f.source);
        assert_eq!(second.evidence["choice"], "program", "{}", second.evidence);
        assert_eq!(second.evidence["cache"]["outcome"], "hit");
        assert!(second.build.is_none());
        let dir = Path::new(second.evidence["program"].as_str().unwrap());
        assert_eq!(
            second.expected,
            Some(device_api::ProgramManifest::read(dir).unwrap())
        );
        assert_eq!(second.plugin.program, PathBuf::from("/bin/program-worker"));
        let plan_arg = second
            .plugin
            .args
            .iter()
            .position(|a| a == "--plan")
            .unwrap()
            + 1;
        let bound: Value = serde_json::from_str(&second.plugin.args[plan_arg]).unwrap();
        assert_eq!(bound["id"], "p");
    }

    #[test]
    fn every_unservable_source_keeps_the_generic_worker() {
        let f = fixture();
        let fallback = |plan: &Plan, source: &Value| {
            let s = select(&f, plan, source);
            assert!(s.build.is_none(), "{}", s.evidence);
            reason(&s)
        };
        let ok = plan(reference::DOMAIN);
        assert!(fallback(&plan("cpu:0"), &f.source).contains("no device plugin"));
        let mut unknown = f.source.clone();
        unknown["format"] = json!("onnx");
        assert!(!fallback(&ok, &unknown).is_empty());
        let mut bare = ok.clone();
        bare.state_spec = None;
        assert!(fallback(&bare, &f.source).contains("state_spec"));
        let mut zero = f.source.clone();
        zero["buckets"] = json!([0]);
        assert!(fallback(&ok, &zero).contains("buckets"));
    }

    #[test]
    fn a_failed_background_build_leaves_the_generic_worker_in_place() {
        let f = fixture();
        let plan = plan(reference::DOMAIN);
        let mut tampered = f.source.clone();
        tampered["digest"] = json!(sha256(b"another graph"));
        let mut first = select(&f, &plan, &tampered);
        let build = first.build.as_mut().unwrap();
        build.wait();
        let report = build.to_json();
        for b in report["buckets"].as_array().unwrap() {
            assert_eq!(b["state"], "failed", "{report}");
        }
        let again = select(&f, &plan, &tampered);
        assert!(reason(&again).starts_with("not cached"));
    }
}
