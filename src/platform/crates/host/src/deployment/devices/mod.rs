//! The host side of device plugins: inventory assembly and per-domain dispatch.
//!
//! The host never names a device family. Products install their providers through
//! [`device_api::install`]; every helper here finds a domain's family among the installed
//! providers, and each `*_in` variant takes the provider list explicitly so it can be tested.
use anyhow::{ensure, Context, Result};
use contracts::{Memory, Plugin};
pub(super) use device_api::NativeTarget;
use device_api::{installed, DeviceProvider};
use serde_json::{json, Value};
use std::collections::BTreeMap;
mod program;
pub(crate) use program::select_program;

type Providers = [Box<dyn DeviceProvider>];

fn family_of<'a>(providers: &'a Providers, domain: &str) -> Option<&'a dyn DeviceProvider> {
    let (family, _) = domain.split_once(':')?;
    providers
        .iter()
        .find(|p| p.family() == family)
        .map(|p| p.as_ref())
}

/// The placement class of an installed family's queue.
pub(crate) fn accelerator_class(domain: &str) -> Option<&'static str> {
    family_of(installed(), domain).map(|p| p.class())
}

/// Whether the domain's family pins fixed-memory workers to a physical pool.
pub(crate) fn has_fixed_pool(domain: &str) -> bool {
    family_of(installed(), domain).is_some_and(|p| p.has_fixed_pool())
}

/// Identity probes, calibration and inference must see the same fixed placement.
pub(crate) fn configure_fixed_pool(command: &mut Plugin, domain: &str) -> Result<()> {
    configure_fixed_pool_in(installed(), command, domain)
}

fn configure_fixed_pool_in(
    providers: &Providers,
    command: &mut Plugin,
    domain: &str,
) -> Result<()> {
    let provider = family_of(providers, domain)
        .filter(|p| p.has_fixed_pool())
        .with_context(|| format!("invalid fixed pool domain {domain}"))?;
    provider.configure_fixed_pool(command, domain)
}

/// Free MiB of the requested device domains whose family can report it.
pub(crate) fn free_memory(devices: &Memory, result: &mut Memory) {
    free_memory_in(installed(), devices, result)
}

fn free_memory_in(providers: &Providers, devices: &Memory, result: &mut Memory) {
    for provider in providers {
        if devices
            .keys()
            .any(|d| family_of(providers, d).is_some_and(|p| p.id() == provider.id()))
        {
            provider.free_memory(devices, result);
        }
    }
}

/// Per-process device memory in a domain, or `None` when its family cannot attribute it.
pub(crate) fn process_usage(domain: &str) -> Option<Result<BTreeMap<u32, u64>>> {
    family_of(installed(), domain)?.process_usage(domain)
}

/// Driver identity of every installed family, in registration order.
pub(crate) fn driver_identity() -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for provider in installed() {
        bytes.extend(provider.driver_identity()?);
    }
    Ok(bytes)
}

pub(super) fn native_target(
    queue: &Value,
    target: &Value,
    extension: &Value,
) -> Option<NativeTarget> {
    native_target_in(installed(), queue, target, extension)
}

fn native_target_in(
    providers: &Providers,
    queue: &Value,
    target: &Value,
    extension: &Value,
) -> Option<NativeTarget> {
    let id = queue["provider"].as_str()?;
    // Older catalog adapters supplied only paths. Their Python registry knows the IDs.
    let legacy_overrides = extension.get("provider_overrides").is_none()
        && extension["device_plugins"]
            .as_array()
            .is_some_and(|paths| !paths.is_empty());
    if legacy_overrides || extension["provider_overrides"].get(id).is_some() {
        return None;
    }
    providers
        .iter()
        .find(|p| id == p.id())?
        .native_target(target)
}

pub(super) fn discover() -> Result<(Value, Value)> {
    let host_mib = crate::probe::host_memory_mib("MemTotal:").context("host memory unavailable")?;
    let mut inventory = json!({
        "version":1, "live_probe":true, "gpu_reserve_mib":128, "devices":{"cpu:0":host_mib}, "features":{},
        "compute_devices":{}, "compute_probes":{}, "plugins":{}, "plans":[], "prewarm":[]
    });
    if let Some(plugin) = device_api::settings::text("DEVICE_INVENTORY") {
        let output = std::process::Command::new("timeout")
            .args(["10s", &plugin])
            .output()
            .context("start device inventory plugin")?;
        ensure!(
            output.status.success(),
            "device inventory plugin failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
        let report: Value = serde_json::from_slice(&output.stdout)?;
        for key in ["devices", "compute_devices"] {
            inventory[key] = report
                .get(key)
                .filter(|v| v.is_object())
                .with_context(|| format!("inventory requires {key}"))?
                .clone();
        }
        for key in [
            "features",
            "memory_probes",
            "compute_probes",
            "device_probe_errors",
        ] {
            if let Some(value) = report.get(key) {
                inventory[key] = value.clone()
            }
        }
        let mut extension = Value::Null;
        if let Some(overrides) = report.get("provider_overrides") {
            let entries = overrides
                .as_object()
                .context("provider_overrides must map provider IDs to entry files")?;
            for (id, file) in entries {
                ensure!(
                    !id.is_empty()
                        && file
                            .as_str()
                            .is_some_and(|p| std::path::Path::new(p).is_absolute()),
                    "device provider {id} needs an absolute entry file"
                );
            }
            extension = json!({"provider_overrides": overrides});
        }
        return Ok((inventory, extension));
    }
    for provider in installed() {
        if let Err(err) = provider.discover(&mut inventory) {
            inventory["device_probe_errors"][provider.id()] = json!(err.to_string())
        }
    }
    Ok((inventory, Value::Null))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static SAMPLED: AtomicUsize = AtomicUsize::new(0);

    /// A pooled family that also binds one native target format.
    struct Pooled;
    impl DeviceProvider for Pooled {
        fn id(&self) -> &'static str {
            "pooled"
        }
        fn family(&self) -> &'static str {
            "pool"
        }
        fn class(&self) -> &'static str {
            "gpu"
        }
        fn discover(&self, _: &mut Value) -> Result<()> {
            Ok(())
        }
        fn native_target(&self, target: &Value) -> Option<NativeTarget> {
            target["native"].as_bool()?.then_some(NativeTarget {
                plugin: "pooled",
                worker: || "w".into(),
                bind: |_, _, _, _| Ok(None),
            })
        }
        fn has_fixed_pool(&self) -> bool {
            true
        }
        fn configure_fixed_pool(&self, command: &mut Plugin, domain: &str) -> Result<()> {
            command.env.insert("POOL".into(), domain.into());
            Ok(())
        }
        fn free_memory(&self, _: &Memory, _: &mut Memory) {
            SAMPLED.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct Plain;
    impl DeviceProvider for Plain {
        fn id(&self) -> &'static str {
            "plain"
        }
        fn family(&self) -> &'static str {
            "acc"
        }
        fn class(&self) -> &'static str {
            "npu"
        }
        fn discover(&self, _: &mut Value) -> Result<()> {
            Ok(())
        }
    }

    fn providers() -> Vec<Box<dyn DeviceProvider>> {
        vec![Box::new(Pooled), Box::new(Plain)]
    }

    #[test]
    fn families_are_found_by_domain_prefix_only() {
        let all = providers();
        let class = |d| family_of(&all, d).map(|p| p.class());
        assert_eq!(class("pool:GPU-1"), Some("gpu"));
        assert_eq!(class("acc:0000:00:0b.0"), Some("npu"));
        assert_eq!(class("cpu:0"), None);
        assert_eq!(class("pool"), None);
        let mut plugin: Plugin = serde_json::from_value(json!({"program": "w"})).unwrap();
        assert!(configure_fixed_pool_in(&all, &mut plugin, "acc:0").is_err());
        assert!(configure_fixed_pool_in(&all, &mut plugin, "cpu:0").is_err());
        configure_fixed_pool_in(&all, &mut plugin, "pool:GPU-1").unwrap();
        assert_eq!(plugin.env["POOL"], "pool:GPU-1");
        assert!(family_of(&all, "acc:0")
            .unwrap()
            .process_usage("acc:0")
            .is_none());
    }

    #[test]
    fn free_memory_samples_only_families_that_were_requested() {
        let all = providers();
        let mut result = Memory::new();
        free_memory_in(&all, &Memory::from([("acc:0".into(), 1)]), &mut result);
        assert_eq!(SAMPLED.load(Ordering::SeqCst), 0);
        free_memory_in(&all, &Memory::from([("pool:0".into(), 1)]), &mut result);
        assert_eq!(SAMPLED.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn native_bindings_require_both_the_provider_and_its_target_format() {
        let all = providers();
        let bind = |queue: &Value, target: &Value, extension: &Value| {
            native_target_in(&all, queue, target, extension)
        };
        let queue = json!({"provider": "pooled"});
        let graph = json!({"native": true});
        assert_eq!(bind(&queue, &graph, &Value::Null).unwrap().plugin, "pooled");
        for other in ["plain", "external"] {
            assert!(bind(&json!({"provider": other}), &graph, &Value::Null).is_none());
        }
        let replaced = json!({"provider_overrides": {"pooled": "/devices/alternative.py"}});
        assert!(bind(&queue, &graph, &replaced).is_none());
        let unrelated = json!({"provider_overrides": {"external": "/devices/other.py"}});
        assert!(bind(&queue, &graph, &unrelated).is_some());
        let legacy = json!({"device_plugins": ["/devices/alternative.py"]});
        assert!(bind(&queue, &graph, &legacy).is_none());
        assert!(bind(&queue, &json!({"native": false}), &Value::Null).is_none());
    }
}
