//! The contract between the host and native device plugins.
//!
//! A device plugin reports inventory, health probes and native target formats for one device
//! family. The host never names a vendor: a product composes the plugins it ships and calls
//! [`install`] once at startup; the host then reaches every family through [`installed`].
//! Programs generated on the target device go through the interfaces in [`program`].
use anyhow::{bail, ensure, Result};
use contracts::{Memory, Plugin};
use serde_json::Value;
use std::{collections::BTreeMap, path::PathBuf, sync::OnceLock};

pub mod background;
pub mod cache;
pub mod process;
pub mod program;
pub mod reference;

pub use background::{
    BackgroundBuild, BackgroundRequest, BucketState, BuildGrant, BuildProgress, Route,
    SwitchReceipt,
};
pub use cache::{CacheKey, CacheOutcome, CacheReceipt, ProgramCache};
pub use program::{
    choose_program, DeviceFingerprint, Fingerprint, OperatorImpl, OperatorProvider, ProgramBuilder,
    ProgramChoice, ProgramExecutor, ProgramManifest, ProgramReceipt,
};

/// The worker contract a provider supplies for a target format it executes natively.
pub struct NativeTarget {
    /// Provider ID recorded in the plan.
    pub plugin: &'static str,
    /// Resolves the native worker program.
    pub worker: fn() -> PathBuf,
    /// Binds `(target, queue, release, plan)` to worker options, or `None` when the queue cannot
    /// run the target.
    pub bind: fn(&Value, &Value, &Value, &mut Value) -> Result<Option<Value>>,
}

/// One device family. Optional capabilities default to "not supported".
pub trait DeviceProvider: Send + Sync {
    /// Provider ID written to `compute_devices[*].provider`.
    fn id(&self) -> &'static str;
    /// Domain family (`<family>:<device>`) of the queues this provider reports.
    fn family(&self) -> &'static str;
    /// Placement class a row may request instead of an exact queue.
    fn class(&self) -> &'static str;
    /// Adds this family's devices, features and probes to the inventory.
    fn discover(&self, inventory: &mut Value) -> Result<()>;
    /// Handle a provider-owned, internally time-bounded readiness command.
    /// Return None to use the host's external command runner.
    fn compute_health(
        &self,
        _command: &Plugin,
    ) -> Option<Result<BTreeMap<String, contracts::QueueHealth>>> {
        None
    }
    /// The native worker contract for `target`, when this provider executes its format.
    fn native_target(&self, _target: &Value) -> Option<NativeTarget> {
        None
    }
    /// Whether fixed-memory workers are pinned to one physical pool.
    fn has_fixed_pool(&self) -> bool {
        false
    }
    /// Pins a worker to the pool of `domain`.
    fn configure_fixed_pool(&self, _command: &mut Plugin, domain: &str) -> Result<()> {
        bail!("invalid fixed pool domain {domain}")
    }
    /// Adds free MiB for the requested domains of this family.
    fn free_memory(&self, _devices: &Memory, _result: &mut Memory) {}
    /// Device memory each process holds in one domain, keyed by PID, when attributable.
    fn process_usage(&self, _domain: &str) -> Option<Result<BTreeMap<u32, u64>>> {
        None
    }
    /// Bytes that change when the active driver changes.
    fn driver_identity(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    /// Identifies the accelerator and software stack behind each domain.
    fn fingerprint(&self) -> Option<&dyn DeviceFingerprint> {
        None
    }
    /// Builders that turn source graphs into programs for this family, in preference order.
    fn builders(&self) -> Vec<&dyn ProgramBuilder> {
        Vec::new()
    }
    /// Binds built programs to workers.
    fn executor(&self) -> Option<&dyn ProgramExecutor> {
        None
    }
    /// Generic operators this family implements.
    fn operators(&self) -> Option<&dyn OperatorProvider> {
        None
    }
}

/// Settings shared by the host and plugins, including the ABI 1 `EDGE_` names.
pub mod settings {
    /// `MUXRT_<suffix>`, falling back to the ABI 1 name `EDGE_<suffix>`.
    pub fn value(suffix: &str) -> Option<std::ffi::OsString> {
        std::env::var_os(format!("MUXRT_{suffix}"))
            .or_else(|| std::env::var_os(format!("EDGE_{suffix}")))
    }

    pub fn text(suffix: &str) -> Option<String> {
        value(suffix)?.into_string().ok()
    }
}

static REGISTRY: OnceLock<Vec<Box<dyn DeviceProvider>>> = OnceLock::new();

/// Registers the device plugins of this process. Products call it once, before any discovery.
pub fn install(providers: Vec<Box<dyn DeviceProvider>>) -> Result<()> {
    check(&providers)?;
    REGISTRY
        .set(providers)
        .map_err(|_| anyhow::anyhow!("device providers are already installed"))
}

/// The installed providers in registration order; empty when the product installed none.
pub fn installed() -> &'static [Box<dyn DeviceProvider>] {
    REGISTRY.get().map_or(&[], Vec::as_slice)
}

/// IDs and families must be unique: the host finds a provider by either.
pub fn check(providers: &[Box<dyn DeviceProvider>]) -> Result<()> {
    for (i, p) in providers.iter().enumerate() {
        ensure!(
            !p.id().is_empty() && !p.family().is_empty() && !p.family().contains(':'),
            "device provider {:?} needs an ID and a family without ':'",
            p.id()
        );
        for q in &providers[..i] {
            ensure!(
                p.id() != q.id(),
                "device provider {} is installed twice",
                p.id()
            );
            ensure!(
                p.family() != q.family(),
                "device providers {} and {} both claim family {}",
                q.id(),
                p.id(),
                p.family()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake(&'static str, &'static str);
    impl DeviceProvider for Fake {
        fn id(&self) -> &'static str {
            self.0
        }
        fn family(&self) -> &'static str {
            self.1
        }
        fn class(&self) -> &'static str {
            "gpu"
        }
        fn discover(&self, _: &mut Value) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn ids_and_families_are_unique_and_installation_happens_once() {
        let pair = |a, b| -> Vec<Box<dyn DeviceProvider>> { vec![Box::new(a), Box::new(b)] };
        assert!(check(&pair(Fake("a", "x"), Fake("a", "y"))).is_err());
        assert!(check(&pair(Fake("a", "x"), Fake("b", "x"))).is_err());
        assert!(check(&pair(Fake("a", "x:1"), Fake("b", "y"))).is_err());
        assert!(installed().is_empty());
        install(pair(Fake("a", "x"), Fake("b", "y"))).unwrap();
        assert!(install(Vec::new()).is_err());
        assert_eq!(installed().len(), 2);
        let mut plugin: Plugin =
            serde_json::from_value(serde_json::json!({"program": "w"})).unwrap();
        assert!(installed()[0]
            .configure_fixed_pool(&mut plugin, "x:0")
            .is_err());
        assert!(installed()[0].process_usage("x:0").is_none());
    }
}

#[cfg(test)]
#[path = "../../../../../tests/support/worker.rs"]
mod native;
