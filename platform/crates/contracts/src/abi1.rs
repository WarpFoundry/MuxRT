//! Frozen ABI 1 wire names and inference rules.
//!
//! ABI 1 shipped with a single pooled device family, so its wire format spells that family's
//! name and older inventories leave the pool domain implicit. This module is the only place in
//! the platform that may know those names. New providers declare `pool_domain` on their compute
//! queues and never reach the inference below.
use crate::{Catalog, ComputeDevice, MemoryBacking};
use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Wire name of [`MemoryBacking::DevicePool`] in plans, releases and evidence.
pub const DEVICE_POOL_BACKING: &str = "cuda-async-pool";
const POOLED_FAMILY: &str = "cuda";
/// Domain prefix of physical accelerator memory (`<family>:GPU-<uuid>`).
const ACCELERATOR_PREFIX: &str = "cuda:GPU-";

/// A physical accelerator memory domain: the host's built-in sampler measures it, the GPU
/// reserve applies to it, and execution tiers are measured on it.
pub fn is_accelerator_domain(domain: &str) -> bool {
    domain.starts_with(ACCELERATOR_PREFIX)
}

/// Runtime versions a memory-profile sample reports, under their ABI 1 wire names.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RuntimeVersions {
    pub torch_version: String,
    pub cuda_version: String,
}

fn pooled(domain: &str) -> bool {
    domain
        .strip_prefix(POOLED_FAMILY)
        .is_some_and(|rest| rest.starts_with(':'))
}

impl MemoryBacking {
    pub fn wire_name(self) -> &'static str {
        match self {
            Self::Unmanaged => "unmanaged",
            Self::DevicePool => DEVICE_POOL_BACKING,
            Self::WorkerFixed => "worker-fixed",
        }
    }
}

impl Serialize for MemoryBacking {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(self.wire_name())
    }
}

impl<'de> Deserialize<'de> for MemoryBacking {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let name = String::deserialize(d)?;
        [Self::Unmanaged, Self::DevicePool, Self::WorkerFixed]
            .into_iter()
            .find(|b| b.wire_name() == name)
            .ok_or_else(|| {
                serde::de::Error::unknown_variant(
                    &name,
                    &["unmanaged", DEVICE_POOL_BACKING, "worker-fixed"],
                )
            })
    }
}

/// Pool domain of a compute queue that predates the `pool_domain` declaration.
pub(crate) fn legacy_pool_domain<'a>(
    device: &'a ComputeDevice,
    queue: &'a str,
) -> Result<Option<&'a str>> {
    if pooled(queue) && device.memory_domains.iter().any(|d| d == queue) {
        return Ok(Some(queue));
    }
    if device.provider != POOLED_FAMILY {
        return Ok(None);
    }
    let mut domains = device.memory_domains.iter().filter(|d| pooled(d));
    let Some(domain) = domains.next() else {
        bail!("queue {queue} has no physical pool domain");
    };
    ensure!(
        domains.next().is_none(),
        "queue {queue} has ambiguous fixed pool domains"
    );
    Ok(Some(domain))
}

/// ABI 1 catalogs may have no compute inventory: a pooled physical device is its own queue.
pub(crate) fn legacy_catalog_pool_domain<'a>(catalog: &Catalog, queue: &'a str) -> Option<&'a str> {
    (pooled(queue) && catalog.devices.contains_key(queue)).then_some(queue)
}
