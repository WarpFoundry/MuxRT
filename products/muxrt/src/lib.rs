//! The MuxRT product: the platform SDK with the built-in device plugins.
//!
//! The platform (`muxrt-host`) never names a device family. This crate chooses which device
//! plugins ship and installs them; embedders call [`install_builtin_devices`] once before
//! loading a catalog.
pub use muxrt_host::*;

use device_api::DeviceProvider;

/// The device plugins this product ships, in driver-identity order.
pub fn builtin_devices() -> Vec<Box<dyn DeviceProvider>> {
    vec![
        Box::new(muxrt_device_cuda::Cuda),
        Box::new(muxrt_device_intel_npu::IntelNpu),
    ]
}

/// Install [`builtin_devices`]. Repeated calls after the first successful one are no-ops.
pub fn install_builtin_devices() -> anyhow::Result<()> {
    static ONCE: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| device_api::install(builtin_devices()).map_err(|e| format!("{e:#}")))
        .clone()
        .map_err(anyhow::Error::msg)
}
