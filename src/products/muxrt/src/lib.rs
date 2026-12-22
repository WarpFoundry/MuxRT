//! The MuxRT product: the platform SDK with the built-in device plugins.
//!
//! The platform (`muxrt-host`) never names a device family. This crate chooses which device
//! plugins ship and registers Python tools only in builds with checkpoint providers;
//! embedders call [`install_builtin_devices`] once before loading a catalog.
mod composition;
pub use muxrt_host::*;

use device_api::DeviceProvider;

/// The device plugins this product ships, in driver-identity order.
pub fn builtin_devices() -> Vec<Box<dyn DeviceProvider>> {
    vec![
        Box::new(muxrt_device_cuda::Cuda),
        #[cfg(feature = "intel-npu")]
        Box::new(muxrt_device_intel_npu::IntelNpu),
    ]
}

/// External device plugins listed in `MUXRT_DEVICE_PLUGINS`, a `PATH`-style list of
/// executables that speak the device plugin protocol. A plugin that fails to connect is an error.
pub fn external_devices() -> anyhow::Result<Vec<Box<dyn DeviceProvider>>> {
    use anyhow::Context;
    let Some(list) = device_api::settings::value("DEVICE_PLUGINS") else {
        return Ok(Vec::new());
    };
    std::env::split_paths(&list)
        .filter(|p| !p.as_os_str().is_empty())
        .map(|program| {
            let command = contracts::Plugin {
                program: program.clone(),
                args: Vec::new(),
                env: Default::default(),
                profile_identity_args: None,
            };
            let plugin = device_api::process::ProcessPlugin::connect(command)
                .with_context(|| format!("device plugin {}", program.display()))?;
            Ok(Box::new(plugin) as Box<dyn DeviceProvider>)
        })
        .collect()
}

/// The product's Python adapter tools (`catalog.py`, `bind_target.py`, ...): the copy in the
/// nearest ancestor of this executable that carries `src/products/muxrt/tools` (an unpacked
/// release archive or a development checkout), else the source tree the binary was built from.
#[cfg(feature = "checkpoint-providers")]
pub fn adapter_tools() -> std::path::PathBuf {
    const RELATIVE: &str = "src/products/muxrt/tools";
    std::env::current_exe()
        .ok()
        .and_then(|exe| {
            exe.ancestors()
                .skip(1)
                .map(|dir| dir.join(RELATIVE))
                .find(|tools| tools.join("catalog.py").is_file())
        })
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tools"))
}

/// Install built-in and external devices and any enabled adapter tools. Repeated calls
/// after the first successful one are no-ops.
pub fn install_builtin_devices() -> anyhow::Result<()> {
    #[cfg(feature = "checkpoint-providers")]
    muxrt_host::install_adapter_tools(adapter_tools());
    muxrt_host::install_module_check(composition::check_module);
    static ONCE: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        let install = || -> anyhow::Result<()> {
            let mut devices = builtin_devices();
            devices.extend(external_devices()?);
            device_api::install(devices)
        };
        install().map_err(|e| format!("{e:#}"))
    })
    .clone()
    .map_err(anyhow::Error::msg)
}
