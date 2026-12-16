//! Runtime settings, including the ABI 1 environment names used by installed launchers.
use std::{
    env,
    ffi::OsString,
    path::{Path, PathBuf},
};

fn value(suffix: &str) -> Option<OsString> {
    device_api::settings::value(suffix)
}

pub(crate) fn text(suffix: &str) -> Option<String> {
    value(suffix)?.into_string().ok()
}

pub(crate) fn log_dir() -> Option<(PathBuf, &'static str)> {
    let (dir, stem) = match env::var_os("MUXRT_LOG_DIR") {
        Some(dir) => (dir, "muxrt"),
        None => (env::var_os("EDGE_LOG_DIR")?, "edge"),
    };
    (!dir.is_empty()).then(|| (dir.into(), stem))
}

pub(crate) fn cache_dir(root: &Path) -> PathBuf {
    value("CACHE").map(PathBuf::from).unwrap_or_else(|| {
        let path = root.join(".muxrt-cache");
        let previous = root.join(".edge-cache");
        if !path.exists() && previous.is_dir() {
            previous
        } else {
            path
        }
    })
}

pub(crate) fn cooperative_yield() -> bool {
    env::var("MUXRT_COOPERATIVE_YIELD").as_deref() == Ok("1")
}

pub(crate) fn cpu_placement() -> anyhow::Result<&'static str> {
    match env::var_os("MUXRT_CPU_PLACEMENT").as_deref() {
        None => Ok("inherit"),
        Some(v) if v == "inherit" => Ok("inherit"),
        Some(v) if v == "compact" => Ok("compact"),
        Some(v) if v == "pair" => Ok("pair"),
        _ => anyhow::bail!("MUXRT_CPU_PLACEMENT must be inherit, compact or pair"),
    }
}
