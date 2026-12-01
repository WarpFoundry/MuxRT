//! Load a runnable catalog or resolve a user deployment once at startup.
use crate::Catalog;
use anyhow::{anyhow, ensure, Context, Result};
use serde_json::Value;
use std::{env, fs, path::Path, process::Command};

/// Paths inside the returned catalog are relative to the input file's directory.
pub fn load_catalog(path: &Path) -> Result<Catalog> {
    let input: Value = serde_json::from_reader(fs::File::open(path)?)?;
    if input.get("plans").is_some() || input.get("models").is_none() {
        return Ok(serde_json::from_value(input)?);
    }
    let mut command = if let Some(tool) = env::var_os("MUXRT_CATALOG_TOOL") {
        Command::new(tool)
    } else {
        let exe = env::current_exe()?;
        let script = exe
            .ancestors()
            .find(|dir| dir.file_name().is_some_and(|name| name == "target"))
            .and_then(Path::parent)
            .map(|root| root.join("tools/catalog.py"))
            .filter(|script| script.is_file())
            .ok_or_else(|| anyhow!("set MUXRT_CATALOG_TOOL to the installed catalog resolver"))?;
        let mut python = Command::new("python3");
        python.arg(script);
        python
    };
    let result = command
        .arg("--deployment")
        .arg(path)
        .output()
        .context("start deployment resolver")?;
    ensure!(
        result.status.success(),
        "deployment resolution failed: {}",
        String::from_utf8_lossy(&result.stderr).trim()
    );
    Ok(serde_json::from_slice(&result.stdout)?)
}
