//! Optional adapter for Python model workers and third-party Python device binders.
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::{
    env,
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
};
static TOOLS: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Register the directory holding the product's Python adapter tools (`catalog.py`,
/// `bind_target.py`, ...). The platform never knows where a product keeps them; the product
/// installs the directory once, next to its device plugins. The first registration wins.
pub fn install_adapter_tools(dir: PathBuf) {
    let _ = TOOLS.set(dir);
}

/// Locate one adapter tool: `MUXRT_CATALOG_TOOL` (or its sibling) first, then the directory
/// the product installed with [`install_adapter_tools`].
pub fn tool(name: &str) -> Result<PathBuf> {
    let explicit = env::var_os("MUXRT_CATALOG_TOOL").map(PathBuf::from);
    if let Some(path) = explicit {
        return Ok(if name == "catalog.py" {
            path
        } else {
            path.with_file_name(name)
        });
    }
    TOOLS
        .get()
        .map(|dir| dir.join(name))
        .filter(|p| p.is_file())
        .context("install the optional Python package adapter or set MUXRT_CATALOG_TOOL")
}
pub fn bind(input: &Value) -> Result<Value> {
    run("bind_target.py", input)
}

/// Run one adapter tool with `input` as JSON on stdin and parse its JSON reply.
pub fn run(name: &str, input: &Value) -> Result<Value> {
    let mut child = Command::new("python3")
        .arg(tool(name)?)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("start optional package adapter")?;
    let mut stdin = child.stdin.take().context("adapter stdin")?;
    let sent = serde_json::to_writer(&mut stdin, input)
        .and_then(|_| stdin.flush().map_err(serde_json::Error::io));
    drop(stdin);
    let out = child.wait_with_output()?;
    ensure!(
        out.status.success(),
        "package adapter: {}",
        String::from_utf8_lossy(&out.stderr).trim()
    );
    sent?;
    Ok(serde_json::from_slice(&out.stdout)?)
}
