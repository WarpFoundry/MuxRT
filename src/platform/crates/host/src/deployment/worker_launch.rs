//! Choose the worker process of a package target and the release inputs it sees.
//!
//! This is the Rust twin of `runtime.planning.worker_launch.resolve_worker`. The rules and the
//! messages are the same; `tests/package_target_cases.json` records what the Python planner
//! produced and `binding::tests` replays it.
use super::bridge;
use anyhow::{bail, ensure, Context, Result};
use plugin_core::{declare, legacy::ROLES};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// Which process serves the target.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Worker {
    /// A device provider supplies the worker program.
    Provider,
    /// A native executable shipped in the release.
    Native,
    /// A Python script in the release that speaks the ABI worker protocol.
    PythonAbi,
    /// The Python model package worker.
    PythonPackage,
}

fn runner_roles() -> impl Iterator<Item = &'static str> {
    ROLES
        .iter()
        .map(|r| r.field)
        .filter(|f| !matches!(*f, "result_encoder" | "stage_entrypoints"))
}

/// Reject declarations that name two incompatible processes, and pick the worker.
pub(super) fn choose(
    target: &Map<String, Value>,
    provider: bool,
    declaration: &str,
    release: &Map<String, Value>,
) -> Result<Worker> {
    let has = |key: &str| target.contains_key(key);
    if let Some(encoder) = target.get("result_encoder") {
        ensure!(
            !(has("native_worker") || (provider && !has("python_worker"))),
            "result_encoder requires a Python worker"
        );
        declare::parse_entrypoint(encoder)?;
    }
    ensure!(
        !(has("python_worker")
            && (has("entrypoint") || has("native_worker") || has("provider_options"))),
        "python_worker requires its own process entrypoint"
    );
    ensure!(
        !(has("entrypoint") && (provider || has("native_worker"))),
        "a Python entrypoint requires the Python package worker"
    );
    ensure!(
        !(runner_roles().any(has) && (provider || has("native_worker") || has("python_worker"))),
        "Python adapter entrypoints require the Python model package worker"
    );
    ensure!(
        !(has("stage_entrypoints") && (provider || has("native_worker"))),
        "Python stage entrypoints require a Python worker"
    );
    let named = |key: &str, what: &str| -> Result<()> {
        match target[key].as_str() {
            Some(name) if name != declaration && release.contains_key(name) => Ok(()),
            _ => bail!("{what}"),
        }
    };
    let worker = if has("native_worker") {
        named(
            "native_worker",
            "native_worker must name an executable in the target files",
        )?;
        Worker::Native
    } else if has("python_worker") {
        named(
            "python_worker",
            "python_worker must name a script in the target release",
        )?;
        Worker::PythonAbi
    } else if provider {
        Worker::Provider
    } else {
        Worker::PythonPackage
    };
    ensure!(
        !has("worker_options") || has("python_worker") || has("native_worker"),
        "worker_options requires python_worker or native_worker"
    );
    Ok(worker)
}

/// The Python interpreter that runs package workers.
pub(super) fn interpreter(worker_python: Option<&Path>, extension: &Value) -> PathBuf {
    worker_python
        .map(Path::to_path_buf)
        .or_else(|| extension["python"].as_str().map(PathBuf::from))
        .or_else(|| std::env::var_os("MUXRT_MODEL_PYTHON").map(PathBuf::from))
        .or_else(|| {
            std::env::var_os("PATH").and_then(|paths| {
                std::env::split_paths(&paths)
                    .map(|dir| dir.join("python3"))
                    .find(|candidate| candidate.is_file())
            })
        })
        .unwrap_or_else(|| PathBuf::from("python3"))
}

/// Command and options for the two Python workers. Returns `(plugin, command, options)`.
#[allow(clippy::too_many_arguments)] // Mirrors the worker command line, one argument per field.
pub(super) fn python_worker(
    kind: &Worker,
    target: &Map<String, Value>,
    python: &Path,
    root: &Path,
    environment: Value,
    revision: &str,
    candidate: &str,
    device: &str,
    declaration: &str,
    default_entrypoint: &str,
    release: &Map<String, Value>,
    options: Value,
) -> Result<(String, Value, Value)> {
    let runtime = root.join("src/platform/python/runtime");
    let script = |name: &str| runtime.join(name).to_string_lossy().into_owned();
    let python = python.to_string_lossy().into_owned();
    match kind {
        Worker::PythonAbi => {
            let entry = target["python_worker"].as_str().expect("checked by choose");
            let mut env = environment;
            if target.contains_key("stage_entrypoints") || target.contains_key("result_encoder") {
                env["MUXRT_RELEASE_ROOT"] = json!("@release/");
            }
            let worker_options = target.get("worker_options").cloned().unwrap_or(json!({}));
            ensure!(
                worker_options.is_object(),
                "worker_options must be a JSON object"
            );
            Ok((
                format!("muxrt-python-abi-v1@{revision}@{candidate}"),
                json!({"program": python,
                    "args": [script("abi_worker.py"), format!("@release/{entry}")],
                    "profile_identity_args": [script("python_identity.py"), "--abi-worker"],
                    "env": env}),
                worker_options,
            ))
        }
        Worker::PythonPackage => {
            let entrypoint = target
                .get("entrypoint")
                .cloned()
                .unwrap_or_else(|| json!(default_entrypoint));
            declare::release_entrypoint(&entrypoint, release, "entrypoint")?;
            let (module, factory) = declare::parse_entrypoint(&entrypoint)?;
            let mut options = options;
            options["entry"] = json!(format!("@release/{declaration}"));
            options["package_module"] = json!(module);
            options["package_factory"] = json!(factory);
            Ok((
                format!("muxrt-model-v1@{device}"),
                json!({"program": python,
                    "args": [script("package_worker.py")],
                    "profile_identity_args": [script("python_identity.py")],
                    "env": environment}),
                options,
            ))
        }
        _ => bail!("not a Python worker"),
    }
}

/// Root of the MuxRT tree that holds the platform's Python runtime (`src/platform/python/runtime`):
/// the nearest ancestor of the installed adapter tools that carries it, else the nearest
/// ancestor of this executable (a development checkout's `target` directory).
pub(super) fn root() -> Result<PathBuf> {
    let has_runtime = |dir: &Path| dir.join("src/platform/python/runtime").is_dir();
    let from_tools = bridge::tool("catalog.py").ok().and_then(|tool| {
        tool.ancestors()
            .skip(1)
            .find(|d| has_runtime(d))
            .map(Path::to_path_buf)
    });
    let from_exe = || {
        std::env::current_exe()
            .ok()?
            .ancestors()
            .skip(1)
            .find(|d| has_runtime(d))
            .map(Path::to_path_buf)
    };
    from_tools
        .or_else(from_exe)
        .context("install the optional Python package adapter or set MUXRT_CATALOG_TOOL")
}
