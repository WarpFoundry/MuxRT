//! Only explicit release executables and bound device providers can serve a target.
use anyhow::{ensure, Context, Result};
use serde_json::{Map, Value};

pub(super) fn choose(
    target: &Map<String, Value>,
    provider: bool,
    declaration: &str,
    release: &Map<String, Value>,
) -> Result<()> {
    ensure!(
        target
            .keys()
            .all(|key| !key.ends_with("_worker") || key == "native_worker"),
        "unsupported worker selector"
    );
    for field in [
        "entrypoint",
        "task_runner",
        "result_encoder",
        "speculative_decoding",
    ] {
        ensure!(
            !target.contains_key(field),
            "unsupported worker field {field}"
        );
    }
    if let Some(worker) = target.get("native_worker") {
        let name = worker.as_str().context("invalid native_worker")?;
        ensure!(
            name != declaration && release.contains_key(name),
            "native_worker must name an executable in the target files"
        );
    } else {
        ensure!(provider, "expected a native worker or device provider");
        ensure!(
            !target.contains_key("worker_options"),
            "worker_options requires native_worker"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn no_implicit_worker_or_mixed_entrypoints() {
        let files = json!({"worker":{}});
        let valid = |t: Value, provider| {
            choose(
                t.as_object().unwrap(),
                provider,
                "manifest",
                files.as_object().unwrap(),
            )
            .is_ok()
        };
        assert!(valid(json!({"native_worker":"worker"}), false));
        assert!(valid(json!({}), true));
        assert!(!valid(json!({}), false));
        assert!(!valid(json!({"native_worker":"missing"}), false));
        assert!(!valid(
            json!({"entrypoint":"mod:build","native_worker":"worker"}),
            false
        ));
    }
}
