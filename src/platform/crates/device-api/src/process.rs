//! Device plugins that run as separate processes and speak JSON lines.
//!
//! The workspace forbids `unsafe`, so vendor code never loads into the host. A plugin is any
//! program that answers one request per run on stdin with zero or more `{"event": ...}` lines and
//! a final `{"ok": ...}` or `{"error": "..."}` line on stdout:
//!
//! | op            | request fields                                   | `ok` value                       |
//! |---------------|--------------------------------------------------|----------------------------------|
//! | `hello`       |                                                  | [`crate::program::manifest`] shape plus `class` |
//! | `discover`    | `inventory`                                      | the updated inventory            |
//! | `fingerprint` | `domain`                                         | fingerprint fields               |
//! | `build`       | `builder`, `request` (see [`build_request_json`]) | program manifest; streams events |
//! | `bind`        | `program`, `manifest`, `plan`                     | worker command (`contracts::Plugin`) |
//!
//! `native/include/muxrt/device_plugin.hpp` serves this protocol for C++ plugins.
use anyhow::{bail, ensure, Context, Result};
use contracts::Plugin;
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
    sync::mpsc,
    time::{Duration, Instant},
};

use crate::{
    program::{json_digest, BuildEvent, BuildRequest, ProgramManifest, DEVICE_PLUGIN_ABI},
    DeviceFingerprint, DeviceProvider, Fingerprint, OperatorImpl, OperatorProvider, ProgramBuilder,
    ProgramExecutor,
};

/// Time any request other than `build` may take.
const REQUEST_SECONDS: u64 = 120;

/// One external device plugin.
pub struct ProcessPlugin {
    command: Plugin,
    id: &'static str,
    family: &'static str,
    class: &'static str,
    builders: Vec<RemoteBuilder>,
    program_formats: Vec<String>,
    operators: Option<Vec<OperatorImpl>>,
    fingerprint: bool,
}

struct RemoteBuilder {
    command: Plugin,
    name: String,
    version: String,
    source_formats: Vec<String>,
    program_format: String,
}

impl ProcessPlugin {
    /// Starts `command` once to read its manifest. IDs are leaked: plugins live for the process.
    pub fn connect(command: Plugin) -> Result<Self> {
        let hello = call(
            &command,
            json!({"op": "hello"}),
            REQUEST_SECONDS,
            &mut |_| Ok(()),
        )
        .with_context(|| format!("device plugin {}", command.program.display()))?;
        ensure!(
            hello["abi"] == DEVICE_PLUGIN_ABI,
            "device plugin {} speaks ABI {}, not {DEVICE_PLUGIN_ABI}",
            command.program.display(),
            hello["abi"]
        );
        let text = |key: &str| -> Result<&'static str> {
            let s = hello[key]
                .as_str()
                .filter(|s| !s.is_empty())
                .with_context(|| format!("device plugin hello needs {key}"))?;
            Ok(Box::leak(s.to_owned().into_boxed_str()))
        };
        let interfaces: Vec<String> =
            serde_json::from_value(hello["interfaces"].clone()).context("plugin interfaces")?;
        let has = |i: &str| interfaces.iter().any(|x| x == i);
        let mut builders = Vec::new();
        if has("builder") {
            for b in hello["builders"].as_array().context("plugin builders")? {
                let field = |key: &str| -> Result<String> {
                    Ok(b[key]
                        .as_str()
                        .with_context(|| format!("builder needs {key}"))?
                        .to_owned())
                };
                builders.push(RemoteBuilder {
                    command: command.clone(),
                    name: field("name")?,
                    version: field("version")?,
                    source_formats: serde_json::from_value(b["source_formats"].clone())?,
                    program_format: field("program_format")?,
                });
            }
        }
        let program_formats = if has("executor") {
            serde_json::from_value(hello["program_formats"].clone()).context("program formats")?
        } else {
            Vec::new()
        };
        let operators = if has("operators") {
            Some(OperatorImpl::list_from_json(&hello)?)
        } else {
            None
        };
        Ok(Self {
            id: text("id")?,
            family: text("family")?,
            class: text("class")?,
            fingerprint: has("fingerprint"),
            command,
            builders,
            program_formats,
            operators,
        })
    }
}

/// The JSON a `build` request carries. The core sends the digests a manifest must repeat, so a
/// plugin never has to reproduce canonical JSON.
pub fn build_request_json(request: &BuildRequest) -> Value {
    json!({
        "source": {
            "format": request.source.format,
            "path": request.source.path,
            "digest": request.source.digest,
        },
        "state_spec": request.state_spec,
        "state_spec_digest": json_digest(&request.state_spec),
        "buckets": request.buckets,
        "budget": {"seconds": request.budget.seconds, "memory_mib": request.budget.memory_mib},
        "fingerprint": request.fingerprint.to_json(),
        "fingerprint_digest": request.fingerprint.digest(),
        "output": request.output,
    })
}

/// Runs one request and returns the `ok` value, passing each event to `on_event`.
fn call(
    command: &Plugin,
    request: Value,
    seconds: u64,
    on_event: &mut dyn FnMut(&Value) -> Result<()>,
) -> Result<Value> {
    let op = request["op"].as_str().unwrap_or_default().to_owned();
    let mut child = Command::new(&command.program)
        .args(&command.args)
        .envs(&command.env)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .with_context(|| format!("starting {}", command.program.display()))?;
    {
        let mut stdin = child.stdin.take().context("plugin stdin")?;
        writeln!(stdin, "{request}")?;
    }
    let stdout = child.stdout.take().context("plugin stdout")?;
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let outcome = loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let line = match rx.recv_timeout(left) {
            Ok(line) => line?,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = child.kill();
                bail!("{op} exceeded {seconds} s")
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                bail!("plugin ended {op} without a result")
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        let message: Value =
            serde_json::from_str(&line).with_context(|| format!("plugin wrote {line:?}"))?;
        if let Some(event) = message.get("event") {
            on_event(event)?;
        } else if let Some(ok) = message.get("ok") {
            break Ok(ok.clone());
        } else if let Some(error) = message.get("error") {
            break Err(anyhow::anyhow!(
                "{op}: {}",
                error.as_str().unwrap_or(&error.to_string())
            ));
        } else {
            bail!("plugin wrote {line:?} without event, ok or error");
        }
    };
    let _ = child.kill();
    let _ = child.wait();
    outcome
}

impl DeviceProvider for ProcessPlugin {
    fn id(&self) -> &'static str {
        self.id
    }
    fn family(&self) -> &'static str {
        self.family
    }
    fn class(&self) -> &'static str {
        self.class
    }
    fn discover(&self, inventory: &mut Value) -> Result<()> {
        *inventory = call(
            &self.command,
            json!({"op": "discover", "inventory": inventory}),
            REQUEST_SECONDS,
            &mut |_| Ok(()),
        )?;
        ensure!(
            inventory.is_object(),
            "plugin {} returned an inventory that is not an object",
            self.id
        );
        Ok(())
    }
    fn fingerprint(&self) -> Option<&dyn DeviceFingerprint> {
        self.fingerprint.then_some(self as _)
    }
    fn builders(&self) -> Vec<&dyn ProgramBuilder> {
        self.builders.iter().map(|b| b as _).collect()
    }
    fn executor(&self) -> Option<&dyn ProgramExecutor> {
        (!self.program_formats.is_empty()).then_some(self as _)
    }
    fn operators(&self) -> Option<&dyn OperatorProvider> {
        self.operators.is_some().then_some(self as _)
    }
}

impl DeviceFingerprint for ProcessPlugin {
    fn fingerprint(&self, domain: &str) -> Result<Fingerprint> {
        let fields = call(
            &self.command,
            json!({"op": "fingerprint", "domain": domain}),
            REQUEST_SECONDS,
            &mut |_| Ok(()),
        )?;
        Fingerprint::from_json(&fields)
    }
}

impl ProgramBuilder for RemoteBuilder {
    fn name(&self) -> &str {
        &self.name
    }
    fn version(&self) -> &str {
        &self.version
    }
    fn source_formats(&self) -> Vec<String> {
        self.source_formats.clone()
    }
    fn program_format(&self) -> &str {
        &self.program_format
    }
    fn build(
        &self,
        request: &BuildRequest,
        events: &mut dyn FnMut(BuildEvent),
    ) -> Result<ProgramManifest> {
        let manifest = call(
            &self.command,
            json!({"op": "build", "builder": self.name, "request": build_request_json(request)}),
            request.budget.seconds,
            &mut |event| {
                events(BuildEvent::from_json(event)?);
                Ok(())
            },
        )?;
        ProgramManifest::from_json(&manifest)
    }
}

impl ProgramExecutor for ProcessPlugin {
    fn program_formats(&self) -> Vec<String> {
        self.program_formats.clone()
    }
    fn bind(&self, program: &Path, manifest: &ProgramManifest, plan: &Value) -> Result<Plugin> {
        let worker = call(
            &self.command,
            json!({"op": "bind", "program": program, "manifest": manifest.to_json(), "plan": plan}),
            REQUEST_SECONDS,
            &mut |_| Ok(()),
        )?;
        Ok(serde_json::from_value(worker).context("bound worker command")?)
    }
}

impl OperatorProvider for ProcessPlugin {
    fn operators(&self) -> Vec<OperatorImpl> {
        self.operators.clone().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::{conformance, sha256, BuildBudget, SourceGraph};
    use std::{collections::BTreeMap, fs, path::PathBuf};

    fn fixture(env: &[(&str, &str)]) -> Plugin {
        let script =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/device_plugin.py");
        Plugin {
            program: "python3".into(),
            args: vec!["-I".into(), script.display().to_string()],
            env: env
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect::<BTreeMap<_, _>>(),
            profile_identity_args: None,
        }
    }

    #[test]
    fn a_plugin_process_passes_conformance() {
        let plugin = ProcessPlugin::connect(fixture(&[])).unwrap();
        assert_eq!(
            (plugin.id(), plugin.family(), plugin.class()),
            ("fixture", "fixture", "cpu")
        );
        let mut inventory = json!({});
        plugin.discover(&mut inventory).unwrap();
        assert_eq!(inventory["devices"][0]["id"], "fixture:0");

        let dir = tempfile::tempdir().unwrap();
        let bytes = br#"{"ops":["embed","decode"]}"#;
        let path = dir.path().join("graph.json");
        fs::write(&path, bytes).unwrap();
        let source = SourceGraph {
            format: "muxrt.reference".into(),
            path,
            digest: sha256(bytes),
        };
        let scratch = dir.path().join("scratch");
        fs::create_dir(&scratch).unwrap();
        let budget = BuildBudget {
            seconds: 60,
            memory_mib: 64,
        };
        let report = conformance(
            &plugin,
            "fixture:0",
            source,
            json!({"kv": "paged"}),
            vec![1, 8],
            budget,
            &scratch,
        )
        .unwrap();
        assert_eq!(
            report["plugin"]["operators"][0]["implementation"],
            "fixture_attention"
        );
        assert_eq!(report["program"]["files"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn plugin_errors_and_bad_abis_are_reported() {
        let plugin = ProcessPlugin::connect(fixture(&[])).unwrap();
        let err = call(&plugin.command, json!({"op": "nope"}), 10, &mut |_| Ok(())).unwrap_err();
        assert!(err.to_string().contains("unknown op nope"), "{err}");
        let mut not_a_plugin = fixture(&[]);
        not_a_plugin.program = "/bin/true".into();
        assert!(ProcessPlugin::connect(not_a_plugin).is_err());
    }
}
