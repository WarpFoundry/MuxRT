//! A CPU reference device plugin that implements every interface in [`crate::program`].
//!
//! It exists so the interfaces and the [`crate::program::conformance`] checks run on any machine.
//! Its builder copies a `muxrt.reference` source graph and writes one file per shape bucket; its
//! executor hands the program to a worker given by the caller.
use anyhow::{ensure, Result};
use contracts::Plugin;
use serde_json::{json, Value};
use std::{fs, path::Path, path::PathBuf};

use crate::{
    program::{BuildEvent, BuildRequest, OperatorImpl, ProgramManifest},
    DeviceFingerprint, DeviceProvider, Fingerprint, OperatorProvider, ProgramBuilder,
    ProgramExecutor,
};

pub const ID: &str = "reference";
pub const FAMILY: &str = "reference";
pub const SOURCE_FORMAT: &str = "muxrt.reference";
pub const PROGRAM_FORMAT: &str = "muxrt.reference.program";
pub const DOMAIN: &str = "reference:0";

/// The reference plugin; `worker` is the program that serves its programs.
pub struct Reference {
    pub worker: PathBuf,
    /// Reported as the `driver` fingerprint field, so tests can simulate a driver change.
    pub driver: String,
}

impl Reference {
    pub fn new(worker: impl Into<PathBuf>) -> Self {
        Self {
            worker: worker.into(),
            driver: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }
}

impl DeviceProvider for Reference {
    fn id(&self) -> &'static str {
        ID
    }
    fn family(&self) -> &'static str {
        FAMILY
    }
    fn class(&self) -> &'static str {
        "cpu"
    }
    fn discover(&self, inventory: &mut Value) -> Result<()> {
        let devices = inventory
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("inventory must be an object"))?
            .entry("compute_devices")
            .or_insert_with(|| json!([]));
        if let Some(list) = devices.as_array_mut() {
            list.push(json!({"id": DOMAIN, "provider": ID, "class": "cpu"}));
        }
        Ok(())
    }
    fn fingerprint(&self) -> Option<&dyn DeviceFingerprint> {
        Some(self)
    }
    fn builders(&self) -> Vec<&dyn ProgramBuilder> {
        vec![self]
    }
    fn executor(&self) -> Option<&dyn ProgramExecutor> {
        Some(self)
    }
    fn operators(&self) -> Option<&dyn OperatorProvider> {
        Some(self)
    }
}

impl DeviceFingerprint for Reference {
    fn fingerprint(&self, domain: &str) -> Result<Fingerprint> {
        ensure!(domain == DOMAIN, "reference plugin has no domain {domain}");
        Fingerprint::new([
            ("vendor", "muxrt"),
            ("arch", std::env::consts::ARCH),
            ("driver", self.driver.as_str()),
            ("runtime", "reference"),
        ])
    }
}

impl ProgramBuilder for Reference {
    fn name(&self) -> &str {
        "reference"
    }
    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }
    fn source_formats(&self) -> Vec<String> {
        vec![SOURCE_FORMAT.to_owned()]
    }
    fn program_format(&self) -> &str {
        PROGRAM_FORMAT
    }
    fn build(
        &self,
        request: &BuildRequest,
        events: &mut dyn FnMut(BuildEvent),
    ) -> Result<ProgramManifest> {
        let graph = fs::read(&request.source.path)?;
        ensure!(
            crate::program::sha256(&graph) == request.source.digest,
            "source graph {} does not match its digest",
            request.source.path.display()
        );
        let mut manifest = ProgramManifest::for_request(self, request);
        fs::write(request.output.join("graph.json"), &graph)?;
        manifest.files.push("graph.json".into());
        let total = request.buckets.len().max(1) as f64;
        for (i, bucket) in request.buckets.iter().enumerate() {
            let name = format!("bucket-{bucket}.json");
            fs::write(
                request.output.join(&name),
                json!({"bucket": bucket, "state_spec": request.state_spec}).to_string(),
            )?;
            manifest.files.push(name);
            events(BuildEvent::Ready {
                buckets: vec![*bucket],
            });
            events(BuildEvent::Progress {
                fraction: (i + 1) as f64 / total,
                note: format!("bucket {bucket}"),
            });
        }
        manifest.write(&request.output)?;
        Ok(manifest)
    }
}

impl ProgramExecutor for Reference {
    fn program_formats(&self) -> Vec<String> {
        vec![PROGRAM_FORMAT.to_owned()]
    }
    fn bind(&self, program: &Path, manifest: &ProgramManifest, plan: &Value) -> Result<Plugin> {
        let buckets: Vec<String> = manifest.buckets.iter().map(u32::to_string).collect();
        Ok(Plugin {
            program: self.worker.clone(),
            args: vec![
                "--program".into(),
                program.display().to_string(),
                "--buckets".into(),
                buckets.join(","),
                "--plan".into(),
                plan.to_string(),
            ],
            env: Default::default(),
            profile_identity_args: None,
        })
    }
}

impl OperatorProvider for Reference {
    fn operators(&self) -> Vec<OperatorImpl> {
        vec![OperatorImpl {
            contract: "paged_attn@1".into(),
            implementation: "reference_paged_attention".into(),
            dtypes: vec!["float32".into()],
            layouts: vec!["paged".into()],
        }]
    }
}
