//! Device-plugin interfaces for programs generated on the target device.
//!
//! A release carries a device-neutral source graph. A device plugin reports a [`Fingerprint`] for
//! each of its domains, builds the source into a program for exactly that device
//! ([`ProgramBuilder`]), binds a built program to a worker that serves the ABI 1 step protocol
//! ([`ProgramExecutor`]) and lists the generic operators it implements ([`OperatorProvider`]).
//! The core never names a vendor: it only compares fingerprint digests and asks plugins.
use anyhow::{bail, ensure, Context, Result};
use contracts::Plugin;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use crate::DeviceProvider;

/// Version of the device-plugin interfaces, reported in every [`manifest`].
pub const DEVICE_PLUGIN_ABI: u32 = 1;
/// File name of the [`ProgramManifest`] inside a program directory.
pub const PROGRAM_MANIFEST: &str = "program.json";

/// Normalized key-values that identify one accelerator and its software stack.
///
/// `vendor`, `arch`, `driver` and `runtime` are required; plugins add any other field
/// (`runtime` is the version of the accelerator compute runtime the plugin reports).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fingerprint(BTreeMap<String, String>);

impl Fingerprint {
    pub const REQUIRED: [&'static str; 4] = ["vendor", "arch", "driver", "runtime"];

    pub fn new<K: Into<String>, V: Into<String>>(
        fields: impl IntoIterator<Item = (K, V)>,
    ) -> Result<Self> {
        let mut map = BTreeMap::new();
        for (k, v) in fields {
            let (k, v) = (k.into(), v.into().trim().to_owned());
            ensure!(
                !k.is_empty()
                    && k.bytes().all(|b| b.is_ascii_lowercase()
                        || b.is_ascii_digit()
                        || b"_.-".contains(&b)),
                "fingerprint key {k:?} must be lowercase [a-z0-9_.-]"
            );
            ensure!(!v.contains('\n'), "fingerprint field {k} spans lines");
            ensure!(
                map.insert(k.clone(), v).is_none(),
                "fingerprint key {k} is repeated"
            );
        }
        for key in Self::REQUIRED {
            ensure!(
                map.get(key).is_some_and(|v| !v.is_empty()),
                "fingerprint needs a non-empty {key}"
            );
        }
        Ok(Self(map))
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(String::as_str)
    }

    pub fn fields(&self) -> &BTreeMap<String, String> {
        &self.0
    }

    /// `sha256:<hex>` over the sorted `key=value` lines; the only thing the core compares.
    pub fn digest(&self) -> String {
        let mut text = String::new();
        for (k, v) in &self.0 {
            text.push_str(&format!("{k}={v}\n"));
        }
        sha256(text.as_bytes())
    }

    pub fn to_json(&self) -> Value {
        json!(self.0)
    }

    pub fn from_json(value: &Value) -> Result<Self> {
        let object = value.as_object().context("fingerprint must be an object")?;
        Self::new(
            object
                .iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_owned())),
        )
    }
}

/// `sha256:<hex>` of `bytes`.
pub fn sha256(bytes: &[u8]) -> String {
    let hash = Sha256::digest(bytes);
    let mut out = String::with_capacity(71);
    out.push_str("sha256:");
    for b in hash {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Digest of a JSON value in canonical form (sorted keys, no whitespace).
pub fn json_digest(value: &Value) -> String {
    // serde_json maps are sorted unless `preserve_order` is enabled, which this workspace does not.
    sha256(value.to_string().as_bytes())
}

/// Reports the fingerprint of one domain of the plugin's family.
pub trait DeviceFingerprint: Send + Sync {
    fn fingerprint(&self, domain: &str) -> Result<Fingerprint>;
}

/// A device-neutral graph shipped with a release.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceGraph {
    /// Source format, such as `onnx`, `tvm.relax` or `muxrt.graph`.
    pub format: String,
    pub path: PathBuf,
    pub digest: String,
}

/// Limits a builder must respect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildBudget {
    pub seconds: u64,
    pub memory_mib: u64,
}

/// One build of a source graph for one device.
#[derive(Clone, Debug)]
pub struct BuildRequest {
    pub source: SourceGraph,
    /// Model state layout the program must keep (KV pages, recurrent state, ...).
    pub state_spec: Value,
    /// Shape buckets to build, in the order the builder should produce them.
    pub buckets: Vec<u32>,
    pub budget: BuildBudget,
    pub fingerprint: Fingerprint,
    /// Empty directory that receives the program files and [`PROGRAM_MANIFEST`].
    pub output: PathBuf,
}

/// Progress a builder reports while it runs.
#[derive(Clone, Debug, PartialEq)]
pub enum BuildEvent {
    Progress {
        fraction: f64,
        note: String,
    },
    /// These buckets are complete and usable before the whole build ends.
    Ready {
        buckets: Vec<u32>,
    },
}

impl BuildEvent {
    pub fn to_json(&self) -> Value {
        match self {
            Self::Progress { fraction, note } => json!({"progress": fraction, "note": note}),
            Self::Ready { buckets } => json!({"ready": buckets}),
        }
    }

    pub fn from_json(value: &Value) -> Result<Self> {
        if let Some(buckets) = value.get("ready") {
            return Ok(Self::Ready {
                buckets: serde_json::from_value(buckets.clone())?,
            });
        }
        let fraction = value["progress"]
            .as_f64()
            .context("build event without progress or ready")?;
        Ok(Self::Progress {
            fraction,
            note: value["note"].as_str().unwrap_or_default().to_owned(),
        })
    }
}

/// What a builder produced, stored as [`PROGRAM_MANIFEST`] beside the program files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramManifest {
    /// Format an executor must accept, such as `tensorrt.engine` or `muxrt.reference`.
    pub format: String,
    pub builder: String,
    pub builder_version: String,
    /// [`Fingerprint::digest`] of the device the program was built for.
    pub fingerprint: String,
    pub source_digest: String,
    pub state_spec_digest: String,
    pub buckets: Vec<u32>,
    /// Program files relative to the program directory.
    pub files: Vec<String>,
}

impl ProgramManifest {
    /// A manifest for `request` with the request's digests filled in.
    pub fn for_request(builder: &dyn ProgramBuilder, request: &BuildRequest) -> Self {
        Self {
            format: builder.program_format().to_owned(),
            builder: builder.name().to_owned(),
            builder_version: builder.version().to_owned(),
            fingerprint: request.fingerprint.digest(),
            source_digest: request.source.digest.clone(),
            state_spec_digest: json_digest(&request.state_spec),
            buckets: request.buckets.clone(),
            files: Vec::new(),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "abi": DEVICE_PLUGIN_ABI,
            "format": self.format,
            "builder": self.builder,
            "builder_version": self.builder_version,
            "fingerprint": self.fingerprint,
            "source_digest": self.source_digest,
            "state_spec_digest": self.state_spec_digest,
            "buckets": self.buckets,
            "files": self.files,
        })
    }

    pub fn from_json(value: &Value) -> Result<Self> {
        ensure!(
            value["abi"] == DEVICE_PLUGIN_ABI,
            "program manifest ABI {} is not {DEVICE_PLUGIN_ABI}",
            value["abi"]
        );
        let text = |key: &str| -> Result<String> {
            let s = value[key]
                .as_str()
                .with_context(|| format!("program manifest needs {key}"))?;
            ensure!(!s.is_empty(), "program manifest {key} is empty");
            Ok(s.to_owned())
        };
        let files: Vec<String> =
            serde_json::from_value(value["files"].clone()).context("program files")?;
        for f in &files {
            let p = Path::new(f);
            ensure!(
                p.is_relative()
                    && p.components()
                        .all(|c| matches!(c, std::path::Component::Normal(_))),
                "program file {f:?} escapes the program directory"
            );
        }
        Ok(Self {
            format: text("format")?,
            builder: text("builder")?,
            builder_version: text("builder_version")?,
            fingerprint: text("fingerprint")?,
            source_digest: text("source_digest")?,
            state_spec_digest: text("state_spec_digest")?,
            buckets: serde_json::from_value(value["buckets"].clone()).context("program buckets")?,
            files,
        })
    }

    pub fn write(&self, dir: &Path) -> Result<()> {
        fs::write(
            dir.join(PROGRAM_MANIFEST),
            serde_json::to_vec_pretty(&self.to_json())?,
        )
        .with_context(|| format!("writing the program manifest in {}", dir.display()))
    }

    /// Reads and checks the manifest of a program directory, including that every file exists.
    pub fn read(dir: &Path) -> Result<Self> {
        let path = dir.join(PROGRAM_MANIFEST);
        let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let manifest = Self::from_json(&serde_json::from_slice(&bytes)?)?;
        for f in &manifest.files {
            ensure!(dir.join(f).is_file(), "program file {f} is missing");
        }
        Ok(manifest)
    }
}

/// Turns a source graph into a program for the device in the request.
pub trait ProgramBuilder: Send + Sync {
    fn name(&self) -> &str;
    fn version(&self) -> &str;
    /// Source formats this builder reads.
    fn source_formats(&self) -> Vec<String>;
    /// Format of the programs it writes.
    fn program_format(&self) -> &str;
    /// Writes the program into `request.output` and returns its manifest. Builders may report
    /// [`BuildEvent::Ready`] for buckets that can serve before the build ends.
    fn build(
        &self,
        request: &BuildRequest,
        events: &mut dyn FnMut(BuildEvent),
    ) -> Result<ProgramManifest>;
}

/// Binds a built program to a worker that serves the ABI 1 step protocol (`model_worker.hpp`).
/// The worker takes device memory only from the fixed pool the host grants it.
pub trait ProgramExecutor: Send + Sync {
    fn program_formats(&self) -> Vec<String>;
    fn bind(&self, program: &Path, manifest: &ProgramManifest, plan: &Value) -> Result<Plugin>;
}

/// One generic operator a plugin implements, such as `paged_attn@1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperatorImpl {
    pub contract: String,
    pub implementation: String,
    pub dtypes: Vec<String>,
    pub layouts: Vec<String>,
}

impl OperatorImpl {
    pub fn to_json(&self) -> Value {
        json!({"contract": self.contract, "implementation": self.implementation,
               "dtypes": self.dtypes, "layouts": self.layouts})
    }

    pub fn from_json(value: &Value) -> Result<Self> {
        let strings = |key: &str| -> Result<Vec<String>> {
            Ok(serde_json::from_value(
                value.get(key).cloned().unwrap_or(json!([])),
            )?)
        };
        Ok(Self {
            contract: value["contract"]
                .as_str()
                .context("operator needs a contract")?
                .to_owned(),
            implementation: value["implementation"]
                .as_str()
                .context("operator needs an implementation")?
                .to_owned(),
            dtypes: strings("dtypes")?,
            layouts: strings("layouts")?,
        })
    }

    /// Reads the `operators` list of a `muxrt-operators.json` document.
    pub fn list_from_json(value: &Value) -> Result<Vec<Self>> {
        value["operators"]
            .as_array()
            .context("operators document needs an operators list")?
            .iter()
            .map(Self::from_json)
            .collect()
    }
}

/// The generic operator path that serves while no tuned program is ready.
pub trait OperatorProvider: Send + Sync {
    fn operators(&self) -> Vec<OperatorImpl>;
}

/// What a device plugin implements: its ID, family, interfaces and formats.
pub fn manifest(provider: &dyn DeviceProvider) -> Value {
    let mut interfaces = vec!["provider"];
    if provider.fingerprint().is_some() {
        interfaces.push("fingerprint");
    }
    let builders = provider.builders();
    if !builders.is_empty() {
        interfaces.push("builder");
    }
    let executor = provider.executor();
    if executor.is_some() {
        interfaces.push("executor");
    }
    let operators = provider.operators();
    if operators.is_some() {
        interfaces.push("operators");
    }
    let mut out = Map::new();
    out.insert("abi".into(), json!(DEVICE_PLUGIN_ABI));
    out.insert("id".into(), json!(provider.id()));
    out.insert("family".into(), json!(provider.family()));
    out.insert("interfaces".into(), json!(interfaces));
    out.insert(
        "builders".into(),
        builders
            .iter()
            .map(|b| {
                json!({"name": b.name(), "version": b.version(),
                       "source_formats": b.source_formats(), "program_format": b.program_format()})
            })
            .collect(),
    );
    out.insert(
        "program_formats".into(),
        json!(executor.map(|e| e.program_formats()).unwrap_or_default()),
    );
    out.insert(
        "operators".into(),
        operators
            .map(|o| o.operators().iter().map(OperatorImpl::to_json).collect())
            .unwrap_or_else(|| json!([])),
    );
    Value::Object(out)
}

/// Binds the program in `dir` for `domain`, refusing a program built for another device.
pub fn bind_program(
    provider: &dyn DeviceProvider,
    domain: &str,
    dir: &Path,
    plan: &Value,
) -> Result<Plugin> {
    let manifest = ProgramManifest::read(dir)?;
    let fingerprint = provider
        .fingerprint()
        .with_context(|| format!("device plugin {} reports no fingerprint", provider.id()))?
        .fingerprint(domain)?;
    ensure!(
        manifest.fingerprint == fingerprint.digest(),
        "program in {} was built for device {} but {domain} is {}",
        dir.display(),
        manifest.fingerprint,
        fingerprint.digest()
    );
    let executor = provider
        .executor()
        .with_context(|| format!("device plugin {} executes no programs", provider.id()))?;
    ensure!(
        executor.program_formats().contains(&manifest.format),
        "device plugin {} cannot execute {} programs",
        provider.id(),
        manifest.format
    );
    executor.bind(dir, &manifest, plan)
}

/// What a worker reports after it loaded a program: the manifest it executes and the memory it
/// took from the fixed grant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramReceipt {
    pub manifest: ProgramManifest,
    pub grant_bytes: u64,
    pub high_water_bytes: u64,
}

impl ProgramReceipt {
    pub fn to_json(&self) -> Value {
        let mut out = self.manifest.to_json();
        out["memory"] = json!({
            "grant_bytes": self.grant_bytes,
            "high_water_bytes": self.high_water_bytes,
        });
        out
    }

    pub fn from_json(value: &Value) -> Result<Self> {
        let memory = &value["memory"];
        let bytes = |key: &str| {
            memory[key]
                .as_u64()
                .with_context(|| format!("program receipt needs memory.{key}"))
        };
        Ok(Self {
            manifest: ProgramManifest::from_json(value)?,
            grant_bytes: bytes("grant_bytes")?,
            high_water_bytes: bytes("high_water_bytes")?,
        })
    }

    /// Checks the receipt stays inside its grant and, when given, matches the expected program
    /// and state specification.
    pub fn check(
        &self,
        expected: Option<&ProgramManifest>,
        state_spec_digest: Option<&str>,
    ) -> Result<()> {
        ensure!(self.grant_bytes > 0, "program receipt has no memory grant");
        ensure!(
            self.high_water_bytes <= self.grant_bytes,
            "program used {} bytes but was granted {}",
            self.high_water_bytes,
            self.grant_bytes
        );
        if let Some(expected) = expected {
            ensure!(
                &self.manifest == expected,
                "worker loaded a different program than the one bound"
            );
        }
        if let Some(digest) = state_spec_digest {
            ensure!(
                self.manifest.state_spec_digest == digest,
                "program was built for state spec {} but the plan needs {digest}",
                self.manifest.state_spec_digest
            );
        }
        Ok(())
    }
}

/// Whether a plan runs a generated program or the generic operator path.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)] // Returned once per load; never stored or queued.
pub enum ProgramChoice {
    Program {
        plugin: Plugin,
        manifest: ProgramManifest,
    },
    /// The program cannot serve this plan; the reason goes into the load evidence.
    Fallback { reason: String },
}

/// Picks the program in `dir` when it was built for this device, this state specification and
/// every bucket the plan needs; otherwise falls back to the generic operator path.
pub fn choose_program(
    provider: &dyn DeviceProvider,
    domain: &str,
    dir: &Path,
    state_spec: &Value,
    buckets: &[u32],
    plan: &Value,
) -> ProgramChoice {
    let chosen = (|| -> Result<ProgramChoice> {
        let manifest = ProgramManifest::read(dir)?;
        let digest = json_digest(state_spec);
        ensure!(
            manifest.state_spec_digest == digest,
            "program was built for state spec {} but the plan needs {digest}",
            manifest.state_spec_digest
        );
        let missing: Vec<u32> = buckets
            .iter()
            .copied()
            .filter(|b| !manifest.buckets.contains(b))
            .collect();
        ensure!(missing.is_empty(), "program lacks buckets {missing:?}");
        let plugin = bind_program(provider, domain, dir, plan)?;
        Ok(ProgramChoice::Program { plugin, manifest })
    })();
    chosen.unwrap_or_else(|e| ProgramChoice::Fallback {
        reason: format!("{e:#}"),
    })
}

/// Builds `source` for `domain` with the first builder of `provider` that reads its format.
#[allow(clippy::too_many_arguments)] // Each argument is an independent input of one build.
pub fn build_program(
    provider: &dyn DeviceProvider,
    domain: &str,
    source: SourceGraph,
    state_spec: Value,
    buckets: Vec<u32>,
    budget: BuildBudget,
    output: &Path,
    events: &mut dyn FnMut(BuildEvent),
) -> Result<ProgramManifest> {
    let fingerprint = provider
        .fingerprint()
        .with_context(|| format!("device plugin {} reports no fingerprint", provider.id()))?
        .fingerprint(domain)?;
    let builders = provider.builders();
    let Some(builder) = builders
        .iter()
        .find(|b| b.source_formats().contains(&source.format))
    else {
        bail!(
            "device plugin {} has no builder for {} graphs",
            provider.id(),
            source.format
        )
    };
    fs::create_dir_all(output)?;
    ensure!(
        fs::read_dir(output)?.next().is_none(),
        "build output {} is not empty",
        output.display()
    );
    let request = BuildRequest {
        source,
        state_spec,
        buckets,
        budget,
        fingerprint,
        output: output.to_owned(),
    };
    let manifest = builder.build(&request, events)?;
    let expected = ProgramManifest::for_request(*builder, &request);
    ensure!(
        manifest.fingerprint == expected.fingerprint
            && manifest.source_digest == expected.source_digest
            && manifest.state_spec_digest == expected.state_spec_digest
            && manifest.builder == expected.builder
            && manifest.builder_version == expected.builder_version
            && manifest.format == expected.format,
        "builder {} returned a manifest that does not match its request",
        builder.name()
    );
    ensure!(
        ProgramManifest::read(output)? == manifest,
        "builder {} did not write the manifest it returned",
        builder.name()
    );
    Ok(manifest)
}

/// Runs the checks every device plugin must pass on one domain and returns a report.
///
/// `scratch` must be an empty directory; the checks build into it and leave the program there.
pub fn conformance(
    provider: &dyn DeviceProvider,
    domain: &str,
    source: SourceGraph,
    state_spec: Value,
    buckets: Vec<u32>,
    budget: BuildBudget,
    scratch: &Path,
) -> Result<Value> {
    let described = manifest(provider);
    for interface in ["fingerprint", "builder", "executor"] {
        ensure!(
            described["interfaces"]
                .as_array()
                .is_some_and(|i| i.contains(&json!(interface))),
            "device plugin {} does not implement {interface}",
            provider.id()
        );
    }
    let fingerprints = provider.fingerprint().context("fingerprint interface")?;
    let first = fingerprints.fingerprint(domain)?;
    ensure!(
        fingerprints.fingerprint(domain)? == first,
        "fingerprint of {domain} changes between calls"
    );
    ensure!(
        Fingerprint::from_json(&first.to_json())? == first,
        "fingerprint of {domain} does not survive JSON"
    );

    let program = scratch.join("program");
    let mut events = Vec::new();
    let built = build_program(
        provider,
        domain,
        source.clone(),
        state_spec.clone(),
        buckets.clone(),
        budget,
        &program,
        &mut |e| events.push(e),
    )?;
    ensure!(
        built.buckets == buckets,
        "program does not cover the requested buckets"
    );
    let mut last = 0.0;
    for event in &events {
        match event {
            BuildEvent::Progress { fraction, .. } => {
                ensure!(
                    (last..=1.0).contains(fraction),
                    "build progress {fraction} is out of order"
                );
                last = *fraction;
            }
            BuildEvent::Ready { buckets: ready } => ensure!(
                ready.iter().all(|b| buckets.contains(b)),
                "builder reported buckets {ready:?} that were not requested"
            ),
        }
        ensure!(
            BuildEvent::from_json(&event.to_json())? == *event,
            "build event {event:?} does not survive JSON"
        );
    }
    ensure!(
        build_program(
            provider,
            domain,
            source,
            state_spec,
            buckets,
            budget,
            &program,
            &mut |_| {}
        )
        .is_err(),
        "a build overwrote an existing program"
    );

    let worker = bind_program(provider, domain, &program, &json!({}))?;
    ensure!(
        !worker.program.as_os_str().is_empty(),
        "bound worker has no program"
    );

    let foreign = scratch.join("foreign");
    fs::create_dir(&foreign)?;
    for file in &built.files {
        fs::copy(program.join(file), foreign.join(file))?;
    }
    let mut other = built.clone();
    other.fingerprint = sha256(b"another device");
    other.write(&foreign)?;
    ensure!(
        bind_program(provider, domain, &foreign, &json!({})).is_err(),
        "a program built for another device was bound"
    );

    Ok(json!({
        "plugin": described,
        "domain": domain,
        "fingerprint": first.to_json(),
        "digest": first.digest(),
        "program": built.to_json(),
        "events": events.iter().map(BuildEvent::to_json).collect::<Vec<_>>(),
        "worker": worker,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::{Reference, DOMAIN, SOURCE_FORMAT};

    fn source(dir: &Path) -> SourceGraph {
        let path = dir.join("graph.json");
        let bytes = br#"{"ops":["embed","decode"]}"#;
        fs::write(&path, bytes).unwrap();
        SourceGraph {
            format: SOURCE_FORMAT.into(),
            path,
            digest: sha256(bytes),
        }
    }

    const BUDGET: BuildBudget = BuildBudget {
        seconds: 60,
        memory_mib: 64,
    };

    #[test]
    fn fingerprints_need_the_required_fields_and_digest_canonically() {
        assert!(Fingerprint::new([("vendor", "x"), ("arch", "y"), ("driver", "1")]).is_err());
        assert!(Fingerprint::new([("Vendor", "x")]).is_err());
        let a = Fingerprint::new([
            ("vendor", "x"),
            ("arch", "y"),
            ("driver", "1"),
            ("runtime", "2"),
        ])
        .unwrap();
        let b = Fingerprint::new([
            ("runtime", "2"),
            ("driver", "1"),
            ("arch", "y"),
            ("vendor", "x "),
        ])
        .unwrap();
        assert_eq!(a.digest(), b.digest());
        let c = Fingerprint::new([
            ("vendor", "x"),
            ("arch", "y"),
            ("driver", "1"),
            ("runtime", "3"),
        ])
        .unwrap();
        assert_ne!(a.digest(), c.digest());
        assert_eq!(Fingerprint::from_json(&a.to_json()).unwrap(), a);
    }

    #[test]
    fn manifests_reject_other_abis_and_escaping_files() {
        let good = json!({"abi": 1, "format": "f", "builder": "b", "builder_version": "1",
            "fingerprint": "sha256:0", "source_digest": "s", "state_spec_digest": "t",
            "buckets": [1], "files": ["a/b.bin"]});
        let parsed = ProgramManifest::from_json(&good).unwrap();
        assert_eq!(
            ProgramManifest::from_json(&parsed.to_json()).unwrap(),
            parsed
        );
        let mut bad = good.clone();
        bad["abi"] = json!(2);
        assert!(ProgramManifest::from_json(&bad).is_err());
        for path in ["../x", "/etc/passwd", "a/../../x"] {
            let mut bad = good.clone();
            bad["files"] = json!([path]);
            assert!(ProgramManifest::from_json(&bad).is_err(), "{path}");
        }
    }

    #[test]
    fn the_reference_plugin_passes_conformance() {
        let dir = tempfile::tempdir().unwrap();
        let plugin = Reference::new("/bin/true");
        let scratch = dir.path().join("scratch");
        fs::create_dir(&scratch).unwrap();
        let report = conformance(
            &plugin,
            DOMAIN,
            source(dir.path()),
            json!({"kv": "paged"}),
            vec![1, 8, 64],
            BUDGET,
            &scratch,
        )
        .unwrap();
        assert_eq!(
            report["plugin"]["interfaces"],
            json!([
                "provider",
                "fingerprint",
                "builder",
                "executor",
                "operators"
            ])
        );
        assert_eq!(report["plugin"]["operators"][0]["contract"], "paged_attn@1");
        assert_eq!(report["program"]["files"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn a_driver_change_invalidates_built_programs() {
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("program");
        let old = Reference::new("/bin/true");
        build_program(
            &old,
            DOMAIN,
            source(dir.path()),
            json!({}),
            vec![1],
            BUDGET,
            &program,
            &mut |_| {},
        )
        .unwrap();
        assert!(bind_program(&old, DOMAIN, &program, &json!({})).is_ok());
        let new = Reference {
            driver: "next".into(),
            ..Reference::new("/bin/true")
        };
        let err = bind_program(&new, DOMAIN, &program, &json!({})).unwrap_err();
        assert!(err.to_string().contains("was built for device"), "{err}");
    }

    #[test]
    fn builds_reject_unknown_formats_and_tampered_sources() {
        let dir = tempfile::tempdir().unwrap();
        let plugin = Reference::new("/bin/true");
        let mut onnx = source(dir.path());
        onnx.format = "onnx".into();
        let out = dir.path().join("a");
        assert!(build_program(
            &plugin,
            DOMAIN,
            onnx,
            json!({}),
            vec![1],
            BUDGET,
            &out,
            &mut |_| {}
        )
        .is_err());
        let mut tampered = source(dir.path());
        tampered.digest = sha256(b"other");
        let out = dir.path().join("b");
        assert!(build_program(
            &plugin,
            DOMAIN,
            tampered,
            json!({}),
            vec![1],
            BUDGET,
            &out,
            &mut |_| {}
        )
        .is_err());
    }

    fn built(dir: &Path, spec: Value, buckets: Vec<u32>) -> (Reference, PathBuf) {
        let plugin = Reference::new("/bin/true");
        let program = dir.join("program");
        build_program(
            &plugin,
            DOMAIN,
            source(dir),
            spec,
            buckets,
            BUDGET,
            &program,
            &mut |_| {},
        )
        .unwrap();
        (plugin, program)
    }

    #[test]
    fn programs_are_chosen_only_when_spec_buckets_and_device_match() {
        let dir = tempfile::tempdir().unwrap();
        let spec = json!({"kv": "paged"});
        let (plugin, program) = built(dir.path(), spec.clone(), vec![1, 8]);
        let choose = |p: &Reference, spec: &Value, buckets: &[u32]| {
            choose_program(p, DOMAIN, &program, spec, buckets, &json!({}))
        };
        match choose(&plugin, &spec, &[1, 8]) {
            ProgramChoice::Program { manifest, .. } => assert_eq!(manifest.buckets, vec![1, 8]),
            other => panic!("{other:?}"),
        }
        let fallback = |choice| match choice {
            ProgramChoice::Fallback { reason } => reason,
            other => panic!("{other:?}"),
        };
        assert!(fallback(choose(&plugin, &json!({"kv": "flat"}), &[1])).contains("state spec"));
        assert!(fallback(choose(&plugin, &spec, &[1, 64])).contains("lacks buckets [64]"));
        let moved = Reference {
            driver: "next".into(),
            ..Reference::new("/bin/true")
        };
        assert!(fallback(choose(&moved, &spec, &[1])).contains("was built for device"));
        let empty = dir.path().join("none");
        assert!(matches!(
            choose_program(&plugin, DOMAIN, &empty, &spec, &[1], &json!({})),
            ProgramChoice::Fallback { .. }
        ));
    }

    #[test]
    fn receipts_must_stay_inside_their_grant_and_match_the_bound_program() {
        let dir = tempfile::tempdir().unwrap();
        let spec = json!({"kv": "paged"});
        let (_, program) = built(dir.path(), spec.clone(), vec![1]);
        let manifest = ProgramManifest::read(&program).unwrap();
        let receipt = ProgramReceipt {
            manifest: manifest.clone(),
            grant_bytes: 1 << 20,
            high_water_bytes: 4096,
        };
        let parsed = ProgramReceipt::from_json(&receipt.to_json()).unwrap();
        assert_eq!(parsed, receipt);
        let digest = json_digest(&spec);
        parsed.check(Some(&manifest), Some(&digest)).unwrap();
        let over = ProgramReceipt {
            high_water_bytes: (1 << 20) + 1,
            ..receipt.clone()
        };
        assert!(over
            .check(None, None)
            .unwrap_err()
            .to_string()
            .contains("was granted"));
        let ungranted = ProgramReceipt {
            grant_bytes: 0,
            high_water_bytes: 0,
            ..receipt.clone()
        };
        assert!(ungranted.check(None, None).is_err());
        assert!(receipt.check(None, Some("other")).is_err());
        let other = ProgramManifest {
            buckets: vec![2],
            ..manifest
        };
        assert!(receipt.check(Some(&other), None).is_err());
        let mut no_memory = receipt.to_json();
        no_memory.as_object_mut().unwrap().remove("memory");
        assert!(ProgramReceipt::from_json(&no_memory).is_err());
    }

    #[test]
    fn providers_without_interfaces_describe_only_the_provider() {
        struct Bare;
        impl DeviceProvider for Bare {
            fn id(&self) -> &'static str {
                "bare"
            }
            fn family(&self) -> &'static str {
                "bare"
            }
            fn class(&self) -> &'static str {
                "gpu"
            }
            fn discover(&self, _: &mut Value) -> Result<()> {
                Ok(())
            }
        }
        assert_eq!(manifest(&Bare)["interfaces"], json!(["provider"]));
        let dir = tempfile::tempdir().unwrap();
        assert!(bind_program(&Bare, "bare:0", dir.path(), &json!({})).is_err());
    }
}
