//! Programs generated on this machine, cached per device.
//!
//! One slot holds the program of one `(domain, builder, source graph, state spec)`. Beside the
//! builder's [`PROGRAM_MANIFEST`] the cache writes [`CACHE_RECORD`]: the full cache key
//! (fingerprint digest, builder name and version, source digest, state-spec digest) and the
//! digest of every file. A lookup serves the slot only when the key still matches the device and
//! every digest still matches the files; otherwise it rebuilds and says why. Programs brought
//! from elsewhere are adopted only when they were built for this device's fingerprint.
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use crate::{
    program::{
        build_program, json_digest, sha256, BuildBudget, BuildEvent, ProgramManifest, SourceGraph,
        PROGRAM_MANIFEST,
    },
    DeviceProvider,
};

/// File name of the cache record inside a cached program directory.
pub const CACHE_RECORD: &str = "cache.json";

/// What a cached program must have been built from. Any change invalidates it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheKey {
    pub fingerprint: String,
    pub builder: String,
    pub builder_version: String,
    pub source_digest: String,
    pub state_spec_digest: String,
}

impl CacheKey {
    /// The key for building `source` on `domain` with the builder `provider` would pick.
    pub fn for_build(
        provider: &dyn DeviceProvider,
        domain: &str,
        source: &SourceGraph,
        state_spec: &Value,
    ) -> Result<Self> {
        let fingerprint = provider
            .fingerprint()
            .with_context(|| format!("device plugin {} reports no fingerprint", provider.id()))?
            .fingerprint(domain)?;
        let builders = provider.builders();
        let builder = builders
            .iter()
            .find(|b| b.source_formats().contains(&source.format))
            .with_context(|| {
                format!(
                    "device plugin {} has no builder for {} graphs",
                    provider.id(),
                    source.format
                )
            })?;
        Ok(Self {
            fingerprint: fingerprint.digest(),
            builder: builder.name().to_owned(),
            builder_version: builder.version().to_owned(),
            source_digest: source.digest.clone(),
            state_spec_digest: json_digest(state_spec),
        })
    }

    fn of(manifest: &ProgramManifest) -> Self {
        Self {
            fingerprint: manifest.fingerprint.clone(),
            builder: manifest.builder.clone(),
            builder_version: manifest.builder_version.clone(),
            source_digest: manifest.source_digest.clone(),
            state_spec_digest: manifest.state_spec_digest.clone(),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "fingerprint": self.fingerprint,
            "builder": self.builder,
            "builder_version": self.builder_version,
            "source_digest": self.source_digest,
            "state_spec_digest": self.state_spec_digest,
        })
    }

    pub fn from_json(value: &Value) -> Result<Self> {
        let text = |key: &str| -> Result<String> {
            Ok(value[key]
                .as_str()
                .with_context(|| format!("cache key needs {key}"))?
                .to_owned())
        };
        Ok(Self {
            fingerprint: text("fingerprint")?,
            builder: text("builder")?,
            builder_version: text("builder_version")?,
            source_digest: text("source_digest")?,
            state_spec_digest: text("state_spec_digest")?,
        })
    }

    /// `sha256:<hex>` of the key; the cache's name for one program.
    pub fn digest(&self) -> String {
        json_digest(&self.to_json())
    }

    /// The first field that differs from `other`, as `field old -> new`.
    fn difference(&self, other: &Self) -> Option<String> {
        let (a, b) = (self.to_json(), other.to_json());
        [
            "fingerprint",
            "builder_version",
            "builder",
            "source_digest",
            "state_spec_digest",
        ]
        .into_iter()
        .find(|k| a[k] != b[k])
        .map(|k| format!("{k} changed from {} to {}", a[k], b[k]))
    }

    /// The slot ignores what changes over time on one device, so a stale program is replaced.
    fn slot(&self, domain: &str) -> String {
        let id = json_digest(&json!({
            "domain": domain,
            "builder": self.builder,
            "source_digest": self.source_digest,
            "state_spec_digest": self.state_spec_digest,
        }));
        let domain: String = domain
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let hex = id.trim_start_matches("sha256:");
        format!("{domain}/{}", &hex[..16])
    }
}

/// How the cache answered one request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheOutcome {
    /// The cached program matched the key and every file digest.
    Hit,
    /// The program was (re)built on this device; `reason` says why the cache could not serve.
    Rebuilt { reason: String },
    /// A program brought from elsewhere was checked and copied into the cache.
    Adopted,
    /// No program is available; the plan falls back to generic operators.
    Rejected { reason: String },
}

/// The evidence of one cache request, written into the load report.
#[derive(Clone, Debug)]
pub struct CacheReceipt {
    pub key: CacheKey,
    pub outcome: CacheOutcome,
    /// The program directory, absent when rejected.
    pub dir: Option<PathBuf>,
    pub manifest: Option<ProgramManifest>,
}

impl CacheReceipt {
    pub fn to_json(&self) -> Value {
        let (outcome, reason) = match &self.outcome {
            CacheOutcome::Hit => ("hit", None),
            CacheOutcome::Rebuilt { reason } => ("rebuilt", Some(reason)),
            CacheOutcome::Adopted => ("adopted", None),
            CacheOutcome::Rejected { reason } => ("rejected", Some(reason)),
        };
        json!({
            "outcome": outcome,
            "reason": reason,
            "key": self.key.to_json(),
            "key_digest": self.key.digest(),
            "dir": self.dir,
            "program": self.manifest.as_ref().map(ProgramManifest::to_json),
        })
    }
}

/// Digest of every file of the program in `dir`, the manifest included.
fn file_digests(dir: &Path, manifest: &ProgramManifest) -> Result<BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    for f in manifest
        .files
        .iter()
        .map(String::as_str)
        .chain([PROGRAM_MANIFEST])
    {
        let bytes = fs::read(dir.join(f)).with_context(|| format!("reading program file {f}"))?;
        out.insert(f.to_owned(), sha256(&bytes));
    }
    Ok(out)
}

/// Checks the program in `dir` against `key` and its recorded digests.
fn verify(dir: &Path, key: &CacheKey) -> Result<ProgramManifest> {
    let record: Value = serde_json::from_slice(
        &fs::read(dir.join(CACHE_RECORD)).context("reading the cache record")?,
    )
    .context("parsing the cache record")?;
    let recorded = CacheKey::from_json(&record["key"])?;
    if let Some(change) = recorded.difference(key) {
        anyhow::bail!("{change}");
    }
    let manifest = ProgramManifest::read(dir)?;
    if let Some(change) = CacheKey::of(&manifest).difference(key) {
        anyhow::bail!("program manifest disagrees with its cache record: {change}");
    }
    let expected: BTreeMap<String, String> =
        serde_json::from_value(record["files"].clone()).context("cache record files")?;
    let actual = file_digests(dir, &manifest)?;
    for (file, digest) in &expected {
        ensure!(
            actual.get(file) == Some(digest),
            "digest of {file} does not match the cache record"
        );
    }
    ensure!(
        actual.keys().eq(expected.keys()),
        "program files do not match the cache record"
    );
    Ok(manifest)
}

/// Why a slot cannot serve a request, and the buckets of the valid program it holds, if any.
struct Miss {
    reason: String,
    buckets: Vec<u32>,
}

/// The verified program in `slot` when it serves every bucket of `want`.
fn cached(slot: &Path, key: &CacheKey, want: &[u32]) -> std::result::Result<ProgramManifest, Miss> {
    if !slot.exists() {
        return Err(Miss {
            reason: "not cached".to_owned(),
            buckets: Vec::new(),
        });
    }
    let manifest = verify(slot, key).map_err(|e| Miss {
        reason: format!("{e:#}"),
        buckets: Vec::new(),
    })?;
    let missing: Vec<u32> = want
        .iter()
        .copied()
        .filter(|b| !manifest.buckets.contains(b))
        .collect();
    if missing.is_empty() {
        Ok(manifest)
    } else {
        Err(Miss {
            reason: format!("cached program lacks buckets {missing:?}"),
            buckets: manifest.buckets,
        })
    }
}

/// Programs generated on this machine, under one root such as `programs/`.
pub struct ProgramCache {
    root: PathBuf,
}

impl ProgramCache {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Serves the cached program for this request without building anything. A miss comes back
    /// rejected with the reason a build would give, and leaves the cache unchanged.
    pub fn lookup(
        &self,
        provider: &dyn DeviceProvider,
        domain: &str,
        source: &SourceGraph,
        state_spec: &Value,
        buckets: &[u32],
    ) -> Result<CacheReceipt> {
        let key = CacheKey::for_build(provider, domain, source, state_spec)?;
        let slot = self.root.join(key.slot(domain));
        Ok(match cached(&slot, &key, buckets) {
            Ok(manifest) => CacheReceipt {
                key,
                outcome: CacheOutcome::Hit,
                dir: Some(slot),
                manifest: Some(manifest),
            },
            Err(miss) => CacheReceipt {
                key,
                outcome: CacheOutcome::Rejected {
                    reason: miss.reason,
                },
                dir: None,
                manifest: None,
            },
        })
    }

    /// Serves the cached program for this request, or builds it on this device and caches it.
    ///
    /// A cached program missing a requested bucket is rebuilt with the union of both bucket sets.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        &self,
        provider: &dyn DeviceProvider,
        domain: &str,
        source: SourceGraph,
        state_spec: Value,
        buckets: Vec<u32>,
        budget: BuildBudget,
        events: &mut dyn FnMut(BuildEvent),
    ) -> Result<CacheReceipt> {
        let key = CacheKey::for_build(provider, domain, &source, &state_spec)?;
        let slot = self.root.join(key.slot(domain));
        let mut want = buckets;
        let reason = match cached(&slot, &key, &want) {
            Ok(manifest) => {
                return Ok(CacheReceipt {
                    key,
                    outcome: CacheOutcome::Hit,
                    dir: Some(slot),
                    manifest: Some(manifest),
                })
            }
            Err(miss) => {
                for b in miss.buckets {
                    if !want.contains(&b) {
                        want.push(b);
                    }
                }
                miss.reason
            }
        };
        let staging = self.staging(&slot)?;
        let built = build_program(
            provider, domain, source, state_spec, want, budget, &staging, events,
        )
        .and_then(|manifest| {
            self.commit(&staging, &slot, &key, &manifest)?;
            Ok(manifest)
        });
        match built {
            Ok(manifest) => Ok(CacheReceipt {
                key,
                outcome: CacheOutcome::Rebuilt { reason },
                dir: Some(slot),
                manifest: Some(manifest),
            }),
            Err(e) => {
                let _ = fs::remove_dir_all(&staging);
                Ok(CacheReceipt {
                    key,
                    outcome: CacheOutcome::Rejected {
                        reason: format!("{reason}; build failed: {e:#}"),
                    },
                    dir: None,
                    manifest: None,
                })
            }
        }
    }

    /// Adopts a program built elsewhere when it was built for this device, this builder version,
    /// this source and this state spec; otherwise rejects it and leaves the cache unchanged.
    pub fn adopt(
        &self,
        provider: &dyn DeviceProvider,
        domain: &str,
        source: &SourceGraph,
        state_spec: &Value,
        external: &Path,
    ) -> Result<CacheReceipt> {
        let key = CacheKey::for_build(provider, domain, source, state_spec)?;
        let slot = self.root.join(key.slot(domain));
        let checked = (|| -> Result<ProgramManifest> {
            let manifest = ProgramManifest::read(external)?;
            if let Some(change) = CacheKey::of(&manifest).difference(&key) {
                anyhow::bail!("external program does not match this device: {change}");
            }
            if external.join(CACHE_RECORD).exists() {
                verify(external, &key)?;
            }
            let staging = self.staging(&slot)?;
            for f in manifest
                .files
                .iter()
                .map(String::as_str)
                .chain([PROGRAM_MANIFEST])
            {
                let to = staging.join(f);
                if let Some(parent) = to.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::copy(external.join(f), to).with_context(|| format!("copying {f}"))?;
            }
            // Check the copy, not the source, so a file swapped during the copy is caught.
            ensure!(
                ProgramManifest::read(&staging)? == manifest,
                "external program changed while it was copied"
            );
            self.commit(&staging, &slot, &key, &manifest)?;
            Ok(manifest)
        })();
        if checked.is_err() {
            if let Ok(staging) = self.staging_path(&slot) {
                let _ = fs::remove_dir_all(staging);
            }
        }
        Ok(match checked {
            Ok(manifest) => CacheReceipt {
                key,
                outcome: CacheOutcome::Adopted,
                dir: Some(slot),
                manifest: Some(manifest),
            },
            Err(e) => CacheReceipt {
                key,
                outcome: CacheOutcome::Rejected {
                    reason: format!("{e:#}"),
                },
                dir: None,
                manifest: None,
            },
        })
    }

    /// An empty directory beside `slot`, so the final rename stays on one file system.
    fn staging(&self, slot: &Path) -> Result<PathBuf> {
        let parent = slot.parent().context("cache slot has no parent")?;
        fs::create_dir_all(parent)?;
        let staging = self.staging_path(slot)?;
        if staging.exists() {
            fs::remove_dir_all(&staging)?;
        }
        Ok(staging)
    }

    fn staging_path(&self, slot: &Path) -> Result<PathBuf> {
        let parent = slot.parent().context("cache slot has no parent")?;
        let name = slot.file_name().context("cache slot has no name")?;
        Ok(parent.join(format!(
            ".{}.{}.tmp",
            name.to_string_lossy(),
            std::process::id()
        )))
    }

    /// Records the key and file digests, then replaces `slot` with `staging`.
    fn commit(
        &self,
        staging: &Path,
        slot: &Path,
        key: &CacheKey,
        manifest: &ProgramManifest,
    ) -> Result<()> {
        let record = json!({
            "key": key.to_json(),
            "files": file_digests(staging, manifest)?,
        });
        fs::write(
            staging.join(CACHE_RECORD),
            serde_json::to_vec_pretty(&record)?,
        )?;
        if slot.exists() {
            fs::remove_dir_all(slot)
                .with_context(|| format!("removing stale program {}", slot.display()))?;
        }
        fs::rename(staging, slot)
            .with_context(|| format!("installing program into {}", slot.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::{Reference, DOMAIN, SOURCE_FORMAT};

    const BUDGET: BuildBudget = BuildBudget {
        seconds: 60,
        memory_mib: 64,
    };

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

    fn resolve(
        cache: &ProgramCache,
        device: &Reference,
        src: &SourceGraph,
        spec: Value,
        buckets: Vec<u32>,
    ) -> CacheReceipt {
        cache
            .resolve(
                device,
                DOMAIN,
                src.clone(),
                spec,
                buckets,
                BUDGET,
                &mut |_| {},
            )
            .unwrap()
    }

    fn rebuilt_because(receipt: &CacheReceipt) -> &str {
        match &receipt.outcome {
            CacheOutcome::Rebuilt { reason } => reason,
            other => panic!("expected a rebuild, got {other:?}"),
        }
    }

    #[test]
    fn lookup_serves_only_hits_and_never_builds() {
        let tmp = tempfile::tempdir().unwrap();
        let src = source(tmp.path());
        let cache = ProgramCache::new(tmp.path().join("programs"));
        let device = Reference::new("/bin/true");
        let spec = json!({"kv": "paged"});
        let miss = |buckets: &[u32]| match cache
            .lookup(&device, DOMAIN, &src, &spec, buckets)
            .unwrap()
            .outcome
        {
            CacheOutcome::Rejected { reason } => reason,
            other => panic!("expected a miss, got {other:?}"),
        };

        assert_eq!(miss(&[1]), "not cached");
        assert!(!cache.root().exists());
        let built = resolve(&cache, &device, &src, spec.clone(), vec![1, 8]);
        let hit = cache.lookup(&device, DOMAIN, &src, &spec, &[8]).unwrap();
        assert_eq!(hit.outcome, CacheOutcome::Hit);
        assert_eq!(hit.dir, built.dir);
        assert!(miss(&[1, 32]).contains("lacks buckets [32]"));
    }

    #[test]
    fn a_second_request_hits_and_more_buckets_rebuild_the_union() {
        let tmp = tempfile::tempdir().unwrap();
        let src = source(tmp.path());
        let cache = ProgramCache::new(tmp.path().join("programs"));
        let device = Reference::new("/bin/true");
        let spec = json!({"kv": "paged"});

        let first = resolve(&cache, &device, &src, spec.clone(), vec![1, 8]);
        assert_eq!(rebuilt_because(&first), "not cached");
        let dir = first.dir.clone().unwrap();
        assert!(dir.starts_with(cache.root().join("reference_0")));
        assert!(dir.join(CACHE_RECORD).exists());

        let second = resolve(&cache, &device, &src, spec.clone(), vec![8]);
        assert_eq!(second.outcome, CacheOutcome::Hit);
        assert_eq!(second.dir, first.dir);
        assert_eq!(second.to_json()["outcome"], "hit");

        let third = resolve(&cache, &device, &src, spec.clone(), vec![32]);
        assert!(rebuilt_because(&third).contains("lacks buckets [32]"));
        let mut buckets = third.manifest.unwrap().buckets;
        buckets.sort();
        assert_eq!(buckets, vec![1, 8, 32]);
        assert_eq!(
            resolve(&cache, &device, &src, spec, vec![1]).outcome,
            CacheOutcome::Hit
        );
    }

    #[test]
    fn a_fingerprint_change_rebuilds_and_says_so() {
        let tmp = tempfile::tempdir().unwrap();
        let src = source(tmp.path());
        let cache = ProgramCache::new(tmp.path().join("programs"));
        let spec = json!({});
        let old = Reference::new("/bin/true");
        let first = resolve(&cache, &old, &src, spec.clone(), vec![1]);

        let new = Reference {
            driver: "next".into(),
            ..Reference::new("/bin/true")
        };
        let second = resolve(&cache, &new, &src, spec, vec![1]);
        let reason = rebuilt_because(&second);
        assert!(reason.starts_with("fingerprint changed"), "{reason}");
        assert_eq!(
            second.dir, first.dir,
            "the stale program is replaced in place"
        );
        assert_ne!(second.key.fingerprint, first.key.fingerprint);
        assert_eq!(second.manifest.unwrap().fingerprint, second.key.fingerprint);
    }

    #[test]
    fn a_tampered_file_is_never_served() {
        let tmp = tempfile::tempdir().unwrap();
        let src = source(tmp.path());
        let cache = ProgramCache::new(tmp.path().join("programs"));
        let device = Reference::new("/bin/true");
        let first = resolve(&cache, &device, &src, json!({}), vec![1]);
        let dir = first.dir.unwrap();
        let file = &first.manifest.unwrap().files[0];
        fs::write(dir.join(file), b"tampered").unwrap();

        let second = resolve(&cache, &device, &src, json!({}), vec![1]);
        let reason = rebuilt_because(&second);
        assert!(reason.contains(&format!("digest of {file}")), "{reason}");
        assert_eq!(
            resolve(&cache, &device, &src, json!({}), vec![1]).outcome,
            CacheOutcome::Hit
        );

        // A forged manifest is caught by its own recorded digest.
        let manifest = dir.join(PROGRAM_MANIFEST);
        let mut forged: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
        forged["buckets"] = json!([1, 2]);
        fs::write(&manifest, serde_json::to_vec(&forged).unwrap()).unwrap();
        let third = resolve(&cache, &device, &src, json!({}), vec![1]);
        assert!(rebuilt_because(&third).contains("digest of program.json"));
    }

    #[test]
    fn a_program_copied_from_another_device_is_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let src = source(tmp.path());
        let other = Reference {
            driver: "elsewhere".into(),
            ..Reference::new("/bin/true")
        };
        let foreign = ProgramCache::new(tmp.path().join("foreign"));
        let shipped = resolve(&foreign, &other, &src, json!({}), vec![1])
            .dir
            .unwrap();

        let cache = ProgramCache::new(tmp.path().join("programs"));
        let device = Reference::new("/bin/true");
        let receipt = cache
            .adopt(&device, DOMAIN, &src, &json!({}), &shipped)
            .unwrap();
        match &receipt.outcome {
            CacheOutcome::Rejected { reason } => {
                assert!(reason.contains("fingerprint changed"), "{reason}")
            }
            other => panic!("expected a rejection, got {other:?}"),
        }
        assert_eq!(receipt.to_json()["outcome"], "rejected");
        assert!(!cache.root().exists(), "a rejected program leaves no trace");
    }

    #[test]
    fn a_program_from_the_same_device_is_adopted_after_its_digests_check() {
        let tmp = tempfile::tempdir().unwrap();
        let src = source(tmp.path());
        let device = Reference::new("/bin/true");
        let elsewhere = ProgramCache::new(tmp.path().join("shipped"));
        let first = resolve(&elsewhere, &device, &src, json!({}), vec![1]);
        let shipped = first.dir.unwrap();
        let cache = ProgramCache::new(tmp.path().join("programs"));

        // A wrong state spec is a different program.
        let wrong = cache
            .adopt(&device, DOMAIN, &src, &json!({"kv": "other"}), &shipped)
            .unwrap();
        assert!(matches!(wrong.outcome, CacheOutcome::Rejected { .. }));

        let file = &first.manifest.unwrap().files[0];
        let original = fs::read(shipped.join(file)).unwrap();
        fs::write(shipped.join(file), b"tampered").unwrap();
        let tampered = cache
            .adopt(&device, DOMAIN, &src, &json!({}), &shipped)
            .unwrap();
        assert!(matches!(tampered.outcome, CacheOutcome::Rejected { .. }));
        fs::write(shipped.join(file), original).unwrap();

        let adopted = cache
            .adopt(&device, DOMAIN, &src, &json!({}), &shipped)
            .unwrap();
        assert_eq!(adopted.outcome, CacheOutcome::Adopted);
        assert_eq!(
            resolve(&cache, &device, &src, json!({}), vec![1]).outcome,
            CacheOutcome::Hit
        );
    }

    #[test]
    fn a_new_state_spec_gets_its_own_program() {
        let tmp = tempfile::tempdir().unwrap();
        let src = source(tmp.path());
        let cache = ProgramCache::new(tmp.path().join("programs"));
        let device = Reference::new("/bin/true");
        let a = resolve(&cache, &device, &src, json!({"kv": "paged"}), vec![1]);
        let b = resolve(&cache, &device, &src, json!({"kv": "ring"}), vec![1]);
        assert_eq!(rebuilt_because(&b), "not cached");
        assert_ne!(a.dir, b.dir);
        assert_ne!(a.key.digest(), b.key.digest());
        assert_eq!(
            resolve(&cache, &device, &src, json!({"kv": "paged"}), vec![1]).outcome,
            CacheOutcome::Hit
        );
    }

    #[test]
    fn a_source_no_builder_reads_has_no_cache_key() {
        let tmp = tempfile::tempdir().unwrap();
        let mut src = source(tmp.path());
        src.format = "onnx".into();
        let cache = ProgramCache::new(tmp.path().join("programs"));
        let device = Reference::new("/bin/true");
        assert!(
            cache
                .resolve(
                    &device,
                    DOMAIN,
                    src,
                    json!({}),
                    vec![1],
                    BUDGET,
                    &mut |_| {}
                )
                .is_err(),
            "no builder reads onnx, so there is no key at all"
        );
    }
}
