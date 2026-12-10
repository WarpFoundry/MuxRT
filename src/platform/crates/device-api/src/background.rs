//! Building device programs in the background while the generic path serves.
//!
//! On first load nothing is built yet, so every request takes the generic operators. A
//! [`BackgroundBuild`] then works through the shape buckets one at a time inside the
//! [`BuildGrant`] the scheduler handed out, resolving each through the [`ProgramCache`] so a
//! bucket counts as ready only once its program is committed to the cache. The executor calls
//! [`BackgroundBuild::at_safe_point`] between steps; only there do newly ready buckets switch from
//! the generic path to the program, and each switch leaves a [`SwitchReceipt`]. A bucket whose
//! build fails, panics or no longer fits the grant stays on the generic path with the reason, and
//! the other buckets carry on.
use serde_json::{json, Value};
use std::{
    collections::BTreeSet,
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, MutexGuard,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use crate::{
    cache::{CacheOutcome, ProgramCache},
    program::{BuildBudget, BuildEvent, SourceGraph},
    DeviceProvider, ProgramManifest,
};

/// Build time and memory the scheduler grants. The scheduler may revoke it at any time; the
/// bucket being built finishes, and the rest stay on the generic path.
#[derive(Clone, Debug)]
pub struct BuildGrant {
    pub time: Duration,
    pub memory_mib: u64,
    revoked: Arc<AtomicBool>,
}

impl BuildGrant {
    pub fn new(time: Duration, memory_mib: u64) -> Self {
        Self {
            time,
            memory_mib,
            revoked: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Stops further builds under this grant, for instance when online latency needs the device.
    pub fn revoke(&self) {
        self.revoked.store(true, Ordering::SeqCst);
    }

    pub fn is_revoked(&self) -> bool {
        self.revoked.load(Ordering::SeqCst)
    }
}

/// Where one bucket's build stands.
#[derive(Clone, Debug, PartialEq)]
pub enum BucketState {
    Queued,
    Building,
    /// Committed to the cache; switches at the next safe point.
    Ready,
    Failed {
        reason: String,
    },
    /// Not built because the grant ran out or was revoked.
    Skipped {
        reason: String,
    },
}

#[derive(Clone, Debug)]
struct BucketProgress {
    bucket: u32,
    state: BucketState,
    /// `hit`, `rebuilt` or `adopted` once ready, with the cache's reason for a rebuild.
    outcome: Option<(String, Option<String>)>,
    fraction: f64,
    note: Option<String>,
    tuning_seconds: Option<f64>,
}

#[derive(Default)]
struct Shared {
    buckets: Vec<BucketProgress>,
    /// The newest committed program; it covers every ready bucket.
    committed: Option<(PathBuf, ProgramManifest)>,
    done: bool,
}

/// The evidence of one switch from the generic path to a program.
#[derive(Clone, Debug, PartialEq)]
pub struct SwitchReceipt {
    pub bucket: u32,
    pub program: PathBuf,
    pub builder: String,
    pub builder_version: String,
    /// Seconds from the start of the background build to the switch.
    pub at_seconds: f64,
    /// Seconds spent resolving this bucket (zero-cost on a cache hit).
    pub tuning_seconds: f64,
}

impl SwitchReceipt {
    pub fn to_json(&self) -> Value {
        json!({
            "bucket": self.bucket,
            "from": "generic",
            "to": self.program,
            "builder": self.builder,
            "builder_version": self.builder_version,
            "at_seconds": self.at_seconds,
            "tuning_seconds": self.tuning_seconds,
        })
    }
}

/// How the executor serves one request.
#[derive(Debug, PartialEq)]
pub enum Route<'a> {
    Program {
        bucket: u32,
        dir: &'a Path,
        manifest: &'a ProgramManifest,
    },
    Generic {
        reason: String,
    },
}

/// The request of one background build.
pub struct BackgroundRequest {
    pub domain: String,
    pub source: SourceGraph,
    pub state_spec: Value,
    /// Buckets in build order; the first is built first.
    pub buckets: Vec<u32>,
}

/// One background build and the executor's view of which buckets have switched.
pub struct BackgroundBuild {
    shared: Arc<Mutex<Shared>>,
    grant: BuildGrant,
    started: Instant,
    handle: Option<JoinHandle<()>>,
    /// Buckets switched to the program, and the program they run.
    active: BTreeSet<u32>,
    program: Option<(PathBuf, ProgramManifest)>,
    switches: Vec<SwitchReceipt>,
}

fn lock(shared: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    shared.lock().unwrap_or_else(|e| e.into_inner())
}

impl BackgroundBuild {
    /// Starts building on a background thread and returns at once; until the first safe point
    /// after a bucket is ready, every request routes to the generic path. `provider` is any
    /// handle the build thread may keep, such as an `Arc` or an installed `&'static` provider.
    pub fn start<P>(
        provider: P,
        cache: ProgramCache,
        request: BackgroundRequest,
        grant: BuildGrant,
    ) -> Self
    where
        P: std::ops::Deref<Target = dyn DeviceProvider> + Send + 'static,
    {
        let mut buckets = request.buckets.clone();
        let mut seen = BTreeSet::new();
        buckets.retain(|b| seen.insert(*b));
        let shared = Arc::new(Mutex::new(Shared {
            buckets: buckets
                .iter()
                .map(|&bucket| BucketProgress {
                    bucket,
                    state: BucketState::Queued,
                    outcome: None,
                    fraction: 0.0,
                    note: None,
                    tuning_seconds: None,
                })
                .collect(),
            ..Default::default()
        }));
        let started = Instant::now();
        let handle = {
            let shared = shared.clone();
            let grant = grant.clone();
            std::thread::Builder::new()
                .name("muxrt-program-build".into())
                .spawn(move || run(&*provider, &cache, request, &grant, started, &shared))
                .expect("spawning the program build thread")
        };
        Self {
            shared,
            grant,
            started,
            handle: Some(handle),
            active: BTreeSet::new(),
            program: None,
            switches: Vec::new(),
        }
    }

    /// Switches every bucket that became ready since the last safe point. The executor calls
    /// this only where no step is in flight.
    pub fn at_safe_point(&mut self) -> Vec<SwitchReceipt> {
        let shared = lock(&self.shared);
        let ready: Vec<&BucketProgress> = shared
            .buckets
            .iter()
            .filter(|b| b.state == BucketState::Ready && !self.active.contains(&b.bucket))
            .collect();
        if ready.is_empty() {
            return Vec::new();
        }
        let Some((dir, manifest)) = shared.committed.clone() else {
            return Vec::new();
        };
        let at_seconds = self.started.elapsed().as_secs_f64();
        let receipts: Vec<SwitchReceipt> = ready
            .into_iter()
            .map(|b| SwitchReceipt {
                bucket: b.bucket,
                program: dir.clone(),
                builder: manifest.builder.clone(),
                builder_version: manifest.builder_version.clone(),
                at_seconds,
                tuning_seconds: b.tuning_seconds.unwrap_or(0.0),
            })
            .collect();
        drop(shared);
        self.active.extend(receipts.iter().map(|r| r.bucket));
        self.program = Some((dir, manifest));
        self.switches.extend(receipts.iter().cloned());
        receipts
    }

    /// The path for a request of `width`: the program of the smallest bucket that covers it once
    /// that bucket has switched, otherwise the generic path and why.
    pub fn route(&self, width: u32) -> Route<'_> {
        let shared = lock(&self.shared);
        let Some(b) = shared
            .buckets
            .iter()
            .filter(|b| b.bucket >= width)
            .min_by_key(|b| b.bucket)
        else {
            return Route::Generic {
                reason: format!("no bucket covers width {width}"),
            };
        };
        if self.active.contains(&b.bucket) {
            if let Some((dir, manifest)) = &self.program {
                return Route::Program {
                    bucket: b.bucket,
                    dir,
                    manifest,
                };
            }
        }
        let bucket = b.bucket;
        let reason = match &b.state {
            BucketState::Queued => format!("bucket {bucket} is queued for building"),
            BucketState::Building => format!("bucket {bucket} is still building"),
            BucketState::Ready => format!("bucket {bucket} switches at the next safe point"),
            BucketState::Failed { reason } => format!("bucket {bucket} build failed: {reason}"),
            BucketState::Skipped { reason } => format!("bucket {bucket} not built: {reason}"),
        };
        Route::Generic { reason }
    }

    pub fn state(&self, bucket: u32) -> Option<BucketState> {
        lock(&self.shared)
            .buckets
            .iter()
            .find(|b| b.bucket == bucket)
            .map(|b| b.state.clone())
    }

    pub fn grant(&self) -> &BuildGrant {
        &self.grant
    }

    /// Whether every bucket has reached a final state.
    pub fn is_done(&self) -> bool {
        lock(&self.shared).done
    }

    /// Waits for the build thread, for shutdown and tests.
    pub fn wait(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    pub fn switches(&self) -> &[SwitchReceipt] {
        &self.switches
    }

    /// Build progress, tuning time and switch receipts for the load report.
    pub fn to_json(&self) -> Value {
        let mut report = progress_json(&self.shared, &self.grant, self.started, Some(&self.active));
        report["switches"] = json!(self
            .switches
            .iter()
            .map(SwitchReceipt::to_json)
            .collect::<Vec<_>>());
        report
    }

    /// A read-only view of the build's progress that another thread may keep, for instance a
    /// status endpoint. It does not own the grant: dropping it never revokes the build.
    pub fn progress(&self) -> BuildProgress {
        BuildProgress {
            shared: self.shared.clone(),
            grant: self.grant.clone(),
            started: self.started,
        }
    }
}

/// Progress of one background build, readable while its owner keeps building. Switches belong
/// to the owner's executor and are not part of this view.
#[derive(Clone)]
pub struct BuildProgress {
    shared: Arc<Mutex<Shared>>,
    grant: BuildGrant,
    started: Instant,
}

impl BuildProgress {
    /// The same report as `BackgroundBuild::to_json` without switch fields.
    pub fn to_json(&self) -> Value {
        progress_json(&self.shared, &self.grant, self.started, None)
    }
}

/// Grant, elapsed time and per-bucket state. `active` adds each bucket's `switched` flag.
fn progress_json(
    shared: &Mutex<Shared>,
    grant: &BuildGrant,
    started: Instant,
    active: Option<&BTreeSet<u32>>,
) -> Value {
    let shared = lock(shared);
    let total = shared.buckets.len().max(1) as f64;
    let finished = shared
        .buckets
        .iter()
        .filter(|b| !matches!(b.state, BucketState::Queued | BucketState::Building))
        .count() as f64;
    let buckets: Vec<Value> = shared
        .buckets
        .iter()
        .map(|b| {
            let (state, reason) = match &b.state {
                BucketState::Queued => ("queued", None),
                BucketState::Building => ("building", None),
                BucketState::Ready => ("ready", None),
                BucketState::Failed { reason } => ("failed", Some(reason)),
                BucketState::Skipped { reason } => ("skipped", Some(reason)),
            };
            let mut row = json!({
                "bucket": b.bucket,
                "state": state,
                "reason": reason,
                "cache": b.outcome.as_ref().map(|(o, r)| json!({"outcome": o, "reason": r})),
                "fraction": b.fraction,
                "note": b.note,
                "tuning_seconds": b.tuning_seconds,
            });
            if let Some(active) = active {
                row["switched"] = json!(active.contains(&b.bucket));
            }
            row
        })
        .collect();
    json!({
        "grant": {
            "seconds": grant.time.as_secs_f64(),
            "memory_mib": grant.memory_mib,
            "revoked": grant.is_revoked(),
        },
        "elapsed_seconds": started.elapsed().as_secs_f64(),
        "done": shared.done,
        "fraction": finished / total,
        "buckets": buckets,
    })
}

impl Drop for BackgroundBuild {
    /// Stops building after the current bucket without blocking the caller.
    fn drop(&mut self) {
        self.grant.revoke();
    }
}

fn update(shared: &Mutex<Shared>, bucket: u32, f: impl FnOnce(&mut BucketProgress)) {
    if let Some(b) = lock(shared).buckets.iter_mut().find(|b| b.bucket == bucket) {
        f(b);
    }
}

fn run(
    provider: &dyn DeviceProvider,
    cache: &ProgramCache,
    request: BackgroundRequest,
    grant: &BuildGrant,
    started: Instant,
    shared: &Arc<Mutex<Shared>>,
) {
    let order: Vec<u32> = lock(shared).buckets.iter().map(|b| b.bucket).collect();
    for (i, &bucket) in order.iter().enumerate() {
        let elapsed = started.elapsed();
        let stop = if grant.is_revoked() {
            Some("build grant revoked".to_owned())
        } else if elapsed >= grant.time {
            Some(format!(
                "build grant of {:.3}s used up after {:.3}s",
                grant.time.as_secs_f64(),
                elapsed.as_secs_f64()
            ))
        } else {
            None
        };
        if let Some(reason) = stop {
            let mut s = lock(shared);
            for b in s
                .buckets
                .iter_mut()
                .filter(|b| order[i..].contains(&b.bucket))
            {
                b.state = BucketState::Skipped {
                    reason: reason.clone(),
                };
            }
            break;
        }
        update(shared, bucket, |b| b.state = BucketState::Building);
        let budget = BuildBudget {
            seconds: (grant.time - elapsed).as_secs_f64().ceil().max(1.0) as u64,
            memory_mib: grant.memory_mib,
        };
        let t = Instant::now();
        // Builder `Ready` events are provisional: the program is not committed until the cache
        // returns, so they only feed the progress note.
        let mut events = |e: BuildEvent| {
            if let BuildEvent::Progress { fraction, note } = e {
                update(shared, bucket, |b| {
                    b.fraction = fraction;
                    b.note = Some(note);
                });
            }
        };
        let resolved = catch_unwind(AssertUnwindSafe(|| {
            cache.resolve(
                provider,
                &request.domain,
                request.source.clone(),
                request.state_spec.clone(),
                vec![bucket],
                budget,
                &mut events,
            )
        }));
        let seconds = t.elapsed().as_secs_f64();
        let mut s = lock(shared);
        let state = match resolved {
            Err(_) => BucketState::Failed {
                reason: "builder panicked".into(),
            },
            Ok(Err(e)) => BucketState::Failed {
                reason: format!("{e:#}"),
            },
            Ok(Ok(receipt)) => match (receipt.outcome, receipt.dir, receipt.manifest) {
                (CacheOutcome::Rejected { reason }, _, _) => BucketState::Failed { reason },
                (outcome, Some(dir), Some(manifest)) => {
                    let outcome = match outcome {
                        CacheOutcome::Rebuilt { reason } => ("rebuilt".to_owned(), Some(reason)),
                        CacheOutcome::Adopted => ("adopted".to_owned(), None),
                        _ => ("hit".to_owned(), None),
                    };
                    s.committed = Some((dir, manifest));
                    if let Some(b) = s.buckets.iter_mut().find(|b| b.bucket == bucket) {
                        b.outcome = Some(outcome);
                        b.fraction = 1.0;
                    }
                    BucketState::Ready
                }
                _ => BucketState::Failed {
                    reason: "cache returned no program".into(),
                },
            },
        };
        if let Some(b) = s.buckets.iter_mut().find(|b| b.bucket == bucket) {
            b.state = state;
            b.tuning_seconds = Some(seconds);
        }
    }
    lock(shared).done = true;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        program::{sha256, BuildRequest},
        reference::{Reference, DOMAIN, SOURCE_FORMAT},
        DeviceFingerprint, ProgramBuilder,
    };
    use anyhow::{bail, Result};
    use std::{fs, sync::mpsc};

    /// The reference plugin with a builder that can wait for a permit or fail.
    struct Gated {
        inner: Reference,
        permits: Option<Mutex<mpsc::Receiver<()>>>,
        fail: Option<u32>,
    }

    impl Gated {
        fn new() -> Self {
            Self {
                inner: Reference::new("/bin/true"),
                permits: None,
                fail: None,
            }
        }
    }

    impl DeviceProvider for Gated {
        fn id(&self) -> &'static str {
            self.inner.id()
        }
        fn family(&self) -> &'static str {
            self.inner.family()
        }
        fn class(&self) -> &'static str {
            self.inner.class()
        }
        fn discover(&self, inventory: &mut Value) -> Result<()> {
            self.inner.discover(inventory)
        }
        fn fingerprint(&self) -> Option<&dyn DeviceFingerprint> {
            DeviceProvider::fingerprint(&self.inner)
        }
        fn builders(&self) -> Vec<&dyn ProgramBuilder> {
            vec![self]
        }
    }

    impl ProgramBuilder for Gated {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn version(&self) -> &str {
            ProgramBuilder::version(&self.inner)
        }
        fn source_formats(&self) -> Vec<String> {
            self.inner.source_formats()
        }
        fn program_format(&self) -> &str {
            self.inner.program_format()
        }
        fn build(
            &self,
            request: &BuildRequest,
            events: &mut dyn FnMut(BuildEvent),
        ) -> Result<ProgramManifest> {
            if let Some(permits) = &self.permits {
                permits.lock().unwrap().recv()?;
            }
            if let Some(bad) = self.fail {
                if request.buckets.contains(&bad) {
                    bail!("no schedule fits bucket {bad}");
                }
            }
            self.inner.build(request, events)
        }
    }

    fn request(dir: &Path, buckets: Vec<u32>) -> BackgroundRequest {
        let path = dir.join("graph.json");
        let bytes = br#"{"ops":["embed","decode"]}"#;
        fs::write(&path, bytes).unwrap();
        BackgroundRequest {
            domain: DOMAIN.into(),
            source: SourceGraph {
                format: SOURCE_FORMAT.into(),
                path,
                digest: sha256(bytes),
            },
            state_spec: json!({"kv": "paged"}),
            buckets,
        }
    }

    fn grant() -> BuildGrant {
        BuildGrant::new(Duration::from_secs(60), 64)
    }

    fn wait_for(build: &BackgroundBuild, bucket: u32, want: impl Fn(&BucketState) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !build.state(bucket).as_ref().is_some_and(&want) {
            assert!(Instant::now() < deadline, "bucket {bucket} never got there");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn generic(route: Route) -> String {
        match route {
            Route::Generic { reason } => reason,
            other => panic!("expected the generic path, got {other:?}"),
        }
    }

    #[test]
    fn the_generic_path_serves_until_a_safe_point_switches_each_ready_bucket() {
        let tmp = tempfile::tempdir().unwrap();
        let (permit, permits) = mpsc::channel();
        let device = Gated {
            permits: Some(Mutex::new(permits)),
            ..Gated::new()
        };
        let mut build = BackgroundBuild::start(
            Arc::new(device) as Arc<dyn DeviceProvider>,
            ProgramCache::new(tmp.path().join("programs")),
            request(tmp.path(), vec![1, 8]),
            grant(),
        );
        assert!(generic(build.route(1)).contains("bucket 1"));
        assert!(build.at_safe_point().is_empty());

        permit.send(()).unwrap();
        wait_for(&build, 1, |s| *s == BucketState::Ready);
        assert!(generic(build.route(1)).contains("next safe point"));

        let switched = build.at_safe_point();
        assert_eq!(switched.len(), 1);
        assert_eq!(switched[0].bucket, 1);
        assert_eq!(switched[0].builder, "reference");
        match build.route(1) {
            Route::Program {
                bucket, manifest, ..
            } => {
                assert_eq!(bucket, 1);
                assert!(manifest.buckets.contains(&1));
            }
            other => panic!("expected the program, got {other:?}"),
        }
        assert!(generic(build.route(5)).contains("bucket 8"));
        assert!(generic(build.route(9)).contains("no bucket covers width 9"));

        permit.send(()).unwrap();
        build.wait();
        let switched = build.at_safe_point();
        assert_eq!(switched.iter().map(|r| r.bucket).collect::<Vec<_>>(), [8]);
        assert!(matches!(build.route(8), Route::Program { bucket: 8, .. }));
        assert!(build.at_safe_point().is_empty());

        let report = build.to_json();
        assert_eq!(report["done"], true);
        assert_eq!(report["fraction"], 1.0);
        assert_eq!(report["buckets"][0]["cache"]["outcome"], "rebuilt");
        assert_eq!(report["buckets"][1]["switched"], true);
        assert_eq!(report["switches"].as_array().unwrap().len(), 2);
        assert_eq!(report["switches"][1]["from"], "generic");
    }

    #[test]
    fn a_failed_bucket_stays_generic_and_the_others_switch() {
        let tmp = tempfile::tempdir().unwrap();
        let device = Gated {
            fail: Some(8),
            ..Gated::new()
        };
        let mut build = BackgroundBuild::start(
            Arc::new(device) as Arc<dyn DeviceProvider>,
            ProgramCache::new(tmp.path().join("programs")),
            request(tmp.path(), vec![1, 8, 32]),
            grant(),
        );
        build.wait();
        let switched: Vec<u32> = build.at_safe_point().iter().map(|r| r.bucket).collect();
        assert_eq!(switched, [1, 32]);
        assert!(generic(build.route(4)).contains("no schedule fits bucket 8"));
        match build.route(20) {
            Route::Program {
                bucket, manifest, ..
            } => {
                assert_eq!(bucket, 32);
                assert!(!manifest.buckets.contains(&8));
            }
            other => panic!("expected the program, got {other:?}"),
        }
        assert_eq!(build.to_json()["buckets"][1]["state"], "failed");
    }

    #[test]
    fn a_used_up_or_revoked_grant_skips_the_remaining_buckets() {
        let tmp = tempfile::tempdir().unwrap();
        // Bucket 8 starts inside the grant and finishes after it; bucket 32 never starts.
        let (permit, permits) = mpsc::channel();
        let device = Gated {
            permits: Some(Mutex::new(permits)),
            ..Gated::new()
        };
        let mut build = BackgroundBuild::start(
            Arc::new(device) as Arc<dyn DeviceProvider>,
            ProgramCache::new(tmp.path().join("programs")),
            request(tmp.path(), vec![1, 8, 32]),
            BuildGrant::new(Duration::from_millis(300), 64),
        );
        permit.send(()).unwrap();
        wait_for(&build, 8, |s| *s == BucketState::Building);
        std::thread::sleep(Duration::from_millis(350));
        permit.send(()).unwrap();
        build.wait();
        assert_eq!(build.state(1), Some(BucketState::Ready));
        assert_eq!(build.state(8), Some(BucketState::Ready));
        assert!(generic(build.route(32)).contains("build grant of 0.300s used up"));

        // The cache now holds 1 and 8; a revoked grant builds nothing more but still serves hits.
        let (permit, permits) = mpsc::channel();
        let device = Gated {
            permits: Some(Mutex::new(permits)),
            ..Gated::new()
        };
        let mut build = BackgroundBuild::start(
            Arc::new(device) as Arc<dyn DeviceProvider>,
            ProgramCache::new(tmp.path().join("programs")),
            request(tmp.path(), vec![8, 32]),
            grant(),
        );
        wait_for(&build, 8, |s| *s == BucketState::Ready);
        wait_for(&build, 32, |s| *s == BucketState::Building);
        build.grant().revoke();
        permit.send(()).unwrap();
        build.wait();
        assert_eq!(build.to_json()["buckets"][0]["cache"]["outcome"], "hit");
        // The bucket already building finishes; nothing after it starts.
        assert_eq!(build.state(32), Some(BucketState::Ready));

        let (_permit, permits) = mpsc::channel::<()>();
        let device = Gated {
            permits: Some(Mutex::new(permits)),
            ..Gated::new()
        };
        let revoked = grant();
        revoked.revoke();
        let mut build = BackgroundBuild::start(
            Arc::new(device) as Arc<dyn DeviceProvider>,
            ProgramCache::new(tmp.path().join("other")),
            request(tmp.path(), vec![1]),
            revoked,
        );
        build.wait();
        assert!(generic(build.route(1)).contains("build grant revoked"));
    }

    #[test]
    fn a_progress_view_follows_the_build_and_never_owns_the_grant() {
        let tmp = tempfile::tempdir().unwrap();
        let (permit, permits) = mpsc::channel();
        let device = Gated {
            permits: Some(Mutex::new(permits)),
            ..Gated::new()
        };
        let mut build = BackgroundBuild::start(
            Arc::new(device) as Arc<dyn DeviceProvider>,
            ProgramCache::new(tmp.path().join("programs")),
            request(tmp.path(), vec![1, 8]),
            grant(),
        );
        let view = build.progress();
        assert_eq!(view.to_json()["done"], false);
        drop(view.clone());
        assert_eq!(view.to_json()["grant"]["revoked"], false);

        permit.send(()).unwrap();
        permit.send(()).unwrap();
        build.wait();
        let report = view.to_json();
        assert_eq!(report["done"], true);
        assert_eq!(report["buckets"][1]["state"], "ready");
        assert!(report.get("switches").is_none());
        assert!(report["buckets"][0].get("switched").is_none());

        drop(build);
        assert_eq!(view.to_json()["grant"]["revoked"], true);
    }
}
