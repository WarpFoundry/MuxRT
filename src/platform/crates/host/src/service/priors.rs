//! Optional startup costs only. No resource grants, reservations or session data.
use contracts::Catalog;
use dispatch::queue::Dispatcher;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime},
};

const MAX_BYTES: u64 = 32 * 1024;
const INTERVAL: Duration = Duration::from_secs(2);

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    scope: String,
    saved: SystemTime,
    // Opaque work shape, milliseconds, age at snapshot in milliseconds.
    rows: Vec<(u64, f64, u64)>,
}

fn scope(cat: &Catalog, index: usize, binary: &[u8], driver: &[u8]) -> Option<String> {
    let plan = cat.plans.get(index)?;
    let plugin = cat.plugins.get(&plan.plugin)?;
    // Only an immutable release binds the actual executable and all weights.
    let worker = plugin.program.to_str()?.strip_prefix("@release/")?;
    if !plan.release.get(Path::new(worker))?.executable
        || plan.compute.is_empty()
        || !plugin.args.is_empty()
        || plugin.profile_identity_args.is_some()
        || plan.memory_profile.is_some()
        || driver.is_empty()
    {
        return None;
    }
    let mut hash = Sha256::new();
    hash.update(
        serde_json::to_vec(&(
            "dispatch-v1",
            binary,
            driver,
            plan,
            plugin,
            &cat.features,
            cat.batch_slice_ms,
            cat.step_slice_ms,
            cat.adaptive_mixed_batches,
            std::env::var_os("LD_LIBRARY_PATH")
                .as_deref()
                .map(|s| s.as_encoded_bytes()),
        ))
        .ok()?,
    );
    for id in &plan.compute {
        let device = cat.compute_devices.get(id)?;
        hash.update(
            serde_json::to_vec(&(
                id,
                &device.provider,
                &device.memory_domains,
                &device.properties,
            ))
            .ok()?,
        );
    }
    Some(format!("{:x}", hash.finalize()))
}

fn load(path: &Path, expected: &str) -> Option<(Record, Duration)> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = File::options()
        .read(true)
        .custom_flags((rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32)
        .open(path)
        .ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > MAX_BYTES {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(MAX_BYTES + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > MAX_BYTES {
        return None;
    }
    let record: Record = serde_json::from_slice(&bytes).ok()?;
    let age = record.saved.elapsed().ok()?;
    (record.scope == expected).then_some((record, age))
}

fn save(dir: &Path, record: &Record) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer(temp.as_file_mut(), record)?;
    if temp.as_file().metadata()?.len() > MAX_BYTES {
        return Ok(());
    }
    temp.persist(dir.join(format!("{}.json", record.scope)))?;
    Ok(())
}

struct Entry {
    index: usize,
    key: String,
    written: Option<Instant>,
}

pub(super) struct Cache {
    dir: PathBuf,
    plans: Vec<Entry>,
    last: Instant,
    writer: Option<JoinHandle<()>>,
}

impl Cache {
    pub(super) fn start(root: &Path, core: &mut Dispatcher) -> Option<Self> {
        if crate::settings::text("TIMING_CACHE").as_deref() != Some("1") {
            return None;
        }
        let mut hash = Sha256::new();
        io::copy(
            &mut File::open(std::env::current_exe().ok()?).ok()?,
            &mut hash,
        )
        .ok()?;
        let binary = hash.finalize();
        let driver = crate::deployment::driver_identity().ok()?;
        let dir = crate::settings::cache_dir(root).join("dispatch-v1");
        let mut plans = Vec::new();
        for index in 0..core.catalog.plans.len() {
            let Some(key) = scope(&core.catalog, index, &binary, &driver) else {
                continue;
            };
            if let Some((record, age)) = load(&dir.join(format!("{key}.json")), &key) {
                core.seed_timing_priors(index, &record.rows, age);
            }
            plans.push(Entry {
                index,
                key,
                written: None,
            });
        }
        (!plans.is_empty()).then(|| Self {
            dir,
            plans,
            last: Instant::now(),
            writer: None,
        })
    }

    pub(super) fn flush(&mut self, core: &Dispatcher, drain: bool) {
        if !drain
            && (self.last.elapsed() < INTERVAL
                || self.writer.as_ref().is_some_and(|w| !w.is_finished()))
        {
            return;
        }
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
        self.last = Instant::now();
        let mut records = Vec::new();
        for plan in &mut self.plans {
            let updated = core.timing_updated(plan.index);
            if updated == plan.written {
                continue;
            }
            let saved = SystemTime::now();
            let rows = core.timing_priors(plan.index);
            plan.written = updated;
            if !rows.is_empty() {
                records.push(Record {
                    scope: plan.key.clone(),
                    saved,
                    rows,
                });
            }
        }
        if records.is_empty() {
            return;
        }
        let dir = self.dir.clone();
        let write = move || {
            for record in records {
                let _ = save(&dir, &record);
            }
        };
        if drain {
            write();
        } else {
            self.writer = thread::Builder::new()
                .name("muxrt-costs".into())
                .spawn(write)
                .ok();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn cost_scope_follows_artifacts_binary_device_and_driver() {
        let mut c: Catalog = serde_json::from_value(json!({
            "version":1,"devices":{"gpu":16384},
            "compute_devices":{"gpu":{"ready":true,"provider":"cuda","memory_domains":["gpu"],"uuid":"a"}},
            "plugins":{"worker":{"program":"@release/run"}},
            "plans":[{"id":"p","model":"m","plugin":"worker","tasks":["generate"],"compute":["gpu"],
                "resident_mib":{},"session_mib":{},"work_mib":{},
                "release":{"run":{"source":"run","sha256":"a".repeat(64),"executable":true},"weights":{"source":"weights","sha256":"b".repeat(64)}}}]
        })).unwrap();
        let key = |c: &Catalog| scope(c, 0, b"exe", b"driver");
        let expected = key(&c);
        assert!(expected.is_some());
        let mut sliced = c.clone();
        sliced.batch_slice_ms = std::num::NonZeroU64::new(2);
        assert_ne!(expected, key(&sliced));
        let mut adaptive = c.clone();
        adaptive.adaptive_mixed_batches = true;
        assert_ne!(expected, key(&adaptive));
        assert_ne!(expected, scope(&c, 0, b"other", b"driver"));
        assert_ne!(expected, scope(&c, 0, b"exe", b"other"));
        let mut other = c.clone();
        other
            .compute_devices
            .get_mut("gpu")
            .unwrap()
            .properties
            .insert("uuid".into(), json!("b"));
        assert_ne!(expected, key(&other));
        for name in ["weights", "run"] {
            let mut other = c.clone();
            other.plans[0]
                .release
                .get_mut(Path::new(name))
                .unwrap()
                .sha256 = "c".repeat(64);
            assert_ne!(expected, key(&other));
        }
        c.plans[0].release.clear();
        assert!(key(&c).is_none());
    }

    #[test]
    fn cache_miss_on_corruption_clock_reversal_and_nonregular_paths() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("abc.json");
        let mut record = Record {
            scope: "abc".into(),
            rows: vec![(1, 3., 0)],
            saved: SystemTime::now(),
        };
        save(dir.path(), &record).unwrap();
        assert_eq!(load(&file, "abc").unwrap().0.rows, record.rows);
        assert!(load(&file, "other").is_none());
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        assert!(load(&link, "abc").is_none());
        record.saved += Duration::from_secs(60);
        save(dir.path(), &record).unwrap();
        assert!(load(&file, "abc").is_none());
        fs::write(&file, b"{").unwrap();
        assert!(load(&file, "abc").is_none());
        fs::write(&file, vec![0; MAX_BYTES as usize + 1]).unwrap();
        assert!(load(&file, "abc").is_none());
    }
}
