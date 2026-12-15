//! Observe the availability of installed releases and their source objects.
use super::{object_key, release_paths, remote, References};
use anyhow::Result;
use contracts::{Catalog, Plan, ReleaseAvailability};
use std::{
    collections::{hash_map::Entry, HashMap},
    path::{Path, PathBuf},
};

/// Read-only description of cache paths. Sampling opens no model or network connection.
pub struct ReleaseProbe {
    directory: PathBuf,
    references: References,
    files: Vec<(Option<PathBuf>, Option<PathBuf>)>,
}

impl ReleaseProbe {
    pub fn new(plan: &Plan, root: &Path) -> Result<Self> {
        let (cache, directory, references) = release_paths(plan, root)?;
        Ok(Self::from_paths(plan, &cache, root, directory, references))
    }

    fn from_paths(
        plan: &Plan,
        cache: &Path,
        root: &Path,
        directory: PathBuf,
        references: References,
    ) -> Self {
        let objects = cache.join("objects");
        let files = plan
            .release
            .values()
            .map(|item| {
                (
                    object_key(item).ok().map(|key| objects.join(key)),
                    (!remote(&item.source)).then(|| root.join(&item.source)),
                )
            })
            .collect();
        Self {
            directory,
            files,
            references,
        }
    }

    pub fn sample(&self) -> ReleaseAvailability {
        use ReleaseAvailability::*;
        if self.files.is_empty() {
            return Unmanaged;
        }
        if self.references.check().is_err() {
            return Unavailable;
        }
        if self.directory.is_dir() {
            return Installed;
        }
        let mut status = Local;
        for (object, source) in &self.files {
            let Some(object) = object else {
                return Unavailable;
            };
            if !object.is_file() {
                match source {
                    Some(path) if !path.is_file() => return Unavailable,
                    None => status = Download,
                    _ => (),
                }
            }
        }
        status
    }
}

/// Plans sharing an installation receive one filesystem sample per observation pass.
pub struct ReleaseProbes {
    groups: Vec<usize>,
    probes: Vec<(ReleaseProbe, Option<ReleaseAvailability>)>,
    sampled: Vec<usize>,
}

impl ReleaseProbes {
    pub fn new(catalog: &Catalog, root: &Path) -> Result<Self> {
        let mut groups = Vec::with_capacity(catalog.plans.len());
        let mut probes = Vec::new();
        let mut by_release = HashMap::new();
        for plan in &catalog.plans {
            let (cache, directory, references) = release_paths(plan, root)?;
            let index = match by_release.entry(directory) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let index = probes.len();
                    probes.push((
                        ReleaseProbe::from_paths(
                            plan,
                            &cache,
                            root,
                            entry.key().clone(),
                            references,
                        ),
                        None,
                    ));
                    entry.insert(index);
                    index
                }
            };
            groups.push(index);
        }
        Ok(Self {
            groups,
            probes,
            sampled: Vec::new(),
        })
    }

    pub fn observe(
        &mut self,
        plans: impl IntoIterator<Item = usize>,
        mut publish: impl FnMut(usize, ReleaseAvailability),
    ) {
        for plan in plans {
            let group = self.groups[plan];
            let (probe, sample) = &mut self.probes[group];
            let state = sample.get_or_insert_with(|| {
                self.sampled.push(group);
                probe.sample()
            });
            publish(plan, *state);
        }
        // Files can appear or disappear before the very next event.
        for group in self.sampled.drain(..) {
            self.probes[group].1 = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;

    #[test]
    fn observations_are_shared_by_release_and_expire_at_the_next_event() -> Result<()> {
        use ReleaseAvailability::{Local, Unavailable};
        let root = tempfile::tempdir()?;
        let a = root.path().join("a");
        let b = root.path().join("b");
        fs::write(&b, b"data")?;
        let plan = |id: &str, source: &Path| {
            json!({
                "id":id,"model":id,"plugin":"worker","tasks":["run"],"compute":["cpu:0"],
                "resident_mib":{},"session_mib":{},"work_mib":{},
                "release":{"weights":{"sha256":"a".repeat(64),"source":source}}
            })
        };
        let mut alternate_role = plan("alternate-role", &a);
        let object = alternate_role["release"]["weights"].take();
        alternate_role["release"] = json!({"subdir/weights":object});
        let catalog = serde_json::from_value(json!({
            "version":1,"devices":{"cpu:0":16},"plugins":{"worker":{"program":"worker"}},
            "plans":[plan("first",&a),plan("independent",&b),plan("shared",&a),alternate_role]
        }))?;
        let mut probes = ReleaseProbes::new(&catalog, root.path())?;
        let mut seen = Vec::new();
        probes.observe([0, 1, 2, 3], |i, state| {
            seen.push((i, state));
            if i == 0 {
                fs::write(&a, b"data").unwrap();
            }
        });
        assert_eq!(
            seen,
            [(0, Unavailable), (1, Local), (2, Unavailable), (3, Local)]
        );
        probes.observe([2], |_, state| assert_eq!(state, Local));
        fs::remove_file(&a)?;
        probes.observe([0], |_, state| assert_eq!(state, Unavailable));
        Ok(())
    }
}
