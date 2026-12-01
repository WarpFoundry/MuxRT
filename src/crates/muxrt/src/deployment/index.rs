//! Acquisition of trusted release metadata. Object installation verifies the bytes separately.
use super::Manifest;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
};
use tempfile::NamedTempFile;

pub const DECLARATION: &str = "muxrt_model.json";
pub fn digest(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Artifact {
    pub source: String,
    pub sha256: String,
    pub size: u64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub executable: bool,
}
impl Artifact {
    pub fn cached(&self, cache: &Path) -> PathBuf {
        cache.join("objects").join(format!(
            "{}-{}",
            self.sha256,
            if self.executable { "x" } else { "r" }
        ))
    }
}
#[derive(Serialize, Deserialize)]
struct Record {
    manifest: String,
    objects: BTreeMap<String, Artifact>,
    revision: String,
}
#[derive(Serialize, Deserialize)]
struct Index {
    version: u32,
    releases: Vec<Record>,
}
pub struct Entry {
    pub spec: Manifest,
    pub objects: BTreeMap<String, Artifact>,
    pub revision: String,
    pub cached_only: bool,
}

fn http(url: &str) -> bool {
    url.strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .and_then(|s| s.split(['/', '?', '#']).next())
        .is_some_and(|host| !host.is_empty())
}
fn object_url(index: &str, source: &str) -> Result<String> {
    if http(source) {
        return Ok(source.into());
    }
    ensure!(
        !source.is_empty()
            && !source.starts_with(['?', '#'])
            && !source.split('/').next().unwrap_or("").contains(':'),
        "invalid release object URL"
    );
    let (scheme, tail) = index.split_once("://").context("invalid HTTP URL")?;
    if source.starts_with("//") {
        let url = format!("{scheme}:{source}");
        ensure!(http(&url), "invalid object host");
        return Ok(url);
    }
    let base = tail.split(['?', '#']).next().unwrap_or(tail);
    let (host, path) = base.split_once('/').unwrap_or((base, ""));
    let dir = path.rsplit_once('/').map_or("", |(dir, _)| dir);
    let path = if source.starts_with('/') {
        source.into()
    } else {
        format!("/{dir}/{source}")
    };
    Ok(format!(
        "{scheme}://{host}/{}",
        path.trim_start_matches('/')
    ))
}

fn decode(url: &str, row: &Record, cached_only: bool) -> Result<Entry> {
    let spec: Manifest = serde_json::from_str(&row.manifest)?;
    let roles: BTreeSet<_> = std::iter::once(DECLARATION)
        .chain(spec.files.iter().map(String::as_str))
        .collect();
    ensure!(
        spec.abi == 1
            && roles.len() == spec.files.len() + 1
            && roles
                .iter()
                .copied()
                .eq(row.objects.keys().map(String::as_str)),
        "invalid release object set"
    );
    let mut objects = row.objects.clone();
    let mut hashes = BTreeMap::new();
    for (role, item) in &mut objects {
        ensure!(
            role.split('/').all(|s| !matches!(s, "" | "." | ".."))
                && !item.executable
                && item.sha256.len() == 64
                && item
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "invalid index object: {role}"
        );
        item.source = object_url(url, &item.source)?;
        hashes.insert(role, &item.sha256);
    }
    // ABI 1 publishers hash compact, ASCII-escaped JSON, including UTF-16 surrogate pairs.
    let mut canonical = String::new();
    for c in serde_json::to_string(&hashes)?.chars() {
        if (' '..='~').contains(&c) {
            canonical.push(c)
        } else {
            for unit in c.encode_utf16(&mut [0; 2]) {
                use std::fmt::Write;
                write!(&mut canonical, "\\u{unit:04x}")?
            }
        }
    }
    ensure!(
        objects[DECLARATION].sha256 == digest(&row.manifest) && row.revision == digest(canonical),
        "release index digest mismatch"
    );
    Ok(Entry {
        spec,
        objects,
        revision: row.revision.clone(),
        cached_only,
    })
}
fn parse(data: &[u8]) -> Result<Index> {
    let index: Index = serde_json::from_slice(data)?;
    ensure!(index.version == 1, "unsupported release index version");
    Ok(index)
}

pub fn read(url: &str, cache: &Path, offline: bool) -> Result<Vec<Entry>> {
    ensure!(http(url), "release_index requires an HTTP(S) URL");
    let dir = cache.join("indexes");
    let path = dir.join(digest(url));
    let current = if offline {
        None
    } else {
        let response = Command::new("curl")
            .args([
                "-q",
                "-fsSL",
                "--proto",
                "=http,https",
                "--proto-redir",
                "=http,https",
                "--max-time",
                "30",
                "--",
                url,
            ])
            .output()
            .context("start HTTP index client")?;
        match response.status.code() {
            Some(0) => Some(parse(&response.stdout)?),
            Some(5 | 6 | 7 | 28) => None,
            _ => bail!(
                "release index fetch failed: {}",
                String::from_utf8_lossy(&response.stderr).trim()
            ),
        }
    };
    let online = current.is_some();
    let mut index = current.unwrap_or(Index {
        version: 1,
        releases: Vec::new(),
    });
    let mut entries = index
        .releases
        .iter()
        .map(|row| decode(url, row, false))
        .collect::<Result<Vec<_>>>()?;
    let mut seen: BTreeSet<_> = entries.iter().map(|e| e.revision.clone()).collect();
    if path.is_file() {
        for row in parse(&fs::read(&path)?)?.releases {
            if seen.insert(row.revision.clone()) {
                let entry = decode(url, &row, true)?;
                if !online || entry.objects[DECLARATION].cached(cache).is_file() {
                    entries.push(entry);
                    index.releases.push(row)
                }
            }
        }
    }
    if online {
        fs::create_dir_all(&dir)?;
        let mut tmp = NamedTempFile::new_in(dir)?;
        serde_json::to_writer(&mut tmp, &index)?;
        tmp.flush()?;
        tmp.persist(path)?;
    }
    Ok(entries)
}
