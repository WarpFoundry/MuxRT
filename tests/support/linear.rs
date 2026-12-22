pub mod worker;
use std::{fs, io, path::Path};

/// Give the example's synthetic 128 MiB budget its own resource ledger in tests.
pub fn catalog(root: &Path) -> io::Result<String> {
    let domain = format!("\"test:linear-{}\"", std::process::id());
    Ok(fs::read_to_string(root.join("catalog.json"))?
        .replace("muxrt-test-worker", worker::worker().to_str().unwrap())
        .replace("\"cpu:0\"", &domain))
}
