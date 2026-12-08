//! Every plugin unit the product ships declares a valid manifest, and the set is consistent.
use plugin_core::manifest::{check_set, Manifest, FILE_NAME};
use std::path::{Path, PathBuf};

fn plugins_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src/plugins")
}

fn find(dir: &Path, found: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            find(&path, found);
        } else if path.file_name().is_some_and(|n| n == FILE_NAME) {
            found.push(path);
        }
    }
}

#[test]
fn shipped_plugin_manifests_are_valid_and_point_at_real_files() {
    let root = plugins_root();
    let mut paths = Vec::new();
    find(&root, &mut paths);
    assert!(paths.len() >= 10, "found only {paths:?}");
    let mut manifests = Vec::new();
    for path in &paths {
        let text = std::fs::read_to_string(path).unwrap();
        let manifest =
            Manifest::parse(&text).unwrap_or_else(|e| panic!("{}: {e:#}", path.display()));
        let dir = path.parent().unwrap();
        let package = dir.strip_prefix(root.parent().unwrap()).unwrap();
        assert_eq!(
            manifest.package,
            package.to_str().unwrap().replace('/', "."),
            "{}: the package must match the directory",
            path.display()
        );
        for export in &manifest.exports {
            assert!(
                dir.join(format!("{export}.py")).is_file() || dir.join(export).is_dir(),
                "{}: export {export} does not exist",
                path.display()
            );
        }
        for native in &manifest.native {
            assert!(
                dir.join(native).exists(),
                "{}: native {native} does not exist",
                path.display()
            );
        }
        manifests.push(manifest);
    }
    check_set(&manifests).unwrap();
}
