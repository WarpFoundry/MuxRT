//! Every plugin unit the product ships declares a valid manifest, and the set is consistent.
use plugin_core::manifest::{check_set, Manifest, ANY_MODEL_TYPE, FILE_NAME};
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

#[test]
fn the_composition_ships_every_plugin_unit_once_by_manifest_id() {
    let mut paths = Vec::new();
    find(&plugins_root(), &mut paths);
    let mut ids: Vec<String> = paths
        .iter()
        .map(|p| {
            Manifest::parse(&std::fs::read_to_string(p).unwrap())
                .unwrap()
                .id
        })
        .collect();
    let declaration = Path::new(env!("CARGO_MANIFEST_DIR")).join("composition.json");
    let composition: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(declaration).unwrap()).unwrap();
    assert_eq!(composition["abi"], 1);
    let mut shipped: Vec<String> = composition["plugins"]
        .as_array()
        .expect("composition lists plugins by manifest ID")
        .iter()
        .map(|id| id.as_str().unwrap().to_owned())
        .collect();
    let declared = shipped.len();
    shipped.sort();
    shipped.dedup();
    assert_eq!(shipped.len(), declared, "a plugin is shipped twice");
    ids.sort();
    assert_eq!(shipped, ids, "the composition and the plugin tree disagree");
}

#[test]
fn every_plugin_unit_serves_model_types_from_the_product_vocabulary() {
    let declaration = Path::new(env!("CARGO_MANIFEST_DIR")).join("composition.json");
    let composition: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(declaration).unwrap()).unwrap();
    let vocabulary: Vec<&str> = composition["model_types"]
        .as_array()
        .expect("composition declares its model-type vocabulary")
        .iter()
        .map(|t| t.as_str().unwrap())
        .collect();
    assert!(!vocabulary.contains(&ANY_MODEL_TYPE));
    let mut paths = Vec::new();
    find(&plugins_root(), &mut paths);
    for path in &paths {
        let manifest = Manifest::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
        for t in &manifest.model_types {
            assert!(
                t == ANY_MODEL_TYPE || vocabulary.contains(&t.as_str()),
                "{}: model type {t} is not in the product vocabulary",
                path.display()
            );
        }
    }
}
