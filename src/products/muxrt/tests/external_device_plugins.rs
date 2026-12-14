//! `MUXRT_DEVICE_PLUGINS` names device plugin executables that the product connects at start.

use std::{fs, os::unix::fs::PermissionsExt, path::PathBuf};

#[test]
fn listed_device_plugins_are_connected_after_the_builtin_ones() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../platform/crates/device-api/tests/fixtures/device_plugin.py");
    let plugin = dir.path().join("fixture-plugin");
    fs::write(
        &plugin,
        format!(
            "#!/bin/sh\nexec python3 -I '{}' \"$@\"\n",
            fixture.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&plugin, fs::Permissions::from_mode(0o755)).unwrap();
    let missing = dir.path().join("missing-plugin");

    // This test binary holds a single test, so changing the environment races nothing.
    std::env::set_var("MUXRT_DEVICE_PLUGINS", &plugin);
    let devices = muxrt::external_devices().unwrap();
    assert_eq!(devices.len(), 1);
    assert_eq!(devices[0].id(), "fixture");

    std::env::set_var(
        "MUXRT_DEVICE_PLUGINS",
        std::env::join_paths([&plugin, &missing]).unwrap(),
    );
    let error = format!("{:#}", muxrt::external_devices().err().unwrap());
    assert!(error.contains("missing-plugin"), "{error}");

    std::env::set_var("MUXRT_DEVICE_PLUGINS", &plugin);
    muxrt::install_builtin_devices().unwrap();
    let ids: Vec<_> = device_api::installed().iter().map(|p| p.id()).collect();
    #[cfg(feature = "intel-npu")]
    assert_eq!(ids, ["cuda", "intel-npu", "fixture"]);
    #[cfg(not(feature = "intel-npu"))]
    assert_eq!(ids, ["cuda", "fixture"]);
}
