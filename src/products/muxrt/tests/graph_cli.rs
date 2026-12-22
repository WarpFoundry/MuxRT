//! The runtime must never execute a build-time importer, even if it is installed.
#![cfg(feature = "scheduler")]
use std::{fs, os::unix::fs::PermissionsExt, process::Command};

#[test]
fn runtime_rejects_offline_graph_commands() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let bin = root.path().join("bin");
    fs::create_dir(&bin)?;
    let host = bin.join("muxrt");
    fs::copy(env!("CARGO_BIN_EXE_muxrt"), &host)?;
    for name in [
        "libexec/muxrt-graph/import",
        "libexec/muxrt-graph/graph/import",
        "libexec/muxrt-graph/worker",
        "bin/axonmill-graph",
    ] {
        let file = root.path().join(name);
        fs::create_dir_all(file.parent().unwrap())?;
        fs::write(&file, "#!/bin/sh\n: > invoked\nexit 23\n")?;
        fs::set_permissions(&file, fs::Permissions::from_mode(0o755))?;
    }
    let run = |args: &[&str]| {
        Command::new(&host)
            .current_dir(root.path())
            .env("PATH", &bin)
            .args(args)
            .output()
    };
    let help = run(&["--help"])?;
    assert!(help.status.success());
    assert!(!String::from_utf8(help.stdout)?.contains("import --graph"));
    for args in [
        ["import", "--graph", "model.onnx", "out"],
        ["import", "--graph", "model.pt2", "out"],
        ["import", "checkpoint", "out", "--graph"],
    ] {
        let result = run(&args)?;
        assert!(!result.status.success());
        assert!(String::from_utf8(result.stderr)?.contains("axonmill-graph"));
        assert!(!root.path().join("invoked").exists());
        assert!(!root.path().join("out").exists());
    }
    Ok(())
}
