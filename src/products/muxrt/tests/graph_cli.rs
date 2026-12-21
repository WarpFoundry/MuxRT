//! The default product can import exported graphs without the chat dependencies.
#![cfg(feature = "scheduler")]

use std::{fs, os::unix::fs::PermissionsExt, process::Command};

#[test]
fn offline_graph_entry_is_independent_of_chat() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let bin = root.path().join("bin");
    fs::create_dir(&bin)?;
    let host = bin.join("muxrt");
    fs::copy(env!("CARGO_BIN_EXE_muxrt"), &host)?;
    let run = |args: &[&str]| Command::new(&host).env("PATH", &bin).args(args).output();

    for args in [&["--help"][..], &["import", "--help"]] {
        let help = run(args)?;
        assert!(help.status.success());
        let text = String::from_utf8(help.stdout)?;
        assert_eq!(text.matches("muxrt import --graph").count(), 1);
        assert_eq!(
            text.contains("muxrt import CHECKPOINT"),
            cfg!(feature = "checkpoint-providers")
        );
        assert_eq!(text.contains("import MODEL"), cfg!(feature = "native-chat"));
    }

    let args = [
        "import",
        "--graph",
        "with spaces.onnx",
        "out",
        "--plan",
        "p.json",
    ];
    let absent = run(&args)?;
    assert!(!absent.status.success());
    assert!(String::from_utf8(absent.stderr)?.contains("muxrt-graph-builder"));

    let addon = root.path().join("libexec/muxrt-graph");
    fs::create_dir_all(&addon)?;
    fs::write(addon.join("__main__.py"), "")?;
    fs::write(addon.join("worker"), "")?;
    let python = bin.join("python3");
    fs::write(&python, "#!/bin/sh\nprintf '%s\\n' \"$@\"\nexit 23\n")?;
    fs::set_permissions(&python, fs::Permissions::from_mode(0o755))?;
    let forwarded = run(&args)?;
    assert_eq!(forwarded.status.code(), Some(23));
    let output = String::from_utf8(forwarded.stdout)?;
    let argv: Vec<_> = output.lines().collect();
    assert_eq!(&argv[..2], ["-I", "-B"]);
    assert_eq!(fs::canonicalize(argv[2])?, addon.canonicalize()?);
    assert_eq!(&argv[3..], &args[2..]);
    Ok(())
}
