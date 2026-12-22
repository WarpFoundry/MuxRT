use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
};

/// Build in an isolated target directory so the outer test runner cannot hold its lock.
pub fn worker() -> &'static Path {
    static BINARY: OnceLock<PathBuf> = OnceLock::new();
    BINARY.get_or_init(|| {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .find(|p| p.join("tests/fixtures/native/Cargo.toml").exists())
            .unwrap();
        let target = std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fixtures");
        assert!(Command::new(env!("CARGO"))
            .current_dir(root)
            .args([
                "build",
                "--quiet",
                "--locked",
                "--offline",
                "-p",
                "muxrt-test-worker",
                "--target-dir"
            ])
            .arg(&target)
            .status()
            .unwrap()
            .success());
        target.join("debug/muxrt-test-worker")
    })
}
