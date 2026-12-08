fn main() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    muxrt::cli::run(env!("CARGO_BIN_NAME"))
}
