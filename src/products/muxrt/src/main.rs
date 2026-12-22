#[cfg(feature = "decoder-chat")]
mod chat;
#[cfg(feature = "decoder-chat")]
mod checkpoint;
#[cfg(feature = "native-text")]
mod text;

fn main() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    #[cfg(feature = "native-text")]
    if text::dispatch()? {
        return Ok(());
    }
    let mut args = std::env::args_os().skip(1);
    if args.next().as_deref() == Some(std::ffi::OsStr::new("import"))
        && args.any(|v| v == "--graph")
    {
        anyhow::bail!(
            "prepare Torch Export or ONNX sources offline with axonmill-graph before running MuxRT"
        );
    }
    #[cfg(feature = "decoder-chat")]
    if chat::dispatch()? {
        return Ok(());
    }
    muxrt::cli::run(env!("CARGO_BIN_NAME"))
}
