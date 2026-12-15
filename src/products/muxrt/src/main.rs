#[cfg(feature = "native-chat")]
mod chat;

fn main() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    #[cfg(feature = "native-chat")]
    if chat::dispatch()? {
        return Ok(());
    }
    muxrt::cli::run(env!("CARGO_BIN_NAME"))
}
