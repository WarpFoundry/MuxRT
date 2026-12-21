#[cfg(feature = "native-chat")]
mod chat;
#[cfg(feature = "checkpoint-providers")]
mod checkpoint;
mod graph;
#[cfg(feature = "native-text")]
mod text;

fn main() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    #[cfg(feature = "native-text")]
    if text::dispatch()? {
        return Ok(());
    }
    if graph::dispatch()? {
        return Ok(());
    }
    #[cfg(feature = "native-chat")]
    if chat::dispatch()? {
        return Ok(());
    }
    muxrt::cli::run(env!("CARGO_BIN_NAME"))
}
