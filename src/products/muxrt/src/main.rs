#[cfg(feature = "native-chat")]
mod chat;
mod checkpoint;
mod graph;

fn main() -> anyhow::Result<()> {
    muxrt::install_builtin_devices()?;
    if graph::dispatch()? {
        return Ok(());
    }
    #[cfg(feature = "native-chat")]
    if chat::dispatch()? {
        return Ok(());
    }
    muxrt::cli::run(env!("CARGO_BIN_NAME"))
}
