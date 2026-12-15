use super::{load_executor, Profile};
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::{fs::File, io::Read, path::Path};
use tokenizers::Tokenizer;

pub(super) fn run(
    root: &Path,
    checkpoint: &Path,
    out: &Path,
    profile: &Profile,
    path: &Path,
) -> Result<()> {
    ensure!(
        profile.tasks.iter().any(|s| s == "transcribe"),
        "plugin does not provide transcription"
    );
    let decoder = profile
        .decoders
        .get("audio")
        .context("missing audio profile")?;
    let file = File::open(path)?;
    let pcm = if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("pcm"))
    {
        let mut bytes = Vec::new();
        file.take(1_048_577).read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= 1_048_576, "raw attachment exceeds 1 MiB");
        bytes
    } else {
        decoder.decode(file)?
    };
    let tokenizer = Tokenizer::from_file(checkpoint.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("invalid tokenizer: {e}"))?;
    let (mut executor, model) = load_executor(root, out)?;
    let request = json!({"id":"asr","model":model,"task":"transcribe",
        "input":{"pcm_base64":base64::encode(pcm)}});
    let mut step = executor.start(serde_json::from_value(request)?)?;
    while step.output.is_none() {
        step = executor.step("asr")?;
    }
    let mut output = step.output.context("missing transcript")?;
    let ids: Vec<u32> = serde_json::from_value(output["token_ids"].take())?;
    let text = tokenizer
        .decode(&ids, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    println!("{}", text.trim());
    if output["truncated"] == true {
        eprintln!("transcript truncated at context limit");
    }
    Ok(())
}
