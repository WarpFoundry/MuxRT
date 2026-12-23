use super::{load_executor, Profile};
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::{
    fs::File,
    io::{self, Read, Write},
    path::Path,
};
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
    let media: super::MediaOptions = super::read(&out.join("package/plugin.json"))?;
    let decoder = media
        .decoders
        .get("audio")
        .context("missing audio profile")?;
    let stream = path == Path::new("-");
    let pcm = if stream {
        None
    } else {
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
        Some(pcm)
    };
    let tokenizer = Tokenizer::from_file(checkpoint.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("invalid tokenizer: {e}"))?;
    let (mut executor, model) = load_executor(root, out)?;
    let mut transcribe = |pcm: &[u8]| -> Result<(String, bool)> {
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
        Ok((text.trim().to_owned(), output["truncated"] == true))
    };
    if let Some(pcm) = pcm {
        let (text, truncated) = transcribe(&pcm)?;
        println!("{text}");
        if truncated {
            eprintln!("transcript truncated at context limit");
        }
    } else {
        let mut input = io::stdin().lock();
        let mut output = io::stdout().lock();
        while let Some(bytes) = read_recording(&mut input)? {
            let (text, truncated) = transcribe(&bytes)?;
            writeln!(output, "{}", json!({"text":text,"truncated":truncated}))?;
            output.flush()?;
        }
    }
    Ok(())
}

fn read_recording(mut source: impl Read) -> Result<Option<Vec<u8>>> {
    let mut length = [0u8; 4];
    if source.read(&mut length[..1])? == 0 {
        return Ok(None);
    }
    source
        .read_exact(&mut length[1..])
        .context("incomplete audio length")?;
    let n = u32::from_le_bytes(length) as usize;
    ensure!(
        n > 0 && n <= 1_048_576 && n.is_multiple_of(2),
        "invalid PCM16 payload length"
    );
    let mut data = vec![0; n];
    source
        .read_exact(&mut data)
        .context("incomplete audio payload")?;
    Ok(Some(data))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn handles_multiple_recordings_and_rejects_truncated_frames() -> Result<()> {
        let mut input = &[2, 0, 0, 0, 1, 2, 4, 0, 0, 0, 3, 4, 5, 6][..];
        assert_eq!(read_recording(&mut input)?, Some(vec![1, 2]));
        assert_eq!(read_recording(&mut input)?, Some(vec![3, 4, 5, 6]));
        assert_eq!(read_recording(&mut input)?, None);
        for bad in [
            &[2, 0][..],
            &[0, 0, 0, 0],
            &[1, 0, 0, 0, 1],
            &[2, 0, 0, 0, 1],
            &[255; 4],
        ] {
            assert!(read_recording(bad).is_err());
        }
        Ok(())
    }
}
