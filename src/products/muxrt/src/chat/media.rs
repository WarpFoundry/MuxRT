//! Optional file decoding at the CLI boundary. Installed profiles declare
//! the wire format. The checkpoint never supplies commands or filters.
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::{fs::File, process::Command};

#[derive(Deserialize)]
#[serde(tag = "format")]
pub(super) enum Decoder {
    #[serde(rename = "rgb24")]
    Image {
        slot: String,
        width: u32,
        height: u32,
    },
    #[serde(rename = "pcm16le")]
    Audio {
        slot: String,
        rate: u32,
        quantum: u32,
        max_samples: u32,
    },
}

impl Decoder {
    pub(super) fn slot(&self) -> &str {
        match self {
            Self::Image { slot, .. } | Self::Audio { slot, .. } => slot,
        }
    }
    pub(super) fn decode(&self, file: File) -> Result<Vec<u8>> {
        ensure!(file.metadata()?.is_file(), "expected local media file");
        let mut cmd = Command::new("ffmpeg");
        cmd.stdin(file).args([
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "pipe",
            "-threads",
            "1",
        ]);
        match *self {
            Self::Image { width, height, .. } => {
                ensure!(
                    width > 0
                        && height > 0
                        && u64::from(width) * u64::from(height) <= 1_048_576 / 3,
                    "invalid image dimensions"
                );
                cmd.args([
                    "-f",
                    "image2pipe",
                    "-i",
                    "pipe:0",
                    "-map",
                    "0:v:0",
                    "-vf",
                    &format!("scale={width}:{height}"),
                    "-frames:v",
                    "1",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                ]);
            }
            Self::Audio {
                rate,
                quantum,
                max_samples,
                ..
            } => {
                ensure!(
                    rate > 0
                        && quantum > 0
                        && max_samples > 0
                        && max_samples <= 524288
                        && max_samples % quantum == 0,
                    "invalid audio format"
                );
                // Read one extra sample to distinguish exact length from truncation.
                cmd.args([
                    "-format_whitelist",
                    "wav,flac,mp3",
                    "-i",
                    "pipe:0",
                    "-map",
                    "0:a:0",
                    "-af",
                    &format!("aresample={rate},atrim=end_sample={}", max_samples + 1),
                    "-ac",
                    "1",
                    "-f",
                    "s16le",
                ]);
            }
        }
        let result = cmd
            .arg("pipe:1")
            .output()
            .context("file decoding requires ffmpeg on PATH")?;
        let mut data = result.stdout;
        ensure!(
            result.status.success() && !data.is_empty(),
            "failed to decode media file"
        );
        match *self {
            Self::Image { width, height, .. } => ensure!(
                data.len() == (width * height * 3) as usize,
                "incomplete image"
            ),
            Self::Audio {
                rate,
                quantum,
                max_samples,
                ..
            } => {
                ensure!(
                    data.len() <= (max_samples * 2) as usize,
                    "audio exceeds {} samples at {} Hz",
                    max_samples,
                    rate
                );
                let unit = quantum as usize * 2;
                data.resize(data.len().div_ceil(unit) * unit, 0);
            }
        }
        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Seek, Write};

    fn recording(count: u32) -> Result<File> {
        let mut f = tempfile::tempfile()?;
        let bytes = count * 2;
        f.write_all(b"RIFF")?;
        f.write_all(&(36 + bytes).to_le_bytes())?;
        f.write_all(b"WAVEfmt ")?;
        for n in [16, 65537, 16000, 32000, 1048578u32] {
            f.write_all(&n.to_le_bytes())?;
        }
        f.write_all(b"data")?;
        f.write_all(&bytes.to_le_bytes())?;
        f.write_all(&vec![1; bytes as usize])?;
        f.rewind()?;
        Ok(f)
    }

    #[test]
    #[ignore = "requires ffmpeg"]
    fn audio_pads_only_to_next_quantum_and_refuses_truncation() -> Result<()> {
        let d = Decoder::Audio {
            slot: "pcm".into(),
            rate: 16000,
            quantum: 640,
            max_samples: 64000,
        };
        let short = d.decode(recording(641)?)?;
        assert_eq!(short.len(), 2560);
        assert!(short[..1282].iter().all(|&x| x == 1));
        assert!(short[1282..].iter().all(|&x| x == 0));
        assert_eq!(d.decode(recording(64000)?)?.len(), 128000);
        assert!(d
            .decode(recording(64001)?)
            .unwrap_err()
            .to_string()
            .contains("exceeds"));
        Ok(())
    }
}
