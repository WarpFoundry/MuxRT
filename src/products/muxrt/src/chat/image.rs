//! The CLI owns PNG encoding. The selected plugin owns the image task.
use super::{load_executor, Profile};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::json;
use std::{io::Write, path::Path};

#[derive(Deserialize)]
struct Rgb {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

impl Rgb {
    fn encode(&self, sink: impl Write) -> Result<()> {
        let size = u64::from(self.width) * u64::from(self.height);
        ensure!(
            size > 0 && size.checked_mul(3) == Some(self.rgb.len() as u64),
            "invalid RGB dimensions"
        );
        let mut encoder = png::Encoder::new(sink, self.width, self.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&self.rgb)?;
        writer.finish()?;
        Ok(())
    }
}

pub(super) fn generate(root: &Path, out: &Path, profile: &Profile, args: &[String]) -> Result<()> {
    ensure!(
        profile.tasks.iter().any(|s| s == "text-to-image"),
        "plugin does not provide text-to-image"
    );
    let dest = Path::new(&args[1]);
    ensure!(
        dest.extension()
            .is_some_and(|v| v.eq_ignore_ascii_case("png")),
        "expected .png output"
    );
    ensure!(!dest.try_exists()?, "output file already exists");
    let dir = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    let mut input = json!({"prompt":args[0]});
    for (key, value) in ["steps", "seed"].iter().zip(&args[2..]) {
        input[*key] = json!(value
            .parse::<u32>()
            .with_context(|| format!("invalid {key}"))?);
    }
    let (mut executor, model) = load_executor(root, out)?;
    let request = json!({"id":"image","task":"text-to-image","model":model,"input":input});
    let mut step = executor.start(serde_json::from_value(request)?)?;
    while step.output.is_none() {
        step = executor.step("image")?;
    }
    let image: Rgb = serde_json::from_value(step.output.context("missing image output")?)?;
    image.encode(tmp.as_file_mut())?;
    tmp.persist_noclobber(dest)?;
    println!("{}", dest.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn png_requires_complete_pixels() -> Result<()> {
        let mut image = Rgb {
            width: 1,
            height: 1,
            rgb: vec![255, 0],
        };
        let mut output = Vec::new();
        assert!(image.encode(&mut output).is_err());
        image.rgb.push(42);
        image.encode(&mut output)?;
        assert!(output.starts_with(b"\x89PNG\r\n\x1a\n"));
        Ok(())
    }
}
