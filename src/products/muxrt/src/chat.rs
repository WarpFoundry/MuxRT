//! Product-side task adapters. Only installed plugins supply executable code.
//! A checkpoint provides data, never a loader, command or executable template.
#[cfg(feature = "native-chat")]
mod image;
#[cfg(feature = "native-chat")]
mod media;
#[cfg(feature = "native-chat")]
mod transcribe;
use super::checkpoint::{filename, package, read, stage_for, ImportOptions, Profile};
use super::text::load_tokenizer;
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead},
    os::unix::fs::symlink,
    path::{Path, PathBuf},
};

#[cfg(not(feature = "native-chat"))]
const USAGE: &str = "muxrt chat MODEL PROMPT [MAX_TOKENS]  (MODEL is a checkpoint directory or installed @recipe such as @default, PROMPT is text or - for one request per line)\nmuxrt import MODEL NEW_DIRECTORY [--max-sessions N] [--context-tokens N]";
#[cfg(feature = "native-chat")]
const USAGE: &str = "muxrt chat MODEL PROMPT [MAX_TOKENS] [--attach NAME FILE]...  (MODEL is a checkpoint directory or installed @recipe such as @default, PROMPT is text or - for one request per line)\nmuxrt image MODEL PROMPT OUTPUT.png [STEPS] [SEED]\nmuxrt transcribe MODEL AUDIO_FILE_OR_-\nmuxrt import MODEL NEW_DIRECTORY [--max-sessions N] [--context-tokens N]";
#[derive(Deserialize)]
struct MediaOptions {
    #[serde(default)]
    tokenizer_directory: Option<String>,
    #[serde(default)]
    chat_formats: Vec<ChatFormat>,
    #[serde(default)]
    #[cfg(feature = "native-chat")]
    attachments: BTreeMap<String, String>,
    #[serde(default)]
    #[cfg(feature = "native-chat")]
    base64_attachments: bool,
    #[serde(default)]
    #[cfg(feature = "native-chat")]
    decoders: BTreeMap<String, media::Decoder>,
    #[serde(default)]
    prefix: String,
    #[serde(default)]
    suffix: String,
    #[serde(default)]
    stops: Vec<String>,
}

#[derive(Deserialize)]
struct ChatFormat {
    required_tokens: Vec<String>,
    prefix: String,
    suffix: String,
    stops: Vec<String>,
}

impl MediaOptions {
    fn tokenizer_root(&self, checkpoint: &Path) -> Result<PathBuf> {
        match self.tokenizer_directory.as_deref() {
            Some(directory) => {
                filename(directory)?;
                Ok(checkpoint.join(directory))
            }
            None => Ok(checkpoint.to_path_buf()),
        }
    }

    fn select_format(&mut self, has: impl Fn(&str) -> bool) -> Result<()> {
        let mut matched = false;
        for format in self.chat_formats.drain(..) {
            ensure!(
                !format.required_tokens.is_empty(),
                "missing chat format markers"
            );
            if format.required_tokens.iter().all(|s| has(s)) {
                ensure!(!matched, "ambiguous chat format markers");
                self.prefix = format.prefix;
                self.suffix = format.suffix;
                self.stops = format.stops;
                matched = true;
            }
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct Recipe {
    sources: BTreeMap<String, String>,
    files: BTreeMap<String, String>,
}

fn recipe_path(plugins: &Path, name: &str) -> Result<PathBuf> {
    ensure!(
        !name.is_empty()
            && name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_')),
        "invalid checkpoint recipe @{name}"
    );
    Ok(if name == "default" {
        plugins.join("default.json")
    } else {
        plugins.join("recipes").join(format!("{name}.json"))
    })
}

fn prepare_checkpoint(path: &Path, root: &Path, dest: &Path) -> Result<()> {
    let recipe: Recipe =
        read(path).with_context(|| format!("cannot read installed recipe {}", path.display()))?;
    let source = env::var("MUXRT_MODEL_SOURCE").unwrap_or_else(|_| "default".into());
    let base = recipe
        .sources
        .get(&source)
        .context("unknown MUXRT_MODEL_SOURCE")?;
    fs::create_dir(dest)?;
    for (name, hash) in recipe.files {
        filename(&name)?;
        let url = format!("{base}{name}");
        eprintln!("Checking {name}");
        let object = muxrt::prepare_data(root, &url, &hash).with_context(|| {
            format!("could not fetch {name}. Supply a local checkpoint directory for offline use")
        })?;
        let mut digest = Sha256::new();
        io::copy(&mut fs::File::open(&object)?, &mut digest)?;
        ensure!(
            format!("{:x}", digest.finalize()) == hash,
            "cached file failed verification: {}",
            object.display()
        );
        symlink(object.canonicalize()?, dest.join(name))?;
    }
    Ok(())
}

fn load_executor(root: &Path, out: &Path) -> Result<(muxrt::Executor, String)> {
    let mut catalog = muxrt::load_catalog(&out.join("deploy.json"))?;
    for plan in &mut catalog.plans {
        muxrt::pin_local_release(plan, root)?;
    }
    let [plan] = catalog.plans.as_slice() else {
        bail!("expected a single eligible GPU plan")
    };
    Ok((
        muxrt::Executor::load(&catalog, &plan.id, root)?,
        plan.model.clone(),
    ))
}

#[cfg(feature = "native-chat")]
fn prepare_attachments(
    profile: &MediaOptions,
    attachments: &[String],
) -> Result<(String, serde_json::Value)> {
    let mut media = BTreeMap::new();
    let mut bytes = 0;
    for args in attachments.chunks(3) {
        ensure!(args.len() == 3 && args[0] == "--attach", "{USAGE}");
        let decoder = profile.decoders.get(&args[1]);
        let name = decoder.map_or(args[1].as_str(), media::Decoder::slot);
        let marker = profile
            .attachments
            .get(name)
            .context("attachment unsupported by plugin")?;
        ensure!(
            !media.contains_key(name) && !name.is_empty(),
            "duplicate or empty attachment"
        );
        use std::io::Read;
        let file = fs::File::open(&args[2])?;
        let data = if let Some(decoder) = decoder {
            decoder.decode(file)?
        } else {
            let mut data = Vec::new();
            file.take(1_048_577).read_to_end(&mut data)?;
            data
        };
        bytes += data.len();
        ensure!(bytes <= 1_048_576, "attachments exceed 1 MiB");
        media.insert(name.to_owned(), (marker, data));
    }
    let markers = media
        .values()
        .map(|(marker, _)| marker.as_str())
        .collect::<String>();
    let mut extras = json!({});
    for (name, (_, data)) in media {
        extras[name] = if profile.base64_attachments {
            json!(base64::encode(data))
        } else {
            json!(data)
        };
    }
    Ok((markers, extras))
}

fn infer(
    root: &Path,
    checkpoint: &Path,
    out: &Path,
    profile: Profile,
    prompt: &str,
    limit: u32,
    attachments: &[String],
) -> Result<()> {
    ensure!(
        profile.tasks.iter().any(|t| t == "generate"),
        "this plugin requires muxrt import and run"
    );
    let mut profile: MediaOptions = read(&out.join("package/plugin.json"))?;
    ensure!(limit > 0, "MAX_TOKENS must be positive");
    #[cfg(feature = "native-chat")]
    let (markers, extras) = prepare_attachments(&profile, attachments)?;
    #[cfg(not(feature = "native-chat"))]
    let (markers, extras) = {
        ensure!(attachments.is_empty(), "{USAGE}");
        ("", json!({}))
    };
    let tokenizer = load_tokenizer(&profile.tokenizer_root(checkpoint)?, None)?;
    profile.select_format(|s| tokenizer.token_to_id(s).is_some())?;
    let stops = profile
        .stops
        .iter()
        .map(|s| {
            tokenizer
                .token_to_id(s)
                .with_context(|| format!("incompatible tokenizer, missing {s}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let (mut executor, model) = load_executor(root, out)?;
    let mut generate = |line: &str| -> Result<()> {
        let text = format!("{}{markers}{line}{}", profile.prefix, profile.suffix);
        let input = tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut request = json!({"id":"chat","task":"generate","model":model,
            "input":{"input_ids":input.get_ids(),"stop_ids":stops,"max_new_tokens":limit}});
        request["input"]["attachments"] = extras.clone();
        let output = executor.complete(serde_json::from_value(request)?)?;
        let tokens: Vec<u32> = serde_json::from_value(output["token_ids"].clone())?;
        let decoded = tokenizer
            .decode(&tokens, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        println!("{}", decoded.trim_end_matches('\u{fffd}'));
        Ok(())
    };
    if prompt == "-" {
        for line in io::stdin().lock().lines() {
            generate(&line?)?;
        }
        Ok(())
    } else {
        generate(prompt)
    }
}

pub fn dispatch() -> Result<bool> {
    let args: Vec<_> = env::args().collect();
    let command = match args.get(1).map(String::as_str) {
        Some("--help" | "-h") => {
            println!("{USAGE}");
            return Ok(false);
        }
        Some(cmd @ ("chat" | "import")) => cmd,
        #[cfg(feature = "native-chat")]
        Some(cmd @ ("image" | "transcribe")) => cmd,
        _ => return Ok(false),
    };
    if args.len() == 3 && args[2] == "--help" {
        println!("{USAGE}");
        return Ok(true);
    }
    let import = match command {
        "import" if args.len() >= 4 => true,
        #[cfg(not(feature = "native-chat"))]
        "chat" if args.len() > 5 || args.get(4).is_some_and(|s| s == "--attach") => {
            bail!("{USAGE}")
        }
        "chat" if args.len() >= 4 => false,
        #[cfg(feature = "native-chat")]
        "transcribe" if args.len() == 4 => false,
        #[cfg(feature = "native-chat")]
        "image" if (5..=7).contains(&args.len()) => false,
        _ => bail!("{USAGE}"),
    };
    let limits = if import {
        ImportOptions::parse(&args[4..])?
    } else {
        ImportOptions::default()
    };
    let plugins = match env::var_os("MUXRT_MODEL_PLUGINS") {
        Some(dir) => PathBuf::from(dir),
        None => env::current_exe()?
            .parent()
            .context("missing bin directory")?
            .join("../plugins"),
    };
    let root = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .context("set XDG_CACHE_HOME or HOME")?
        .join("muxrt");
    fs::create_dir_all(&root)?;
    let stage = if import {
        stage_for(Path::new(&args[3]))?
    } else {
        tempfile::tempdir_in(&root)?
    };
    let checkpoint = if let Some(name) = args[2].strip_prefix('@') {
        let path = recipe_path(&plugins, name)?;
        let dir = stage.path().join("checkpoints").join(name);
        fs::create_dir(stage.path().join("checkpoints"))?;
        prepare_checkpoint(&path, &root, &dir)?;
        dir
    } else {
        Path::new(&args[2])
            .canonicalize()
            .context("missing local checkpoint")?
    };
    let profile = package(&plugins, &checkpoint, stage.path(), &limits)?;
    match command {
        "import" => {
            fs::rename(stage.path(), &args[3])?;
            println!("{}/deploy.json", args[3]);
        }
        #[cfg(feature = "native-chat")]
        "transcribe" => {
            transcribe::run(
                &root,
                &checkpoint,
                stage.path(),
                &profile,
                Path::new(&args[3]),
            )?;
        }
        #[cfg(feature = "native-chat")]
        "image" => {
            image::generate(&root, stage.path(), &profile, &args[3..])?;
        }
        _ => {
            let limit = args
                .get(4)
                .filter(|v| *v != "--attach")
                .map(|v| v.parse::<u32>())
                .transpose()?
                .unwrap_or(64);
            let offset = if args.get(4).is_some_and(|s| s != "--attach") {
                5
            } else {
                4
            };
            infer(
                &root,
                &checkpoint,
                stage.path(),
                profile,
                &args[3],
                limit,
                &args[offset..],
            )?;
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tokenizer_directory_is_one_optional_child() -> Result<()> {
        let root = Path::new("model");
        let profile: MediaOptions = serde_json::from_value(json!({}))?;
        assert_eq!(profile.tokenizer_root(root)?, root);
        for name in ["", "..", "/tmp", "dir/sub", "../sibling", "compat"] {
            let profile: MediaOptions =
                serde_json::from_value(json!({"tokenizer_directory":name}))?;
            if name == "compat" {
                assert_eq!(profile.tokenizer_root(root)?, root.join(name));
            } else {
                assert!(profile.tokenizer_root(root).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn tokenizer_selects_one_complete_chat_format() -> Result<()> {
        let format = json!({"required_tokens":["start","end"],"prefix":"start","suffix":"end","stops":["stop"]});
        let make = |formats: serde_json::Value| -> Result<MediaOptions> {
            Ok(serde_json::from_value(
                json!({"prefix":"plain","chat_formats":formats}),
            )?)
        };
        let mut default = make(json!([format]))?;
        default.select_format(|s| s == "start")?;
        assert_eq!(default.prefix, "plain");
        let mut matched = make(json!([format]))?;
        matched.select_format(|_| true)?;
        assert_eq!(matched.prefix, "start");
        assert_eq!(matched.suffix, "end");
        assert_eq!(matched.stops, ["stop"]);
        assert!(make(json!([format, format]))?
            .select_format(|_| true)
            .is_err());
        Ok(())
    }

    #[test]
    fn chat_preserves_prompt_beyond_export_cap() -> Result<()> {
        use tokenizers::{models::bpe::BPE, AddedToken, Tokenizer, TruncationParams};

        let root = tempfile::tempdir()?;
        let mut tokenizer = Tokenizer::new(BPE::default());
        tokenizer.add_tokens(&[AddedToken::from("x", false), AddedToken::from("!", false)]);
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 2048,
                ..Default::default()
            }))
            .unwrap();
        let text = format!("{}!", "x".repeat(2048));
        assert_eq!(tokenizer.encode(text.as_str(), false).unwrap().len(), 2048);
        tokenizer
            .save(root.path().join("tokenizer.json"), false)
            .unwrap();
        let loaded = load_tokenizer(root.path(), None)?;
        let encoded = loaded.encode(text, false).unwrap();
        assert_eq!(encoded.len(), 2049);
        assert_eq!(encoded.get_ids().last().copied(), loaded.token_to_id("!"));
        Ok(())
    }

    #[test]
    fn recipes_are_installed_names() -> Result<()> {
        let root = Path::new("plugins");
        assert_eq!(recipe_path(root, "default")?, root.join("default.json"));
        assert_eq!(
            recipe_path(root, "demo-1_b")?,
            root.join("recipes/demo-1_b.json")
        );
        for name in ["", ".", "../default", "/abs", "a/b", "x.json"] {
            assert!(recipe_path(root, name).is_err());
        }
        Ok(())
    }
}
