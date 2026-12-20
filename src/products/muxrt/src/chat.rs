//! Product-side task adapters. Only installed plugins supply executable code.
//! A checkpoint provides data, never a loader, command or executable template.
mod image;
mod media;
mod transcribe;
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead},
    os::unix::fs::symlink,
    path::{Path, PathBuf},
    process::Command,
};
use tokenizers::Tokenizer;

const USAGE: &str = "muxrt chat MODEL PROMPT [MAX_TOKENS] [--attach NAME FILE]...  (MODEL is a checkpoint directory or installed @recipe such as @default, PROMPT is text or - for one request per line)\nmuxrt image MODEL PROMPT OUTPUT.png [STEPS] [SEED]\nmuxrt transcribe MODEL AUDIO_FILE_OR_-\nmuxrt import MODEL NEW_DIRECTORY [--max-sessions N] [--context-tokens N]\nmuxrt import MODEL NEW_DIRECTORY --graph SOURCE [--plan FILE] [--batch-size N] [--max-sessions N]\nmuxrt import --graph SOURCE NEW_DIRECTORY [--plan FILE] [--batch-size N]";
#[derive(Deserialize)]
struct Profile {
    abi: u32,
    #[serde(default)]
    matches: BTreeMap<String, Value>,
    #[serde(default = "text_tasks")]
    tasks: Vec<String>,
    #[serde(default)]
    attachments: BTreeMap<String, String>,
    #[serde(default)]
    base64_attachments: bool,
    #[serde(default)]
    decoders: BTreeMap<String, media::Decoder>,
    #[serde(default)]
    model_type: String,
    #[serde(default)]
    architecture: String,
    #[serde(default)]
    prefix: String,
    #[serde(default)]
    suffix: String,
    #[serde(default)]
    stops: Vec<String>,
}

fn text_tasks() -> Vec<String> {
    vec!["generate".into()]
}

#[derive(Deserialize)]
struct Recipe {
    sources: BTreeMap<String, String>,
    files: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Description {
    files: Vec<String>,
    target: Value,
    #[serde(default)]
    alternative_targets: Vec<Value>,
}

fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    ensure!(fs::metadata(path)?.len() <= 16 << 20, "metadata too large");
    serde_json::from_reader(fs::File::open(path)?)
        .with_context(|| format!("invalid {}", path.display()))
}

fn filename(name: &str) -> Result<()> {
    ensure!(
        Path::new(name).file_name() == Some(name.as_ref()),
        "invalid checkpoint filename {name:?}"
    );
    Ok(())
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

fn select(plugins: &Path, config: &Value) -> Result<(PathBuf, Profile)> {
    let mut selected = None;
    for entry in fs::read_dir(plugins)
        .with_context(|| format!("missing native plugin directory {}", plugins.display()))?
    {
        let folder = entry?.path();
        let file = folder.join("plugin.json");
        if !file.is_file() {
            continue;
        }
        let profile: Profile = read(&file)?;
        let compatible = if profile.matches.is_empty() {
            !profile.model_type.is_empty()
                && !profile.architecture.is_empty()
                && config["model_type"] == profile.model_type
                && config["architectures"] == json!([profile.architecture])
        } else {
            profile
                .matches
                .iter()
                .all(|(k, v)| config.get(k) == Some(v))
        };
        if compatible {
            ensure!(
                !profile.tasks.is_empty() && profile.tasks.iter().all(|t| !t.is_empty()),
                "invalid plugin tasks"
            );
            ensure!(profile.abi == 1, "incompatible plugin ABI");
            ensure!(
                selected.is_none(),
                "ambiguous model plugins for {}",
                profile.architecture
            );
            selected = Some((folder, profile));
        }
    }
    selected.with_context(|| {
        format!(
            "no installed native plugin for {} ({})",
            config["model_type"], config["architectures"]
        )
    })
}

// The installed worker owns supported values, combinations and memory costs.
// The installed graph builder may replace graph data in the staged copy.
#[derive(Default)]
struct ImportOptions {
    graph: Option<PathBuf>,
    plan: Option<PathBuf>,
    batch: Option<u32>,
    sessions: Option<u32>,
    context: Option<u32>,
}

impl ImportOptions {
    fn parse(args: &[String]) -> Result<Self> {
        let mut limits = Self::default();
        for pair in args.chunks(2) {
            let flag = pair[0].as_str();
            if matches!(flag, "--graph" | "--plan") {
                let slot = if flag == "--graph" {
                    &mut limits.graph
                } else {
                    &mut limits.plan
                };
                ensure!(slot.is_none(), "duplicate {flag}");
                let path = pair
                    .get(1)
                    .with_context(|| format!("{flag} requires a file"))?;
                *slot = Some(Path::new(path).canonicalize()?);
                continue;
            }
            let slot = match flag {
                "--batch-size" => &mut limits.batch,
                "--max-sessions" => &mut limits.sessions,
                "--context-tokens" => &mut limits.context,
                _ => bail!("unknown import option {flag}\n{USAGE}"),
            };
            ensure!(slot.is_none(), "duplicate {flag}");
            let value = pair
                .get(1)
                .and_then(|v| v.parse::<u32>().ok())
                .filter(|v| *v > 0)
                .with_context(|| format!("{flag} requires a positive integer"))?;
            *slot = Some(value);
        }
        ensure!(
            limits.plan.is_none() || limits.graph.is_some(),
            "--plan requires --graph"
        );
        Ok(limits)
    }

    fn descriptor(&self, installed: &Path, staged: &Path) -> Result<PathBuf> {
        if self.batch.is_none() && self.sessions.is_none() && self.context.is_none() {
            fs::copy(installed, staged)?;
            return Ok(installed.to_owned());
        }
        let mut config: Value = read(installed)?;
        ensure!(config.is_object(), "invalid plugin descriptor");
        if let Some(n) = self.batch {
            config["batch_size"] = json!(n);
        }
        if let Some(n) = self.sessions {
            config["max_sessions"] = json!(n);
        }
        if let Some(n) = self.context {
            config["context_tokens"] = json!(n);
        }
        fs::write(staged, serde_json::to_vec_pretty(&config)?)?;
        Ok(staged.to_owned())
    }

    fn verify(&self, target: &Value) -> Result<()> {
        if let Some(n) = self.batch {
            let tasks = target["step_batch"].as_object();
            ensure!(
                (n == 1 && target.get("step_batch").is_none())
                    || tasks.is_some_and(|t| !t.is_empty() && t.values().all(|v| v == n)),
                "model plugin did not confirm batch size {n}"
            );
        }
        for (field, requested) in [("max_sessions", self.sessions), ("context", self.context)] {
            if let Some(n) = requested {
                ensure!(
                    target[field].as_u64() == Some(u64::from(n)),
                    "model plugin did not confirm {field}={n}"
                );
            }
        }
        Ok(())
    }
}

// All profiles use the same installed worker and checkpoint files.
// Preserve the original object form for single-target plugins.
fn import_targets(
    primary: Value,
    alternatives: Vec<Value>,
    limits: &ImportOptions,
) -> Result<Value> {
    let multiple = !alternatives.is_empty();
    let mut profiles = std::collections::BTreeSet::new();
    let mut targets = Vec::new();
    for mut target in std::iter::once(primary).chain(alternatives) {
        ensure!(target.is_object(), "invalid plugin target");
        limits.verify(&target)?;
        if multiple {
            let name = target["profile"]
                .as_str()
                .filter(|p| !p.is_empty())
                .context("missing target profile")?;
            ensure!(profiles.insert(name.to_owned()), "duplicate target profile");
        }
        target["native_worker"] = json!("worker");
        targets.push(target);
    }
    Ok(if multiple {
        Value::Array(targets)
    } else {
        targets.remove(0)
    })
}

fn package(
    plugins: &Path,
    checkpoint: &Path,
    out: &Path,
    limits: &ImportOptions,
) -> Result<Profile> {
    let metadata = if checkpoint.join("config.json").try_exists()? {
        "config.json"
    } else {
        "model_index.json"
    };
    let config: Value = read(&checkpoint.join(metadata))
        .context("expected checkpoint config.json or model_index.json")?;
    let (folder, profile) = select(plugins, &config)?;
    let release = out.join("package");
    fs::create_dir(&release)?;
    let staged = release.join("plugin.json");
    let mut descriptor = limits.descriptor(&folder.join("plugin.json"), &staged)?;
    if let Some(source) = &limits.graph {
        let mut builder = graph_builder("graph")?;
        builder.arg(source).arg(checkpoint).arg(&staged);
        if let Some(plan) = &limits.plan {
            builder.arg("--plan").arg(plan);
        }
        ensure!(
            builder.status()?.success(),
            "checkpoint graph import failed"
        );
        descriptor = staged;
    }
    let worker = folder.join("worker");
    let result = Command::new(&worker)
        .arg("--inspect")
        .arg(checkpoint)
        .arg(descriptor)
        .output()
        .with_context(|| format!("inspect using {}", worker.display()))?;
    ensure!(
        result.status.success(),
        "model plugin rejected checkpoint: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let Description {
        mut files,
        target,
        alternative_targets,
    } = serde_json::from_slice(&result.stdout)?;
    ensure!(
        target.is_object() && files.iter().any(|f| f == metadata),
        "invalid plugin description"
    );
    let target = import_targets(target, alternative_targets, limits)?;
    for file in &files {
        // Only create directories in this fresh staging area. Never follow an
        // earlier file link as a parent, or shadow host-owned package files.
        for part in file.split('/') {
            filename(part)?;
        }
        ensure!(
            !matches!(
                file.split('/').next(),
                Some("plugin.json" | "worker" | "muxrt_model.json")
            ),
            "reserved package path {file}"
        );
        let source = checkpoint.join(file).canonicalize()?;
        ensure!(source.is_file(), "missing {file}");
        let dest = release.join(file);
        fs::create_dir_all(dest.parent().context("invalid package path")?)?;
        if limits.graph.is_some() {
            fs::copy(source, dest)?;
        } else {
            symlink(source, dest)?;
        }
    }
    fs::copy(worker, release.join("worker"))?;
    files.extend(["plugin.json".to_owned(), "worker".to_owned()]);
    let model = checkpoint
        .file_name()
        .and_then(|s| s.to_str())
        .context("invalid checkpoint name")?;
    let manifest = json!({"abi":1,"model":model,"tasks":profile.tasks,"files":files,"targets":{"cuda":target}});
    fs::write(
        release.join("muxrt_model.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    fs::write(
        out.join("deploy.json"),
        serde_json::to_vec_pretty(
            &json!({"models":[{"path":"package","device":"gpu","prewarm":false}]}),
        )?,
    )?;
    Ok(profile)
}

fn load_executor(root: &Path, out: &Path) -> Result<(muxrt::Executor, String)> {
    ensure!(
        env::var_os("MUXRT_CATALOG_TOOL").is_none()
            && env::var_os("MUXRT_CATALOG_ADAPTERS").is_none(),
        "unset catalog adapter overrides for native inference"
    );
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

fn chat_tokenizer(checkpoint: &Path) -> Result<Tokenizer> {
    let mut tokenizer = Tokenizer::from_file(checkpoint.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("invalid tokenizer: {e}"))?;
    // An export-time length cap can silently drop the question or
    // assistant suffix. The execution plan checks the entire request.
    tokenizer
        .with_truncation(None)
        .map_err(|e| anyhow::anyhow!("invalid truncation policy: {e}"))?;
    tokenizer.with_padding(None);
    Ok(tokenizer)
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
    ensure!(limit > 0, "MAX_TOKENS must be positive");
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
    let tokenizer = chat_tokenizer(checkpoint)?;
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
        let mut step = executor.start(serde_json::from_value(request)?)?;
        while step.output.is_none() {
            step = executor.step("chat")?;
        }
        let output = step.output.context("missing generation output")?;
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

fn graph_builder(entry: &str) -> Result<Command> {
    let root = env::current_exe()?
        .parent()
        .context("missing installation directory")?
        .join("../libexec/muxrt-graph");
    let builder = root.join(entry);
    ensure!(
        builder.join("__main__.py").is_file() && root.join("worker").is_file(),
        "install the matching muxrt-graph-builder archive alongside bin/muxrt"
    );
    let mut command = Command::new("python3");
    command.args(["-I", "-B"]).arg(builder);
    Ok(command)
}

pub fn dispatch() -> Result<bool> {
    let args: Vec<_> = env::args().collect();
    if args.get(1).is_some_and(|s| s == "import") && args.get(2).is_some_and(|s| s == "--graph") {
        use std::os::unix::process::CommandExt;
        return Err(graph_builder("")?.args(&args[3..]).exec())
            .context("cannot start python3 for offline graph import");
    }
    let import = match args.get(1).map(String::as_str) {
        Some("import") if args.len() >= 4 => true,
        Some("chat") if args.len() >= 4 => false,
        Some("transcribe") if args.len() == 4 => false,
        Some("image") if (5..=7).contains(&args.len()) => false,
        Some("chat" | "image" | "transcribe" | "import")
            if args.len() == 3 && args[2] == "--help" =>
        {
            println!("{USAGE}");
            return Ok(true);
        }
        Some("chat" | "image" | "transcribe" | "import") => bail!("{USAGE}"),
        Some("--help" | "-h") => {
            println!("{USAGE}");
            return Ok(false);
        }
        _ => return Ok(false),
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
    let parent = if import {
        let dest = Path::new(&args[3]);
        ensure!(!dest.exists(), "output directory already exists");
        dest.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    } else {
        &root
    };
    let stage = tempfile::tempdir_in(parent)?;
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
    if import {
        fs::rename(stage.path(), &args[3])?;
        println!("{}/deploy.json", args[3]);
    } else if args[1] == "transcribe" {
        transcribe::run(
            &root,
            &checkpoint,
            stage.path(),
            &profile,
            Path::new(&args[3]),
        )?;
    } else if args[1] == "image" {
        image::generate(&root, stage.path(), &profile, &args[3..])?;
    } else {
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
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn chat_preserves_prompt_beyond_export_cap() -> Result<()> {
        use tokenizers::{models::bpe::BPE, AddedToken, TruncationParams};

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
        let loaded = chat_tokenizer(root.path())?;
        let encoded = loaded.encode(text, false).unwrap();
        assert_eq!(encoded.len(), 2049);
        assert_eq!(encoded.get_ids().last().copied(), loaded.token_to_id("!"));
        Ok(())
    }

    fn install(root: &Path, name: &str, abi: u32) -> Result<()> {
        let plugin = root.join(name);
        fs::create_dir(&plugin)?;
        fs::write(
            plugin.join("plugin.json"),
            serde_json::to_vec(&json!({
                "abi":abi,"architecture":"Example","model_type":"demo",
                "prefix":"start","suffix":"end","stops":[]
            }))?,
        )?;
        let worker = plugin.join("worker");
        fs::write(&worker, "#!/bin/sh\ntest \"$1\" = --inspect || exit 2\necho '{\"files\":[\"config.json\"],\"target\":{\"context\":512}}'\n")?;
        fs::set_permissions(worker, fs::Permissions::from_mode(0o755))?;
        Ok(())
    }

    #[test]
    fn import_limits_require_unique_positive_numbers() {
        for args in [
            "--unknown 1",
            "--graph",
            "--plan Cargo.toml",
            "--graph Cargo.toml --graph Cargo.toml",
            "--max-sessions",
            "--batch-size 0",
            "--batch-size 2 --batch-size 4",
            "--max-sessions 0",
            "--max-sessions 4 --max-sessions 2",
            "--context-tokens -1",
            "--context-tokens 4294967296",
            "--context-tokens auto",
        ] {
            let args: Vec<_> = args.split_whitespace().map(String::from).collect();
            assert!(ImportOptions::parse(&args).is_err());
        }
    }

    #[test]
    fn batch_width_is_independent_of_admission() -> Result<()> {
        let options =
            ImportOptions::parse(&["--batch-size", "2", "--max-sessions", "4"].map(String::from))?;
        assert!(options.verify(&json!({"max_sessions":4})).is_err());
        assert!(options
            .verify(&json!({"max_sessions":4,"step_batch":{"diffuse":4}}))
            .is_err());
        options.verify(&json!({"max_sessions":4,"step_batch":{"diffuse":2}}))
    }

    #[test]
    fn staged_limits_require_worker_confirmation() -> Result<()> {
        let root = tempfile::tempdir()?;
        install(root.path(), "custom", 1)?;
        let installed = root.path().join("custom/plugin.json");
        let original = fs::read(&installed)?;
        let staged = root.path().join("plugin.json");
        ImportOptions::default().descriptor(&installed, &staged)?;
        assert_eq!(fs::read(&staged)?, original);
        let limits = ImportOptions::parse(
            &["--context-tokens", "4096", "--max-sessions", "4"].map(String::from),
        )?;
        assert_eq!(limits.descriptor(&installed, &staged)?, staged);
        assert_eq!(fs::read(&installed)?, original);
        let mut expected: Value = serde_json::from_slice(&original)?;
        expected["max_sessions"] = json!(4);
        expected["context_tokens"] = json!(4096);
        assert_eq!(read::<Value>(&staged)?, expected);
        assert!(limits.verify(&json!({"context":4096})).is_err());
        assert!(limits
            .verify(&json!({"context":1024,"max_sessions":4}))
            .is_err());
        limits.verify(&json!({"context":4096,"max_sessions":4}))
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

    #[test]
    fn selection_requires_exactly_one_compatible_installed_plugin() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let config = json!({"architectures":["Example"],"model_type":"demo"});
        assert!(select(dir.path(), &config).is_err());
        install(dir.path(), "first", 1)?;
        assert_eq!(select(dir.path(), &config)?.1.prefix, "start");
        assert!(select(
            dir.path(),
            &json!({"model_type":"demo","architectures":["Different"]})
        )
        .is_err());
        install(dir.path(), "second", 1)?;
        assert!(select(dir.path(), &config).is_err());
        fs::remove_dir_all(dir.path().join("first"))?;
        fs::remove_dir_all(dir.path().join("second"))?;
        install(dir.path(), "next", 2)?;
        assert!(select(dir.path(), &config).is_err());
        Ok(())
    }

    #[test]
    fn alternatives_share_worker_and_confirm_import_limits() -> Result<()> {
        let limits = ImportOptions {
            sessions: Some(4),
            context: Some(1024),
            ..Default::default()
        };
        let base = json!({"profile":"base","max_sessions":4,"context":1024});
        let mut other =
            json!({"profile":"other","max_sessions":4,"context":1024,"native_worker":"other"});
        let targets = import_targets(base.clone(), vec![other.clone()], &limits)?;
        assert_eq!(targets[0]["native_worker"], "worker");
        assert_eq!(targets[1]["native_worker"], "worker");
        assert!(import_targets(base.clone(), vec![base.clone()], &limits).is_err());
        other["context"] = json!(512);
        assert!(import_targets(base.clone(), vec![other], &limits).is_err());
        Ok(())
    }

    #[test]
    fn checkpoint_cannot_select_its_own_executable() -> Result<()> {
        let plugins = tempfile::tempdir()?;
        let data = tempfile::tempdir()?;
        let out = tempfile::tempdir()?;
        install(plugins.path(), "external", 1)?;
        fs::write(data.path().join("worker"), "untrusted")?;
        fs::write(
            data.path().join("config.json"),
            serde_json::to_vec(&json!({
                "architectures":["Example"],"model_type":"demo","native_worker":"worker"
            }))?,
        )?;
        package(
            plugins.path(),
            data.path(),
            out.path(),
            &ImportOptions::default(),
        )?;
        assert_eq!(
            fs::read(out.path().join("package/worker"))?,
            fs::read(plugins.path().join("external/worker"))?
        );
        let manifest: Value = read(&out.path().join("package/muxrt_model.json"))?;
        assert_eq!(manifest["targets"]["cuda"]["context"], 512);
        Ok(())
    }

    #[test]
    fn non_text_profile_matches_metadata_and_owns_tasks() -> Result<()> {
        let root = tempfile::tempdir()?;
        install(root.path(), "custom", 1)?;
        let desc = root.path().join("custom/plugin.json");
        fs::write(
            desc,
            r#"{"abi":1,"matches":{"_class_name":"Fixture","size":8},"tasks":["render"]}"#,
        )?;
        assert!(select(root.path(), &json!({"_class_name":"Fixture"})).is_err());
        let cp = root.path().join("sample");
        fs::create_dir(&cp)?;
        fs::write(
            cp.join("config.json"),
            r#"{"_class_name":"Fixture","size":8}"#,
        )?;
        let out = tempfile::tempdir()?;
        package(root.path(), &cp, out.path(), &ImportOptions::default())?;
        let manifest: Value = read(&out.path().join("package/muxrt_model.json"))?;
        assert_eq!(manifest["tasks"], json!(["render"]));
        Ok(())
    }

    #[test]
    fn pipeline_keeps_distinct_subfolder_weights() -> Result<()> {
        let plugins = tempfile::tempdir()?;
        let cp = tempfile::tempdir()?;
        install(plugins.path(), "pipeline", 1)?;
        let worker = plugins.path().join("pipeline/worker");
        fs::write(
            cp.path().join("model_index.json"),
            r#"{"architectures":["Example"],"model_type":"demo"}"#,
        )?;
        for part in ["encoder", "decoder"] {
            fs::create_dir(cp.path().join(part))?;
            fs::write(cp.path().join(part).join("weights"), part)?;
        }
        for role in [
            "../escape",
            "/etc/passwd",
            "encoder//weights",
            "worker",
            "plugin.json",
            "muxrt_model.json",
            "decoder/weights",
        ] {
            let out = tempfile::tempdir()?;
            let desc = json!({"target":{},"files":["model_index.json","encoder/weights",role]});
            fs::write(&worker, format!("#!/bin/sh\necho '{desc}'\n"))?;
            let result = package(
                plugins.path(),
                cp.path(),
                out.path(),
                &ImportOptions::default(),
            );
            if role == "decoder/weights" {
                result?;
                for part in ["encoder", "decoder"] {
                    assert_eq!(
                        fs::read_to_string(out.path().join("package").join(part).join("weights"))?,
                        part
                    );
                }
            } else {
                assert!(result.is_err(), "{role}");
            }
        }
        Ok(())
    }

    #[test]
    fn file_roles_are_flat() {
        for name in ["", "..", ".", "/tmp/x", "x/", "a/b", "./a", "../weights"] {
            assert!(filename(name).is_err(), "{name}");
        }
        assert!(filename("parts-1.safetensors").is_ok());
    }
}
