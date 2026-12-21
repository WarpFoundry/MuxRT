//! Raw text completion for a single local greedy decoder. No chat template or model dispatch.
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::{self, BufRead, Write};
use std::{env, fs, path::Path};
use tokenizers::Tokenizer;

const USAGE: &str =
    "muxrt generate [--stream] DEPLOYMENT PROMPT [MAX_NEW_TOKENS]\nmuxrt generate --reuse DEPLOYMENT";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Text {
    schema: String,
    tokenizer_sha256: String,
    manifest_sha256: String,
    eos_token_ids: Vec<u32>,
}

pub(super) fn load_tokenizer(dir: &Path, expected: Option<&str>) -> Result<Tokenizer> {
    let raw = fs::read(dir.join("tokenizer.json"))?;
    if let Some(hash) = expected {
        ensure!(
            format!("{:x}", Sha256::digest(&raw)) == hash,
            "different text tokenizer"
        );
    }
    let mut tokenizer =
        Tokenizer::from_bytes(raw).map_err(|e| anyhow::anyhow!("invalid tokenizer: {e}"))?;
    // Reject oversized requests at the execution boundary instead of silently truncating them.
    tokenizer
        .with_truncation(None)
        .map_err(|e| anyhow::anyhow!("invalid truncation policy: {e}"))?;
    tokenizer.with_padding(None);
    Ok(tokenizer)
}

fn load(dir: &Path) -> Result<(Text, Tokenizer)> {
    let cfg: Text = serde_json::from_slice(
        &fs::read(dir.join("text.json"))
            .context("missing text.json, build the checkpoint with --text")?,
    )?;
    ensure!(cfg.schema == "decoder-text-v1", "unsupported text schema");
    let manifest = fs::read(dir.join("package/muxrt_model.json"))?;
    ensure!(
        format!("{:x}", Sha256::digest(manifest)) == cfg.manifest_sha256,
        "different decoder manifest"
    );
    let deploy: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("deploy.json"))?)?;
    ensure!(
        deploy["models"] == json!([{"path":"package","device":"gpu","prewarm":false}]),
        "expected a single local graph deployment"
    );
    let tokenizer = load_tokenizer(dir, Some(&cfg.tokenizer_sha256))?;
    ensure!(
        !cfg.eos_token_ids.is_empty()
            && cfg
                .eos_token_ids
                .iter()
                .all(|&i| tokenizer.id_to_token(i).is_some()),
        "invalid EOS IDs"
    );
    Ok((cfg, tokenizer))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Completion {
    prompt: String,
    #[serde(default = "default_limit")]
    max_new_tokens: usize,
}

fn default_limit() -> usize {
    16
}

fn serve(
    input: impl BufRead,
    mut out: impl Write,
    mut run: impl FnMut(Completion) -> Result<String>,
) -> Result<()> {
    for (i, line) in input.lines().enumerate() {
        let request = serde_json::from_str(&line?)
            .with_context(|| format!("invalid request on line {}", i + 1))?;
        let text = run(request)?;
        writeln!(out, "{}", json!({"text":text}))?;
        out.flush()?;
    }
    Ok(())
}

fn encode(tokenizer: &Tokenizer, prompt: String, limit: usize) -> Result<tokenizers::Encoding> {
    ensure!(limit > 0 && !prompt.is_empty(), "{USAGE}");
    let encoded = tokenizer
        .encode(prompt, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(!encoded.is_empty(), "empty encoded prompt");
    Ok(encoded)
}

// A continuation consumes the previous prediction in the same KV session.
// Only newly generated IDs cross the worker boundary.
fn stream_text(
    executor: &mut muxrt::Executor,
    model: &str,
    cfg: &Text,
    tokenizer: &Tokenizer,
    request: Completion,
    mut out: impl Write,
) -> Result<()> {
    let limit = request.max_new_tokens;
    let encoded = encode(tokenizer, request.prompt, limit)?;
    let mut input = json!({"token_ids":encoded.get_ids(), "max_new_tokens":1,
                           "stop_ids":cfg.eos_token_ids});
    if limit > 1 {
        input["more_generation"] = true.into();
        input["stream_delta"] = true.into();
    }
    let job = serde_json::from_value(json!({"id":"completion","model":model,
        "task":"forward","input":input}))?;
    let mut decoder = tokenizer.decode_stream(true);
    let mut ids = Vec::new();
    let mut written = String::new();
    let mut step = executor.start(job)?;
    loop {
        let done = step.output.is_some();
        let value = if let Some(value) = step.output {
            value
        } else if let Some(boundary) = step.input_boundary {
            boundary.update
        } else {
            step = executor.step("completion")?;
            continue;
        };
        let [id]: [u32; 1] = serde_json::from_value(value["token_ids"].clone())?;
        ids.push(id);
        let stop = cfg.eos_token_ids.contains(&id);
        ensure!(
            done == (stop || ids.len() == limit),
            "invalid completion boundary"
        );
        if done {
            // Flush any buffered bytes, including a partial UTF-8 sequence at the limit.
            let full = decode(tokenizer, &cfg.eos_token_ids, &ids)?;
            let tail = full
                .strip_prefix(&written)
                .context("unstable streaming tokenizer")?;
            writeln!(out, "{tail}")?;
            out.flush()?;
            return Ok(());
        }
        ensure!(
            tokenizer.id_to_token(id).is_some(),
            "generated ID outside tokenizer vocabulary"
        );
        if let Some(text) = decoder.step(id).map_err(|e| anyhow::anyhow!("{e}"))? {
            out.write_all(text.as_bytes())?;
            out.flush()?;
            written.push_str(&text);
        }
        step = executor.append_input(
            "completion",
            muxrt::InputChunk {
                sequence: (ids.len() - 1) as u64,
                end: ids.len() + 1 == limit,
                data: json!({"max_new_tokens":1}),
            },
        )?;
    }
}

fn generate(
    executor: &mut muxrt::Executor,
    model: &str,
    cfg: &Text,
    tokenizer: &Tokenizer,
    Completion {
        prompt,
        max_new_tokens: limit,
    }: Completion,
) -> Result<String> {
    let encoded = encode(tokenizer, prompt, limit)?;
    let request = serde_json::from_value(json!({"id":"completion","model":model,"task":"forward",
        "input":{"token_ids":encoded.get_ids(),"max_new_tokens":limit,"stop_ids":cfg.eos_token_ids}}))?;
    let output = executor.complete(request)?;
    let ids: Vec<u32> = serde_json::from_value(output["token_ids"].clone())?;
    ensure!(
        ids.len() == limit
            || (ids.len() < limit && ids.last().is_some_and(|id| cfg.eos_token_ids.contains(id))),
        "incomplete decoder output"
    );
    decode(tokenizer, &cfg.eos_token_ids, &ids)
}

fn decode(tokenizer: &Tokenizer, stops: &[u32], ids: &[u32]) -> Result<String> {
    let end = ids
        .iter()
        .position(|id| stops.contains(id))
        .unwrap_or(ids.len());
    ensure!(
        ids[..end]
            .iter()
            .all(|&i| tokenizer.id_to_token(i).is_some()),
        "generated ID outside tokenizer vocabulary"
    );
    tokenizer
        .decode(&ids[..end], true)
        .map_err(|e| anyhow::anyhow!("{e}"))
}

pub(super) fn dispatch() -> Result<bool> {
    let mut args = env::args_os().skip(1);
    let Some(cmd) = args.next() else {
        return Ok(false);
    };
    if cmd == "--help" || cmd == "-h" {
        println!("{USAGE}");
    }
    if cmd != "generate" {
        return Ok(false);
    }
    let dir = args.next().context(USAGE)?;
    if dir == "--help" || dir == "-h" {
        println!("{USAGE}");
        return Ok(true);
    }
    let stream = dir == "--stream";
    let (dir, single) = if dir == "--reuse" {
        (args.next().context(USAGE)?, None)
    } else {
        let dir = if stream {
            args.next().context(USAGE)?
        } else {
            dir
        };
        let prompt = args
            .next()
            .context(USAGE)?
            .into_string()
            .map_err(|_| anyhow::anyhow!("expected UTF-8 prompt"))?;
        let max_new_tokens = args
            .next()
            .map(|n| n.to_str().context(USAGE)?.parse::<usize>().context(USAGE))
            .transpose()?
            .unwrap_or_else(default_limit);
        ensure!(max_new_tokens > 0 && !prompt.is_empty(), "{USAGE}");
        (
            dir,
            Some(Completion {
                prompt,
                max_new_tokens,
            }),
        )
    };
    ensure!(args.next().is_none(), "{USAGE}");
    let dir = Path::new(&dir).canonicalize()?;
    let (cfg, tokenizer) = load(&dir)?;
    let catalog = muxrt::load_catalog(&dir.join("deploy.json"))?;
    let [plan] = catalog.plans.as_slice() else {
        bail!("expected a single eligible graph plan")
    };
    muxrt::with_stream_placement(&catalog, || {
        let mut executor = muxrt::Executor::load(&catalog, &plan.id, &dir)?;
        if stream {
            return stream_text(
                &mut executor,
                &plan.model,
                &cfg,
                &tokenizer,
                single.context(USAGE)?,
                io::stdout().lock(),
            );
        }
        let mut run = |request| generate(&mut executor, &plan.model, &cfg, &tokenizer, request);
        if let Some(request) = single {
            println!("{}", run(request)?);
            Ok(())
        } else {
            serve(io::stdin().lock(), io::stdout().lock(), run)
        }
    })?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{models::bpe::BPE, AddedToken};

    #[test]
    fn independent_lines_preserve_text_and_budgets() {
        let input = r#"{"prompt":"你好\n"}
{"prompt":"abc","max_new_tokens":3}
{"unknown":1}
"#;
        let mut out = Vec::new();
        let err = serve(input.as_bytes(), &mut out, |r| {
            Ok(format!("{}{}", r.prompt, r.max_new_tokens))
        })
        .unwrap_err();
        assert!(err.to_string().contains("line 3"));
        assert_eq!(
            String::from_utf8(out).unwrap(),
            r#"{"text":"你好\n16"}
{"text":"abc3"}
"#
        );
    }

    #[test]
    fn first_stop_ends_text_even_when_tokens_follow() -> Result<()> {
        let mut tokenizer = Tokenizer::new(BPE::default());
        tokenizer.add_tokens(&[AddedToken::from("a", false), AddedToken::from("b", false)]);
        let a = tokenizer.token_to_id("a").unwrap();
        let b = tokenizer.token_to_id("b").unwrap();
        assert_eq!(decode(&tokenizer, &[4, b], &[a, b, a])?, "a");
        assert_eq!(decode(&tokenizer, &[b], &[b, a])?, "");
        assert!(decode(&tokenizer, &[b], &[9999]).is_err());
        Ok(())
    }

    #[test]
    fn changed_assets_fail_before_loading_the_executor() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        fs::create_dir(dir.join("package"))?;
        fs::write(dir.join("package/muxrt_model.json"), b"{}")?;
        fs::write(
            dir.join("deploy.json"),
            r#"{"models":[{"path":"package","device":"gpu","prewarm":false}]}"#,
        )?;
        let mut tokenizer = Tokenizer::new(BPE::default());
        tokenizer.add_tokens(&[AddedToken::from("end", false)]);
        tokenizer.save(dir.join("tokenizer.json"), false).unwrap();
        let config = json!({"schema":"decoder-text-v1","eos_token_ids":[0],
            "manifest_sha256":format!("{:x}",Sha256::digest(b"{}")),
            "tokenizer_sha256":format!("{:x}",Sha256::digest(fs::read(dir.join("tokenizer.json"))?))});
        fs::write(dir.join("text.json"), config.to_string())?;
        load(dir)?;
        fs::write(dir.join("tokenizer.json"), b"{}")?;
        assert!(load(dir)
            .err()
            .unwrap()
            .to_string()
            .contains("different text tokenizer"));
        fs::write(dir.join("package/muxrt_model.json"), b"changed")?;
        assert!(load(dir)
            .err()
            .unwrap()
            .to_string()
            .contains("different decoder manifest"));
        Ok(())
    }
}
