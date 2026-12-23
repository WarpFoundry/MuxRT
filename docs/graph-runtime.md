# MuxRT decoder runtime for Linux x86_64

[Local checkpoint](#run-a-local-checkpoint) · [Offline preparation](#run-a-verified-hybrid-checkpoint) · [Generate text](#generate-text) · [Multiple decoders](#serve-two-decoder-bundles-on-one-gpu)

## Supported models

The `decoder-runtime` archive runs BF16 autoregressive text generation on Linux x86_64 (Ubuntu 24.04) with one NVIDIA CUDA GPU. The checkpoints below were tested on an RTX 5060 Ti with 16 GiB of VRAM. Model weights are downloaded separately.

| Checkpoint | Local SafeTensors via `muxrt chat` | AxonMill hybrid checkpoint | Validation scope |
|---|---|---|---|
| Qwen/Qwen3.5-0.8B | Yes | Yes | Text only. Both offline graph frontends tested. |
| Qwen/Qwen3.5-2B | Yes | Yes | Text only. Additional verification after packaging. Exported and direct outputs matched. |
| Qwen/Qwen3.5-4B | Yes | Yes | Text only. Grouped recurrent heads, split prefill and session reuse tested. |
| Qwen/Qwen3-0.6B | Yes | Unverified | Chat and multi-model lifecycle tests. |
| Qwen/Qwen3-4B | Yes | Unverified | Greedy generation tested. Token log probabilities unavailable on the tested plan. |
| HuggingFaceTB/SmolLM2-135M-Instruct | Yes | Unverified | Chat smoke test. |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | Yes | Unverified | Chat smoke test. |
| meta-llama/Llama-3.2-1B-Instruct | Yes | Unverified | Paged generation and dual sessions up to 1024 tokens. |
| meta-llama/Llama-3.2-3B-Instruct | Yes | Unverified | Paged generation and dual sessions up to 1024 tokens. |

Use the original BF16 checkpoint directory with `bin/muxrt chat MODEL PROMPT`. For the three verified hybrid entries, AxonMill can also prepare a checkpoint offline from Torch Export and ONNX. The runtime reads the prepared checkpoint. The separate `decoder-builder` archive is for offline graph imports.

Coverage applies only to the listed sizes and variants. Other checkpoints, quantized weights, GGUF, image and audio inputs, diffusion, ASR and multi-GPU execution are outside this release. Only Qwen3.5-0.8B passed the paired local Hyperflare checks. Separate direct tests of Qwen3.5-2B and 4B fell short of the targets. Results depend on the GPU, driver and execution plan.

The [native continuation test](../replays/evidence/graph-checkpoint/native-resume/) covers all nine direct imports with workers rebuilt at `8c313524`. See the [request format](model-packages.md#native-autoregressive-runner) for pausing and resuming generation.

## Run a local checkpoint

The decoder-runtime archive includes native text plugins and a GPU probe. Keep bin and plugins together. A supported model directory needs its original config.json, tokenizer.json and SafeTensors weights including the index for sharded checkpoints.

```sh
bin/muxrt chat ~/models/Qwen3.5-0.8B "What is the capital of France?" 16
bin/muxrt chat ~/models/Qwen3-0.6B "中国的首都是哪里？" 16
```

The hybrid text profile targets dense tied embeddings where the recurrent value head count is a positive multiple of the recurrent key head count. It uses BF16 KV and FP32 recurrent state. The default context is 2048 tokens. A first run may cache a copy of the weights. Use MUXRT_CACHE to choose a private cache directory. CUDA 13 cuBLAS is optional. Use the same library environment for import and execution.

On compute capability 12.0, the standard multi-architecture worker can use blocked prefill for eligible windows when cuBLAS 13 supports full reduction. Other devices and installations without that library use an ordered scan. Reimport older hybrid deployments after upgrading the worker. The updated package reserves additional state for partially processed windows.

## Run a verified hybrid checkpoint

On the build machine use AxonMill’s [hybrid-bundle command](https://github.com/WarpFoundry/AxonMill/blob/main/docs/hybrid.md). The compiler checks the Torch Export and ONNX plans and every tensor before producing one checkpoint directory. Copy its config.json, tokenizer.json and model.safetensors together. The decoder-runtime archive includes the gated-blocks worker.

```sh
bin/muxrt chat /path/to/checkpoint "What is the capital of France?" 16
```

## Run a prepared graph

Use a single NVIDIA CUDA GPU with a compatible driver. Keep bin/muxrt-cuda-probe beside bin/muxrt. A complete decoder directory contains bin, package, deploy.json, tokenizer.json and text.json. Copy the whole directory to the target.

## Build a runnable decoder directory

Use a private build machine. The decoder-runtime archive contains the host and device probe. The decoder-builder archive contains the native graph worker, ABI header and version markers. Use matching versions and verify their checksums. Obtain the optimizer and offline importers separately from AxonMill.

From the AxonMill root, set VERSION and DIST to the MuxRT version and directory with both archives and checksums. Use absolute paths for OPTIMIZER and CHECKPOINT.

```sh
builders/tools/build-decoder-bundle.sh "$VERSION" "$DIST" "$OPTIMIZER" "$CHECKPOINT" "$PWD/decoder"
```

For a pair of trusted exports of one checkpoint, append `--from-graphs model.onnx model.pt2`. The offline tools verify the sources and prepare a native package. To import a single graph manually, extract both archives into a new prefix and run AxonMill's `builders/tools/install.sh "$PREFIX"` before invoking `"$PREFIX/bin/axonmill-graph" --muxrt "$PREFIX/bin/muxrt" model.onnx new-directory`. Only the offline optimizer invokes this importer. MuxRT never starts it.

## Matrix recurrence in a decoder session

The graph worker accepts a `gated_delta` node with a key width K in
1..128. Inputs are five dynamic token-major BF16 matrices in the following order.
prepared query, key, value, multiplicative decay and update gain.
The two gates have one column per value head. Adjacent groups of value
heads can share one query/key head. The producer owns normalization,
scaling and gate activation. The output has the value shape.

For each head the initial FP32 matrix S is zero. Each row computes
`A = decay * S`, `S = A + outer(key, gain * (value - key @ A))`
and the BF16 result `query @ S`. Full execution and replay start from
zero. Incremental execution reads the prior committed matrix and writes
a separate session buffer. The same transaction publishes matrix,
filter history, attention pages and token feedback.

Each matrix writer has two fixed slots per session. For total value
width C and maximum block length B each slot reserves
`align256(4 * (K + B) * C)` bytes. The K rows of state use value-major
storage. The suffix carries this block's readouts. Only the matrix
feeds the next step. Slots stay separate from temporary graph outputs
and the page allocator. State recovery uses replay.

## Causal filter state

A `causal_filter` node reads a token-major BF16 activation [T,C] and an
immutable BF16 tap matrix [K,C]. Each channel uses taps from oldest to
newest. Negative input positions contribute zero. The worker accumulates
in FP32 and stores BF16. The output retains the input shape.

In append mode the producer owns the history. A window must cover K
rows including the current position, even when a prompt spans multiple
pages. The native inspector checks each reader independently. A shared
unrestricted attention reader requires the full history. Session pages,
eviction and replay use the existing graph state protocol. This does
not implement a recurrent matrix update.

## Check continuations during offline plan selection

With AxonMill 73f61dd or later, use independent prompts to check that a
candidate preserves greedy output through a session resume. Run this on
the build machine from the AxonMill root. Choose a session budget in MiB
that fits your device and use new output directories.

```sh
cat > checks.json <<'JSON'
[{"text":"A compass points","check_steps":8},{"text":"用一句话介绍月球。","check_steps":4},"Three plus two equals"]
JSON
builders/tools/build-decoder-bundle.sh "$VERSION" "$DIST" "$OPTIMIZER" "$CHECKPOINT" \
  "$PWD/decoder" --auto-tune 512 --check-texts "$PWD/checks.json" --save-trials "$PWD/trials"
```

Here 512 is the session budget. The requested lengths include the first
token. Each must fit the exported context together with its prompt. A
plain string checks only the first prediction. The builder compares the
candidate with the original on both imports outside the timed requests.
Use separate labeled questions to evaluate accuracy against other engines.

Keep the trial records on the build machine. Only the decoder directory
is required for serving. Its `sources.json` records the ordered prompt and
length digest in `tuning.check_cases_sha256`.

## Generate text

```sh
decoder/bin/muxrt generate decoder "The capital of France is" 12
```

This produces a greedy continuation of the raw prompt. No chat template
is added. The tokenizer's own special-token processing is enabled and
padding and truncation are disabled. The optional final argument sets
the generation budget, default 16. Generation stops at the first configured EOS and
the displayed text excludes it. Raw greedy requests can pass an array
of vocabulary IDs in `stop_ids`. The final response includes the matched
ID even with `more_generation`. Prompt tokens never trigger a stop.
Omitting the array or passing `[]` retains fixed-budget execution.
Checking stops requires reading each generated ID on the host. During
multi-turn CUDA replay the worker can prepare the next graph while the
previous ID is pending. It checks that ID before launching the graph and
before returning a command result. A stop discards the prepared turn
without running it on the GPU. The prompt
and requested generation must fit the exported capacity.

For interactive output on a recent decoder-runtime, run

```sh
decoder/bin/muxrt generate --stream decoder "The capital of France is" 12
```

The CLI flushes decoded text as it becomes available. One session retains
the KV state, and each continuation returns one new ID. A split UTF-8
character may span several IDs. EOS ends the stream without printing the
stop token. This mode makes an extra host round trip per continuation.
Use the exit status to detect an interrupted or failed stream, since
partial output can already be visible. Use ordinary generation for one
complete response or for tokenizers that rewrite previously decoded text.

For independent prompts in one process, keep stdin open and send one JSON
object per line. Each response is flushed before reading the next request.
The tokenizer and executor stay loaded. Each prompt starts a fresh context
and uses the same EOS and budget rules as one-shot generation.

```sh
bin/muxrt generate --reuse decoder <<'END'
{"prompt":"The capital of France is","max_new_tokens":12}
{"prompt":"The capital of Japan is"}
END
```

Each output line is a JSON object with a single `text` field. EOF ends the
process. An invalid request ends it with an error. Requests run sequentially.

## Share a decoder between the direct SDK and service

With AxonMill 6856004 or later, a fixed decoder build can combine
`--stream-turns 16 --max-sessions 3 --batch-size 2`. Direct execution
uses the configured turn limit when a single request runs without tracing.
The shared service continues to schedule individual requests and batch
compatible steps. See the [paired SDK and service replay](../replays/evidence/graph-checkpoint/forward-capture/#one-deployment-through-the-rust-sdk-and-shared-service).

Rust callers can drive a single request with
`Executor::complete_with_input(request, callback)`. The callback receives
the model's partial JSON value and returns a sequenced `InputChunk`.
For example, start a greedy decoder with `max_new_tokens=1` and
`more_generation=true`, then ask for another 17 IDs.

```rust
let result = executor.complete_with_input(request, |partial| {
    println!("{}", partial["token_ids"]);
    Ok(muxrt::InputChunk {
        sequence: 0,
        end: true,
        data: serde_json::json!({"max_new_tokens": 17}),
    })
})?;
```

The executor must be idle. On callback error the SDK cancels the active
request before returning. Discard the executor if cancellation fails.
Use `start`, `step` and `append_input` for manually interleaved sessions.

## Serve two decoder bundles on one GPU

Create a deployment next to your two prepared directories. Give each
package its own public name even if both manifests declare `graph`.

```sh
cat > routes.json <<'JSON'
{"models":[
  {"path":"smol/package","device":"gpu","served_as":"small"},
  {"path":"qwen/package","device":"gpu","served_as":"large"}
]}
JSON
smol/bin/muxrt serve routes.json "$PWD/routes.sock"
```

Use the matching tokenizer for each route. The service accepts token IDs
for the `forward` task. The `generate` command still takes one bundle.

From the MuxRT source root, run this separate regression with absolute
paths to two bundles that produce different greedy outputs. It starts a
temporary service, cancels each route in turn and checks the surviving
session and a fresh request against isolated runs.

```sh
cargo run --locked -p muxrt --features native-text --example verify_routes -- "$SMOL/bin/muxrt" "$SMOL" "$QWEN"
```
