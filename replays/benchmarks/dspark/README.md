# DSpark on a local Qwen3 target

The MuxRT plugin binds to a package exposing its causal model as `speculative_target`. It uses the separately installed DeepSpec drafter, its selected hidden layers and learned confidence head. The target supplies SDPA forward, logits and a cache that supports prefix rollback. The tested profile is batch 1, greedy decoding, a linear draft block and a single device. Each scheduler step performs either prefill or one verification round. The implementation lives in [the optional decoder](../../../src/plugins/llm/decoding/dspark.py).

For a separately installed decoder, install the same Python module as `dspark` into the model worker environment, set `"source":"installed"` on the decoder entrypoint and keep its checkpoint in the verified package. The packaged profile copies the module into the release. Both routes use `dspark:bind`.

This comparison uses DeepSpec revision `005e03b81cec38b7da6399833d609ee89a2587f2`, Transformers 5.10.2, Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c` and the block-7 draft revision `3457dff1417cb84927f6098a5fcb7cee85c934b7`. Configure a worker environment containing the upstream source and its inference dependencies. The default MuxRT installation needs none of them. [Official evaluator](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/dspark/evaluator.py) · [Draft checkpoint](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7/tree/3457dff1417cb84927f6098a5fcb7cee85c934b7)

To reproduce the upstream environment in a fresh checkout, choose a CUDA-capable PyTorch environment compatible with the machine. The upstream requirements pin the full evaluation stack. On the RTX 5060 Ti the measured environment used PyTorch 2.8.0+cu128 and Triton 3.4.0 with the pinned Transformers version. Pin both model revisions when fetching their inference files.

```bash
git clone https://github.com/deepseek-ai/DeepSpec.git "$DEEPSPEC"
git -C "$DEEPSPEC" checkout --detach 005e03b81cec38b7da6399833d609ee89a2587f2
python -m pip install -r "$DEEPSPEC/requirements.txt"
export PYTHONPATH="$DEEPSPEC${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from deepspec.eval.dspark.evaluator import Qwen3DSparkEvaluator'
```

From the MuxRT root, select a fresh persistent package directory on the filesystem that holds both checkpoints. The benchmark package uses hard links and two selectable profiles, `ar` and `dspark`.

```bash
bench=replays/benchmarks/dspark/benchmark.py
python "$bench" panel --upstream "$DEEPSPEC" --target "$TARGET" --output panel.jsonl
python "$bench" stage --target "$TARGET" --draft "$DRAFT" --output "$PACKAGE"
python "$bench" record --arm ar --package "$PACKAGE" --target "$TARGET" --draft "$DRAFT" \
  --panel panel.jsonl --output ar.jsonl
python "$bench" record --arm official --target "$TARGET" --draft "$DRAFT" \
  --panel panel.jsonl --output official.jsonl
```

Run each arm independently on an otherwise idle device. Select `"profile":"dspark"` for the package in the MuxRT deployment, set `MUXRT_MODEL_PYTHON` to the worker interpreter, then start the service. Once its real warmup has completed, record the client path.

```bash
python "$bench" record --arm muxrt --socket "$SOCKET" --target "$TARGET" --draft "$DRAFT" \
  --panel panel.jsonl --output muxrt.jsonl
```

The panel uses the first eight GSM8K evaluation questions in the upstream repository, its own non-thinking chat encoding, a 64-token cap, a 0.3 confidence threshold and five measured repetitions after two warmups. The official arm invokes the upstream evaluator's generation method unchanged. The AR arm invokes the target's greedy Transformers generation. MuxRT executes the same weights and drafts with a direct greedy verifier. Feed the three JSONL outputs into RSI-evaluator's `speculative.py`. The official paper's nine-dataset acceptance suite uses a different scope and sampling configuration.

The precision diagnostic uses a separate staged package. Supply
`--vocab-precision "$AXON_RUNTIME/vocab_precision.py"` to `stage` and pass
that same `--package` to all three `record` commands. Each arm retains the
BF16 target body and uses FP32 output from the vocabulary GEMM. Keep
its traces and reference metrics separate from the unmodified upstream comparison.

## Qwen3-8B with the official FP8 target

The second target uses `Qwen/Qwen3-8B-FP8` at `220b46e3b2180893580a4454f21f22d3ebb187d3` with the BF16 `deepseek-ai/dspark_qwen3_8b_block7` draft at `03326e5043815da1f81b109078b2889737c26017`. The three measured arms use the same quantized checkpoint. DeepSpec's paper used the BF16 target. The optional worker for the FP8 experiment uses `kernels==0.12.3` and `accelerate==1.12.0` with the versions above. On SM120, Transformers dispatches to the official fine-grained FP8 Triton implementation. [FP8 target](https://huggingface.co/Qwen/Qwen3-8B-FP8/tree/220b46e3b2180893580a4454f21f22d3ebb187d3) · [Draft](https://huggingface.co/deepseek-ai/dspark_qwen3_8b_block7/tree/03326e5043815da1f81b109078b2889737c26017) · [CUDA kernel](https://huggingface.co/kernels-community/finegrained-fp8/tree/11ecd2182a4efedc61eaf8f91f599e62e77791e1/build/torch-cuda)

Download the pinned CUDA kernel once into the optional model worker's Hugging Face cache. Use the same `HF_HOME` for the AR, official and MuxRT workers.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("kernels-community/finegrained-fp8", revision="11ecd2182a4efedc61eaf8f91f599e62e77791e1", allow_patterns=["build/torch-cuda/*"])'
```

Use `--fp8-kernel-revision 11ecd2182a4efedc61eaf8f91f599e62e77791e1 --grant-mib 15360 --context 320` for each 8B package. For the independent AR and official arms, stage a plain package and pass it explicitly to both `record` commands. Stage the candidate separately with its selected AxonMill operators. The model worker can run offline once both checkpoints, the package and the pinned CUDA implementation are present.

## Decode-only timing

Add `--measure-decode` to each `record` command and stage the MuxRT package with the current decoder. Run all three arms on the same host. The MuxRT worker samples the host monotonic clock when the first generated token has reached the host. The official DSpark evaluator samples it on entry to its post-first-token draft initialization after synchronizing the device. Stock ordinary generation samples it immediately before preparing the second forward, after synchronizing the first. These one-time markers preserve the original generation algorithms. The end timestamp is the benchmark client's receipt of the full output, including MuxRT's final scheduling and IPC. A request ending on its first token contributes zero tokens and zero decode time. Aggregate all later tokens divided by their total measured seconds. End-to-end timings remain in each trace.

```bash
python replays/benchmarks/dspark/decode_report.py results \
  official=official.jsonl ar=ar.jsonl muxrt=muxrt.jsonl
```

Use `stage --verifier-graph` for a package backed by the separately installed AxonMill dense CUDA verifier. Its fixed-width causal pass calculates every candidate position, then commits only the confident prefix accepted by the target. Requests exceeding the graph capacity use eager verification. The graph and request-owned cache may be released independently. `--rounds-per-step` controls how many verification rounds the worker can perform within one scheduling budget; the default is one.

For a W4A16 target comparison, export a full-width MLP overlay with the companion AxonMill `evidence/dspark/pack.py` and use `stage --mlp-overlay PATH`. Use the same overlay package for independent `record --arm ar` and `record --arm official` runs. The benchmark keeps BF16 and matched W4 references separate.

## Packed FP8 target and a W4A16 draft

Use the Qwen3-8B-FP8 and matching DSpark block-7 revisions above. The following opt-in recipe keeps the target's FP8 codes and scales. The offline packer encodes every MLP and vocabulary row in the draft. Run it with the AxonMill checkout on the compiler's Python path, TorchAO 0.13.0, PyTorch 2.8.0 and CUDA. Allocate a new destination directory for each command.

```bash
PYTHONPATH="$AXONMILL" "$WORKER" "$AXONMILL/evidence/dspark/pack.py" \
  "$DRAFT" "$DRAFT_OVERLAY" --include-head
ops="$AXONMILL/axonmill/runtime"
python replays/benchmarks/dspark/benchmark.py stage \
  --target "$TARGET" --draft "$DRAFT" --output "$PACKAGE" \
  --model Qwen3-8B-FP8-DSpark-W4Draft --context 704 --grant-mib 15360 \
  --fp8-kernel-revision 11ecd2182a4efedc61eaf8f91f599e62e77791e1 \
  --fp8-shared-input "$ops/fp8_shared_input.py" --fp8-packed \
  --norm "$ops/norm.py" --norm-mode affine --selector "$ops/dspark_markov.py" \
  --draft-overlay "$DRAFT_OVERLAY" --overlay-runtime "$ops/torchao_weights.py" \
  --rounds-per-step 4 --chat-adapter "$AXONMILL/evidence/chat_request.py"
```

Select `dspark` for speculation or `ar` for ordinary decoding. Both profiles accept `chat` with the checkpoint template and `spec-generate` with pre-rendered token IDs. Weights, operator modules and the template adapter are included in the staged files. The worker needs the pinned CUDA kernel, DeepSpec, Transformers and the matching TorchAO/PyTorch libraries. For performance comparisons keep the independent official reference in a stock package and run the reference and the served package one at a time.

For a hybrid history and learned proposal policy, stage with
`--lookup-width 32 --lookup-ngram 5`. The index contains only the current
request's prompt and committed tokens. A matching suffix can bypass the
draft forward. The target verifies every proposed token. With a fixed target
graph, the lookup limit is also bounded by the captured block width.
The reply reports lookup rounds and the numbers of copied tokens proposed
and accepted. A zero lookup width selects learned proposals for all rounds.
Use `--threshold 0` on the upstream and served arms to measure the cost and
benefit of always verifying the entire learned block.

`--extension-width 15` enables a second policy. After the learned drafter
predicts a confident prefix, MuxRT queries the request's existing history
for its continuation. It appends matched tokens up to that total proposal
width. The tentative prefix never enters the index. A fixed verifier captures
one extra input for the current token and pads shorter proposals causally.
The reply counts accepted extension tokens separately from learned tokens.

To ship the resident target verifier inside a model package, pass
`--graph-runtime "$AXONMILL/axonmill/runtime"` when staging. This enables
the graph verifier and bundles the graph, KV transaction, and normalization
modules needed at inference. The worker can run the package with AxonMill
absent from its Python import path. The FP8 variant also requires
`--fp8-packed`, `--fp8-shared-input` and the pinned CUDA FP8 dependency above.
Supply `--fp8-verify-tile 64` to select the optional column-tiled kernel
for a block-128 FP8 verifier of up to 64 rows. The default dispatch
uses the pinned kernel's own tiling.

For tree verification, stage with `--threshold 0 --side-branches` and supply
the bundled graph runtime and the top-two Markov selector with `--selector`.
For a seven-position draft the default tree contains the anchor, seven primary
tokens, and one alternative at each depth. The target scores all 15 nodes
together. Each node can attend to the committed prefix and its own ancestors.
Only the selected path enters the request's KV cache. If the tree cannot fit
in the graph capacity, the worker uses linear verification for that request.

Use `--branch-lengths 4 2 1` to spend the same seven extra slots on longer
continuations from the first three forks. Extra draft tokens use the learned
Markov selector conditioned on their own preceding token. Compare the number
of target passes, end-to-end decode time, output agreement and task scores
when changing the tree. Kernel reduction order can change greedy choices.

`--proposal-horizon N` appends prediction positions beyond the trained block.
The original positions keep their training-time attention range. Extra draft
queries can read the entire block. Both linear and tree policies verify every
emission with the target. The draft configuration and checkpoint stay intact.
Longer horizons change proposal quality and arithmetic shapes. Benchmark them
on both short and long requests before selecting a package.

## Package-owned tree projection

A tree selector returned by the package's `build_draft_selector` can implement
`project_top_two(draft_hidden, previous_token)`. It returns vocabulary logits
for branch continuation and the same two rows of token IDs as `top_two`.
The package controls the draft head, quantization and selection kernels together.
Its returned buffers may be borrowed until the next projection on the same serial
worker. A selector providing only `top_two(logits, previous_token)` keeps the
existing projection path. Multi-token side branches also call the selector to
extend their chosen prefix.

A dense tree verifier may opt into `--compact-tree-columns` with
`--side-branches` and `--graph-runtime`. When a verified path visits a
sibling, the package moves its KV column across the compatible resident
layers in one CUDA launch. It prepares the operator during graph setup.
The original per-layer copies remain available for other cache layouts.

## Stage-bound FP8 target

For a qualified Qwen3 FP8 DSpark release with masked grouped queries, the following command builds a sibling benchmark release on the same filesystem. It hard-links the original weights and copies the changed Python modules. The model config must declare Qwen3 and FP8. The ordinary generation profile binds attention. The speculative profile can also bind a private draft cache and the existing projected tree if that release ships it.

```sh
python3 -m replays.benchmarks.dspark.stage_package "$QUALIFIED_PACKAGE" "$NEW_PACKAGE" \
  --attention "$AXONMILL/axonmill/runtime/masked_query_groups.py" --buffer-draft
```

The optional shared attention entrypoint is available in AxonMill revision `bd1a6f1`. Omitting `--attention` binds the source release's original grouped-query implementation. Omitting `--buffer-draft` keeps its original draft cache. A named deployment chooses the resulting `ar` or `dspark` profile and uses the source release's worker and resource limits.
