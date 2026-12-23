# Stage providers across model and device boundaries

## Ownership

| Owner | Decision |
| --- | --- |
| Host device registry | Opens a site provider by the entry file selected during inventory and verifies its ID and ABI. Explicit site binding can complete without loading unrelated device providers. |
| Machine controller | Admits a model under its fixed grant. Uses the release, selected stage providers and effective worker environment when deciding whether it can reuse a memory measurement. |
| Instance | Imports the release factory and selected exports into one namespace. Attaches adapters, checks the binding receipt, and warms the runner before serving requests. |
| Model package | Owns stage order, weights, graph capture and tensor lifetimes. The chain and tree verifiers can bind the same greedy-token provider to their own output heads. |

The token selection provider lives in AxonMill commit `4a56077`. The qualification packs use a dense, bias-free BF16 CUDA output head. The 8B target also uses FP8 projections elsewhere. The package binds the head once and allocates scores, intermediate reductions and result indices for each graph width before capture. Inference reuses the captured operators. The slot adds no worker command. An ordinary autoregressive profile in the same release can use its original loader. [Qualification builder](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/graph_head_package.py) · [Ordinary-profile controls](ordinary-target.json.gz)

The release tested equal maximum scores across vocabulary blocks, infinities, NaNs, and reuse of two independently captured widths. A prototype that supplied capture-local logits to Triton failed under the fixed async allocator. The deployed provider allocates the referenced buffers before capture. The 4B worker also emitted PyTorch's uncaptured-free diagnostic at teardown in the control and candidate. [4B two-session replay and 8B capacity decision](sessions.json)

## Frozen generation requests

The primary run used the local RTX 5060 Ti, batch one, four warmups per service start and worker CPU affinity 0–7. Each rate aggregates tokens and elapsed time across a complete panel. The request rate includes the first token. The comparison checks every input and output token against the frozen reference and finds the best archived value for each rate separately. The screening directory preserves the other completed timed runs from this experiment. Primary trials use the final worker and controller. [Primary report](suite-report.json) · [Other timed runs](screening-rates.json)

| Model and panel | Matched requests | Decode tok/s | Delta vs best | Request tok/s | Delta vs best |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B short | 48 | 368.00 | -0.522 | 332.02 | -0.792 |
| 0.8B long | 128 | 361.82 | -0.337 | 346.81 | -0.270 |
| 4B short | 42 | 248.96 | +0.014 | 218.36 | -0.060 |
| 4B long | 64 | 124.12 | -0.071 | 119.01 | -0.077 |
| 8B short | 42 | 216.38 | +0.049 | 187.36 | +0.056 |
| 8B long | 64 | 111.91 | -0.021 | 98.92 | -0.030 |

3 of 12 rate measurements reached the best prior value for that workload. Each row represents one service start. These timings do not establish a general speedup. The 4B two-session test restored both verified sequences. The 8B two-session configuration requested 15,616 MiB on CUDA and was refused before load with a 135 MiB shortfall. Both 8B single-session panels ran under a 15,360 MiB GPU grant.

## Other workloads

Generation, ASR, embedding and decision shared the same GPU in four service starts. Each arm ran twelve requests per role. All 24 audio chunks met the 120 ms deadline. Audio P95 was 64.47 ms for the control and 74.18 ms for the staged 0.8B package. Generation produced 347.54 and 351.84 tokens per active second respectively. The mixed replay exercises the shared scheduler and does not use the new 4B/8B prediction slot. [Per-role comparison](mixed-comparison.json) · [Four raw replays](mixed.json.gz)

The image diffusion replay compared 160 service samples across four starts with direct inference, including eight overlapping samples. The Omni Thinker checked image, audio and combined inputs against its reference on the same checkpoint and interleaved an image and an audio request. These runs check independent stage choices and output agreement. [Image diffusion](images.json.gz) · [Omni Thinker](omni.json.gz)

The built-in and site-defined NPU queues ran the same three denoising steps on the physical Intel NPU and reported the same latents under a 145 MiB fixed grant. The site test supplied a local model deployment and an inventory executable. Both the service and the offline SDK used the reported queue and returned the same output. An integration regression also resolved a mixed local and indexed deployment against its site inventory. This run used a non-root container with temporary device access. The installed-code memory fixture measured again after a timestamp-valid Python bytecode file was removed, even though the model release and helper source were unchanged. [NPU receipts](npu.json) · [Installed-code profile receipts](installed-code-profile.json)

## Reproduction

Apply the fixture to the matching staged short or long release on the same filesystem. Weights are hard-linked and changed provider sources are copied into the new release. Select the deployment through the usual local service. The new package paths and deployments are opt-in.

```sh
python3 -m replays.benchmarks.stage_composition.graph_head_package \
  "$STAGED_RELEASE" "$NEW_RELEASE" "$AXONMILL"

python3 -m replays.benchmarks.stage_composition.whole_release_report \
  --runs replays/evidence/stage-composition/plugin-boundaries/graph-prediction/suite \
  --prior-archive replays/evidence --require-highs
```

Use the evidence archive at this commit to reproduce the historical comparison. A negative delta returns exit status 1.
