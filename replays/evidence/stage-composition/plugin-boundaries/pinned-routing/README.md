# Explicit plan routing and cooperative prefill

The controller at `00f963d` indexes the plan IDs it validates. The service uses the dispatcher's lookup for release availability. Eligibility, fixed grants and worker activation still run on the chosen plan. The starting revision was `01929e5`. The final binary digest begins with `a2289db1`. The initial screen used a build with the same routing change and formatting differences, identified by `130010e4`. Both sets of measurements are retained.

## Pinned requests across a large catalog

The live model sat at the last index. Each fresh service warmed up 12 times and processed 200 requests of three steps each on CPUs 0–7. Control and indexed binaries ran in ABBA order for each catalog size. Values are the medians of individual starts. The first-step interval includes socket ingress, admission, dispatch and the worker call. The request interval ends at the client.

| Catalog plans | Control first step, μs | Indexed first step, μs | Control request, μs | Indexed request, μs |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 19.75 / 19.02 | 18.84 / 18.59 | 65.6 / 64.1 | 64.6 / 62.6 |
| 128 | 22.42 / 20.42 | 21.25 / 19.13 | 72.8 / 65.3 | 72.0 / 64.7 |
| 1,024 | 32.92 / 35.80 | 19.26 / 20.38 | 79.1 / 86.4 | 65.6 / 69.5 |

The clearest effect was on explicit ID lookups with many unrelated plans. Catalog edits by a standalone dispatcher user still resolve the current ID. A regression reordered and renamed plans and verified that the wrong task was rejected. The Rust workspace passed 174 tests. The scheduler-free SDK configuration passed 20. [Samples and binary digests](routes.json.gz) · [Per-start medians](route-medians.json) · [Routing regression](../../../../../src/platform/crates/dispatch/tests/admission.rs)

## Four tasks sharing one GPU

A preceding replay showed peers waiting for the generation worker to return from its first prefill layer. In an isolated 93-token diagnostic, the first linear-attention layer took 855 μs at the median. Cache creation took 18 μs and rotary setup 105 μs. Each component ended in a CUDA synchronization in this diagnostic. [Component measurements](setup-components.json)

A release-local provider offered a handoff immediately after setup. The state test forced this handoff and verified cancellation and three interleaved sessions against 50 reference tensors each. The new boundary was never requested during its four ordinary service starts. The qualified controller's four starts with the original and setup providers met all speech deadlines and reproduced the reference generation, ASR, embedding and decision results under the same grants. All five per-start performance records remained out of reach. The earlier controller and intermediate build are included in the nine-start archive. [Timed runs and bindings](mixed.json.gz) · [Tail attribution and frozen records](mixed-summary.json) · [State comparison](setup-states.json) · [Package change](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/pinned-routing/setup-release.diff.gz)

### CUDA graph compatibility

A second experiment captured the first layer for one **declared** exact length, 93 tokens. A reversed prompt of that length shared the graph. A 92-token prompt used the ordinary layer. Capturing the whole layer under PyTorch's native allocator reduced the first cooperative turn for the original prompt from 1,032 / 1,028 μs to 483 / 484 μs. All four interleaved states matched the independent reference, including two distinct equal-length prompts. This was an isolated worker test.

MuxRT fixed CUDA deployments use the async allocator. The experimental full-layer provider failed to load there. A standalone replay using that allocator also failed in FLA's Triton L2-normalization launch during capture. Preallocating the result and cache did not fix it. The guarded release checks the active allocator during binding and returns the specific incompatibility before capture. A live decision worker on the same GPU returned the same output and kept the same PID and grant across the rejected load. [Failed captures](failed-captures.json) · [Full capture patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/pinned-routing/graph-release.diff.gz) · [Guarded patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/pinned-routing/guarded-release.diff.gz) · [Isolation receipt](guarded-start.json) · [Full graph state comparison](graph-peers.json.gz)

A smaller provider leaves the recurrent operation eager and captures the feed-forward portion of the first layer. It passed on the actual fixed CUDA backend. The independent state test reproduced 50 tensors per session and the final outputs for four sessions. With the async allocator, two short-turn medians fell from 1,133 / 1,112 μs to 1,092 / 1,044 μs for the 93-token prompt. On the four-model service, the two speech P95s were 35.96 / 36.25 ms versus 38.75 / 37.89 ms for the original provider. Embedding P95 rose to 16.64 / 16.13 ms from 13.46 / 13.33 ms. Each start contained six arrivals per role. The original provider remains the default. [Release patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/pinned-routing/suffix-release.diff.gz) · [State comparison](suffix-states.json.gz) · [Turn samples](turn-samples.json.gz) · [Service runs](graph-mixed.json.gz) · [All five metrics](graph-qualification.json)

## Workload qualification

- The frozen 0.8B, 4B and 8B short and long language panels reproduced all 388 token sequences. Two of twelve throughput metrics reached their historical best, 4B long whole-request throughput and 8B long decode. Their margins were 0.012 and 0.001 tok/s. Each final trace confirms the running worker, controller digest, stage bindings and fixed grant. The strict all-highs gate failed. The initial 0.8B long screen is archived separately. [Rates against prior records](language-report.json) · [Comparison including the screen](language-including-screen.json) · [Final traces and receipts](language) · [Screen](screen-language)
- The CUDA image denoiser matched its direct reference for 38 sequential and two overlapping samples per start across four starts. The Omni Thinker matched text outputs for image, audio and combined inputs, including interleaved image and audio sessions. [Image diffusion](diffusion.json.gz) · [Omni](omni.json.gz)
- The Intel NPU completed three denoising steps through both its built-in queue and an externally named queue. Both confirmed a 145 MiB host-memory grant. The offline SDK also ran the externally named queue. The hardware busy counter advanced in all three calls. [Physical NPU receipts](npu.json)

## Reproduction

Run the following from the repository root. Use the optional worker that matches the release and build the release binary and SDK example first. The package patches can be inspected with `gzip -dc` and applied to independent copies of the original interactive prefill release. The guarded and feed-forward variants are alternative patches against that same source release. The full graph and the smaller graph use the same prompt length for these comparisons.

```sh
python3 replays/benchmarks/scheduler_ticks/benchmark.py --muxrt target/release/muxrt \
  --pin-plan --plans 1024 --steps 3 --warmups 12 --requests 200 --output route.json
"$worker" -m replays.benchmarks.stage_composition.prefill_first_turn "$package" \
  replays/evidence/mtp-decode/qwen35-08b/panel.jsonl.gz first-turn.json
"$worker" -m replays.benchmarks.stage_composition.composed_prefill_states "$package" \
  replays/evidence/speculative-decode/qwen35-08b/short/resident_width3.jsonl.gz \
  states.json --urgent-layer-handoff
```

Use `PYTORCH_ALLOC_CONF=backend:cudaMallocAsync` and `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` for the fixed-backend turn comparison. The four-model replay uses six coincident arrivals per role, a 42 ms slice, a 120 ms speech target, 384 MiB outside the speech pool and worker CPUs 0–7. [Four-task harness](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/mixed.py) · [Language protocol](../fixed-domain-admission/README.md#reproduction)
