# Package planning and resumable prefill

MuxRT filters local targets by the model's configured placement before calling their device binders. It builds the plan from a manifest without importing the model. The worker imports only the selected stage exports at activation. The public local catalog API also works in a distribution containing the planner, worker runtime and device plugins with no model descriptors. A two-queue regression records the actual binder invocations. [Placement regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/local_stage_placement.py) · [Minimal installation](minimal-install.json)

## One instance with two stage providers

The 0.8B package binds a prefill implementation and a recurrent verification implementation on one MTP decoder. The provider keeps the layer cursor, hidden state, rotary tensors and hybrid cache on the request. It checks for pending work or an expired budget every four layers and synchronizes the current stream before returning an intermediate turn. The final layer continues directly to token selection. Verification owns its own resident state. The provider is shipped with the package in AxonMill commit `b880240`.

Three requests were interleaved on the same decoder and each paused at layers 4, 8, 12, 16 and 20. All 50 tensors compared per request matched uninterrupted prefill bit for bit, including the final hidden state, shifted inputs and the hybrid attention caches. Normal generation, an explicit first-token stop and a one-token input/output limit reproduced their outputs. Dropping another partially executed request released its intermediate hidden tensor. Both installed package variants reproduced the first eight tokens of their frozen request through the public service. [Interleaved state and output](states.json) · [Installed revisions and worker receipts](installed.json)

## Four models sharing one GPU

The control uses the same prepared recurrent verifier with uninterrupted prefill. The bound release adds the prefill provider. Starts ran in bound, control, control, bound order with the same priorities, CPU affinity, fixed grants and 42 ms step budget. Each start had six coincident arrivals per role. The metric below measures from scheduled arrival to completion. At twelve requests per role and arm, nearest-rank P95 is the observed maximum.

| Role | Control P95 (ms) | Bound P95 (ms) |
| --- | ---: | ---: |
| Speech recognition | 75.37 | 50.81 |
| Generation | 396.46 | 390.97 |
| Embedding | 31.77 | 11.37 |
| Decision | 31.95 | 10.13 |

Both arms met the 120 ms speech target for every chunk. The first dispatch wait of the respective P95 speech requests was 28.40 and 4.75 ms. Generation produced 352.14 and 353.90 tokens per active second. Outputs agreed, including partial transcripts, decision, generation and embeddings. Two of the twelve candidate generation requests used two prefill turns. The others completed prefill in one turn. Arrival order also contributes to the observed difference, so this replay does not isolate the effect of yielding on each request. [Comparison and tail attribution](mixed-comparison.json) · [Four service starts](mixed.json.gz)

## Frozen language panels

The RTX 5060 Ti replay used batch one and the frozen prompts, token budgets and stop rules. The comparison checks each output and scans earlier receipted traces with the same request policy. Each rate is pooled over one complete panel. The 4B XPress and 8B DSpark graph providers are existing reference packages. All 388 requests matched. One of twelve rates reached its preceding high. Both 0.8B deployment variants remain opt-in. [Full report with historical references](suite-report.json) · [Traces and worker receipts](suite/)

| Panel | Requests | Decode tok/s | Delta vs best | Request tok/s | Delta vs best |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-long | 128 | 362.17 | -0.021 | 347.29 | +0.137 |
| 08b-short | 48 | 368.12 | -0.404 | 332.24 | -0.573 |
| 4b-long | 64 | 124.20 | -0.017 | 119.09 | -0.020 |
| 4b-short | 42 | 248.90 | -0.293 | 218.19 | -0.229 |
| 8b-long | 64 | 111.92 | -0.049 | 98.92 | -0.053 |
| 8b-short | 42 | 216.30 | -0.080 | 187.19 | -0.167 |

## Other execution paths

A diffusion checkpoint ran through the service and SDK as a single forward and as three denoising steps. Both returned the same latent. The opaque forward declared a two-coordinate memory profiling input. The stepped variant exposed its own stage and batch contract. A separate Intel NPU denoiser ran on the built-in queue and through a site-defined queue. The external deployment also ran through the offline SDK, returned the same latent and reported device activity. [GPU diffusion](diffusion.json) · [Physical NPU](npu.json)

## Reproduce

Use the short or long Qwen3.5 MTP grouped-query static-gain package as the source. The builder hard-links the existing weight artifacts and copies the model-side provider sources into a new directory on the same filesystem.

```sh
python3 -m replays.benchmarks.stage_composition.mtp_recurrent_package \
  "$SOURCE_PACKAGE" "$NEW_PACKAGE" "$AXONMILL/axonmill/runtime" --layers-per-check 4
python3 -m replays.benchmarks.stage_composition.whole_release_report \
  --runs replays/evidence/stage-composition/plugin-boundaries/resumable-prefill/suite \
  --prior-archive replays/evidence --require-highs
```

Use the evidence tree at this commit for the recorded comparison. The strict command exits with status 1 while any historical high is unmet.
