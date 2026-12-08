# Binding a packed proposal vocabulary

A single Qwen3.5-0.8B qualification release carries its original profiles and two additional CUDA profiles, `mtp-draft-int4-w2` and `mtp-draft-int4-w3`. The optional slots are the prefill forward and the MTP proposal projection. Binding the projection installs the same prepacked head in eager proposals and captured draft graphs before warmup. A separate release exercises the projection with the original whole prefill. Input checkpoint digests from both source manifests must agree. The target vocabulary head, checkpoint weights and target verifier remain the same across the comparison.

The builder accepts an existing packed head and its operator library from an AxonMill release. Both INT4 profiles reference one copy of these objects. Each profile keeps the original device and host grants. MuxRT validates stage contracts during selection and the worker confirms both installed providers at LOAD. Local and fallback package resolution filter an explicit profile before invoking device-specific binders. The regression uses an unselected device binder that records entry and fails. Both paths must select the requested profile without invoking it.

## Measurements

The RTX 5060 Ti served one service at a time. The four-model replays used the [previous workload](../prefill-turns/README.md), identical weights for the other three models, fixed grants, a 42 ms service slice and the 120 ms audio response target. Six requests per role ran in each start. The shared-release comparison used the order width-three INT4, INT8, width-two INT4, width-two INT4, INT8 and width-three INT4. P95 spans scheduled arrival through client delivery. Each arm contains 12 observations, so P95 equals its largest observed latency.

| Shared release | Active generation tok/s | Generation P95 ms | Embedding P95 ms | Decision P95 ms | Audio P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Width-two INT8 | 285.70 | 480.84 | 20.32 | 20.68 | 62.47 |
| Width-two INT4 | 325.69 | 426.25 | 16.53 | 16.11 | 61.60 |
| Width-three INT4 | 335.17 | 413.96 | 15.09 | 15.38 | 57.77 |

The median sum of worker steps per generation request was 416.01, 364.56 and 349.97 ms respectively. Dispatch time in excess of worker steps was 6.36, 6.22 and 5.64 ms. This interval includes worker commands, open, encoding, transport and service handling. Each component is reported as its own median. These comparisons isolate the width-two change in draft precision and the additional width-three change in proposal length. The 128 generated IDs on the coincident prompt matched across all three profiles.

The final executable with the profile-selection fix repeated one coincident start per profile at 285.77, 324.61 and 335.90 active tok/s. A further paced crossover advanced generation by 80 ms. It measured 284.61, 323.06 and 335.64 active tok/s across two starts per profile. Final audio responses took 54.51/55.66 ms with INT8, 65.88/61.81 ms with width-two INT4, and 53.97/55.84 ms with width-three INT4. All 36 paced audio boundaries met the 120 ms target. Short-task results depend on the arrival pattern.

## Sequence fidelity and solo performance

| Current profile | Exact against its own archived panel | Archived request tok/s | Current request tok/s |
| --- | ---: | ---: | ---: |
| Width-two INT8 | 48/48 | 282.59 | 286.08 |
| Width-two INT4 | 48/48 | 299.50 | 303.42 |
| Width-three INT4 | 48/48 | 312.70 | 316.68 |

All three rows used the original inputs, repeats and output budget with the indicated profile selected from the shared release. The reported clock runs through delivery of the response. The archived width-two INT4 and INT8 controls themselves agreed on 39/48 sequences.

| Compared to the archived width-two INT8 outputs | Confirmation exact | Request tok/s | Holdout exact | Request tok/s |
| --- | ---: | ---: | ---: | ---: |
| Original staged INT8 | 128/128 | 293.80 | 40/40 | 278.15 |
| Width-two INT4 | 128/128 | 318.78 | 25/40 | 288.88 |
| Width-three INT4 | 112/128 | 337.64 | 25/40 | 297.79 |

Confirmation repeated eight GSM8K prompts 16 times each. Holdout repeated eight mixed-topic prompts five times each. The width-three confirmation differences came from one distinct prompt. Each INT4 holdout differed on three distinct prompts. The summary preserves every first differing position and separately compares the same outputs with archived ordinary generation and SGLang. Token agreement measures reproducibility on these prompts. Task accuracy would require grading the responses against answers.

All four dedicated service arms matched on nine additional cases, including the 512-token eager path, the transition across graph capacity, multi-row ordinary generation and chat. The sampled target distribution matched exactly at eight positions, including token IDs, top-128 log probabilities, gold log probabilities and the residual probability mass. Every arm reported the same fixed grant.

## Reproduction

Run `python3 -m replays.benchmarks.stage_composition.qwen_draft_package PREFILL_RELEASE PACKED_DONOR OUTPUT --width 2 3`. The prefill source is the two-layer/eight-round variant from the [prefill protocol](../prefill-turns/README.md). The donor publishes the INT4 vocabulary tensor, Python projection loader and compiled CUDA operator for the same checkpoint. Pin one of the three profiles in the deployment. The `--whole-prefill` switch builds the independent projection test arm.

Use `replays.benchmarks.decoder_contention.mixed` with cooperative hints and the coincident or paced arrival pattern, passing the corresponding `--profile`. Run the panel harness at batch one with a 64-token budget. Use 16 warm-up requests on the 48-request original width/precision panels, eight for confirmation, and one for holdout. Width and precision comparisons below use the client whole-request clock. The archive retains the produced sequences, complete inputs, reference identity and per-request times. Cross-profile panel runs use `--record-token-differences`; checking a release against its own reference uses strict comparison or recomputation of all sequences.

The dedicated `replays.benchmarks.stage_composition.qwen_draft_fidelity` service replay covers the graph boundary at 256 input tokens, the 512-token eager path, short tails, a heterogeneous-length batch, templated chat, and teacher-forced top-128 logits. Recompute the [summary](summary.json) from the [raw trials](trials.json.gz) with `python3 -m replays.benchmarks.stage_composition.qwen_draft_report replays/evidence/stage-composition/mixed/draft-vocabulary/trials.json.gz`.
