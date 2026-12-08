# Qwen2.5-Omni Thinker stage replay

The optional package runs the public BF16 Thinker on CUDA through the MuxRT service. Audio and vision encoding stages feed the same causal text worker. Each request owns its input embeddings, position state and KV cache. The comparison calls Transformers greedy generation on the same resident checkpoint, using the same chat template, EOS and 32-token ceiling. Timings describe three examples on an already loaded worker. They do not qualify sustained throughput or speech synthesis.

Run from the repository root on a CUDA device with enough memory for the declared fixed grant. Supply the local checkpoint, an executable Python with PyTorch, Transformers, torchvision, Pillow and audio feature extraction dependencies, a release build of MuxRT, the JFK regression WAV and an output path. The replay uses hard links on the checkpoint filesystem to assemble the release.

```sh
python3 -m replays.benchmarks.stage_composition.omni.replay \
  "$CHECKPOINT" "$WORKER_PYTHON" "$MUXRT_BINARY" "$JFK_WAV" "$RESULT"
```

The recorded RTX 5060 Ti run used PyTorch 2.8.0+cu128, torchvision 0.23 and Transformers 5.5.4. Image-only, audio-only and combined inputs matched the reference token for token. An additional image and audio request overlapped on one instance and each reproduced its own output. The checkpoint manifest identifies the individual source files used in the release. [Replay](../../../evidence/stage-composition/omni/replay.json) · [Checkpoint](../../../evidence/stage-composition/omni/checkpoint.json)

## Warm paired service measurements

Two independent starts of the b73878d controller used the same checkpoint, worker, fixed grant and three stage bindings. The first matched call of each implementation and modality warmed the model. Four measured pairs per input per start alternated which implementation ran first. Both paths returned the archived token sequences and the overlapping image and audio requests matched their isolated outputs. The table reports medians over eight observations per input and implementation. The reference invokes Transformers greedy generation through the same resident MuxRT worker. These three inputs cover the Thinker text output path.

| Input | Output tokens | Staged service / reference, ms | Staged client / reference, ms |
|---|---:|---:|---:|
| image | 10 | 203.18 / 201.14 | 204.64 / 202.34 |
| audio | 18 | 420.94 / 413.72 | 423.48 / 416.16 |
| both | 11 | 313.95 / 312.24 | 316.57 / 315.64 |

Reproduce by adding `--paired-repeats 4` to the replay command above and running two independent service starts. [Paired service and client medians](../../../evidence/stage-composition/omni/warm-summary.json) · [Ordered calls, fixed grants and outputs](../../../evidence/stage-composition/omni/warm-pairs.json.gz)

## Package-owned text scheduling

The package optionally binds `thinker.greedy-four` to its text turn. The shared decoder-slice helper advances up to four consecutive greedy text steps within the service budget and checks the live yield hint between tokens. Vision, audio and prefill each retain their own dispatch. Four fresh starts ran grouped, single, single and grouped with a 42 ms service budget and cooperative yields. Each arm contributed eight warmed client timings per input and execution path. All 96 timed calls returned the frozen outputs. Each start also verified two overlapping image and audio sessions.

| Input | Staged client ms, single / grouped | Reference client ms in the same starts | Decode dispatches, single / grouped |
|---|---:|---:|---|
| image | 204.44 / 202.23 | 202.95 / 202.87 | [9, 9] / [5, 5] |
| audio | 423.55 / 418.91 | 418.72 / 417.51 | [17, 17] / [9, 9] |
| both | 317.03 / 313.14 | 314.89 / 314.87 | [10, 10] / [5, 5] |

Counts come from the first matched staged request in each start. The reference always uses the same resident Transformers generate path. Reproduce with `MUXRT_COOPERATIVE_YIELD=1`, `--paired-repeats 4 --step-slice-ms 42` and `--group-text` for the grouped arm. [Paired results](../../../evidence/stage-composition/omni/bounded-text-summary.json) · [Traces, bindings, grants and token counts](../../../evidence/stage-composition/omni/bounded-text-turns.json.gz)

## Text-only coordinates after multimodal prefill

The optional `--text-attention` package binds a separate causal attention implementation only for single-token text decode. At that point the temporal, vertical and horizontal rotary coordinates coincide. The package selects one axis and uses the installed Transformers Qwen2 attention with the original projection weights and dynamic cache. Audio, vision, prefill and the resident greedy reference retain the original model. Run the optional worker on `check_text_attention.py` to compare four hidden states and 16 cache tensors exactly after a prefill with distinct media coordinates.

Four service starts ran provider/eager/eager/provider with `--group-text --paired-repeats 4 --step-slice-ms 42` and cooperative yields. All 96 timed responses reproduced the historical IDs and text. Each start also matched two overlapping sessions. The table shows median client times for eight calls per path and input. The provider improved the image and audio cases in this crossover. The combined input favored the original implementation, which remains the default.

| Input | Eager / text-attention stage, ms | Resident greedy in eager / provider starts, ms |
|---|---:|---:|
| Image | 202.22 / 201.66 | 202.65 / 203.11 |
| Audio | 416.58 / 415.49 | 415.53 / 415.37 |
| Image and audio | 312.12 / 313.24 | 313.36 / 313.97 |

[Worker plans, medians and startup times](../../../evidence/stage-composition/omni/text-attention/summary.json) · [Ordered service trials](../../../evidence/stage-composition/omni/text-attention/trials.json.gz) · [CUDA graph comparison](../../../evidence/stage-composition/omni/feed-forward-graphs/README.md)
