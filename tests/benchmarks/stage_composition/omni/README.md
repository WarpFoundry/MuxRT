# Qwen2.5-Omni Thinker stage replay

The optional package runs the public BF16 Thinker on CUDA through the MuxRT service. Audio and vision encoding stages feed the same causal text worker. Each request owns its input embeddings, position state and KV cache. The comparison calls Transformers greedy generation on the same resident checkpoint, using the same chat template, EOS and 32-token ceiling. Timings describe three examples on an already loaded worker. They do not qualify sustained throughput or speech synthesis.

Run from the repository root on a CUDA device with enough memory for the declared fixed grant. Supply the local checkpoint, an executable Python with PyTorch, Transformers, torchvision, Pillow and audio feature extraction dependencies, a release build of MuxRT, the JFK regression WAV and an output path. The replay uses hard links on the checkpoint filesystem to assemble the release.

```sh
python3 -m tests.benchmarks.stage_composition.omni.replay \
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
