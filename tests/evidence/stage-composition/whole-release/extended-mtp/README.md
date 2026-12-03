# Long MTP turns on dedicated and shared CUDA execution

One RTX 5060 Ti ran the same width-three Qwen3.5-0.8B target and draft through the public MuxRT service. The two package declarations differed only in their maximum verification rounds and elapsed time per turn. All 29 other package files shared inodes. Both runs used the same 5,258 MiB GPU and 4,096 MiB host reservation. The dedicated panel used batch one, four untimed warmups per start, the same eight worker CPUs, cooperative yield hints and an output cap of 256 tokens. All 512 responses matched the frozen token sequences.

| Max rounds / time | Decode tok/s | Whole-request tok/s | Slices per 128 requests | Verifier rounds | P95 replacement response after cancellation |
|---|---:|---:|---:|---:|---:|
| 24 / 192 ms | 341.52 | 327.27 | 370 | 7,356 | 47.28 ms |
| 48 / 384 ms | 342.34 | 328.37 | 220 | 7,356 | 47.52 ms |

Rates pool two service starts per arm. The candidate ran first and last. Both candidate starts exceeded the preceding long-panel highs of 341.93 decode and 328.15 request tok/s. The separate cancellation replay used 16 foreground arrivals per arm. The candidate increased terminal cancellation P95 from 9.16 to 9.46 ms. [Timing and verification counts](summary.json) · [Profile identities](profiles.json)

A second crossover loaded generation, Whisper, BGE and decision workers together. Six coincident arrivals per role per start requested 128 generated tokens and used a 120 ms audio response target. The shared scheduler granted a 42 ms step budget in both arms. All four reservations, frozen output tokens, embedding coordinates and decisions matched. Each group had 12 observations per role, so nearest-rank P95 is the slowest observation.

| Package | Active generation tok/s | Generation P95 | ASR P95 | Embedding P95 | Decision P95 | Missed audio deadlines |
|---|---:|---:|---:|---:|---:|---:|
| 24 rounds | 325.50 | 425.24 ms | 76.28 ms | 33.33 ms | 33.63 ms | 0 |
| 48 rounds | 325.38 | 424.92 ms | 75.09 ms | 33.28 ms | 29.28 ms | 0 |

The longer cap improves throughput on the dedicated long panel. Under a shared scheduler budget the two arms delivered similar generation rates. The package can retain an unbroken device implementation while the service bounds the work granted to a competing request. [Mixed timings](mixed.json) · [Arrivals, outputs, grants and steps](mixed-trials.json.gz)

Use the [long-panel replay instructions](../long-turns/README.md) with the limits in [the candidate manifest](muxrt_model.json). Recalculate the dedicated-panel comparison from the repository root.

```bash
root=tests/evidence/stage-composition/whole-release
p="$root/extended-mtp"
python3 -m tests.benchmarks.stage_composition.turn_comparison "$root/short-turns/suite/08b-long.jsonl.gz" \
  "$p/cancellations.json.gz" --control "$p"/*-control.jsonl.gz --candidate "$p"/*-candidate.jsonl.gz
```
