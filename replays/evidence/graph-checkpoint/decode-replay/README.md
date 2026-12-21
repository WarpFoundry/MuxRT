# Single-session CUDA graph replay experiment

Keep ordinary launches. On the RTX 5060 Ti, replay reduced median decode
throughput at all lengths in both orders. The experiment covered fixed
scratch-only runs of three or more projections and normalizations. Attention,
KV updates, sampling and the CPU execution plan still ran every step.
This result does not evaluate whole-turn capture or concurrent decode.

Use local experiment 95682ba3 and AxonMill f263599 with the
[deployed BF16 setup](../deployed-stream/). Compare the same worker
with MUXRT_GRAPH_REPLAY set to 0 (A, control) and 1 (B, muxrt).
Use graph_baseline.run with the seed from deployed-stream/vllm-perf.json.gz,
six warmups and 24 measured prompts per process. The reference digest
identifies the prompt panel. The expected IDs come from the native
histories in that report. Neither reference engine was rerun.

| Input tokens | [ABBA](abba.json.gz) first token | ABBA decode | [BAAB](baab.json.gz) first token | BAAB decode |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 1.015 | 0.981 | 0.998 | 0.977 |
| 128 | 0.999 | 0.977 | 1.027 | 0.979 |
| 512 | 0.999 | 0.979 | 1.002 | 0.981 |

Ratios are B throughput divided by A throughput. Each order pairs one
ONNX and one Torch export run per arm. All 192 measured responses matched
the stored 16-token trajectories. Sampled GPU peaks were 1634 MiB throughout.
A separate CUPTI probe on four ONNX requests recorded 28 graph instantiations
and 1680 launches across 60 decode steps. This confirms reuse without
establishing which costs dominated latency.

Recompute each table row from the raw samples in this directory.

```sh
python3 - <<'PY'
import gzip, json, statistics
for name in ('abba', 'baab'):
    with gzip.open(name + '.json.gz') as f:
        runs = json.load(f)['runs']
    for n in (16, 128, 512):
        def latency(key, enabled):
            return statistics.median(s[key] for r in runs if r['replay'] == enabled
                                     for s in r['samples'] if s['length'] == n)
        print(name, n, *(round(latency(k, False) / latency(k, True), 3)
                         for k in ('first_ms', 'remaining_ms')))
PY
```
