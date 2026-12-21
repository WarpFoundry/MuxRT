# Resume and advance a direct session in one command

RTX 5060 Ti, Qwen3-0.6B BF16. Reuse the [paired build](../paired-stream/)
with AxonMill 86ac8aa and capacity 640. Both arms used the same updated
sm_120 worker, weights, manifests and 16-turn policy. A used the aa3a9847
host and B used the host in this change. The control ignores the new
worker capability. Only the direct host command path varies.

Run `replays.benchmarks.graph_baseline.run` with engine muxrt, published_stream
enabled, turns 16, inherited CPU placement, and panel seed 2901. Use order
ABBA then BAAB, ONNX for the first two runs of each order and Torch for
the last two. Each run has six warmups followed by 24 measured requests.
Compare each measured ID sequence to the first native run of the paired
vLLM report. All 192 matched. Sampled peak was 1634 MiB in both arms.
No external engine was rerun. The panel uses fixed generation lengths.

| Input | First token A/B (ms) | Next 15 tokens A/B (ms) |
| ---: | ---: | ---: |
| 16 | 4.566 / 4.572 | 56.159 / 55.729 |
| 128 | 7.259 / 7.290 | 56.746 / 56.379 |
| 512 | 18.591 / 18.635 | 60.416 / 60.054 |

The change applies after the first token. Small timing differences can
include clock variation. Recompute pooled medians from this directory.

```sh
python3 - <<'PY'
import gzip, json, statistics
runs = json.load(gzip.open("runs.json.gz"))
ref = json.load(gzip.open("../paired-stream/vllm-perf.json.gz"))["runs"][0]
assert len(runs) == 8 and len(ref["samples"]) == 24
for run in runs:
    assert [s["ids"] for s in run["samples"]] == [s["ids"] for s in ref["samples"]]
for n in (16, 128, 512):
    for key in ("first_ms", "remaining_ms"):
        print(n, key, [round(statistics.median(s[key] for r in runs if r["arm"] == arm
                       for s in r["samples"] if s["length"] == n), 3) for arm in "AB"])
PY
```
