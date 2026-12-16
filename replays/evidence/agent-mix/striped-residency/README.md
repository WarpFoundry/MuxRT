# Two resident Qwen3-4B workers on RTX 5060 Ti

The uncalibrated resolver assigned BF16 gate-cache-18 (9864 MiB) throughout.
NVFP4 moved from fp4-qkv (4627 MiB) to fp4-qkv-striped (5310 MiB).
Each plan also requested 16 MiB of work space. This comparison requires
enough free memory for the new pair but insufficient room for fp4-qkv-gate.
The footprint depends on other GPU users and the runtime reserve.

Each service warmed up one pair per model then alternated eight BF16 and
eight NVFP4 pairs, each request generating 64 tokens. All 1024 tokens per
precision matched across all four runs. The separate mixed.json.gz smoke
test compares alternating requests with isolated full layouts.

| Precision | Order | Input tokens/s through both first tokens, change | Decode tokens/s old → new | Decode change | Output tokens/s change |
|---|---|---:|---:|---:|---:|
| BF16 | old first | −0.27% | 100.41 → 100.21 | −0.19% | −0.20% |
| BF16 | new first | +0.21% | 100.31 → 100.33 | +0.02% | +0.03% |
| NVFP4 | old first | −0.30% | 241.60 → 246.45 | +2.01% | +1.88% |
| NVFP4 | new first | +0.02% | 240.15 → 247.29 | +2.97% | +2.81% |

Decode counts tokens after both requests have started streaming.
Paired 95% bootstrap intervals for NVFP4 decode were [1.47, 2.56]%
and [2.40, 3.49]% across prompts. Run-to-run drift remains possible.
This tests alternating batches within MuxRT only. It gives no estimate
of simultaneous model execution, task accuracy or gains over vLLM.

Use the previous worker at 0405b30f and the worker from this change
with the same CLI and CUDA 13 SM120f build. The checker pins the archived
worker hashes and verifies local model and GPU identity.

```sh
T=replays/benchmarks/native_stock
python "$T/striped_residency.py" "$OLD" "$NEW" "$BF" "$FP" "$OUT"
python tests/plugins/native_auto_layout.py "$NEW" "$BF" "$FP"
python "$T/check_striped_residency.py" replays/evidence/agent-mix/striped-residency "$BF" "$FP"
```
