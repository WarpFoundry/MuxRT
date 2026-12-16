# Optional attention projection views for prefill

The [storage measurements](../storage-activity/README.md) showed that
unpacking BF16 projections during prefill costs time while packed reads
help decode. On RTX 5060 Ti the dense CUDA plugin at cfeeed81 can retain
a budgeted prefix of QKV and output matrices alongside packed weights.
The same code handles grouped query and multi-head attention.

## Internal comparison

Both installations pinned bf16_single_copy=true on the same worker.
Only the new installation enabled bf16_prefill_cache. Every service
started fresh. The [isolated schedule](../isolated/README.md) used
seed 93624173, four sessions, greedy sampling, BF16 weights and KV,
full reductions, no pruning, speculation or prefix reuse. Each order
used the same eight bursts after warmup. Input covers the client
interval through the final delivery on one-token requests. Decode
counts deliveries after all rows started on 64-token requests.

| Model | Budget MiB | Layers cached | Sampled peak MiB old / new |
|---|---:|---:|---:|
| SmolLM2-1.7B-Instruct | 4600 | 19 of 24 | 3790 / 4398 |
| Qwen3-0.6B | 2100 | 14 of 28 | 1742 / 1902 |

| Model and order | Input old / new tok/s | Decode old / new tok/s |
|---|---:|---:|
| SmolLM2 forward | 7100.78 / 7496.01 | 512.70 / 512.55 |
| SmolLM2 reverse | 7127.61 / 7457.77 | 512.69 / 513.41 |
| Qwen3 forward | 20486.08 / 21103.94 | 1146.31 / 1128.62 |
| Qwen3 reverse | 19925.51 / 20984.89 | 1128.10 / 1142.73 |

All 2048 generated IDs per model agreed across the four runs.
Paired 95% bootstrap intervals for input gains were 4.44–6.53%
and 3.31–5.89% on SmolLM2, −0.29–7.37% and 2.10–9.16% on Qwen3.
All decode and full-stream intervals included zero. These intervals
sample bursts within a run and omit between-run variability.
The plugin setting remains opt-in.

## External comparison

Separate processes ran vLLM, MuxRT, MuxRT, vLLM. Both engines used
the same local BF16 checkpoint and generation settings per model.
Only the MuxRT planner enforces the budget. Both processes were sampled
every 20 ms and transient peaks may be missed. The results cover the
32 short tasks only. Independent accuracy qualification remains open.

| Model and order | Input M/V tok/s | Decode M/V tok/s | Correct M/V | Different before EOS |
|---|---:|---:|---:|---:|
| SmolLM2 forward | 7485.76 / 8665.71 | 517.46 / 436.78 | 21 / 21 | 1 |
| SmolLM2 reverse | 7399.62 / 7754.10 | 516.20 / 435.29 | 21 / 21 | 1 |
| Qwen3 forward | 21356.82 / 15741.95 | 1128.69 / 1047.16 | 17 / 17 | 0 |
| Qwen3 reverse | 21219.16 / 13259.53 | 1120.76 / 1047.59 | 17 / 17 | 0 |

Both orders improve both rates for Qwen3 against vLLM 0.35.0.
The two engines still differed after EOS in 13 and 12 rows.
SmolLM2 fails input in both orders despite faster decode. Its add/1
output differed by one token. Both engines missed that task.
Sampled peaks M/V were 4398/4552 MiB for SmolLM2 and 1902/2022 MiB
for Qwen3. The external differences include the entire runtime.
Only the internal controls isolate the effect of the optional views.

## Replay

Use the [client environment](../isolated/README.md#replay) with SM and
Q06 set to the local checkpoint directories without trailing slashes.
For new runs use the [pinned descriptor settings](../../../../../extensions/dense-cuda/README.md#single-copy-bf16-projection-storage)
with the shared client. Run the commands below to check archived data.
The last command exits 1 for the SmolLM2 input regression.

```bash
T=replays/benchmarks/native_stock
P=extensions/dense-cuda
D=replays/evidence/agent-mix/bf16-matrix/prefill-views
export PYTHONPATH="$T:${PYTHONPATH:-}"
python - "$SM" "$Q06" "$D" "$P" <<'PY'
from check_client_burst import (read, verify, check_budget, measure_stream, intervals,
    burst_panel, sequence_groups, schedule_digest, identity)
from pathlib import Path
import sys
sm, q, root, plugins = map(Path, sys.argv[1:])
for model, plugin, budget, depth in [(sm, "plain", 4600, 19), (q, "qk-norm", 2100, 14)]:
    panel = burst_panel(sequence_groups(model, plugins/plugin/"plugin.json", 93624173)[0], 4)
    costs, reference = {}, None
    for name in ("old", "new", "reverse-new", "reverse-old"):
        data = read(root/"order"/model.name, name)
        verify(data, dict(identity(model), seed=93624173, schedule=schedule_digest(panel)), "muxrt", "bf16")
        assert check_budget(data, budget)
        assert data["layout"] == (f"prefill-attention-{depth}" if name.endswith("new") else None)
        rates, costs[name], ids, _ = measure_stream(panel, data["trials"], 4, data["single"])
        assert reference is None or reference == (data["worker"], ids)
        reference = data["worker"], ids
        print(model.name, name, rates)
    for prefix in ("", "reverse-"):
        print(intervals(costs[prefix+"old"], costs[prefix+"new"]))
PY
python "$T/check_client_burst.py" "$D/stock/${Q06##*/}" "$Q06" bf16 --isolate-first \
    --width 4 --sequence-profile "$P/qk-norm/plugin.json" --seed 93624173 --budget-mib 2100
python "$T/check_client_burst.py" "$D/stock/${SM##*/}" "$SM" bf16 --isolate-first \
    --width 4 --sequence-profile "$P/plain/plugin.json" --seed 93624173 --budget-mib 4600
```
