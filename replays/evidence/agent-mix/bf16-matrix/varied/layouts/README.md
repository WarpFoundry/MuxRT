# Stable BF16 decode arithmetic across memory budgets

On one RTX 5060 Ti, changing only the selected resident layout used
to switch the 2–4 request decode arithmetic in the wide grouped-query
worker. A successful calibration requires exact output equality, including
tokens forced after EOS. The [previous 10,000 MiB run](../budget/README.md)
and [earlier full cache run](../README.md) had identical visible answers
but 11 of 64 generated sequences diverged after EOS in each order.

## Calibration regression

The first four requests from that schedule, with 48 forced tokens each,
reproduce the problem. Use a clean cache, a fresh directory for each
release, and four sessions. Allow enough memory for every tier.

```sh
E=replays/evidence/agent-mix/bf16-matrix/varied/layouts
"$CLI" import "$MODEL" "$OUT" --max-sessions 4
"$CLI" tune "$OUT/deploy.json" "$E/tune.json"
```

With the previous worker, tune stopped with
`calibration output changed across runs or layouts`. The updated
[report](after-timing.json) contains the base, gate-cache-18,
gate-cache-36 and projection-cache-36 samples. This means the output
check passed on one warmup and five repeats for each of the four
layouts. Use the recorded timings only to identify a completed run.

## Whole service

With the updated worker and the same adaptive build as the parent
directory, run the following for both budgets. These runs compare
layouts within MuxRT. They do not establish a speedup against vLLM.

```sh
for budget in 10000 15000; do
  python replays/benchmarks/native_stock/client_burst.py "$MODEL" "$budget.json" \
    --binary "$CLI" --stream --vary-width --seed 93624173 --budget-mib "$budget"
done
```

Check the archived results with the following command from the repo root.

```sh
python - <<'PY'
import gzip, json
from pathlib import Path
root = Path("replays/evidence/agent-mix/bf16-matrix/varied/layouts")
a, b = [json.load(gzip.open(root / f"{name}.json.gz")) for name in ("base", "full")]
assert all(a[k] == b[k] for k in ("gpu", "files", "worker", "plugin", "schedule", "seed"))
assert a["layout"] is None and b["layout"] == "projection-cache-36"
def rows(run):
    return [row["tokens"] for burst in run["trials"] for row in burst]
assert len(rows(a)) == 64 and all(len(row) == 64 for row in rows(a))
assert rows(a) == rows(b)
PY
```

| Budget MiB | Layout | NVML sampled peak MiB | Input tok/s through last first token | Subsequent tok/s | Exact answers |
|---:|---|---:|---:|---:|---:|
| 10000 | Base | 8688 | 6039.99 | 127.60 | 60/64 |
| 15000 | projection-cache-36 | 13968 | 6045.34 | 156.42 | 60/64 |

Both runs emitted the same 4096 IDs, including the forced suffixes.
The previous base recorded 127.74 and 127.78 subsequent tokens/s. The
new base shows no measured throughput improvement. The benefit here is
that calibration can compare the memory and time costs of the layouts
without changing the output on these inputs. This does not cover other
checkpoints or establish general accuracy parity.
