# Intermediate BF16 gate caches on a single RTX 5060 Ti

The [previous base run](../layouts/README.md) left 1,108 MiB unallocated
in a 10,000 MiB deployment. The 18-layer cache needed 1,296 MiB. With the
same checkpoint, four sessions, full reductions, adaptive CUDA build,
and no timing record, the host now fits 15 gate layers. The worker
advertises 1,080 MiB for that depth and 1,152 MiB for the next one.
The host applies the same pool budget to either layout.

| Run | Layout | Sampled peak MiB | Input tok/s through last first token | Subsequent tok/s |
|---|---|---:|---:|---:|
| Earlier release | Base | 8688 | 6039.99 | 127.60 |
| First | gate-cache-15 | 9776 | 6055.80 | 132.24 |
| Second | gate-cache-15 | 9776 | 6049.49 | 132.26 |

Both runs emitted all 4096 reference IDs and scored 60/64. The observed
3.6% subsequent throughput difference costs 1088 MiB of additional sampled
memory. This is a comparison with a prior MuxRT run, with a shared ceiling
and different actual memory use. It does not establish a gain over vLLM,
a constant-memory improvement or a change in prefill kernel speed.

To reproduce, use the [varied panel](../README.md) and the
[budget client](../budget/README.md). Run only the MuxRT streaming
command twice in a clean cache with the updated release and a 10000 MiB
limit. To verify the archived runs from the repository root, use the
vLLM test environment with MODEL pointing to the same BF16 checkpoint.

```sh
PYTHONPATH=replays/benchmarks/native_stock python - "$MODEL" <<'PY'
from check_client_burst import (Path, check_budget, four_panel, identity,
    measure_stream, read, schedule_digest, varied_bursts, verify)
import sys
model = Path(sys.argv[1])
root = Path("replays/evidence/agent-mix/bf16-matrix/varied")
panel, _ = varied_bursts(four_panel(model, 93624173))
expected = dict(identity(model), seed=93624173, schedule=schedule_digest(panel))
for name in ("layouts/base", "intermediate/first", "intermediate/second"):
    row = read(root, name)
    verify(row, expected, "muxrt", "bf16")
    assert check_budget(row, 10000)
    rates, _, ids, _ = measure_stream(panel, row["trials"], None)
    if name == "layouts/base":
        assert row["layout"] is None
        reference = ids
    else:
        assert row["layout"] == "gate-cache-15" and ids == reference
    print(name, rates[:2])
PY
```

## Calibration and sharing

Using the [four-request fixture](../layouts/tune.json) at the same
10,000 MiB limit, [tune](tuning.json) measured only the base and depth
15. The resolver selected depth 15 at 9,972 MiB and the base at 9,971.
Raising the limit to 15,000 MiB retained the measured 15-layer tier.

With two sessions per model, the joint test kept Qwen3-0.6B's 636 MiB
row cache and selected eight Qwen3-4B gate layers at 11,679 MiB. Reducing
the limit by one MiB retained seven gate layers. Reversing declaration
order at 11,678 MiB produced the same allocation. Each deployment
alternated two-request decode
batches between the models and verified the generated IDs.

```sh
python tests/plugins/native_layout_budget.py "$CLI" "$MODEL" "$SMALL"
```
