# Single-stream restoration of long BF16 projections

The [wider opening experiment](../shared-openings/README.md) reduced
repeated work, but some requests waited longer for the first output.
Here both workers keep the original 128-token opening threshold.
Larger initial prompts still execute in pairs. The new CUDA backend
compares full restoration with smaller output-row panels for 513–4096
input rows. It uses the L2 size reported on the current device.

## Selection and correctness

On this RTX 5060 Ti the 32 MiB L2 gives a 2048-row panel for the
16384 × 2048 gate/up projection. Each panel occupies 8 MiB before
multiplication. The 2048 × 8192 projection does not qualify for
the long path. A separate stream for restoring future panels gave
inconsistent results across matrix sizes in development probes.
The shipped candidate reuses the worker stream and existing scratch.

The initial comparison keeps the output from full cuBLAS, even if a
candidate fails. On this device the [CUDA fixture](../../../../benchmarks/native_stock/bf16_panel.cu)
verified the strided outputs with exception tiles and guard regions.
A separate check changed the final element of a middle strip on the
last token and verified the mismatch flag and full reference recovery.
See the [implementation and build instructions](../../../../../extensions/dense-cuda/README.md#prefill-with-restored-row-panels).

## Service comparison

We used the SmolLM2-1.7B-Instruct checkpoint and the same 128 labeled
prompts as the earlier opening experiment. Both installations used
bf16_single_copy and bf16_prefill_cache, with 24 attention views.
Both engines used the same model and tokenizer files, unpruned BF16,
full reductions, BF16 KV, greedy generation, four 1024-token slots
and no prefix reuse or speculation. The 4864 MiB budget limits native
planning only. Both process groups were sampled every 20 ms. Samples
can miss brief peaks.

The order was b466e695, 50b641ab, vLLM 0.35.0, vLLM, 50b641ab and
b466e695. Each service started fresh, warmed up on one short burst and
streamed 64 outputs on every measured request. First encounters with
the longer shapes include validation and tuning. Input covers the
client interval through delivery of the last first token in a burst.
It can include early decode work. Decode counts only later deliveries.
Mean time to first token averages the wait of all 128 requests.

| Run | Input tok/s | Decode tok/s | Mean first token ms | Peak MiB |
|---|---:|---:|---:|---:|
| Original first | 11572.54 | 475.16 | 109.52 | 4558 |
| New first | 11792.95 | 475.75 | 107.57 | 4558 |
| vLLM first | 12758.65 | 406.46 | 112.80 | 4618 |
| vLLM second | 12642.13 | 406.18 | 112.89 | 4618 |
| New second | 11760.32 | 475.40 | 107.80 | 4558 |
| Original second | 11561.43 | 474.67 | 109.60 | 4558 |

The internal input gains were 1.90% and 1.72%. Paired 95% intervals
were 1.31–2.63% and 1.15–2.44%. Both decode intervals include zero.
These intervals resample bursts within each run, without capturing
variation between process starts. The 291-token prompts gained most
(10451 to 11068 and 10455 to 11033 input tokens/s).
All four native runs reproduced the same 8192 output IDs.

Input throughput still missed vLLM by 7.57% and 6.98%. Decode gains
were 17.05% and 17.04%. All services solved the same 17 short and 7
inventory questions. Twelve first tokens differed between engines in
each order. This sample cannot establish general accuracy parity.

## Replay

Use the [client environment](../isolated/README.md#replay), the local
checkpoint as SM and the two pinned storage options described in the
[plugin guide](../../../../../extensions/dense-cuda/README.md#single-copy-bf16-projection-storage).
Keep the default opening limit. For each fresh process run
terminal_answers.py with the same model, profile, seed and budget
below, specifying --binary only for native workers. The final checker
returns 1 for the input regression.

```bash
T=replays/benchmarks/native_stock
dir=replays/evidence/agent-mix/bf16-matrix/long-panels
dense=extensions/dense-cuda
sm="$SM"
export PYTHONPATH="$T:${PYTHONPATH:-}"
python - "$dir" "$sm" "$dense/plain/plugin.json" <<'PY'
from pathlib import Path
import sys
from check_client_burst import read, verify, check_budget, identity, schedule_digest, measure_stream, intervals
from terminal_answers import questions
root,model,profile=map(Path,sys.argv[1:])
_,cases=questions(model,profile,61592714)
expected=dict(identity(model),seed=61592714,schedule=schedule_digest(cases))
controls={}
reference=None
for name in ("previous","ab-muxrt","ba-muxrt","second-control"):
    run=read(root,name)
    verify(run,expected,"muxrt","bf16")
    assert check_budget(run,4864)
    rows=run.pop("trials")
    rates,costs,tokens,early=measure_stream(cases,rows)
    assert reference is None or reference==tokens
    reference=tokens
    assert run["layout"]=="prefill-attention-24" and not early
    assert controls.setdefault(name.endswith("muxrt"),run)==run
    print(name,[round(r,2) for r in rates],sum(row["ns"][0] for batch in rows for row in batch)/128e6)
    for j in [0,8,9,10]:
        idx=range(8) if j==0 else range(j,32,3)
        print(j,round(sum(len(x) for i in idx for x,_ in cases[i])*1e9/sum(costs[i][0] for i in idx),2))
    if name in ("previous","ba-muxrt"):
        first=costs
    else:
        print(intervals(first,costs) if name=="ab-muxrt" else intervals(costs,first))
assert controls[False]["worker"]!=controls[True]["worker"]
assert controls[False]["plugin"]==controls[True]["plugin"]
PY
python "$T/check_terminal_answers.py" "$dir" "$sm" "$dense/plain/plugin.json" \
    --seed 61592714 --budget-mib 4864 --by-size
```
