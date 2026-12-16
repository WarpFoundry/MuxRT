# Full-reduction BF16 choices across CUDA projection shapes

On RTX 5060 Ti, the [single-copy prefill views](../prefill-views/README.md)
leave the MLP matrices packed between requests. The CUDA backend can now
time restoration plus a strided CUTLASS product alongside both cuBLAS
paths. All three accumulate over the original K dimension. Selection uses
real layer launches after an exact first-layer comparison against the
full cuBLAS result for this shape. The reference result serves that
first invocation. Cached attention views above 256 tokens can also
participate in the existing direct GEMM comparison.

## CUDA tests

The panel fixture ran both with and without MUXRT_SHORT_BF16. It
checked 2–512 input tokens on 16384 × 2048 and 2048 × 8192 projections,
including exception tiles and output guards. The direct tile fixture
checked nine matrix shapes at 32–512 tokens with three seeds each.
The stream selection fixture checks both two-way and three-way tuning,
including discarded partial samples. See the
[build notes](../../../../../extensions/dense-cuda/README.md#prefill-with-restored-row-panels).

## Controls

The shared client ran four simultaneous requests over eight bursts after
warmup, with a separate one-token response and a 64-token stream per
prompt. Input includes queueing through final first delivery. Decode
excludes outputs that arrived before every stream started. The two
checkpoints use the [same settings and workloads](../prefill-views/README.md)
as before. Total prompt sizes per burst were 263 and 184 respectively.
The internal runs used the same descriptor, checkpoint files, BF16 KV,
full BF16 reduction policy, greedy sampling, no prefix reuse, pruning
or speculation. Both workers received the same allocation per model.

The client ran cfeeed81, 836f7106, 836f7106, cfeeed81.
Every measured sequence matched exactly across all four runs per
model (2048 generated IDs per run). The CUDA fixture independently
matched the full-reduction reference for 12987 direct products.
These checks cannot guarantee identical outputs on unseen inputs.

| Model and order | Input old / new tok/s | Decode old / new tok/s | MuxRT peak MiB |
|---|---:|---:|---:|
| SmolLM2 forward | 7488.14 / 8762.92 | 513.35 / 511.19 | 4398 |
| SmolLM2 reverse | 7482.99 / 8837.28 | 511.78 / 512.10 | 4398 |
| Qwen3 forward | 21574.38 / 21316.34 | 1144.65 / 1144.04 | 1902 |
| Qwen3 reverse | 20746.59 / 22819.39 | 1130.20 / 1169.27 | 1902 |

Paired 95% bootstrap intervals for SmolLM2 input gains are
15.81–18.07% and 16.72–19.37%. Both decode intervals include zero.
Qwen3 input and decode changes varied in sign by order. Its 184-token
bursts use the original direct cuBLAS path for retained views.
The intervals sample prompts within one run and exclude between-run
variation. No consistent speedup over the prior Qwen3 worker is evident.

## Independent vLLM comparison

The same client started vLLM 0.35.0, MuxRT, MuxRT and vLLM separately.
SmolLM2 used 19 attention views at a 4600 MiB planning budget. Qwen3
used 14 at 2100 MiB. Only MuxRT enforces the configured planning limit.
Sampling every 20 ms can miss transient device allocations. Each engine
used the same model and tokenizer hashes per test, four 1024-token
slots and matched generation settings. The identical sets of short
prompt lengths across bursts allow reuse of calibrated decisions.
The measurements exclude cold startup and initial warmup.

| Model and order | Input M/V tok/s | Decode M/V tok/s | Correct M/V | Different before EOS |
|---|---:|---:|---:|---:|
| SmolLM2 forward | 8893.75 / 8723.76 | 513.57 / 435.84 | 21 / 21 | 1 |
| SmolLM2 reverse | 8904.92 / 8572.54 | 511.57 / 436.50 | 21 / 21 | 1 |
| Qwen3 forward | 21102.74 / 15318.38 | 1148.71 / 1051.94 | 17 / 17 | 0 |
| Qwen3 reverse | 21576.35 / 17893.32 | 1143.89 / 1050.77 | 17 / 17 | 0 |

SmolLM2 input gains were 1.95% and 3.88%, with paired 95% intervals
of −2.75 to 6.89% and −1.42 to 9.48%. This passes the point estimate
test but leaves sustained input gains unproven. Mean streamed time
to first token also remained higher on MuxRT (29.46 vs 26.68 ms and
29.85 vs 27.87 ms). Decode gains were 17.84% and 17.20%. One token
differed on add/1, missed by both. Qwen3 input gains were 37.76%
and 20.58%, with decode gains of 9.20% and 8.86%. Both orders had
14 continuations with differences only after EOS. Both models retained
all vLLM successes in this panel. Sampled peaks M/V were 4398/4552 MiB
for SmolLM2 and 1902/2022 MiB for Qwen3.

## Replay

Use the [client environment](../isolated/README.md#replay) with SM and
Q06 set to the checkpoint directories without trailing slashes. The CLI
must use a CUTLASS build with the pinned single-copy and prefill cache
settings described in the [plugin guide](../../../../../extensions/dense-cuda/README.md#single-copy-bf16-projection-storage).
For the internal comparison build once per revision and reimport on each
run. To verify the archived files use the following commands.

```bash
T=replays/benchmarks/native_stock
D=replays/evidence/agent-mix/bf16-matrix/panel-tuning
P=extensions/dense-cuda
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
        assert data["layout"] == f"prefill-attention-{depth}"
        rates, costs[name], ids, _ = measure_stream(panel, data["trials"], 4, data["single"])
        assert reference is None or reference == (data["plugin"], ids)
        reference = data["plugin"], ids
        print(model.name, name, rates)
    for prefix in ("", "reverse-"):
        print(intervals(costs[prefix+"old"], costs[prefix+"new"]))
PY
python "$T/check_client_burst.py" "$D/stock/${Q06##*/}" "$Q06" bf16 --isolate-first \
    --width 4 --sequence-profile "$P/qk-norm/plugin.json" --seed 93624173 --budget-mib 2100
python "$T/check_client_burst.py" "$D/stock/${SM##*/}" "$SM" bf16 --isolate-first \
    --width 4 --sequence-profile "$P/plain/plugin.json" --seed 93624173 --budget-mib 4600
```

## Mixed lengths on SmolLM2

After building 836f7106, we generated a second panel using seed 61592714.
Each service streamed 64 tokens on 32 short questions and 96 inventory
questions after warmup. Each size below covers eight four-request bursts.
Here input ends when the last first token arrives on the long stream.
Some vLLM responses delivered subsequent tokens inside that interval.
This differs from the isolated one-token requests above.

| Input tokens per burst | Input M/V forward | Input M/V reverse | Decode M/V forward | Decode M/V reverse |
|---:|---:|---:|---:|---:|
| 263 | 8787 / 9087 | 8747 / 8351 | 513 / 438 | 512 / 436 |
| 1164 | 10341 / 12651 | 10361 / 12417 | 489 / 419 | 487 / 418 |
| 2124 | 11801 / 12905 | 11806 / 12949 | 460 / 396 | 461 / 397 |
| 3084 | 12064 / 13108 | 12059 / 13058 | 441 / 379 | 439 / 379 |

The previous worker ran first, followed by MuxRT, vLLM, vLLM and MuxRT.
Both MuxRT runs reproduced every one of the previous 8192 output IDs.
All five runs solved the same 17 short and 7 inventory questions.
Twelve first tokens differed between engines in each order. The low
absolute scores limit conclusions about general model quality.

Both orders failed the input gate (−9.91% and −9.10%) while decode was
faster (+16.58% and +16.50%). MuxRT sampled 4398 MiB. Both vLLM
runs sampled 4618 MiB, exceeding the 4600 MiB comparison ceiling.
These rates are diagnostic only. The following command exits 1 for
both input and memory failures.

```bash
python "$T/check_terminal_answers.py" "$D/mixed" "$SM" "$P/plain/plugin.json" \
    --seed 61592714 --budget-mib 4600 --by-size
```
