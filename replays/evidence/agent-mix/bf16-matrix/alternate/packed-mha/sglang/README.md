# BF16 packed attention compared with SGLang 1.0.0

On one RTX 5060 Ti, we used the host at 11249256 and dense worker at
7bc366b5 with SmolLM2-1.7B-Instruct. The [previous comparison](../../paired-release/README.md)
missed the 10% input threshold in one order. We reran all services.
The [base-layout experiment](../README.md) isolates the worker change.
The difference between external comparisons also includes run-to-run
variation and should not be attributed to the attention kernel alone.

Both engines used the same unmodified BF16 checkpoint, BF16 KV,
full reductions, four 1024-token slots, greedy generation, no prefix
reuse, no pruning and no speculation. SGLang reported FlashInfer
attention and 16-token pages. The common budget was 5328 MiB.
MuxRT used pair placement. Calibration used the first four requests
from seed 94724631. Of five candidates the shortest total was 501225 us.
The resolver chose prefill-measured-256-1352mib with the lowest time
to first outputs among candidates within 2% of that total. We kept
the same bundle and calibration for both panels.

Each order includes eight four-request bursts after a warmup.
Input throughput counts prompt tokens through the last first output
in a one-token probe. Decode counts tokens delivered after all four
streams started in a 64-token run. This input metric differs from
mean streaming time to first token. Peak usage is sampled every
20 ms and can miss transients.

| Seed | First engine | Input gain | Decode gain | Overall gain | Correct MuxRT / SGLang | Lost answers |
|---|---|---:|---:|---:|---:|---|
| 20261218 | SGLang | 14.71% | 17.73% | 17.57% | 18 / 18 | None |
| 20261218 | MuxRT | 11.13% | 18.13% | 17.75% | 18 / 18 | None |
| 20261228 | SGLang | 6.94% | 17.43% | 16.89% | 16 / 16 | None |
| 20261228 | MuxRT | 13.85% | 17.85% | 17.50% | 16 / 16 | None |

All four comparisons sampled 5134 MiB for MuxRT and 5328 MiB for
SGLang. One pre-EOS output differed on seed 20261218. Both engines
answered add/7 incorrectly. All generated IDs matched on seed 20261228.
One counting prompt repeats between panels. The small panels do not
establish general accuracy.

Input throughput missed 10% in the reference-first run of 20261228.
Leaving out any one burst gives 6.19–7.49%. All bursts in both panels
have 263 input tokens. In the missed run the reference took 221.005 ms
and MuxRT took 206.655 ms across eight one-output probes. At that
reference rate MuxRT needs to save about 0.72 ms per burst to pass.
Even the passing reverse run of 20261218 had a paired bootstrap
interval of 7.35–15.59% for input. The decode point estimates all
exceeded 15%. These measurements do not show consistent input gains
above target.

To reproduce, follow the SGLang SmolLM2 row of the previous comparison.
Prepare once, run both orders on seed 20261218, then reuse the bundle,
cache and calibration for 20261228. Only change the seed and report
directory. To audit the archives from the repository root, run the
following with SEED set to either value. The second seed should exit
nonzero after verifying the measurement orders.

```bash
OUT=replays/evidence/agent-mix/bf16-matrix/alternate/packed-mha/sglang/$SEED
python replays/benchmarks/native_stock/check_client_burst.py "$OUT" \
  "$HOME/models/SmolLM2-1.7B-Instruct" bf16 --sglang --completion-slack-pct 2 \
  --check-order --engine-target --isolate-first --width 4 --budget-mib 5328 \
  --seed "$SEED" --sequence-profile extensions/dense-cuda/plain/plugin.json
```
