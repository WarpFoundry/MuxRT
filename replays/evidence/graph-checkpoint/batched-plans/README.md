# Multi-session BF16 graph plans

Use the updated worker and builder from this commit alongside the
muxrt-decoder-runtime-ar-KQ6ISML4 host and AxonMill af1de2e. Both models
use the original BF16 checkpoints, an exported capacity of 128, greedy
generation, no speculation and no pruning. Run once per model with a fresh
WORK directory containing decoder.onnx and decoder.pt2 exported together
by axonmill.compilers.export_decoder. Use the standard interactive scheduler.

```sh
for mode in plain dual
do
    set --
    if [ "$mode" = dual ]; then set -- --parallel-linear --fuse-residual-rms; fi
    "$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$WORK/decoder.onnx" \
        --peer-graph "$WORK/decoder.pt2" --output "$WORK/$mode" --prefill-rows 16 \
        --max-sessions 4 --max-session-mib 1024 --batch-size 4 "$@"
done
PYTHONPATH=. python3 -B replays/evidence/graph-checkpoint/batched-plans/compare.py "$HOST" "$WORK"
```

The initial selection used widths 1, 2 and 4 within each plan. Compare
the final four deployments at the same selected width. Check the shared
diagnostic digest (full logits and IDs), worker, weights, scheduler and
unchanged plan fields. Alternate all four warm processes with two warmups
and ten timed bursts per case. Each burst submits eight mixed-length
requests with up to four live sessions. All generated IDs must match.
This measures time to complete the whole burst, including scheduling.
It does not measure individual first-token or decode latency.

## Results

Median milliseconds pooled across the two import formats on RTX 5060 Ti.
The initial files record an intermediate worker that grouped only parallel
projections and still dispatched each residual separately. Its diagnostic
digest came from the ONNX width search. The final worker groups both kinds
and compare.py verifies the diagnostic digest on all four deployments.
All initial and final output hashes agree for the corresponding workload.

| Checkpoint | Generated per request | Initial plain / dual | Final plain / dual |
| --- | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | 16 | 81.40 / 87.70 | 80.04 / 80.85 |
| SmolLM2-135M-Instruct | 8 | 51.13 / 52.12 | 50.42 / 47.01 |
| Qwen3-0.6B | 16 | 157.71 / 169.45 | 157.80 / 158.35 |
| Qwen3-0.6B | 8 | 96.91 / 103.23 | 97.04 / 97.15 |

The two cases use different prompt sets. The throughput improvement on
one panel does not generalize. Keep both rewrites opt-in. The final
binding replays reached at least three shared requests in prefill and
four in decode for every dual-output node. A separate diagnostic sent
one invalid prompt and checked that the seven peers retained their IDs.
