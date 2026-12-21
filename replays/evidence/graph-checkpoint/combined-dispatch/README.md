# Packed decode calibration with shared prefill

Single RTX 5060 Ti, CUDA 13, BF16, one session, capacity 640. The
[original suite](../decoder-runtime-suite/) supplies the combined_contiguous
plan for each shape. The new comparison uses 17 output IDs (first plus
16), two panels and seven measured samples per length and frontend.
The external comparison uses 16 IDs in total. No vLLM or SGLang timing
was collected here.

## Reproduction

Use an empty working directory T. For each S in smol and qwen, save
the source plan as T/S.json. Export each checkpoint as in the original
suite. For each F in onnx and pt2 import without a plan into T/S-base-F.
Import the ONNX base with S.json into T/S-control. Use a 16-turn direct
stream with inherited placement. With AxonMill on PYTHONPATH, run the
following for both controls and then run trial.py once.

```sh
python3 -Bm axonmill.compilers.graph_profile "$HOST" "$T/$S-control" "$COLLECTOR" \
    --prompt-tokens 512 --decode-steps 15 --calibrate-projections "$T/$S-cal" \
    --filter-regressions > "$T/$S-profile.json"
```

```sh
python3 -B trial.py "$T" "$HOST"
python3 -B probe.py "$T" "$HOST"
```

The second command makes separate test deployments that deliberately
request an eligible single-row index for a delegated matrix. It checks
actual prefill and decode bindings against the control IDs. These test
choices never enter the measured competition.

## Measurements

Medians in ms for 16 / 128 / 512 input tokens pool both panels and
both imports. Selection uses the stricter per-panel checks in policy.json.

| Workload and plan | First token | Next 16 | Peak MiB |
|---|---|---|---:|
| SmolLM2 native | 2.198 / 2.535 / 6.862 | 23.013 / 23.416 / 25.306 | 546 |
| SmolLM2 shared | 2.197 / 2.625 / 6.069 | 23.017 / 23.431 / 25.329 | 558 |
| SmolLM2 calibrated | 2.207 / 2.519 / 6.852 | 22.039 / 22.479 / 24.357 | 546 |
| SmolLM2 calibrated shared | 2.212 / 2.615 / 6.077 | 22.074 / 22.485 / 24.349 | 558 |
| Qwen3 native | 4.562 / 7.410 / 18.616 | 59.137 / 59.739 / 63.586 | 1474 |
| Qwen3 shared | 4.571 / 6.722 / 18.113 | 59.112 / 59.737 / 63.614 | 1486 |

MuxRT b19da419 and AxonMill 2ba6a97. Calibration passed on SmolLM2.
Adding its single-row choice to shared reduced pooled next-16 latency
by 3.9% to 4.1% versus shared alone. Both shared plans exceeded the
control peak. The native plan ranked ahead of calibrated on the screen.
Qwen3 did not pass the independent 5% calibration test. No calibrated
alternatives entered its competition. Both selections retained native.

The [binding probe](probe.txt) counts cuBLAS calls and fixed choices
at each step. Both layouts retained the selected single-row launches
during decode. To verify the archived policies, decompress each model's
policy and replay the two compressed reports with AxonMill.

```sh
gzip -dc policy.json.gz > "$T/policy.json"
python3 -Bm axonmill select-graph-v1 run-0.json.gz --repeat run-1.json.gz \
    --max-session-mib 128 --min-speedup 1 --verify-policy "$T/policy.json"
```
