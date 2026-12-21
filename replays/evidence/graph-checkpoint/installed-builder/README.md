# Installed BF16 decoder builds

On 2026-12-22, used the decoder-runtime files from the local ar-FnxaNddp
preview, a freshly packaged decoder-builder from MuxRT 3079d2e0 (sm_120)
and a standalone decoder-only optimizer from AxonMill 64729da.
Ran outside both checkouts with the export environment active.

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$QWEN3_0_6B" qwen
bin/muxrt-build-decoder "$OPTIMIZER" "$SMOLLM2_135M_INSTRUCT" smol --auto-tune 128 --decode-first
```

For each build the installed smoke check compared cold and warm text with
only the deployed bin on PATH. Renamed the optimizer and builder installation,
moved both output directories to new paths containing spaces, repeated
the smoke check and compared its stdout against the original build.
All comparisons matched. The prompt was “The capital of France is” with
a 12-token budget. The two builds produced the following continuations.

* Qwen3 produced “ Paris. The capital of France is also the capital of the”
* SmolLM2 produced “ Paris. Paris is the largest city in France and the capital”

The receipts identify both exports, the audited checkpoint, the runtime
and the selected plan for the tuned build. Holdout speedups are relative
to the original MuxRT plan. This packaging test does not qualify either
workload against external engines.
