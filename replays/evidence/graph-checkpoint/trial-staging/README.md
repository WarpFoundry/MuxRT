# Staging alternative BF16 graph plans

Use AxonMill 173762d with a matching decoder builder and runtime.
Run in AxonMill for each SmolLM2-135M-Instruct and Qwen3-0.6B export
(capacity 640, both .pt2 and .onnx).

```sh
python3 -Bm tests.check_trial_staging "$HOST" "$EXPORT"
```

The test runs four individual imports from one base and repeats them with
`--stage-plans`. Prefill limits are 32, 16, 8 and 4. The test verifies
each plan and all weights, compares deployment files, workers, mappings
and manifests by digest, and rejects aliases to the original base.

| Input | Individual imports (s) | Group (s) | Unique weight bytes in group |
| --- | ---: | ---: | ---: |
| SmolLM2 ONNX | 0.96 | 0.32 | 269193856 |
| SmolLM2 Torch | 1.01 | 0.31 | 269193856 |
| Qwen3 ONNX | 6.50 | 1.32 | 1192427520 |
| Qwen3 Torch | 6.22 | 1.30 | 1192427520 |

These are single observations on ext4 with other work running. Counts
cover candidate files only. The previous optimizer already deduplicated
files after each import. The new path avoids writing redundant intermediate
copies. These measurements exclude export, base import, AxonMill checks,
measurement and publication. They cannot establish a total disk peak,
a full build speedup or any inference speedup.

For a separate live integration run on SmolLM2 use the two exported files
and the [16/128/512 panels](../phase-providers/). Recompute the saved
decision from this directory.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$P/decoder.onnx" \
  --peer-graph "$P/decoder.pt2" --prefill-rows 512 --stream-turns 16 \
  --max-session-mib 512 --measure-plans ../phase-providers/screen.json \
  ../phase-providers/holdout.json --output "$OUT"
"$OPTIMIZER" select-graph-v1 run-0.json.gz --repeat run-1.json.gz \
  --max-session-mib 512 --min-speedup 1 --verify-policy policy.json
```

The measured choice was combined. Both delivered weights had link count
one after trial cleanup. After relocating the pair, both imports produced
[198, 1, 520, 9531, 198, 57, 5248, 18948] for input [1, 8, 15] with
a budget of eight greedy tokens on an RTX 5060 Ti.
