# Final-row search for incremental decoders

2026-12-22. AxonMill 4af83d8 and the MuxRT 0f1935ed CUDA worker on
one RTX 5060 Ti. For each checkpoint the planner measured ten candidates
on both Torch Export and ONNX. The terminal candidates kept the same
history boundary and extended final-row execution from two to ten logical
nodes. The new boundary removed one incompatible residual normalization
fusion on each graph. The engine still validated the unfused dependencies.

Use capacity 640 with BF16 exports from axonmill.compilers.export_decoder.
Run the standalone decoder optimizer against the installed decoder builder.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$EXPORTS/decoder.onnx" \
  --peer-graph "$EXPORTS/decoder.pt2" --auto-tune --max-session-mib 128 --output "$PAIR"
```

The archived ONNX and PT2 reports are run 0 and run 1 respectively.
Each uses two disjoint panels, two launch orders and seven samples per
length and order. Internal timing uses a first token and 16 subsequent
tokens. External qualification uses a first token and 15 subsequent tokens.
To replay selection from this directory without loading models, run

```sh
for s in smol qwen; do
    "$OPTIMIZER" select-graph-v1 "$s-run-0.json.gz" --repeat "$s-run-1.json.gz" \
      --max-session-mib 128 --min-speedup 1 --require-top-scores --verify-policy "$s-policy.json"
done
```

## Results

The balanced selector retained combined_contiguous for SmolLM2 and
chose terminal with paged history for Qwen3. Replaying with --decode-first
instead of --verify-policy chose terminal_contiguous on both. No extra
GPU timings were taken for this alternative ranking.

For each frontend, pool the two panels and both orders per length and
take median first_ns and next16_ns. At 512 tokens terminal reduced
first-token time versus combined by about 2.1% on SmolLM2 and 1.3% on
Qwen3. With contiguous storage for both arms, the reduction was about
1.2% to 1.4%. Next-16 times at this length differed by less than 0.3%
within each layout. Short prompts showed mixed results. On Qwen3 the
balanced winner compared with combined_contiguous had a faster 512-token
prefill but slower next-16 times at every length (roughly 0.5% to 0.7%).
Candidate eligibility checks parity against the seed, not every sibling.

All corresponding terminal and combined variants had identical top-eight
score traces on the timing panels. The selected deployment pairs each
reproduced all 384 archived MuxRT answers from [live calibration](../live-calibration/).
The quality replay used the phase-layouts/quality.py procedure with the
new pairs and those archived peers. No external engine was rerun.
