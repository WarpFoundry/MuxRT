# Verification slice comparisons

Each release retained the original architecture, weights, arithmetic, proposal width and fixed resource declarations. The selected decoder profile's `rounds_per_step` option changed from 4 to 12. The service used the same deployment CPU set (0–7), timestamp boundaries, prompts, repeats, warm-ups and output caps as its frozen control. These results measure solo execution. Longer verification slices may change competing requests' response times.

SmolLM2-1.7B-Instruct kept its short-panel 512-position graph and the eager long-panel verifier. All 48 short and 64 long replies matched token-for-token. The long panel used four warm-up requests followed by 32 prompts twice at a 256-token cap. Separately enabling a 1280-position verifier graph on the long panel changed the token at position 197 (zero based) on its first measured prompt. The graph experiment was rejected at that point. [SmolLM2 results](smol.json) · [Mismatch](long-graph-rejected.json)

Use `python3 -m replays.benchmarks.stage_composition.request_rate REFERENCE.jsonl.gz REPLAY.jsonl.gz` to recompute an end-to-end rate from either release. The command checks input tokens, request identity and all output tokens before reporting throughput.

The INT8 EAGLE3 package used its own round loop. In 12/4/4/12 order, four fresh service starts replayed 16 prompts three times after 16 warm-ups. Each run reproduced the same 48 outputs as the original confirmation panel. This comparison qualifies solo throughput of the selected profile; the package still owns its yield boundaries. [EAGLE3 crossover](eagle.json)
