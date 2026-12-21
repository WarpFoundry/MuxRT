# Release-length selection replay

2026-12-22, RTX 5060 Ti, BF16. MuxRT 102a0295, decoder preview host.
AxonMill was built during development of f1bf96a, before the custom-panel
switch and capacity-boundary adjustment. The final optimizer verified
both saved policies and reproduced the previous external suite byte for byte.

Each checkpoint used capacity 640, ONNX first and Torch Export second.
Run decoder-v1 with both graphs and --auto-tune --no-fusion --decode-first
--max-session-mib 128. This limits the protocol test to original and
contiguous history. Both retained original. The two panels each cover
16, 128 and 512 input tokens. Each trial records first token and next
15 separately, seven samples per order. Both pairs passed audit-decoder-v1.
No external engines were timed. Do not compare these selections with
the full fusion search as a performance test.

From either checkpoint directory run

```sh
"$OPTIMIZER" select-graph-v1 run-0.json.gz --repeat run-1.json.gz \
  --decode-first --max-session-mib 128 --min-speedup 1 --verify-policy policy.json
```
