# Comparing prefill plans with a common decoder backend

AxonMill 2f4afb0, MuxRT 5aa03f42 worker and ar-FnxaNddp preview host,
RTX 5060 Ti, CUDA 13. One BF16 session, capacity 640, 16 direct turns.
All plans use contiguous history and CUDA graph decode. Native matches
the step-suite combined_graph. Terminal extends last-row execution through
eligible projections. Query extends the suffix through the final attention
query. Blocked splits long prompts at 256 rows and skips unused logits.

Median client milliseconds for first ID / next 15 IDs. Each cell pools
eight requests per format after warmup. ONNX ran in table order and
Torch Export in reverse order. Peak is the larger sampled process peak.

| Workload | Layout | Peak MiB | 16 | 128 | 512 |
|---|---|---:|---|---|---|
| SmolLM2 | Native | 546 | 2.156 / 19.843 | 2.483 / 20.286 | 6.868 / 22.070 |
| SmolLM2 | Terminal | 546 | 2.176 / 19.819 | 2.505 / 20.279 | 6.724 / 22.020 |
| SmolLM2 | Query | 546 | 2.066 / 19.715 | 2.368 / 20.035 | 6.648 / 21.887 |
| SmolLM2 | Blocked | 546 | 2.232 / 19.922 | 2.558 / 20.314 | 7.659 / 22.078 |
| Qwen3 | Native | 1474 | 4.534 / 53.696 | 7.295 / 54.175 | 18.488 / 57.807 |
| Qwen3 | Terminal | 1474 | 4.532 / 53.731 | 7.266 / 54.240 | 18.299 / 57.860 |
| Qwen3 | Query | 1474 | 4.559 / 53.729 | 7.283 / 54.242 | 18.094 / 57.727 |
| Qwen3 | Blocked | 1474 | 4.598 / 53.812 | 7.389 / 54.340 | 24.327 / 57.847 |

All 384 timed sequences matched within workload. Each new plan reproduced
the 384 archived answers for each workload on both imports. Query reduced
512-token first-ID medians by 3.2% and 2.1%. Short prompts varied. Keep
the fixed preview unchanged. These are controlled fixed-plan comparisons.
Full automatic selection and external qualification were not repeated.

Run `python3 -B replays/evidence/graph-checkpoint/replay-prefill/recheck.py`
from MuxRT. For a fresh run use the [paired workflow](../graph-prefill/)
with these archived plans. Pass native, terminal, query and blocked to
phase-layouts/replay.py. For each new plan run phase-layouts/quality.py
against step-suite. To regenerate plans, use the step-suite original seed
without scratch_slots or diagnostic_rows with AxonMill cross_node,
allow_replay=True and timed_prompt="auto". Prepare combined_graph,
terminal_graph, terminal_query_graph and blocked_graph with scratch
packing and compact diagnostics against a new ONNX base.
