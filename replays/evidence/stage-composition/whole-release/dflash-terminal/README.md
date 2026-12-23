# Target-only DFlash turns

The original frozen Qwen3 4B short workload took 12.265 seconds across 42 service requests. The sum of 48 model-step intervals was 12.190 seconds. These measurements locate the work inside the model worker and include GPU waits. [Worker intervals](frozen-worker-steps.jsonl.gz) · [Totals](worker-time.json)

The decoding plugin now prepares draft KV and target features according to the remaining output budget. The target still commits the accepted KV before yielding its final prediction. A package can supply `prefill_token` to produce the same prompt KV and greedy token without exporting intermediate hidden states. The package owns this optional callable. The scheduler and worker wire protocol receive the usual progress and output. [Implementation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/plugins/llm/decoding/dflash_block.py) · [Package contract](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/model-packages.md#target-only-dflash-prefill)

## Frozen 4B releases on the RTX 5060 Ti

The stage provider, target weights, draft weights, decoder options, fixed grant, worker affinity and startup probe results were held constant across the terminal-request comparison. Both arms staged the same [optional provider change](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/whole-release/dflash-terminal/prefill-token.patch) against the packed-gate package. The previous arm used the MuxRT adapter from `2e3d351`. The current arm used `cdabda0`. The model release revision identifies the resulting package separately in each arm.

Four independent service starts ran previous/current/current/previous. Each start used the original 42 prompts and tested a one-token cap, a two-token cap and a stop on the first predicted token. All 504 outputs matched the frozen prefixes. Neither arm drafted a token in these cases. The median latencies are close and the direction varies by case. [Replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/dflash_terminal.py) · [Request samples and grants](terminal.json.gz) · [Summary](latency.json)

| Request | Previous median | Current median |
| --- | ---: | ---: |
| One token | 40.028 ms | 40.042 ms |
| Two tokens | 63.181 ms | 63.192 ms |
| Stop on the first token | 40.124 ms | 40.059 ms |

The full 64- and 256-token panels used the same EOS policy as their frozen references. The final packages reproduced all 42 short and 64 long sequences and held the expected stage bindings, fixed grants and readiness receipts. Short measured 250.111 decode and 219.296 whole-request tok/s. Long measured 124.717 and 119.619 tok/s. Both panels remained below both prior rate maxima. The four additional short starts in the summary isolate the initial draft-state change with the original prefill interface. [All rates](generation.json) · [Short receipt](final-short-receipt.json) · [Long receipt](final-long-receipt.json)

Two 64-token sessions overlapped on one GPU worker, produced their separate expected sequences, and released the fixed allocation on stop. The replay also checked the oversized input and subsequent request boundaries. Seventeen small real-network tests exercised the Python adapter, including the ordinary target, fixed-width tree and target-only hook. [Interleaving and release](sessions.json) · [Adapter tests](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/dflash_block.py)

## Device pool usage at the prefill boundary

A separate worker run measured eight requests per arm after startup. It synchronized the current private CUDA pool, reset its used-memory high watermark at prefill entry and read the current and high values at return. The fixed reservation stayed at 12,928 MiB on the GPU in both arms. Instrumentation ran only on explicitly measured requests and was absent from the latency comparison. [Pool samples and activation receipts](prefill-storage.json) · [Diagnostic wrapper appended to each staged adapter](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/whole-release/dflash-terminal/pool-instrumentation.txt)

For the 138-token prompt with output cap one or two, additional live bytes at the prefill peak fell from 36,812,880 to 33,280,080. Both caps dropped 3,532,800 bytes of retained draft features. The 30-token prompt saved 768,000 bytes. On an unexpected first-token stop with a 64-token cap, the same feature storage was released, with the same peak as the previous implementation. Ordinary continuing requests retained the original features and peak. Stage-specific savings describe usage within the fixed grant.
