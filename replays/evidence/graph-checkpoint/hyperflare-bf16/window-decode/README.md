# Prefill limits and subsequent greedy decoding

On 2026-12-23 the [installed 0efcfcf2 build](../installed-0efcfcf2/bundle/)
ran direct imports of the original Qwen3.5 BF16 checkpoints on an RTX 5060 Ti.
Each used one session, context 1024, default layer views and greedy top-1.

| Size | Requests | Different token sequences | Different log probabilities | First-token differences vs archived MuxRT |
|---|---:|---:|---:|---:|
| 0.8B | 1,152 | 0 | 0 | 0 |
| 2B | 1,152 | 0 | 0 | 0 |
| 4B | 1,152 | 0 | 0 | 0 |

Each of the 384 prompts ran three times. The 512-token limit split
5 prompts, 256 split 69, and 127 split 279 per model. Each request
returned one prefill result and two decode steps. The scheduling traces
confirm actual per-step progress. All three tokens and scores agreed
across the limits. The first result also matches the
[earlier single-token captures](../staged-residual/local/), including
their errors. These limits cannot account for the observed lost answers.
Other limits, longer generations and simultaneous requests are untested
here. This is an internal consistency check without a new peer run.

Run `bash recheck.sh /path/to/questions.json` from this directory with
the frozen panel. To collect new captures use the [window stability
driver](../../../../benchmarks/decoder_panel/README.md#window-stability-through-decode)
with count 3. The raw files are gzip-compressed JSON lines in request order.
