# Reusing MXFP8 weights across prefill rows

On the RTX 5060 Ti each eligible block reads four output channels.
Extending its input span from eight rows to sixteen reuses each decoded
pair twice as often. The arithmetic still follows the same 128 column
chains, adjacent-column merge and final tree. Eight-row tails and
unaligned addresses retain the earlier dispatch. No changes to
single-token decode, cache layout, model bytes or activation precision.

## GPU trace

All times in ms, from a single measured prefill at each length. The
projection column sums MXFP8 channel and joint tile kernels, including
narrow joint launches. GPU totals cover all prefill kernels and exclude
transfers and idle time.

| Schedule | Projection 16 / 128 / 512 | All kernels 16 / 128 / 512 |
|---|---:|---:|
| [Control](../packed-scale/) | 9.97 / 66.01 / 265.04 | 41.21 / 209.98 / 834.60 |
| All | 11.69 / 70.41 / 282.73 | 42.90 / 214.05 / 851.33 |
| Standalone | 10.25 / 64.65 / 259.85 | 41.42 / 208.42 / 829.05 |
| Split | 10.82 / 64.57 / 258.64 | 42.03 / 208.03 / 825.12 |
| Final | 9.96 / 64.77 / 259.91 | 41.21 / 208.65 / 829.07 |

The control uses the [prior trace](../packed-scale/). Rebuilding from
cab6c043 reproduced its installed worker, client and descriptor hashes.
The first trial enlarged the tiles in both joint and standalone launches.
The second kept eight rows in joint launches. The third launched each
eligible wide target separately, sharing the original activation rounding
pass. The number of launches can therefore change.

## Reproduction

For each trial apply its compressed patch to cab6c043. For the final
worker use the code in this commit without a patch. Follow the
[preload build](../dynamic-preload/#reproduction) with the same plan,
using a fresh deployment for each version. Run
`bash extensions/mixed-moe/check-experts.sh "$MODEL" "$LAYOUT"` to compare
standalone and joint launches against separate eight-row tiles.
Use the [q4-speed profiler](../../../../benchmarks/decoder_panel/q4-speed/)
in muxrt mode at round zero with memory tracing, then run its device
command with 4096 output bytes. Aggregate kernels with
[the waves script](../exact-products/waves.sh). The trace arms ran
sequentially. Other imports during setup can affect I/O. No client
timings from these traces are used to claim a service speedup.
Run `bash check.sh` here to verify the counts, kernel totals, prompt
IDs, generated IDs and scores against the frozen trace.

## Selected schedule

The final worker uses the standalone schedule for aligned MXFP8 spans
divisible by 16 with at least 32 rows. It retains eight-row blocks at
16 rows, where every trial increased projection cost. The split trial
added launches for only a small additional gain on long inputs.

The final native stream reproduced the [original score digest](../vocabulary-rounding/)
for all 95,354,880 FP32 logits on 384 development prompts. Run
`bash verify-scores.sh "$MODEL" "$LAYOUT" "$PLUGIN_JSON" "$QUESTIONS"`
using the installed descriptor and frozen development panel. The script
streams scores directly to the digest. The holdout was excluded. The
comparison with independent Flare and its precision checks remain open.
