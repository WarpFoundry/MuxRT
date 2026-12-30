# MXFP8 scale application on RTX 5060 Ti

All runs used the [same first-route W4A16 plan](../routed-batches/a16.json)
and the original nine shards. The worker can apply a power of two directly
from its biased scale byte. E8M0 and FP32 use bias 127. The code handles
the subnormal factor at byte zero explicitly and preserves the previous
exponent behavior at 255. The multiplication rounds to FP32 before the
existing FMA chains. Weight files, block scales, activation rounding
policy, NVFP4 experts, KV format and reduction order are unchanged.

## Service runs

Each fresh process ran five rounds, each with two warmups per length
and one measured request per length. Cells give median client TTFT in
milliseconds and subsequent decode tokens/s over 15 intervals. Rows
are in service run order. The two series had separate control processes.

| Process | 16 tokens | 128 tokens | 512 tokens |
|---|---:|---:|---:|
| scaled1 | 170.76 / 58.94 | 695.35 / 58.52 | 2347.72 / 49.17 |
| base1 | 192.77 / 60.01 | 698.69 / 53.37 | 2367.38 / 47.96 |
| base2 | 173.22 / 60.53 | 696.67 / 57.38 | 2354.71 / 48.19 |
| scaled2 | 168.53 / 53.59 | 706.07 / 56.54 | 2371.47 / 48.37 |
| full1 | 168.27 / 60.54 | 696.17 / 57.49 | 2357.15 / 47.84 |
| base3 | 174.20 / 48.65 | 717.79 / 52.74 | 2355.96 / 47.48 |
| base4 | 178.79 / 59.72 | 695.29 / 55.74 | 2364.72 / 49.53 |
| full2 | 186.15 / 57.39 | 705.59 / 51.62 | 2345.63 / 47.56 |

The scaled trial covered all MXFP8 paths, including activation scaling.
It reduced short-prompt decode throughput in both pairs. The full variant
changes only full eight-row prefill tiles in the four-channel dispatch.
It leaves short grants and single-token decode unchanged. Client results
vary in both directions. Neither series establishes a consistent service
speedup or Flare parity.

## Independent GPU captures

Summed duration of MXFP8 channel_tile and wide joint_tile kernels in ms,
one measured prefill window per length and process. The script also
reports totals including other MXFP8 projections and activation kernels.

| Worker | 16 | 128 | 512 |
|---|---:|---:|---:|
| base | 17.247 | 136.638 | 548.371 |
| scaled | 16.735 | 133.128 | 532.829 |
| full | 16.742 | 133.334 | 534.035 |

The full variant reduced the measured wide projection time in each
window. At 512 tokens the sum across all kernels fell from 2,059 to
2,040 ms. Traces include CPU submission gaps and are separate from
the uninstrumented client measurements. The full and base workers
were captured in different processes with uncontrolled system load.

## Numerical checks

The native expert test compares the scaling helper to the previous
device ldexpf for every BF16 and E4M3 bit pattern at all 256 scale
bytes. It compares 16,842,752 results by bits, permitting any NaN payload
when both values are NaNs. The projection tests also compare complete
output buffers. The eight service runs matched the archived control on
all 5,760 generated IDs and selected-token log probabilities.

For each variant the [full vocabulary comparison](../grant-order/#comparing-native-implementations)
used the same 29 prompts and two output positions with a 127-token grant.
The harness checked incremental output against full recomputation in each
arm, then compared every byte across builds. Both [scaled](scaled-logits.json)
and [full](full-logits.json) matched the original on 14,402,560 FP32 values
each. The raw vectors are temporary and the summaries preserve their digests.

## Reproduction

Use eeef94ce for the original decoder with the current comparison tool,
apply the decompressed [trial patch](scaled.patch.gz) to that revision for
scaled, or use the implementation shipped with this report for full.
Build the worker from each source tree with the same A16 plan and run
the [service procedure](../lookup-tiles/#reproduction). Run
`bash extensions/mixed-moe/check-experts.sh MODEL LAYOUT` for the native
test and follow the comparison command linked above. Use
[device tracing](../../../../benchmarks/decoder_panel/q4-speed/)
with the 4096-byte marker and run
[kernels.sh](../routed-batches/density/kernels.sh) on each device report
and raw TSV. GPU UUIDs in client traces are replaced with GPU-0.

Run `bash check.sh` here to replay archived comparisons, cross-check
aggregate kernel counts and times, and print total and wide MXFP8 ms.
The two columns are based on the captured encoding and template symbols.
Verify the [input manifest](../verify-input.sh) before and after GPU runs.

## Service regression

The [full variant](https://github.com/WarpFoundry/MuxRT/commit/b08d722d)
matched the original worker on every ID and score in the
[continuation test](resume.json) at prompt lengths 16, 128, 512, 513 and
1009. The two frozen panels matched the control on all 768 emitted IDs
with 245/384 development and 248/384 holdout answers correct. The
[Flare discrepancies](../reference-repeat/) remain. Both panels ran
through the installed service using the decoder panel scripts
`questions/run-q4.sh HOST DEPLOYMENT PANEL` and the continuation check
used `check-resume.sh HOST DEPLOYMENT --scores`. Input IDs were checked
against each frozen panel before saving question and token ID pairs.
The source manifest matched before and after testing.
