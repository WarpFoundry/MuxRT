# Greedy output transfer on RTX 5060 Ti

The [unchanged W4A16 plan](../routed-batches/a16.json) ran on the original
Qwen4 checkpoint. The control was 74ef2778 and the candidate was 0117f4bb.
Both used the same host and request client. In [the hashes](binaries.sha256),
base is the control and hint is the candidate. The newer analyzer was used
offline. The only edit to service traces replaces the GPU UUID with GPU-0.

## Client medians

Each process ran five rounds. Each round had two warmups and one measured
request per length, with 16 outputs per request. Columns give TTFT in ms
and subsequent tokens/s in run order. All 180 responses matched the
[previous worker](../routed-batches/density/) on 2,880 IDs and log probabilities.

| Process | 16 | 128 | 512 |
|---|---:|---:|---:|
| compact1 | 185.46 / 52.82 | 711.63 / 55.90 | 2380.48 / 44.59 |
| full1 | 179.76 / 51.71 | 731.54 / 49.73 | 2407.62 / 45.86 |
| full2 | 200.50 / 56.81 | 719.16 / 54.47 | 2393.59 / 45.35 |
| compact2 | 182.90 / 44.81 | 845.39 / 40.57 | 2609.40 / 45.40 |

No consistent end-to-end improvement was measured. This is a comparison
between MuxRT workers. The [Flare accuracy discrepancies](../reference-repeat/)
and matched speed gates remain open.

The unscored path preserved all 768 answers (245 and 248 correct on
the two panels). All five scored continuation lengths matched the
control, including IDs and scores across the resume boundary.
The first four development questions also preserved all five ranked
IDs and scores with top_logprobs enabled. The source manifest passed
verification after the runs.

## Output traffic and prefill cost

Each separate CUPTI capture covered nine requests including warmup.
The copy files contain monotonic start and end times in ns and byte
counts for device-to-host copies of either output size. The control
copied 144 full rows (143,032,320 bytes). The candidate copied 144
blocks of partial results and one full row for serial scoring
(1,583,104 bytes). This reduced output traffic by 98.89%. Other device
traffic is excluded. The analyzer includes the fallback in the measured
128-token request. Ranked alternatives still use a full row.

For the measured 512-token prompt, summed kernel time was 2,053 ms on
the control and 2,047 ms on the candidate. The candidate spent 809 ms
in grouped expert projections and 880 ms in channel and joint projection
tiles. Together these accounted for 82.5% of kernel time. Unoccupied
time in the device window varied from 349 to 913 ms. Neither copy size
nor kernel time alone predicts client latency. Future prefill comparisons
should track both projection families and the gaps between GPU activities.

## Reproduction

Run `bash check.sh` here for the archived comparisons. Use the
[service procedure](../routed-batches/) and [device replay](../../../../benchmarks/decoder_panel/q4-speed/)
for fresh captures. Use 993280 for the control and 4096 for the candidate.
Run [kernels.sh](../routed-batches/density/kernels.sh) with the device report
and full worker TSV before discarding raw activities. The stored kernel
aggregates support call and duration checks only.

Run `check-resume.sh HOST DEPLOYMENT --scores` from the decoder panel
directory and `questions/run-q4.sh HOST DEPLOYMENT PANEL` for each frozen
panel. Verify every input ID against the panel before retaining only
[question ID, emitted token ID] pairs. Checkpoint verification uses
`bash ../verify-input.sh SOURCE`. No model data is written by these tests.
