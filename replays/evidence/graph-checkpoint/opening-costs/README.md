# Predicting the next unbatched prefill · 26 December 2026

Three Qwen3.5 BF16 checkpoints, one RTX 5060 Ti 16 GiB, one request at a
time. We sent 30 requests to each fresh server, alternating 16, 128 and
512 input tokens and asking for four greedy tokens. Each row below
replays four predictors on exactly the same dispatch durations. Values
are mean absolute prediction errors in milliseconds on the last 24
requests. They do **not** measure a change in inference latency.

| Size | Recorded service | Shared EMA | Shared recent | Length EMA | Length recent |
|---|---|---:|---:|---:|---:|
| 0.8B | Shared | 5.07 | 3.94 | 0.58 | 0.31 |
| 0.8B | Length | 5.09 | 3.87 | 0.59 | 0.31 |
| 2B | Shared | 12.10 | 8.83 | 0.78 | 0.43 |
| 2B | Length | 12.01 | 8.79 | 0.50 | 0.27 |
| 4B | Shared | 27.21 | 19.87 | 0.90 | 0.49 |
| 4B | Length | 30.54 | 19.92 | 15.32 | 4.04 |

All 360 generated IDs agreed across the two services. This is a
single-session forecast test. It cannot establish concurrent throughput,
tail latency, or answer retention on a labeled panel.

## Reading the replay

The EMA gives the latest sample a weight of 0.2. Recent uses the same
startup rule for two samples and then a rolling median of up to five.
Length uses the integer base-two logarithm of the declared input length.
We borrowed the idea of robust shape-specific cost histories from
[Hyperflare's scheduler](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/scheduler/cost.rs).
MuxRT measures the worker round trip. It keeps histories per plan and
stage, with no device-specific timing dependency in the scheduler.

Prewarming can race the first request. We infer whether the first trip
entered the warm history from the presence of an estimate at the first
repeat of its key. The replay checks every subsequent estimate and the
initial values. Only the 4B length run retained its first 129.40 ms
prefill. The next 16-token turn took 25.64 ms. With just two samples the
third forecast was still 108.64 ms. A prior 4B attempt lost the first
client response at the 20-second timeout. We increased that timeout to
120 seconds and repeated the entire run.

## Reproduce

Run `bash check.sh` here with jq and GNU coreutils. For a fresh trace,
run `bash capture.sh HOST CHECKPOINT >new.jsonl` with socat installed.
Use a short private temporary path for the Unix socket. Each record keeps
the generated IDs, first worker duration and estimate before dispatch.

The shared runs used the host from 911ee7e1 and the installed 73bcd188
hybrid worker. The length runs used this change with the worker rebuilt
for sm_120. Compile the Rust release binary with scheduler,decoder-chat
and no default features. Keep the native probe and plugins next to the
binary as in the decoder runtime archive. Reimport each checkpoint. The
new host SHA-256 was `1a73853689fff4a3de13d65e7c57e7c0a19daabae630f0c37cdb37c40901c032`
and the worker SHA-256 was `7a80605ab19d0d9e2ff76ffeddac7600c15cad17695647308ce50fc7f7ddd7ea`.
