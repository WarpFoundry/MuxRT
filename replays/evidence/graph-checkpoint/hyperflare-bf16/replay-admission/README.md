# Prefill graph admission after a change in request lengths

We compared the four-entry prefill graph cache in 96c0bd3e with the
new policy on an RTX 5060 Ti 16 GiB. A third sighting of a shape in
a short interval can reclaim an idle entry sooner. The memory bound,
graph key and arithmetic are unchanged.

## Request trace

With a single slot and log probabilities enabled, the prompt length
identifies the graph. A prompt longer than the 512-token grant cannot
take the first-window graph path because it needs more than one grant.
The trace simulates admission from the real request lengths. It does
not instrument the GPU. Both policies admitted 19 graphs and served 13
hits during the holdout questions, and 43 graphs and 16 hits during
development. After the holdout, the 512-token capture moved from trial
7 to trial 3. The 16- and 128-token captures remained at trial 2.

From this directory run `bash trace.sh INCLUDE PANELS` with the
`src/plugins/devices/cuda/native/include` directory of each revision and
the two JSON files from the [question builder](../../../../benchmarks/decoder_panel/questions/).

## Service measurements

The four fresh processes used the [previous installation](../activation-window-4b-4b41dad9/)
with the same a61f45d6 host, Qwen3.5-4B Torch Export checkpoint, BF16
weights and KV, graph rounding, mixer-matrix tails, one greedy session,
1,024-token context, no pruning, speculation or prefix reuse. Each process
ran 30 requests, answered 384 holdout questions in both orders, then
repeated the 30 requests. The three input lengths were interleaved.
Medians include eight requests per length after two warmups, including
any capture that occurred after warmup.

Run `bash recheck.sh` to check all outputs against the archived MuxRT
capture and print both timing rounds. To repeat, build each worker
with the default architecture list via `extensions/hybrid-cuda/build.sh`
in a disposable runtime. Import the same checkpoint using
`--context-tokens 1024 --max-sessions 1`. Build the [solo client](../direct-2b-4b/prepare-client.sh)
and use the local invocation from [the sequential runner](../../../../benchmarks/decoder_panel/run-graph-sequential.sh)
with holdout.json. Save each JSON with gzip -n in the order shown below.

| Process | Initial 512 TTFT (ms) | After questions 16 TTFT | 128 TTFT | 512 TTFT | 512 next 15 (ms) |
|---|---:|---:|---:|---:|---:|
| next.1 | 82.347 | 23.842 | 28.634 | 83.178 | 274.950 |
| prior.1 | 82.650 | 23.518 | 28.295 | 84.667 | 275.114 |
| prior.2 | 82.700 | 23.695 | 28.388 | 84.741 | 274.701 |
| next.2 | 82.659 | 23.452 | 28.180 | 82.690 | 274.731 |

The 512-token median after the questions fell by 1.489 and 2.051 ms.
Shorter lengths and decode showed mixed changes. All four processes
matched the archived 960 timing token IDs and scores and all 384
questions in both orders. These runs exercised only MuxRT. The previous
answer losses remain and the external release comparison is still open.
